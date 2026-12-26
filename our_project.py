from nn import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
import torch
import torch.nn as nn


FEATURE_IMAGE_SIZE = 128
FEATURE_BATCH_SIZE = 64
FEATURE_DIM = 1280


import hashlib
import os
import time

FEATURE_CACHE_DIR = "feature_cache"


def _get_cache_path(x, image_size, cache_dir=FEATURE_CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    h = hashlib.sha256()
    h.update(f"mobilenet_v2_{image_size}_{x.shape}_".encode("utf-8"))
    h.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    digest = h.hexdigest()[:16]
    return os.path.join(cache_dir, f"features_{len(x)}_{image_size}_{digest}.npy")


def extract_features(images, batch_size=FEATURE_BATCH_SIZE,
                     image_size=FEATURE_IMAGE_SIZE, verbose=True,
                     use_cache=True, cache_dir=FEATURE_CACHE_DIR):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    if batch_size <= 0 or image_size < 32:
        raise ValueError("batch_size must be positive and image_size >= 32")

    x = np.asarray(images, dtype=np.float32)

    if x.ndim == 1:
        if x.shape[0] != 784:
            raise ValueError(f"Expected a 784-pixel image, got shape {x.shape}")
        x = x.reshape(1, 28, 28)
    elif x.ndim == 2:
        if x.shape[1] == 784:
            x = x.reshape(len(x), 28, 28)
        elif x.shape == (28, 28):
            x = x.reshape(1, 28, 28)
        else:
            raise ValueError(f"Expected (N, 784) or (28, 28), got {x.shape}")
    elif x.ndim == 3:
        if x.shape[1:] != (28, 28):
            raise ValueError(f"Expected (N, 28, 28), got {x.shape}")
    else:
        raise ValueError(f"Unsupported image shape: {x.shape}")

    if len(x) == 0:
        raise ValueError("No images were given to extract_features")

    if x.min() < 0:
        raise ValueError("MNIST pixel values must be non-negative")
    if x.max() > 1.0:
        x = x / 255.0

    cache_path = None
    if use_cache:
        cache_path = _get_cache_path(x, image_size, cache_dir=cache_dir)
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.shape == (len(x), FEATURE_DIM) and np.isfinite(cached).all():
                if verbose:
                    print(f"Loaded cached features from {cache_path} ({cached.shape})")
                return cached.astype(np.float32, copy=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"Extracting features on device: {device}")

    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    backbone = nn.Sequential(
        model.features,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(1),
    ).to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    n = len(x)
    show_progress = verbose and n > batch_size
    all_features = []
    start_time = time.time()

    with torch.no_grad():
        for batch_index, start in enumerate(range(0, n, batch_size)):
            stop = min(start + batch_size, n)

            batch = torch.from_numpy(x[start:stop].copy()).unsqueeze(1).to(device)
            batch = F.interpolate(
                batch,
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            )
            batch = batch.repeat(1, 3, 1, 1)
            batch = (batch - mean) / std

            features = backbone(batch)
            all_features.append(
                features.cpu().numpy().astype(np.float32, copy=False)
            )

            if show_progress and ((batch_index + 1) % 20 == 0 or stop == n):
                elapsed = time.time() - start_time
                print(
                    f"\rExtracting features: {stop}/{n} images ({elapsed:.1f}s)",
                    end="",
                    flush=True,
                )

    if show_progress:
        print()

    features = np.concatenate(all_features, axis=0)
    if features.shape != (n, FEATURE_DIM):
        raise RuntimeError(f"Unexpected feature shape: {features.shape}")
    if not np.isfinite(features).all():
        raise RuntimeError("Feature array contains NaN or infinity")

    if use_cache and cache_path is not None:
        np.save(cache_path, features)
        if verbose:
            print(f"Saved extracted features to {cache_path}")

    return features


def train_on_embedding(X_train, y_train, X_validation, y_validation, params, activation):
    X = extract_features(X_train)
    X_val = extract_features(X_validation)
    

    params = train(X, y_train, X_val, y_validation, params, activation, epochs=20, learning_rate=0.1)
    parameters, history = params
    MODEL["parameters"] = parameters
    MODEL["activation"] = activation
    return parameters, history


def build_model(layer_sizes, activation):
    act = nn.ReLU if activation == "relu" else nn.Sigmoid
    layers = []
    for i in range(len(layer_sizes) - 1):
        layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
        if i < len(layer_sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


def to_tensors(X, y):
    return (torch.tensor(X, dtype=torch.float32),
            torch.tensor(np.argmax(y, axis=1), dtype=torch.long))


def evaluate(model, X, y, loss_fn):
    model.eval()
    with torch.no_grad():
        out = model(X)
    pred = out.argmax(1)
    return loss_fn(out, y).item(), (pred == y).float().mean().item(), pred.numpy()


def train_model(model, train_set, val_set, epochs=20, learning_rate=0.1, batch_size=64):
    X_train, y_train = train_set
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_train))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss_fn(model(X_train[idx]), y_train[idx]).backward()
            optimizer.step()

        for name, (X, y) in (("train", train_set), ("val", val_set)):
            loss, acc, _ = evaluate(model, X, y, loss_fn)
            history[f"{name}_loss"].append(loss)
            history[f"{name}_acc"].append(acc)

        print(f"Epoch {epoch:02d}/{epochs} | "
              f"Train Loss: {history['train_loss'][-1]:.4f}, Acc: {history['train_acc'][-1]:.4f} | "
              f"Val Loss: {history['val_loss'][-1]:.4f}, Acc: {history['val_acc'][-1]:.4f}")

    return history


def classification_report(cm):
    support = cm.sum(axis=1)
    correct = np.diag(cm)
    precision = correct / np.maximum(cm.sum(axis=0), 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    total = support.sum()

    lines = [f"{'class':>12}{'precision':>11}{'recall':>9}{'f1-score':>10}{'support':>9}", ""]
    for c in range(len(cm)):
        lines.append(f"{c:>12}{precision[c]:>11.4f}{recall[c]:>9.4f}{f1[c]:>10.4f}{support[c]:>9}")
    lines.append("")
    lines.append(f"{'accuracy':>12}{'':>20}{correct.sum() / total:>10.4f}{total:>9}")
    for name, weights in (("macro avg", np.ones(len(cm))), ("weighted avg", support)):
        values = [np.average(v, weights=weights) for v in (precision, recall, f1)]
        lines.append(f"{name:>12}{values[0]:>11.4f}{values[1]:>9.4f}{values[2]:>10.4f}{total:>9}")
    return "\n".join(lines)


# ===== Evaluation & Integration =====
OUT_DIR = "results"


def _slug(name):
    return name.lower().replace(" ", "_")


def plot_results(history, model_name, out_dir=OUT_DIR):
    """One figure for train/val loss and one for train/val accuracy."""
    os.makedirs(out_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    paths = []
    for key, label in (("loss", "Loss"), ("acc", "Accuracy")):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(epochs, history[f"train_{key}"], marker="o", ms=3, label=f"Training {label}")
        ax.plot(epochs, history[f"val_{key}"], marker="s", ms=3, label=f"Validation {label}")
        ax.set(title=f"{model_name}: {label}", xlabel="Epoch", ylabel=label)
        ax.set_xticks(list(epochs))
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        paths.append(os.path.join(out_dir, f"{_slug(model_name)}_{key}.png"))
        fig.savefig(paths[-1], dpi=200)
        plt.close(fig)
    return paths


def plot_confusion_matrix(cm, model_name, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(title=f"{model_name}: Confusion Matrix (test)",
           xlabel="Predicted class", ylabel="True class",
           xticks=range(len(cm)), yticks=range(len(cm)))
    fig.tight_layout()
    path = os.path.join(out_dir, f"{_slug(model_name)}_confusion.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def class_metrics(cm):
    support = cm.sum(axis=1)
    correct = np.diag(cm)
    precision = correct / np.maximum(cm.sum(axis=0), 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return precision, recall, f1, support


def _table(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    return t


def _image(path, width=460):
    h, w = plt.imread(path).shape[:2]
    return Image(path, width=width, height=width * h / w)


def build_report(results, dataset_info, setup_notes, path="Project_Report.pdf",
                 out_dir=OUT_DIR):
    """results: {name: {"history", "cm", "test_loss"}} where cm is the test confusion matrix."""
    s = getSampleStyleSheet()
    P = lambda text, style="BodyText": Paragraph(text, s[style])
    story = [P("MNIST Digit Classification: Evaluation Report", "Title"),
             P("1. Data and Preprocessing", "Heading1")]
    story.append(_table([["Item", "Value"]] + [list(r) for r in dataset_info], [180, 280]))
    story += [Spacer(1, 8),
              P("Cleaning removes non-finite, out-of-range, blank or constant images and "
                "invalid labels. The split is stratified 70% / 15% / 15% (seed 42)."),
              P("<b>Change made to the data:</b> each 28x28 grayscale image is upscaled to "
                "128x128 (bilinear), repeated over 3 channels and normalized with ImageNet "
                "mean and standard deviation, so that it fits a pretrained CNN. A frozen "
                "MobileNetV2 then turns each image into a 1280-value feature vector. "
                "Upscaling adds no new information; it only matches the input the "
                "backbone was designed for."),
              P("2. Experimental Setup", "Heading1")]
    story += [P(n) for n in setup_notes]

    summary = {}
    for k, (name, r) in enumerate(results.items()):
        h, cm = r["history"], r["cm"]
        precision, recall, f1, support = class_metrics(cm)
        acc = np.trace(cm) / cm.sum()
        summary[name] = dict(val_acc=h["val_acc"][-1], val_loss=h["val_loss"][-1],
                             acc=acc, loss=r["test_loss"], f1=f1.mean(), cm=cm,
                             gap=h["train_acc"][-1] - h["val_acc"][-1],
                             best_epoch=int(np.argmin(h["val_loss"])) + 1,
                             epochs=len(h["val_loss"]))
        loss_png, acc_png = plot_results(h, name, out_dir)
        cm_png = plot_confusion_matrix(cm, name, out_dir)
        story += [PageBreak(), P(f"{k + 3}. {name}", "Heading1"),
                  P("Training Curves", "Heading2"),
                  _image(loss_png), _image(acc_png), PageBreak(),
                  P("Classification Report (test set)", "Heading2")]
        rows = [["Class", "Precision", "Recall", "F1-score", "Support"]]
        rows += [[str(c), f"{precision[c]:.4f}", f"{recall[c]:.4f}", f"{f1[c]:.4f}",
                  int(support[c])] for c in range(len(cm))]
        for label, w in (("Macro avg", None), ("Weighted avg", support)):
            rows.append([label] + [f"{np.average(v, weights=w):.4f}"
                                   for v in (precision, recall, f1)] + [int(support.sum())])
        rows.append(["Accuracy", "", "", f"{acc:.4f}", int(support.sum())])
        story += [_table(rows, [100, 85, 85, 85, 70]), Spacer(1, 10),
                  KeepTogether([P("Confusion Matrix", "Heading2"), _image(cm_png, 350)])]

    # The winner is chosen on validation data so the test set stays an unbiased check.
    best = max(summary, key=lambda n: (summary[n]["val_acc"], -summary[n]["val_loss"]))
    story += [PageBreak(), P(f"{len(results) + 3}. Model Comparison", "Heading1")]
    rows = [["Metric"] + list(summary)]
    for label, key in (("Validation accuracy", "val_acc"), ("Validation loss", "val_loss"),
                       ("Test accuracy", "acc"), ("Test loss", "loss"),
                       ("Test macro F1", "f1"), ("Train - val accuracy gap", "gap")):
        rows.append([label] + [f"{summary[n][key]:.4f}" for n in summary])
    rows.append(["Test errors"] + [int(summary[n]["cm"].sum() - np.trace(summary[n]["cm"]))
                                   for n in summary])
    story += [_table(rows, [160] + [150] * len(summary)), Spacer(1, 10)]

    for name, m in summary.items():
        off = m["cm"].copy()
        np.fill_diagonal(off, 0)
        pairs = [np.unravel_index(i, off.shape) for i in np.argsort(off, axis=None)[::-1][:3]]
        confused = ", ".join(f"{t} read as {p} ({off[t, p]} images)" for t, p in pairs)
        story.append(P(f"<b>{name}:</b> most frequent errors: {confused}. Lowest validation "
                       f"loss at epoch {m['best_epoch']} of {m['epochs']}."))

    text = (f"<b>Best model: {best}</b>, selected by final validation accuracy "
            f"({summary[best]['val_acc'] * 100:.2f}%). Its test accuracy is "
            f"{summary[best]['acc'] * 100:.2f}%.")
    accs = [m["acc"] for m in summary.values()]
    if max(accs) - min(accs) < 0.005:
        text += (" The test accuracies differ by less than 0.5 percentage points, so the two "
                 "models perform about the same; the ranking could change with another seed.")
    story += [Spacer(1, 8), P(text)]

    SimpleDocTemplate(path, pagesize=A4, title="MNIST Evaluation Report").build(story)
    print(f"Report saved to {path} (best model: {best})")
    return best


def main():
    
    X_train, y_train, X_val, y_val, X_test, y_test = (
        load_and_prep_data()
    )

    print("\n===== Dataset Shapes =====")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    input_size = X_train.shape[1]
    output_size = y_train.shape[1]

    layer_sizes, activation = create_network(
                FEATURE_DIM,
                10
            )
        
    parameters = initialize_parameters(layer_sizes, activation)
    parameters, numpy_history = train_on_embedding(X_train, y_train, X_val, y_val, parameters, activation)

    X_test = extract_features(X_test)
    accuracy, cm = evaluate_model(X_test, y_test, parameters, activation)

    print("\n===== Sample Predictions =====")

    for i in range(5):
        true_label = int(np.argmax(y_test[i]))
        print(f"\nTest sample {i} (true label: {true_label})")
        predict(X_test[i], is_embedding=True, show_image=False)

    print("\n===== PyTorch Model =====")
    train_set = to_tensors(extract_features(X_train), y_train)
    val_set = to_tensors(extract_features(X_val), y_val)
    X_test_tensor, y_true = to_tensors(X_test, y_test)

    torch.manual_seed(SEED)
    builtin = build_model(layer_sizes, activation)
    torch_history = train_model(builtin, train_set, val_set)

    test_loss, test_acc, y_pred = evaluate(builtin, X_test_tensor, y_true, nn.CrossEntropyLoss())
    builtin_cm = confusion_matrix(y_true.numpy(), y_pred)

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print("\nClassification Report\n" + classification_report(builtin_cm))
    print("\nConfusion Matrix (rows = true, columns = predicted)")
    print(builtin_cm)
    torch.save(builtin.state_dict(), "builtin_model.pt")

    numpy_probs, _ = forward_propagation(X_test, parameters, activation)
    n_train, n_val, n_test = len(y_train), len(y_val), len(y_true)
    build_report(
        results={
            "NumPy Model": {"history": numpy_history, "cm": cm,
                            "test_loss": compute_loss(numpy_probs, y_test)},
            "PyTorch Model": {"history": torch_history, "cm": builtin_cm,
                              "test_loss": test_loss},
        },
        dataset_info=[("Dataset", "MNIST (CSV)"),
                      ("Images after cleaning", n_train + n_val + n_test),
                      ("Train / Validation / Test", f"{n_train} / {n_val} / {n_test}")],
        setup_notes=[
            "Feature extractor: frozen MobileNetV2 (torchvision, IMAGENET1K_V1).",
            f"Classifier layers: {layer_sizes}; hidden activation: {activation}; output: softmax.",
            "Both models: mini-batch SGD, learning rate 0.1, batch size 64, 20 epochs, "
            "cross-entropy loss. Weight initialization and shuffling order differ.",
            "NumPy Model: forward and backward propagation written from scratch. "
            "PyTorch Model: the same architecture with built-in layers.",
        ],
    )

    return accuracy, cm


if __name__ == "__main__":
    main()

from nn import *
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
    MODEL["parameters"] = params[0]
    MODEL["activation"] = activation
    return params[0];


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
    parameters = train_on_embedding(X_train, y_train, X_val, y_val, parameters, activation)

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
    train_model(builtin, train_set, val_set)

    test_loss, test_acc, y_pred = evaluate(builtin, X_test_tensor, y_true, nn.CrossEntropyLoss())
    builtin_cm = confusion_matrix(y_true.numpy(), y_pred)

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print("\nClassification Report\n" + classification_report(builtin_cm))
    print("\nConfusion Matrix (rows = true, columns = predicted)")
    print(builtin_cm)
    torch.save(builtin.state_dict(), "builtin_model.pt")

    return accuracy, cm
    


if __name__ == "__main__":
    main()

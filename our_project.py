# Member 1
import os

import numpy as np  # type: ignore[import-not-found]


def train_test_split(X, y, test_size, stratify, random_state):
    """Split arrays into train/test sets without requiring scikit-learn."""
    n_samples = len(X)
    n_test = int(np.ceil(n_samples * test_size))
    rng = np.random.RandomState(random_state)

    if stratify is None:
        indices = rng.permutation(n_samples)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
    else:
        classes, class_indices, counts = np.unique(
            stratify, return_inverse=True, return_counts=True
        )
        if n_test < len(classes) or n_samples - n_test < len(classes) or np.any(counts < 2):
            raise ValueError("Not enough samples in each class for a stratified split")

        ideal = counts * (n_test / n_samples)
        test_counts = np.floor(ideal).astype(int)
        test_counts = np.maximum(test_counts, 1)
        test_counts = np.minimum(test_counts, counts - 1)
        while test_counts.sum() < n_test:
            eligible = test_counts < counts - 1
            scores = np.where(eligible, ideal - test_counts, -np.inf)
            test_counts[np.argmax(scores)] += 1
        while test_counts.sum() > n_test:
            eligible = test_counts > 1
            scores = np.where(eligible, ideal - test_counts, np.inf)
            test_counts[np.argmin(scores)] -= 1

        train_parts, test_parts = [], []
        for class_id, count in enumerate(test_counts):
            indices = rng.permutation(np.flatnonzero(class_indices == class_id))
            test_parts.append(indices[:count])
            train_parts.append(indices[count:])
        train_indices = rng.permutation(np.concatenate(train_parts))
        test_indices = rng.permutation(np.concatenate(test_parts))

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

SEED = 42
# put MNIST.csv in the same folder as this script
folder = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(folder, "MNIST.csv")


def clean_data(X, y):
    # drop corrupted samples (NaN, out of range, blank image, bad label)
    flat = X.reshape(len(X), -1)
    valid = (
        np.isfinite(flat).all(axis=1)
        & (flat.min(axis=1) >= 0)
        & (flat.max(axis=1) <= 255)
        & (flat.max(axis=1) > flat.min(axis=1))  # not a single solid color
        & np.isin(y, np.arange(10))
    )
    print(f"Removed {np.sum(~valid)} corrupted samples out of {len(X)}")
    return X[valid], y[valid]


def one_hot(y):
    # e.g. 3 -> [0,0,0,1,0,0,0,0,0,0]
    return np.eye(10, dtype=np.float32)[y]


def load_and_prep_data():
    # skip the first line if it's a header (column names)
    with open(CSV_PATH) as f:
        has_header = not f.readline().split(",")[0].strip().isdigit()

    # each row is the label followed by 784 pixels
    data = np.loadtxt(CSV_PATH, delimiter=",", dtype=np.float32,
                      skiprows=int(has_header))
    y = data[:, 0].astype(int)
    X = data[:, 1:].reshape(-1, 28, 28)
    assert X.shape[1:] == (28, 28), "Images must be 28x28"

    X, y = clean_data(X, y)

    # flatten and scale to 0-1
    X = X.reshape(len(X), 784) / 255.0

    # 70% train, then split the other 30% in half for val and test.
    # stratify keeps the digit proportions about the same in each set
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED
    )

    # one-hot goes last because stratify needs the plain digit labels
    return (X_train, one_hot(y_train),
            X_val, one_hot(y_val),
            X_test, one_hot(y_test))


# Commented out during integration: main() already loads the data once.
# if __name__ == "__main__":
#     X_train, y_train, X_val, y_val, X_test, y_test = load_and_prep_data()
#
#     splits = {
#         "Train": (X_train, y_train),
#         "Validation": (X_val, y_val),
#         "Test": (X_test, y_test),
#     }
#     for name, (X, y) in splits.items():
#         print(f"{name}: X={X.shape}, y={y.shape}")
#         # summing the one-hot columns gives the count for each digit
#         print(f"  samples per class: {y.sum(axis=0).astype(int)}")

# =====================================================================
# =====================================================================
# Member 2



# ==========================================
# 1. Activation Functions
# ==========================================

def relu(Z):
    return np.maximum(0, Z)


def sigmoid(Z):

    Z = np.asarray(Z, dtype=float)
    A = np.empty_like(Z)

    positive = Z >= 0
    negative = ~positive

    A[positive] = 1 / (1 + np.exp(-Z[positive]))

    exp_z = np.exp(Z[negative])
    A[negative] = exp_z / (1 + exp_z)

    return A


def softmax(Z):

    Z_stable = Z - np.max(
        Z,
        axis=0,
        keepdims=True
    )

    exp_Z = np.exp(Z_stable)

    return exp_Z / np.sum(
        exp_Z,
        axis=0,
        keepdims=True
    )


# ==========================================
# 2. Activation Derivatives
# ==========================================

def relu_derivative(Z):

    return (Z > 0).astype(float)


def sigmoid_derivative(Z):

    A = sigmoid(Z)

    return A * (1 - A)


def softmax_derivative(Z):
    """
    Computes the Softmax Jacobian
    for one sample.

    Z shape: (classes, 1)
    """

    Z = np.asarray(Z)

    if Z.ndim != 2 or Z.shape[1] != 1:
        raise ValueError(
            "Expected Z shape: (classes, 1)"
        )

    S = softmax(Z).reshape(-1, 1)

    return np.diagflat(S) - S @ S.T


# ==========================================
# 3. Dynamic Network Architecture
# ==========================================

def create_network(input_size=784, output_size=10):

    print("\n===== Network Configuration =====")

    num_hidden_layers = int(
        input("Enter number of hidden layers: ")
    )

    if num_hidden_layers < 0:
        raise ValueError(
            "Number of hidden layers cannot be negative."
        )

    layer_sizes = [input_size]

    for i in range(num_hidden_layers):

        neurons = int(
            input(
                f"Enter neurons in hidden layer {i+1}: "
            )
        )

        if neurons <= 0:
            raise ValueError(
                "Number of neurons must be positive."
            )

        layer_sizes.append(neurons)

    layer_sizes.append(output_size)

    print("\nChoose activation function:")
    print("1. ReLU")
    print("2. Sigmoid")

    while True:

        choice = input("Enter choice (1/2): ")

        if choice == "1":
            activation = "relu"
            break

        elif choice == "2":
            activation = "sigmoid"
            break

        else:
            print("Invalid choice. Try again.")

    print("\nNetwork Architecture:", layer_sizes)
    print("Hidden Activation:", activation)
    print("Output Activation: Softmax")

    return layer_sizes, activation


# ==========================================
# 4. Parameters Initialization
# ==========================================

def initialize_parameters(
    layer_sizes,
    activation,
    seed=42
):

    if activation not in ("relu", "sigmoid"):
        raise ValueError("Invalid activation function.")

    if len(layer_sizes) < 2 or any(
        size <= 0 for size in layer_sizes
    ):
        raise ValueError("Invalid layer sizes.")

    rng = np.random.default_rng(seed)

    parameters = {}

    L = len(layer_sizes) - 1

    for l in range(1, L + 1):

        n_in = layer_sizes[l - 1]
        n_out = layer_sizes[l]

        if l == L:

            # Xavier for output layer
            scale = np.sqrt(
                2.0 / (n_in + n_out)
            )

        elif activation == "relu":

            # He Initialization
            scale = np.sqrt(2.0 / n_in)

        else:

            # Xavier Initialization
            scale = np.sqrt(
                2.0 / (n_in + n_out)
            )

        parameters[f"W{l}"] = (
            rng.standard_normal((n_out, n_in))
            * scale
        )

        parameters[f"b{l}"] = np.zeros(
            (n_out, 1)
        )

    return parameters


# ==========================================
# 5. Forward Propagation
# ==========================================

def forward_propagation(
    X,
    parameters,
    activation
):

    if activation not in ("relu", "sigmoid"):
        raise ValueError("Invalid activation function.")

    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError(
            "X must have shape (samples, features)."
        )

    # Member 1: (samples, features)
    # Internal: (features, samples)

    X = X.T

    cache = {}

    A = X

    cache["A0"] = A

    L = len(parameters) // 2

    for l in range(1, L + 1):

        W = parameters[f"W{l}"]
        b = parameters[f"b{l}"]

        # Linear computation
        Z = W @ A + b

        # Output layer
        if l == L:

            A = softmax(Z)

        # Hidden layers
        else:

            if activation == "relu":

                A = relu(Z)

            else:

                A = sigmoid(Z)

        # Save for backpropagation
        cache[f"Z{l}"] = Z
        cache[f"A{l}"] = A

    # Return predictions as (samples, classes)
    return A.T, cache



def compute_loss(y_pred, y_true):
    """
    Categorical Cross-Entropy Loss.
    y_pred: (samples, classes) - output from forward_propagation
    y_true: (samples, classes) - one-hot labels from Member 1
    """
    m = y_true.shape[0]
    # Clip predictions to avoid log(0) -> NaN
    eps = 1e-15
    y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
    loss = -np.sum(y_true * np.log(y_pred_clipped)) / m
    return float(loss)


def compute_accuracy(y_pred, y_true):
    """Returns accuracy as a float between 0 and 1."""
    pred_classes = np.argmax(y_pred, axis=1)
    true_classes = np.argmax(y_true, axis=1)
    return float(np.mean(pred_classes == true_classes))


def backward_propagation(y_true, parameters, cache, activation):
    """
    Computes gradients dW and db for every layer using the chain rule.
    y_true: (samples, classes) one-hot encoded
    parameters: dict with W1, b1, ..., WL, bL
    cache: dict with A0, Z1, A1, ..., ZL, AL (each shaped (neurons, samples))
    activation: "relu" or "sigmoid"
    """
    grads = {}
    L = len(parameters) // 2
    m = y_true.shape[0]

   
    Y = y_true.T
    AL = cache[f"A{L}"]

    # Output layer error (Softmax + Cross-Entropy derivative)
    dZ = AL - Y

    # Loop backward from layer L down to layer 1
    for l in range(L, 0, -1):
        A_prev = cache[f"A{l-1}"]
        W = parameters[f"W{l}"]

        grads[f"dW{l}"] = (dZ @ A_prev.T) / m
        grads[f"db{l}"] = np.sum(dZ, axis=1, keepdims=True) / m

        
        if l > 1:
            dA_prev = W.T @ dZ
            Z_prev = cache[f"Z{l-1}"]

            if activation == "relu":
                dZ = dA_prev * relu_derivative(Z_prev)
            else:
                dZ = dA_prev * sigmoid_derivative(Z_prev)

    return grads


def update_parameters(parameters, grads, learning_rate):
    """Gradient Descent parameter update: param -= lr * grad"""
    L = len(parameters) // 2
    for l in range(1, L + 1):
        parameters[f"W{l}"] -= learning_rate * grads[f"dW{l}"]
        parameters[f"b{l}"] -= learning_rate * grads[f"db{l}"]
    return parameters


def train(X_train, y_train, X_val, y_val, parameters, activation,
          epochs=20, learning_rate=0.1, batch_size=64):
   
    n_samples = X_train.shape[0]
    rng = np.random.default_rng(42)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        # Mini-batch loop
        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            #Forward pass
            y_pred_batch, cache = forward_propagation(
                X_batch, parameters, activation
            )
            #Backward pass
            grads = backward_propagation(
                y_batch, parameters, cache, activation
            )
            #Update weights & biases
            parameters = update_parameters(
                parameters, grads, learning_rate
            )

        # Evaluate full train & validation sets at end of epoch
        train_pred, _ = forward_propagation(X_train, parameters, activation)
        val_pred, _ = forward_propagation(X_val, parameters, activation)

        train_loss = compute_loss(train_pred, y_train)
        train_acc = compute_accuracy(train_pred, y_train)
        val_loss = compute_loss(val_pred, y_val)
        val_acc = compute_accuracy(val_pred, y_val)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

    return parameters, history




# =====================================================================
# Member 4
# =====================================================================

# Holds the trained model after training so predict(sample) only needs the sample
MODEL = {}


# ==========================================
# 1. Prediction
# ==========================================

def predict(sample, parameters=None, activation=None, show_image=False):
    """
    Takes ONE test sample (flat 784 pixels or a 28x28 image), runs a forward
    pass and prints the predicted class.
    """
    # Use the trained model saved in main() if parameters are not passed
    if parameters is None:
        if not MODEL:
            raise RuntimeError("No trained model yet. Train first or pass parameters.")
        parameters = MODEL["parameters"]
        activation = MODEL["activation"]

    # Reshape to (1, 784) because forward_propagation expects 2D input
    x = np.asarray(sample, dtype=np.float32).reshape(1, -1)

    # Normalize raw [0, 255] pixels (test data is already in [0, 1])
    if x.max() > 1.0:
        x = x / 255.0

    # Forward pass for this single sample
    probabilities, _ = forward_propagation(x, parameters, activation)

    # The class with the highest probability is the prediction
    predicted_class = int(np.argmax(probabilities, axis=1)[0])
    confidence = float(probabilities[0, predicted_class]) * 100
    print(f"Predicted class: {predicted_class} (confidence: {confidence:.2f}%)")

    # Optional: display the image (needs matplotlib)
    if show_image:
        try:
            import importlib
            plt = importlib.import_module("matplotlib.pyplot")
            plt.imshow(x.reshape(28, 28), cmap="gray")
            plt.title(f"Predicted class: {predicted_class}")
            plt.axis("off")
            plt.show()
        except ImportError:
            print("matplotlib is not installed; skipping image display.")

    return predicted_class


# ==========================================
# 2. Evaluation & Confusion Matrix
# ==========================================

def confusion_matrix(y_true, y_pred, num_classes=10):
    """
    Row = true class, Column = predicted class.
    cm[i, j] = number of samples of class i predicted as class j.
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def evaluate_model(X_test, y_test, parameters, activation):
    """
    Runs the trained model on the unseen test set, prints the test loss,
    test accuracy and confusion matrix.
    """
    # One forward pass over all test samples
    y_prob, _ = forward_propagation(X_test, parameters, activation)

    # Convert one-hot labels and probabilities to class numbers (0-9)
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(y_prob, axis=1)

    accuracy = float(np.mean(y_true == y_pred))

    print("\n===== Test Set Evaluation =====")
    print(f"Test Loss: {compute_loss(y_prob, y_test):.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    cm = confusion_matrix(y_true, y_pred)

    print("\nConfusion Matrix (rows = true class, columns = predicted class):")
    print("      " + "".join(f"{c:>6}" for c in range(10)))
    for row in range(10):
        print(f"{row:>4} |" + "".join(f"{cm[row, col]:>6}" for col in range(10)))

    return accuracy, cm


# =====================================================================
# Project 2 - Member 2: Feature Extraction with MobileNetV2
# =====================================================================

FEATURE_IMAGE_SIZE = 128
FEATURE_BATCH_SIZE = 64
FEATURE_DIM = 1280


def extract_features(images, batch_size=FEATURE_BATCH_SIZE,
                     image_size=FEATURE_IMAGE_SIZE, verbose=True):
    """
    Turn MNIST images into feature vectors using a frozen pretrained
    MobileNetV2.

    Parameters
    ----------
    images : array-like
        MNIST images in any of these shapes:
        - (784,)          one image
        - (28, 28)        one image
        - (N, 784)        batch (the format returned by load_and_prep_data)
        - (N, 28, 28)     batch
        Pixel values may be in [0, 1] (our prepared splits) or [0, 255].
    batch_size : int
        Number of images processed at a time.
    image_size : int
        Side length used to upscale 28 x 28 MNIST digits before the
        pretrained model. 128 is a good CPU/accuracy trade-off for this
        dataset; 224 is the original ImageNet input size.
    verbose : bool
        Print progress while extracting a large split.

    Returns
    -------
    np.ndarray, shape (N, 1280), dtype float32
        One global-average-pooled MobileNetV2 feature vector per image,
        in the same order as the input images.
    """
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    if batch_size <= 0 or image_size < 32:
        raise ValueError("batch_size must be positive and image_size >= 32")

    x = np.asarray(images, dtype=np.float32)

    # Accept one image or a batch, flat (784) or as 28 x 28.
    if x.ndim == 1:
        if x.shape[0] != 784:
            raise ValueError(
                f"Expected a 784-pixel image, got shape {x.shape}"
            )
        x = x.reshape(1, 28, 28)
    elif x.ndim == 2:
        if x.shape[1] == 784:
            x = x.reshape(len(x), 28, 28)
        elif x.shape == (28, 28):
            x = x.reshape(1, 28, 28)
        else:
            raise ValueError(
                f"Expected (N, 784) or (28, 28), got {x.shape}"
            )
    elif x.ndim == 3:
        if x.shape[1:] != (28, 28):
            raise ValueError(f"Expected (N, 28, 28), got {x.shape}")
    else:
        raise ValueError(f"Unsupported image shape: {x.shape}")

    if len(x) == 0:
        raise ValueError("No images were given to extract_features")

    if x.min() < 0:
        raise ValueError("MNIST pixel values must be non-negative")
    # Prepared splits are in [0, 1]; tolerate raw 0-255 pixels as well.
    if x.max() > 1.0:
        x = x / 255.0

    # Load ImageNet-pretrained MobileNetV2 and keep only the
    # convolutional feature extractor + global average pooling.
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    backbone = nn.Sequential(
        model.features,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(1),
    )
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)

    # ImageNet normalization constants used during pretrained training.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    n = len(x)
    show_progress = verbose and n > batch_size
    all_features = []
    start_time = time.time()

    with torch.no_grad():
        for batch_index, start in enumerate(range(0, n, batch_size)):
            stop = min(start + batch_size, n)

            # 28 x 28 grayscale -> 3 x image_size x image_size
            batch = torch.from_numpy(x[start:stop].copy()).unsqueeze(1)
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
                features.numpy().astype(np.float32, copy=False)
            )

            if show_progress and ((batch_index + 1) % 20 == 0 or stop == n):
                elapsed = time.time() - start_time
                print(
                    f"\rExtracting features: {stop}/{n} images "
                    f"({elapsed:.1f}s)",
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

    return features


# ==========================================
# 3. Test Integration With Members 1, 2, 3
# ==========================================

def main():

    # Load prepared data (Member 1)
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

    # Automatically get input/output sizes
    input_size = X_train.shape[1]
    output_size = y_train.shape[1]

    # Create network from user input (Member 2)
    layer_sizes, activation = create_network(
        input_size,
        output_size
    )

    # Initialize parameters (Member 2)
    parameters = initialize_parameters(
        layer_sizes,
        activation
    )

    print("\n===== Parameters Shapes =====")

    L = len(layer_sizes) - 1

    for l in range(1, L + 1):

        print(
            f"W{l}:",
            parameters[f"W{l}"].shape
        )

        print(
            f"b{l}:",
            parameters[f"b{l}"].shape
        )

    # Train the network (Member 3)
    parameters, history = train(
        X_train, y_train, X_val, y_val,
        parameters, activation,
        epochs=20, learning_rate=0.1, batch_size=64
    )

    # Save the trained model so predict(sample) can be called with one argument
    MODEL["parameters"] = parameters
    MODEL["activation"] = activation

    # Evaluate on the unseen test set (Member 4)
    accuracy, cm = evaluate_model(X_test, y_test, parameters, activation)

    # Show predict() on a few test samples (Member 4)
    print("\n===== Sample Predictions =====")

    for i in range(5):
        true_label = int(np.argmax(y_test[i]))
        print(f"\nTest sample {i} (true label: {true_label})")
        predict(X_test[i], show_image=False)

    return accuracy, cm


# ==========================================
# Run
# ==========================================

if __name__ == "__main__":
    main()
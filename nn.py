import os

import numpy as np


def train_test_split(X, y, test_size, stratify, random_state):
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
folder = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(folder, "MNIST.csv")


def clean_data(X, y):
    flat = X.reshape(len(X), -1)
    valid = (
        np.isfinite(flat).all(axis=1)
        & (flat.min(axis=1) >= 0)
        & (flat.max(axis=1) <= 255)
        & (flat.max(axis=1) > flat.min(axis=1))
        & np.isin(y, np.arange(10))
    )
    print(f"Removed {np.sum(~valid)} corrupted samples out of {len(X)}")
    return X[valid], y[valid]


def one_hot(y):
    return np.eye(10, dtype=np.float32)[y]


def load_and_prep_data():
    with open(CSV_PATH) as f:
        has_header = not f.readline().split(",")[0].strip().isdigit()

    data = np.loadtxt(CSV_PATH, delimiter=",", dtype=np.float32,
                      skiprows=int(has_header))
    y = data[:, 0].astype(int)
    X = data[:, 1:].reshape(-1, 28, 28)
    assert X.shape[1:] == (28, 28), "Images must be 28x28"

    X, y = clean_data(X, y)

    X = X.reshape(len(X), 784) / 255.0

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED
    )

    return (X_train, one_hot(y_train),
            X_val, one_hot(y_val),
            X_test, one_hot(y_test))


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


def relu_derivative(Z):

    return (Z > 0).astype(float)


def sigmoid_derivative(Z):

    A = sigmoid(Z)

    return A * (1 - A)


def softmax_derivative(Z):
    Z = np.asarray(Z)

    if Z.ndim != 2 or Z.shape[1] != 1:
        raise ValueError(
            "Expected Z shape: (classes, 1)"
        )

    S = softmax(Z).reshape(-1, 1)

    return np.diagflat(S) - S @ S.T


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

            scale = np.sqrt(
                2.0 / (n_in + n_out)
            )

        elif activation == "relu":

            scale = np.sqrt(2.0 / n_in)

        else:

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

    X = X.T

    cache = {}

    A = X

    cache["A0"] = A

    L = len(parameters) // 2

    for l in range(1, L + 1):

        W = parameters[f"W{l}"]
        b = parameters[f"b{l}"]

        Z = W @ A + b

        if l == L:

            A = softmax(Z)

        else:

            if activation == "relu":

                A = relu(Z)

            else:

                A = sigmoid(Z)

        cache[f"Z{l}"] = Z
        cache[f"A{l}"] = A

    return A.T, cache



def compute_loss(y_pred, y_true):
    m = y_true.shape[0]
    eps = 1e-15
    y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
    loss = -np.sum(y_true * np.log(y_pred_clipped)) / m
    return float(loss)


def compute_accuracy(y_pred, y_true):
    pred_classes = np.argmax(y_pred, axis=1)
    true_classes = np.argmax(y_true, axis=1)
    return float(np.mean(pred_classes == true_classes))


def backward_propagation(y_true, parameters, cache, activation):
    grads = {}
    L = len(parameters) // 2
    m = y_true.shape[0]

    Y = y_true.T
    AL = cache[f"A{L}"]

    dZ = AL - Y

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

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            y_pred_batch, cache = forward_propagation(
                X_batch, parameters, activation
            )
            grads = backward_propagation(
                y_batch, parameters, cache, activation
            )
            parameters = update_parameters(
                parameters, grads, learning_rate
            )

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


MODEL = {}


def predict(sample, parameters=None, activation=None, is_embedding=False, show_image=False):
    if parameters is None:
        if not MODEL:
            raise RuntimeError("No trained model yet. Train first or pass parameters.")
        parameters = MODEL["parameters"]
        activation = MODEL["activation"]

    x = np.asarray(sample, dtype=np.float32).reshape(1, -1)

    if not is_embedding:
        if x.max() > 1.0:
                x = x / 255.0

    probabilities, _ = forward_propagation(x, parameters, activation)

    predicted_class = int(np.argmax(probabilities, axis=1)[0])
    confidence = float(probabilities[0, predicted_class]) * 100
    print(f"Predicted class: {predicted_class} (confidence: {confidence:.2f}%)")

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


def confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def evaluate_model(X_test, y_test, parameters, activation):
    y_prob, _ = forward_propagation(X_test, parameters, activation)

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

# Member 1
import os

from django.core.files import File
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
# put MNIST.csv in the same folder as this script
folder = os.path.dirname(os.path.abspath(File))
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


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_prep_data()

    splits = {
        "Train": (X_train, y_train),
        "Validation": (X_val, y_val),
        "Test": (X_test, y_test),
    }
    for name, (X, y) in splits.items():
        print(f"{name}: X={X.shape}, y={y.shape}")
        # summing the one-hot columns gives the count for each digit
        print(f"  samples per class: {y.sum(axis=0).astype(int)}")

# =====================================================================
# =====================================================================
# Member 2
import numpy as np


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


# ==========================================
# 6. Test Integration With Member 1
# ==========================================

def main():

    # Import Member 1 function
    #from member1 import load_and_prep_data

    # Load prepared data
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

    # Create network
    layer_sizes, activation = create_network(
        input_size,
        output_size
    )

    # Initialize parameters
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

    # Use 5 real samples for testing
    X_sample = X_train[:5]

    output, cache = forward_propagation(
        X_sample,
        parameters,
        activation
    )

    print("\n===== Forward Propagation =====")

    print("Input Shape:", X_sample.shape)
    print("Output Shape:", output.shape)

    print("\nOutput Probabilities:")
    print(output)

    print("\nPredicted Classes:")
    print(np.argmax(output, axis=1))

    print("\n===== Cache Shapes =====")

    for key, value in cache.items():

        print(key, ":", value.shape)

    print("\nForward Propagation Successful!")


# ==========================================
# Run
# ==========================================

if __name__ == "__main__":
    main()
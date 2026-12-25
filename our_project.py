
# =====================================================================
# Project 2 - Member 2: Feature Extraction with MobileNetV2
# =====================================================================
from nn import *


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

def train_on_embedding(X_train, y_train, X_validation, y_validation, params, activation):
    X = extract_features(X_train)
    X_val = extract_features(X_validation)
    

    params = train(X, y_train, X_val, y_validation, params, activation, epochs=20, learning_rate=0.1)
    MODEL["parameters"] = params
    MODEL["activation"] = activation
    return params;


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

    layer_sizes, activation = create_network(
                FEATURE_DIM,
                10
            )
        
    parameters = initialize_parameters(layer_sizes, activation)
    parameters = train_on_embedding(X_train, y_train, X_val, y_val, parameters, activation)

    
    """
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
    """


# ==========================================
# Run
# ==========================================

if __name__ == "__main__":
    main()
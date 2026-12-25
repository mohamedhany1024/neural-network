
# =====================================================================
# Project 2 - Member 2: Feature Extraction with MobileNetV2
# =====================================================================
from nn import *


FEATURE_IMAGE_SIZE = 128
FEATURE_BATCH_SIZE = 64
FEATURE_DIM = 1280


import hashlib
import os
import time

FEATURE_CACHE_DIR = "feature_cache"


def _get_cache_path(x, image_size, cache_dir=FEATURE_CACHE_DIR):
    """Build a deterministic cache path from image bytes, shape, and image_size."""
    os.makedirs(cache_dir, exist_ok=True)
    h = hashlib.sha256()
    h.update(f"mobilenet_v2_{image_size}_{x.shape}_".encode("utf-8"))
    h.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    digest = h.hexdigest()[:16]
    return os.path.join(cache_dir, f"features_{len(x)}_{image_size}_{digest}.npy")


def extract_features(images, batch_size=FEATURE_BATCH_SIZE,
                     image_size=FEATURE_IMAGE_SIZE, verbose=True,
                     use_cache=True, cache_dir=FEATURE_CACHE_DIR):
    """
    Turn MNIST images into feature vectors using a frozen pretrained
    MobileNetV2, with CUDA support and automatic disk caching.
    """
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

    # --- Cache lookup ---
    cache_path = None
    if use_cache:
        cache_path = _get_cache_path(x, image_size, cache_dir=cache_dir)
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.shape == (len(x), FEATURE_DIM) and np.isfinite(cached).all():
                if verbose:
                    print(f"Loaded cached features from {cache_path} ({cached.shape})")
                return cached.astype(np.float32, copy=False)

    # --- Select device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"Extracting features on device: {device}")

    # --- Cache miss: run MobileNetV2 ---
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


# ==========================================
# 3. Test Integration With Members 1, 2, 3
# ==========================================

def train_on_embedding(X_train, y_train, X_validation, y_validation, params, activation):
    X = extract_features(X_train)
    X_val = extract_features(X_validation)
    

    params = train(X, y_train, X_val, y_validation, params, activation, epochs=20, learning_rate=0.1)
    MODEL["parameters"] = params[0]
    MODEL["activation"] = activation
    return params[0];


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

    # Evaluate on the unseen test set (Member 4)
    X_test = extract_features(X_test)
    accuracy, cm = evaluate_model(X_test, y_test, parameters, activation)

    # Show predict() on a few test samples (Member 4)
    print("\n===== Sample Predictions =====")

    for i in range(5):
        true_label = int(np.argmax(y_test[i]))
        print(f"\nTest sample {i} (true label: {true_label})")
        predict(X_test[i], is_embedding=True, show_image=False)

    return accuracy, cm
    


# ==========================================
# Run
# ==========================================

if __name__ == "__main__":
    main()
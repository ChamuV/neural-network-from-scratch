# src/data.py

import numpy as np
import tensorflow as tf


def load_mnist():
    """Load and normalise the MNIST dataset."""
    (train_images, train_labels), (test_images, test_labels) = (
        tf.keras.datasets.mnist.load_data()
    )

    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0

    return train_images, train_labels, test_images, test_labels


def add_noise(images, noise_factor=0.5, seed=42):
    """Add Gaussian noise to images and clip values to [0, 1]."""
    rng = np.random.default_rng(seed)
    noisy_images = images + noise_factor * rng.normal(size=images.shape)

    return np.clip(noisy_images, 0.0, 1.0)
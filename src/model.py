# src/model.py

import tensorflow as tf


def build_dense_classifier(
    input_shape=(28, 28),
    hidden_units=(500, 300),
    num_classes=10,
):
    """Build a simple feedforward neural network for MNIST classification."""

    model = tf.keras.Sequential([
        tf.keras.Input(shape=input_shape),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(hidden_units[0], activation="relu"),
        tf.keras.layers.Dense(hidden_units[1], activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
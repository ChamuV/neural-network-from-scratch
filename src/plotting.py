# src/plotting.py

import matplotlib.pyplot as plt


def plot_sample(image, label=None, title=None):
    plt.imshow(image, cmap="gray")
    if title:
        plt.title(title)
    elif label is not None:
        plt.title(f"Label: {label}")
    plt.axis("off")
    plt.show()


def plot_original_vs_noisy(original, noisy, label=None):
    plt.figure(figsize=(4, 2))

    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(noisy, cmap="gray")
    plt.title("Noisy")
    plt.axis("off")

    if label is not None:
        plt.suptitle(f"Label: {label}")

    plt.tight_layout()
    plt.show()


def plot_training_history(history):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]

    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.plot(acc, label="train")
    plt.plot(val_acc, label="val")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss, label="train")
    plt.plot(val_loss, label="val")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()
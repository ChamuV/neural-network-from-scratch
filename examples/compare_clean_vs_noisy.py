# examples/run_noisy_mnist.py

from src.data import load_mnist, add_noise
from src.model import build_dense_classifier
from src.plotting import plot_training_history


# Load data
train_images, train_labels, test_images, test_labels = load_mnist()

# Create noisy data
x_train_noisy = add_noise(train_images, noise_factor=0.5, seed=42)
x_test_noisy = add_noise(test_images, noise_factor=0.5, seed=42)


# Model A: train on clean data
print("\nTraining baseline model on clean images...\n")

clean_model = build_dense_classifier()

clean_history = clean_model.fit(
    train_images,
    train_labels,
    batch_size=100,
    epochs=10,
    validation_data=(test_images, test_labels),
)

clean_on_clean = clean_model.evaluate(test_images, test_labels, verbose=0)
clean_on_noisy = clean_model.evaluate(x_test_noisy, test_labels, verbose=0)


# Model B: train on noisy data
print("\nTraining robust model on noisy images...\n")

noisy_model = build_dense_classifier()

noisy_history = noisy_model.fit(
    x_train_noisy,
    train_labels,
    batch_size=100,
    epochs=10,
    validation_data=(x_test_noisy, test_labels),
)

noisy_on_noisy = noisy_model.evaluate(x_test_noisy, test_labels, verbose=0)
noisy_on_clean = noisy_model.evaluate(test_images, test_labels, verbose=0)


# Results
print("\n=== Clean vs Noisy Comparison ===")

print(f"Clean-trained model on clean test data: {clean_on_clean[1]:.4f}")
print(f"Clean-trained model on noisy test data: {clean_on_noisy[1]:.4f}")

print(f"Noisy-trained model on noisy test data: {noisy_on_noisy[1]:.4f}")
print(f"Noisy-trained model on clean test data: {noisy_on_clean[1]:.4f}")


print("\nPlotting clean-trained model history...")
plot_training_history(clean_history)

print("\nPlotting noisy-trained model history...")
plot_training_history(noisy_history)
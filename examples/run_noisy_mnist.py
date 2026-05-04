# examples/run_noisy_mnist.py

from src.data import load_mnist, add_noise
from src.model import build_dense_classifier
from src.plotting import (
    plot_sample,
    plot_original_vs_noisy,
    plot_training_history,
)


# Load data
train_images, train_labels, test_images, test_labels = load_mnist()

# Visualise sample
plot_sample(train_images[0], train_labels[0])

# Add noise
x_train_noisy = add_noise(train_images, noise_factor=0.5)
x_test_noisy = add_noise(test_images, noise_factor=0.5)

plot_original_vs_noisy(train_images[0], x_train_noisy[0], train_labels[0])

# Build model
model = build_dense_classifier()

model.summary()

# Train
history = model.fit(
    x_train_noisy,
    train_labels,
    batch_size=100,
    epochs=10,
    validation_data=(x_test_noisy, test_labels),
)

# Plot results
plot_training_history(history)

# Final metrics
print("Final train acc:", history.history["accuracy"][-1])
print("Final val acc:", history.history["val_accuracy"][-1])
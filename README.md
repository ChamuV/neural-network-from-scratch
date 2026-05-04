# Neural Network from Scratch

This project is a small, self-contained implementation of a neural network built from the ground up while working through Andrew Ng’s Machine Learning course. The goal was not to build a large or state-of-the-art model, but to understand how neural networks work at a low level.

Instead of treating models as black boxes, this project focuses on the mechanics: how data flows through layers, how predictions are formed, and how training updates parameters through backpropagation.

---

## What this project does

The model is trained on the MNIST dataset (handwritten digits), with an additional twist:

> Instead of only training on clean images, we study how noise affects performance.

Two setups are compared:

- **Clean-trained model** → trained on clean MNIST
- **Noisy-trained model** → trained on artificially corrupted MNIST

Both are evaluated on clean and noisy test data.

---

## Key result

Fromt the experiments:

| Model              | Clean Test | Noisy Test |
|-------------------|-----------|------------|
| Clean-trained     | 97.7%     | 57.4%      |
| Noisy-trained     | 96.2%     | 91.3%      |

**Takeaway:**

Training with noise significantly improves robustness, while still maintaining strong performance on clean data.

This turns a basic MNIST model into a simple robustness experiment.

---

## Structure

```
src/
├── data.py          # loading + preprocessing MNIST
├── model.py         # neural network architecture
├── plotting.py      # visualisations

examples/
├── run_noisy_mnist.py
├── compare_clean_vs_noisy.py
```

---

## Why this exists

This is mainly a learning project — a way to move from using pre-built ML tools to actually understanding what they are doing.

It also acts as a base that can be extended later (e.g. different architectures, regularisation, optimisation methods).

---

## What I’d improve next

- add a proper denoising autoencoder (instead of classification-only)
- test different noise levels
- compare optimisation methods (e.g. momentum, adaptive methods)

---

## License

This project is licensed under the MIT License — see the LICENSE file for details.
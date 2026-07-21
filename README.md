# PyTorch MNIST Baseline: MLP vs. CNN

This repository contains a foundational Computer Vision R&D project demonstrating the training, evaluation, and comparison of two different neural network architectures (Multi-Layer Perceptron and Convolutional Neural Network) on the MNIST dataset using PyTorch.

## 🚀 Features

*   **Custom Architectures:** Implements both a standard fully connected network (MLP) and a spatial-aware convolutional network (CNN).
*   **CLI Integration:** Fully configurable via command-line arguments (`argparse`) for rapid experimentation (learning rate, epochs, batch size, model selection).
*   **Model Comparison:** Automated side-by-side training and evaluation of both architectures.
*   **Visualization:** Automatically generates plots for Training Loss and Test Accuracy (`matplotlib`).

## 🛠️ Installation

1. Clone this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
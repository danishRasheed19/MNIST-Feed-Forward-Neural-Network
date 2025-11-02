# Feedforward Neural Network (FFNN)

A simple feedforward neural network (FFNN) built from scratch using NumPy, designed to classify handwritten digits from the MNIST dataset. This project demonstrates forward propagation, backpropagation, batch training, and performance evaluation — all without using high-level deep learning libraries.

## Dataset
Source: MNIST Handwritten Digit Dataset

Format:

- Inputs: 28×28 grayscale images flattened into 784-dimensional vectors
- Labels: One-hot encoded vectors representing digits (0–9)

## Network Architecture

- Input Layer: 784 neurons
- Hidden Layer 1: 128 neurons (Sigmoid activation)
- Hidden Layer 2: 64 neurons (Sigmoid activation)
- Output Layer: 10 neurons (Softmax activation)

## Implementation Details

- Weights are initialized using the Xavier (Glorot) method to ensure stable gradients during training.

### Activation Functions

- Sigmoid: For hidden layers

- Softmax: For output layer (to produce probability distributions)

### Training Process

- Batch-based forward and backward propagation
- Gradient updates after each batch
- Training repeated over multiple epochs
- Performance measured on test data after each epoch
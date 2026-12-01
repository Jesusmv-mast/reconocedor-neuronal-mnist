import numpy as np

from src.neural_network.activations import relu_derivative


def compute_gradients(model, cache, y_true):
    """Calcula los gradientes de pesos y sesgos mediante Backpropagation."""

    X = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    A2 = cache["A2"]

    m = X.shape[1]

    # Gradientes de la capa de salida
    dZ2 = A2 - y_true
    dW2 = (dZ2 @ A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    # Gradientes de la capa oculta
    dZ1 = (model.W2.T @ dZ2) * relu_derivative(Z1)
    dW1 = (dZ1 @ X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    gradients = {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2,
    }

    return gradients
import numpy as np


def relu(x):
    """Aplica la función de activación ReLU."""
    return np.maximum(0, x)


def relu_derivative(x):
    """Calcula la derivada de ReLU."""
    return (x > 0).astype(float)


def softmax(x):
    """Convierte los valores de salida en probabilidades."""
    x_shifted = x - np.max(x, axis=0, keepdims=True)
    exp_values = np.exp(x_shifted)

    return exp_values / np.sum(
        exp_values, axis=0, keepdims=True
    )
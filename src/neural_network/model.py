import numpy as np

from src.neural_network.activations import relu, softmax


class NeuralNetwork:
    """Red neuronal feedforward para clasificar dígitos MNIST."""

    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Inicialización de pesos
        self.W1 = np.random.randn(hidden_size, input_size) * np.sqrt(
            2.0 / input_size
        )
        self.b1 = np.zeros((hidden_size, 1))

        self.W2 = np.random.randn(output_size, hidden_size) * np.sqrt(
            1.0 / hidden_size
        )
        self.b2 = np.zeros((output_size, 1))

    def forward(self, X):
        """Realiza la propagación hacia adelante."""

        # Capa oculta
        Z1 = self.W1 @ X + self.b1
        A1 = relu(Z1)

        # Capa de salida
        Z2 = self.W2 @ A1 + self.b2
        A2 = softmax(Z2)

        # Guardar valores para Backpropagation
        cache = {
            "X": X,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
        }

        return A2, cache

    def predict(self, X):
        """Obtiene el dígito con mayor probabilidad."""

        probabilities, _ = self.forward(X)

        return np.argmax(probabilities, axis=0)
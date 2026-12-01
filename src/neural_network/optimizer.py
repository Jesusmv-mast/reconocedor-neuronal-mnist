class SGD:
    """Optimizador mediante descenso de gradiente estocástico."""

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def update(self, model, gradients):
        """Actualiza los pesos y sesgos del modelo."""

        model.W1 -= self.learning_rate * gradients["dW1"]
        model.b1 -= self.learning_rate * gradients["db1"]

        model.W2 -= self.learning_rate * gradients["dW2"]
        model.b2 -= self.learning_rate * gradients["db2"]
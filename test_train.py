
import numpy as np

from src.neural_network.model import NeuralNetwork
from src.neural_network.optimizer import SGD
from src.training.train import train


# Generar datos simulados
X_train = np.random.rand(100, 784).astype(np.float32)
y_train = np.random.randint(0, 10, size=100)

# Crear modelo y optimizador
model = NeuralNetwork(hidden_size=64)
optimizer = SGD(learning_rate=0.01)

# Entrenar
history = train(
    model,
    optimizer,
    X_train,
    y_train,
    epochs=3,
    batch_size=16,
)

print("\nEntrenamiento de prueba completado.")
print("Historial:", history)

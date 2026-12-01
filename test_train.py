
from src.data.dataset import load_mnist
from src.neural_network.model import NeuralNetwork
from src.neural_network.optimizer import SGD
from src.training.train import train


print("Cargando MNIST...")

X_train, y_train, X_test, y_test = load_mnist()

print("Dataset cargado.")
print("Usaremos 5.000 imágenes para esta prueba.")

# Seleccionar un subconjunto de entrenamiento
X_subset = X_train[:5000]
y_subset = y_train[:5000]

# Crear modelo
model = NeuralNetwork(hidden_size=128)

# Crear optimizador
optimizer = SGD(learning_rate=0.01)

# Entrenar
history = train(
    model,
    optimizer,
    X_subset,
    y_subset,
    epochs=5,
    batch_size=64,
)

print("\nEntrenamiento con MNIST completado.")
print("Loss:", history["loss"])
print("Accuracy:", history["accuracy"])

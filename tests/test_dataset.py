
from src.data.dataset import load_mnist

print("Cargando MNIST...")

X_train, y_train, X_test, y_test = load_mnist()

print("\nDataset cargado correctamente.")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nPrimeras 10 etiquetas:")
print(y_train[:10])

"""Script manual de entrenamiento sobre un subconjunto de MNIST.

Este archivo no forma parte de la suite automatizada de ``tests/``.
Se ejecuta manualmente con ``python test_train.py``.
"""

from src.data.dataset import load_mnist
from src.neural_network.model import NeuralNetwork
from src.training.train import train


def main() -> None:
    print("Cargando MNIST...")

    x_train, y_train, _, _ = load_mnist()

    print("Dataset cargado.")
    print("Usaremos 5.000 imágenes para esta prueba.")

    x_subset = x_train[:5000]
    y_subset = y_train[:5000]

    model = NeuralNetwork(hidden_size=128, seed=42)

    history = train(
        model,
        x_subset,
        y_subset,
        epochs=5,
        batch_size=64,
        learning_rate=0.01,
        seed=42,
    )

    print("\nEntrenamiento con MNIST completado.")
    print("Loss:", history["loss"])
    print("Accuracy:", history["accuracy"])


if __name__ == "__main__":
    main()

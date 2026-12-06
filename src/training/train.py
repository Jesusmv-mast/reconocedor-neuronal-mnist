"""Bucle de entrenamiento del modelo y guardado de parámetros.

Contrato: ``docs/CONTRATO_INTEGRACION.md``, sección 6.8.
Responsable: Integrante 2.

Convención del contrato:
``x_train: (N, 784)``, ``y_train: (N,)`` y probabilidades ``(N, 10)``.
"""

from __future__ import annotations

import numpy as np

from src.neural_network.backpropagation import backward
from src.neural_network.loss import cross_entropy
from src.neural_network.model import NeuralNetwork
from src.neural_network.optimizer import SGD
 

def _one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Convierte etiquetas enteras ``(N,)`` en una matriz ``(N, C)``."""
    labels = np.asarray(labels, dtype=np.int64)

    if labels.ndim != 1:
        raise ValueError(
            "Las etiquetas deben ser un arreglo 1D con forma (N,); "
            f"se recibió un arreglo con {labels.ndim} dimensiones."
        )
    if labels.size > 0:
        if labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError(
                f"Las etiquetas deben estar en [0, {num_classes - 1}]."
            )

    encoded = np.zeros((labels.size, num_classes), dtype=np.float64)
    encoded[np.arange(labels.size), labels] = 1.0

    return encoded


def _validate_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    model: NeuralNetwork,
) -> None:
    """Valida previas a entrenar.

    Parameters
    ----------
    x_train:
        Imágenes de entrenamiento con forma ``(N, input_size)``.
    y_train:
        Etiquetas enteras con forma ``(N,)``.
    model:
        Modelo ya instanciado.

    Raises
    ------
    ValueError
        Si los datos contienen NaN o Inf, o si los valores de entrada no
        están en [0, 1], o si alguna etiqueta está fuera del rango.
    """
    x = np.asarray(x_train, dtype=np.float64)

    if not np.all(np.isfinite(x)):
        raise ValueError("x_train contiene valores NaN o Inf.")

    if x.min() < 0.0 or x.max() > 1.0:
        raise ValueError("Los valores de x_train deben estar en el rango [0, 1].")

    y = np.asarray(y_train, dtype=np.int64)

    if y.min() < 0 or y.max() >= model.output_size:
        raise ValueError(
            f"Las etiquetas deben estar en [0, {model.output_size - 1}]."
        )


def train(
    model: NeuralNetwork,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.1,
    seed: int | None = None,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Entrena la red neuronal con mini-lotes.

    Parameters
    ----------
    model:
        Modelo ya instanciado.
    x_train:
        Imágenes de entrenamiento con forma ``(N, input_size)`` y valores
        en ``[0, 1]``.
    y_train:
        Etiquetas enteras con forma ``(N,)`` y valores en
        ``[0, output_size)``.
    epochs:
        Número de épocas. Debe ser positivo.
    batch_size:
        Tamaño de cada mini-lote. Debe ser positivo y no superar ``N``.
    learning_rate:
        Tasa de aprendizaje para crear el optimizador SGD.
    seed:
        Semilla opcional para mezclar los datos de forma reproducible.
    verbose:
        Si es ``True``, muestra el progreso por época.

    Returns
    -------
    dict[str, list[float]]
        Historial con las claves ``"loss"`` y ``"accuracy"``, cada una con
        una entrada por época.

    Raises
    ------
    ValueError
        Si las formas, etiquetas o hiperparámetros no son válidos.
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)

    # Validaciones previas al entrenamiento
    _validate_data(x_train, y_train, model)

    if x_train.ndim != 2:
        raise ValueError(
            "x_train debe ser un arreglo 2D con forma (N, input_size)."
        )
    if x_train.shape[1] != model.input_size:
        raise ValueError(
            "x_train tiene una dimensión de características incorrecta: "
            f"{x_train.shape[1]}; se esperaba {model.input_size}."
        )
    if y_train.ndim != 1:
        raise ValueError("y_train debe ser un arreglo 1D con forma (N,).")
    if y_train.shape[0] != x_train.shape[0]:
        raise ValueError(
            "x_train y y_train deben tener el mismo número de muestras; "
            f"se recibieron {x_train.shape[0]} y {y_train.shape[0]}."
        )

    num_samples = x_train.shape[0]
    if num_samples == 0:
        raise ValueError("El conjunto de entrenamiento no puede estar vacío.")
    if epochs <= 0:
        raise ValueError("epochs debe ser positivo.")
    if batch_size <= 0:
        raise ValueError("batch_size debe ser positivo.")
    if batch_size > num_samples:
        raise ValueError(
            "batch_size no puede superar el número de muestras: "
            f"{batch_size} > {num_samples}."
        )

    optimizer = SGD(learning_rate=learning_rate)

    rng = np.random.default_rng(seed)
    history: dict[str, list[float]] = {
        "loss": [],
        "accuracy": [],
    }

    for epoch in range(epochs):
        indices = rng.permutation(num_samples)
        epoch_loss = 0.0
        correct_predictions = 0

        for start in range(0, num_samples, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]

            x_batch = x_train[batch_indices]
            y_batch = y_train[batch_indices]
            y_one_hot = _one_hot(y_batch, model.output_size)

            probabilities, cache = model.forward(
                x_batch,
                return_cache=True,
            )

            batch_loss = cross_entropy(y_one_hot, probabilities)
            gradients = backward(
                model,
                x_batch,
                y_one_hot,
                cache=cache,
            )

            optimizer.step(model, gradients)

            epoch_loss += batch_loss * y_batch.size

            predictions = np.argmax(probabilities, axis=1)
            correct_predictions += int(np.sum(predictions == y_batch))

        epoch_loss /= num_samples
        epoch_accuracy = correct_predictions / num_samples

        history["loss"].append(float(epoch_loss))
        history["accuracy"].append(float(epoch_accuracy))

        if verbose:
            print(
                f"Época {epoch + 1}/{epochs} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Accuracy: {epoch_accuracy:.4f}"
            )

    return history


def main(output_path: str = "models/modelo_entrenado_mnist.npz") -> None:
    """Entrena con augmentation y guarda el modelo en ``output_path``.

    Antes de entrenar se normaliza la geometría de las imágenes de MNIST con
    el mismo criterio que ``preprocess_canvas()`` y se añade una copia
    aumentada por imagen (rotación, desplazamiento, zoom y grosor), de modo
    que el dataset efectivo pasa de 60.000 a 120.000 muestras.

    Por defecto guarda en la ruta de producción; ``--output`` permite
    escribir en una ruta separada para comparar versiones antes de promover.
    """
    # Se importan aquí para que importar ``train`` no cargue scikit-learn
    # ni intente acceder a datos.
    from src.data.augmentation import (
        build_augmented_dataset,
        normalize_geometry,
    )
    from src.data.dataset import load_mnist

    x_train, y_train, _, _ = load_mnist()

    print("Normalizando geometria de MNIST (crop + 20px + centrado)...")
    x_normalized = normalize_geometry(x_train)

    print("Generando dataset aumentado (1 copia por imagen)...")
    x_augmented, y_augmented = build_augmented_dataset(
        x_normalized,
        y_train,
        copies=1,
        seed=42,
    )
    print(f"Muestras de entrenamiento: {x_augmented.shape[0]}")

    model = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10,
        hidden_activation="relu",
        seed=42,
    )

    train(
        model,
        x_augmented,
        y_augmented,
        epochs=20,
        batch_size=64,
        learning_rate=0.1,
        seed=42,
        verbose=True,
    )

    model.save(output_path)
    print(f"Modelo guardado en {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Entrena el reconocedor MNIST con augmentation.",
    )
    parser.add_argument(
        "--output",
        default="models/modelo_entrenado_mnist.npz",
        help="Ruta donde guardar el modelo entrenado (.npz).",
    )
    main(parser.parse_args().output)

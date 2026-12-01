"""Bucle de entrenamiento del modelo y guardado de parámetros.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.8.
Responsable: Integrante 2.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.neural_network.model import NeuralNetwork


def train(
    model: "NeuralNetwork",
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
        Imágenes de entrenamiento con forma ``(N, 784)`` y valores en ``[0, 1]``.
    y_train:
        Etiquetas enteras con forma ``(N,)`` y valores en ``[0, 9]``.
    epochs:
        Número de épocas.
    batch_size:
        Tamaño de cada mini-lote.
    learning_rate:
        Tasa de aprendizaje usada por SGD.
    seed:
        Semilla opcional para mezclar los datos de forma reproducible.
    verbose:
        Si es ``True``, muestra el progreso por época.

    Returns
    -------
    dict[str, list[float]]
        Historial con las claves ``"loss"`` y ``"accuracy"``, cada una con
        una entrada por época.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 2. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.8."
    )


def main() -> None:
    """Carga MNIST, entrena el modelo y lo guarda en ``models/model.npz``."""
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 2. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.8."
    )

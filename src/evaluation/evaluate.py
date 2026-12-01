"""Evaluación del modelo entrenado y generación de métricas.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.9.
Responsable: Integrante 3.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.neural_network.model import NeuralNetwork


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray:
    """Construye la matriz de confusión.

    Parameters
    ----------
    y_true:
        Etiquetas reales con forma ``(N,)``.
    y_pred:
        Etiquetas predichas con forma ``(N,)``.
    num_classes:
        Número de clases. Por defecto 10.

    Returns
    -------
    np.ndarray
        Matriz ``(num_classes, num_classes)`` de enteros, donde las filas
        son la clase real y las columnas la clase predicha.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 3. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.9."
    )


def evaluate(
    model: "NeuralNetwork",
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, object]:
    """Evalúa el modelo sobre el conjunto de prueba.

    Parameters
    ----------
    model:
        Modelo entrenado.
    x_test:
        Imágenes de prueba con forma ``(N, 784)``.
    y_test:
        Etiquetas reales con forma ``(N,)``.

    Returns
    -------
    dict[str, object]
        Diccionario con ``"accuracy"`` (float), ``"confusion_matrix"``
        (``np.ndarray`` de ``(10, 10)``) y ``"y_pred"`` (``np.ndarray``).
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 3. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.9."
    )


def main(
    model_path: str = "models/model.npz",
    data_dir: str = "data",
    results_dir: str = "results",
) -> None:
    """Carga el modelo, evalúa y guarda los resultados en ``results/``."""
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 3. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.9."
    )

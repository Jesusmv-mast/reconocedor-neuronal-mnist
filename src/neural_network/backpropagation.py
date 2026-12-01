"""Cálculo manual de gradientes mediante retropropagación.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.6.
Responsable: Integrante 2.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import NeuralNetwork


def backward(
    model: "NeuralNetwork",
    x: np.ndarray,
    y_true: np.ndarray,
    cache: dict | None = None,
) -> dict[str, np.ndarray]:
    """Calcula los gradientes de ``W1``, ``b1``, ``W2`` y ``b2``.

    Parameters
    ----------
    model:
        Instancia de ``NeuralNetwork`` con los pesos actuales.
    x:
        Lote de entrada con forma ``(N, 784)``.
    y_true:
        Etiquetas one-hot con forma ``(N, 10)``.
    cache:
        Cache opcional de un forward previo. Si es ``None``, se ejecuta
        el forward internamente.

    Returns
    -------
    dict[str, np.ndarray]
        Diccionario con las claves ``"W1"``, ``"b1"``, ``"W2"`` y ``"b2"``,
        y las mismas formas que los parámetros del modelo.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 2. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.6."
    )

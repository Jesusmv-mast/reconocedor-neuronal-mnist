"""Función de pérdida Cross-Entropy multiclase y su gradiente.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.4.
Responsable: Integrante 2.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

import numpy as np


def cross_entropy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-12,
) -> float:
    """Calcula la Cross-Entropy media de un lote.

    Parameters
    ----------
    y_true:
        Etiquetas one-hot con forma ``(N, 10)``.
    y_pred:
        Probabilidades Softmax con forma ``(N, 10)``.
    epsilon:
        Valor mínimo aplicado a ``y_pred`` para evitar ``log(0)``.

    Returns
    -------
    float
        Pérdida media del lote.
    """
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")


def cross_entropy_gradient(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Calcula el gradiente de Softmax + Cross-Entropy respecto a los logits.

    Parameters
    ----------
    y_true:
        Etiquetas one-hot con forma ``(N, 10)``.
    y_pred:
        Probabilidades Softmax con forma ``(N, 10)``.

    Returns
    -------
    np.ndarray
        Gradiente con forma ``(N, 10)``, ya promediado entre el tamaño del lote:
        ``(y_pred - y_true) / N``.
    """
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")

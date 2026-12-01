"""Funciones de activación y sus derivadas.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.3.
Responsable: Integrante 2.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """Calcula ReLU elemento a elemento."""
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Calcula la derivada de ReLU, con ``relu_derivative(0) == 0``."""
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Calcula la sigmoide elemento a elemento."""
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Calcula la derivada de la sigmoide."""
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")


def softmax(z: np.ndarray) -> np.ndarray:
    """Calcula Softmax por filas de forma numéricamente estable.

    Parameters
    ----------
    z:
        Arreglo con forma ``(N, 10)``.

    Returns
    -------
    np.ndarray
        Probabilidades con la misma forma que ``z``; cada fila suma 1.
    """
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")


def get_activation(
    name: str,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Devuelve un par ``(activación, derivada)`` según el nombre.

    Raises
    ------
    ValueError
        Si ``name`` no corresponde a una activación soportada.
    """
    raise NotImplementedError("Pendiente de implementación por el Integrante 2.")

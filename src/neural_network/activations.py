"""Funciones de activación y sus derivadas.

Contrato: ``docs/CONTRATO_INTEGRACION.md``, sección 6.3.
Responsable: Integrante 2.

Todas las funciones trabajan con arreglos de NumPy y asumen la convención
del contrato: lotes con forma ``(N, D)``.
"""
 
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """Calcula ReLU elemento a elemento."""
    return np.maximum(0.0, np.asarray(z, dtype=np.float64))


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Calcula la derivada de ReLU.

    La derivada en ``z == 0`` se define como ``0``, según el contrato.
    """
    return (np.asarray(z, dtype=np.float64) > 0.0).astype(np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Calcula la sigmoide elemento a elemento de forma estable."""
    z = np.asarray(z, dtype=np.float64)
    # El recorte evita desbordamientos en ``exp`` sin cambiar el resultado
    # de forma apreciable para los valores usados en la práctica.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Calcula la derivada de la sigmoide."""
    activation = sigmoid(z)
    return activation * (1.0 - activation)


def softmax(z: np.ndarray) -> np.ndarray:
    """Calcula Softmax por filas de forma numéricamente estable.

    Parameters
    ----------
    z:
        Arreglo con forma ``(N, D)``. También se acepta un vector ``(D,)``.

    Returns
    -------
    np.ndarray
        Probabilidades con la misma forma que ``z``. En el caso 2D, cada
        fila suma 1.
    """
    z = np.asarray(z, dtype=np.float64)

    if z.ndim == 1:
        if z.size == 0:
            raise ValueError("softmax no admite un vector vacío.")
        shifted = z - np.max(z)
        exponentials = np.exp(shifted)
        return exponentials / np.sum(exponentials)

    if z.ndim != 2:
        raise ValueError(
            "softmax espera un arreglo 1D o 2D; "
            f"se recibió uno con {z.ndim} dimensiones."
        )
    if z.shape[1] == 0:
        raise ValueError("softmax no admite filas vacías.")

    shifted = z - np.max(z, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def get_activation(
    name: str,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Devuelve un par ``(activación, derivada)`` según el nombre.

    Parameters
    ----------
    name:
        ``"relu"`` o ``"sigmoid"``.

    Raises
    ------
    ValueError
        Si ``name`` no corresponde a una activación soportada.
    """
    if not isinstance(name, str):
        raise ValueError("El nombre de la activación debe ser una cadena.")

    activations = {
        "relu": (relu, relu_derivative),
        "sigmoid": (sigmoid, sigmoid_derivative),
    }

    key = name.strip().lower()
    if key not in activations:
        supported = ", ".join(sorted(activations))
        raise ValueError(
            f"Activación no soportada: {name!r}. "
            f"Opciones válidas: {supported}."
        )

    return activations[key]

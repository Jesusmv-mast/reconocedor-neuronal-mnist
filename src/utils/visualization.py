"""Utilidades de visualización para imágenes de MNIST.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.2.
Responsable: Integrante 1.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

import numpy as np


def plot_digit(
    image: np.ndarray,
    label: int | None = None,
    ax=None,
) -> None:
    """Dibuja un dígito de MNIST.

    Parameters
    ----------
    image:
        Vector de 784 valores o arreglo 2D de ``28 x 28``.
    label:
        Etiqueta opcional para el título.
    ax:
        Eje de Matplotlib opcional. Si es ``None``, se crea uno nuevo.

    Returns
    -------
    None
        La función dibuja la imagen; no devuelve un valor.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 1. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.2."
    )


def plot_grid(
    images: np.ndarray,
    labels: np.ndarray | None = None,
    n_rows: int = 4,
    n_cols: int = 4,
    save_path: str | None = None,
) -> None:
    """Dibuja una cuadrícula de dígitos.

    Parameters
    ----------
    images:
        Arreglo con forma ``(N, 784)`` o ``(N, 28, 28)``.
    labels:
        Etiquetas opcionales con forma ``(N,)``.
    n_rows:
        Número de filas de la cuadrícula.
    n_cols:
        Número de columnas de la cuadrícula.
    save_path:
        Ruta opcional para guardar la figura.

    Returns
    -------
    None
        La función muestra o guarda la figura; no devuelve un valor.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 1. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.2."
    )

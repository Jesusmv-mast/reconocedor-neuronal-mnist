"""Utilidades de visualización para imágenes de MNIST.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.2.
Responsable: Integrante 1.

Este módulo solo recibe arreglos ya preparados: no carga MNIST ni entrena.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _to_28x28(image: np.ndarray) -> np.ndarray:
    """Devuelve la imagen como matriz de 28 x 28."""
    image = np.asarray(image)
    if image.size != 784:
        raise ValueError(f"se esperaban 784 valores, se recibieron {image.size}")
    return image.reshape(28, 28)


def plot_digit(
    image: np.ndarray,
    label: int | None = None,
    ax=None,
) -> None:
    """Dibuja un dígito; ``image`` puede ser un vector de 784 o una matriz 28 x 28."""
    if ax is None:
        _, ax = plt.subplots()

    ax.imshow(_to_28x28(image), cmap="gray", vmin=0.0, vmax=1.0)
    ax.axis("off")
    if label is not None:
        ax.set_title(f"Etiqueta: {label}")


def plot_grid(
    images: np.ndarray,
    labels: np.ndarray | None = None,
    n_rows: int = 4,
    n_cols: int = 4,
    save_path: str | None = None,
) -> None:
    """Dibuja una cuadrícula de ``n_rows`` x ``n_cols`` dígitos.

    Con ``save_path`` guarda la figura; sin él, la muestra.
    """
    images = np.asarray(images)
    if images.ndim not in (2, 3):
        raise ValueError("images debe tener forma (N, 784) o (N, 28, 28)")

    needed = n_rows * n_cols
    if len(images) < needed:
        raise ValueError(f"se necesitan {needed} imágenes, hay {len(images)}")

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.5, n_rows * 1.5))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        plot_digit(images[i], label=None if labels is None else labels[i], ax=ax)

    fig.tight_layout()
    if save_path is None:
        plt.show()
    else:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)

"""Carga y preprocesamiento del dataset MNIST.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.1.
Responsable: Integrante 1.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

import numpy as np


def load_mnist(
    data_dir: str = "data",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carga MNIST, aplana las imágenes y normaliza los píxeles.

    Parameters
    ----------
    data_dir:
        Carpeta donde se buscan o almacenan los archivos de MNIST.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``x_train`` con forma ``(60000, 784)`` y valores en ``[0, 1]``,
        ``y_train`` con forma ``(60000,)`` y enteros en ``[0, 9]``,
        ``x_test`` con forma ``(10000, 784)`` y valores en ``[0, 1]``,
        ``y_test`` con forma ``(10000,)`` y enteros en ``[0, 9]``.

    Raises
    ------
    FileNotFoundError
        Si los datos no están disponibles y no se pueden descargar.
    ValueError
        Si las formas o los rangos de los datos no son los esperados.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 1. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.1."
    )

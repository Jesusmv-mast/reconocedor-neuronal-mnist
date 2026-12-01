"""Optimizador SGD para actualizar pesos y sesgos.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.7.
Responsable: Integrante 2.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import NeuralNetwork


class SGD:
    """Descenso de gradiente estocástico."""

    def __init__(self, learning_rate: float = 0.1) -> None:
        """Inicializa el optimizador.

        Parameters
        ----------
        learning_rate:
            Tasa de aprendizaje. Por defecto 0.1.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.7."
        )

    def step(
        self,
        model: "NeuralNetwork",
        gradients: dict[str, np.ndarray],
    ) -> None:
        """Actualiza los parámetros del modelo in-place.

        Parameters
        ----------
        model:
            Modelo cuyos parámetros serán modificados.
        gradients:
            Diccionario con ``"W1"``, ``"b1"``, ``"W2"`` y ``"b2"``.

        Returns
        -------
        None
            La actualización se aplica directamente sobre ``model``.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.7."
        )

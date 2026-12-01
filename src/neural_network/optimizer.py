"""Optimizador SGD para actualizar pesos y sesgos.

Contrato: ``docs/CONTRATO_INTEGRACION.md``, sección 6.7.
Responsable: Integrante 2.

Convención del contrato:
``W1: (784, H)``, ``b1: (H,)``, ``W2: (H, 10)`` y ``b2: (10,)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.neural_network.model import NeuralNetwork


class SGD:
    """Descenso de gradiente estocástico."""

    PARAMETER_NAMES = ("W1", "b1", "W2", "b2")

    def __init__(self, learning_rate: float = 0.1) -> None:
        """Inicializa el optimizador.

        Parameters
        ----------
        learning_rate:
            Tasa de aprendizaje positiva. Por defecto 0.1.
        """
        learning_rate = float(learning_rate)
        if learning_rate <= 0.0:
            raise ValueError("learning_rate debe ser positivo.")

        self.learning_rate = learning_rate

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

        Raises
        ------
        KeyError
            Si falta alguna de las claves de gradientes.
        ValueError
            Si la forma de un gradiente no coincide con la del parámetro.
        """
        missing = [
            name for name in self.PARAMETER_NAMES if name not in gradients
        ]
        if missing:
            raise KeyError(
                "Faltan gradientes para: " + ", ".join(sorted(missing)) + "."
            )

        for name in self.PARAMETER_NAMES:
            parameter = getattr(model, name)
            gradient = np.asarray(gradients[name], dtype=np.float64)

            if parameter.shape != gradient.shape:
                raise ValueError(
                    f"El gradiente {name} tiene forma {gradient.shape}; "
                    f"se esperaba {parameter.shape}."
                )

            setattr(
                model,
                name,
                parameter - self.learning_rate * gradient,
            )

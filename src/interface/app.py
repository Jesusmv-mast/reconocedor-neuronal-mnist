"""Interfaz gráfica Tkinter para dibujar un dígito y predecirlo.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.10.
Responsable: Integrante 3.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.neural_network.model import NeuralNetwork


def preprocess_canvas(image) -> np.ndarray:
    """Convierte el dibujo del lienzo a un vector compatible con MNIST.

    Pipeline esperado: escala de grises, inversión si es necesario, recorte
    del trazo, redimensionado conservando proporción a ``20 x 20``, centrado
    en un lienzo negro de ``28 x 28``, normalización a ``[0, 1]`` y
    aplanado a ``(784,)``.

    Parameters
    ----------
    image:
        Imagen del lienzo, preferiblemente ``PIL.Image.Image``.

    Returns
    -------
    np.ndarray
        Vector con forma ``(784,)`` y valores en ``[0, 1]``.
    """
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 3. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.10."
    )


class DigitRecognizerApp:
    """Aplicación de escritorio para reconocer dígitos manuscritos."""

    def __init__(
        self,
        model: "NeuralNetwork",
        master=None,
    ) -> None:
        """Inicializa la ventana y guarda el modelo cargado.

        Parameters
        ----------
        model:
            Modelo entrenado que se usará para predecir.
        master:
            Ventana padre opcional de Tkinter.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 3. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.10."
        )

    def clear_canvas(self) -> None:
        """Limpia el lienzo de dibujo."""
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 3."
        )

    def predict_digit(self) -> None:
        """Procesa el dibujo y muestra la predicción del modelo."""
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 3."
        )

    def run(self) -> None:
        """Inicia el bucle principal de la interfaz."""
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 3."
        )


def main(model_path: str = "models/model.npz") -> None:
    """Carga el modelo y lanza la interfaz gráfica."""
    raise NotImplementedError(
        "Pendiente de implementación por el Integrante 3. "
        "Ver docs/CONTRATO_INTEGRACION.md, sección 6.10."
    )

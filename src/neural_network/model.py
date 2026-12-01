"""Modelo de red neuronal de una capa oculta, implementado con NumPy.

Contrato: docs/CONTRATO_INTEGRACION.md, secciones 5 y 6.5.
Responsable: Integrante 2.

Arquitectura inicial: 784 -> H -> 10, con ReLU en la capa oculta y Softmax
en la salida.

Este archivo es un stub de integración. No contiene lógica todavía.
"""

from __future__ import annotations

import numpy as np


class NeuralNetwork:
    """Red neuronal densa de una capa oculta."""

    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 128,
        output_size: int = 10,
        hidden_activation: str = "relu",
        seed: int | None = None,
    ) -> None:
        """Inicializa la arquitectura y los parámetros de la red.

        Parameters
        ----------
        input_size:
            Número de características de entrada. Por defecto 784.
        hidden_size:
            Número de neuronas de la capa oculta. Por defecto 128.
        output_size:
            Número de clases de salida. Por defecto 10.
        hidden_activation:
            Nombre de la activación de la capa oculta. Por defecto ``"relu"``.
        seed:
            Semilla opcional para la inicialización reproducible de los pesos.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.5."
        )

    def forward(
        self,
        x: np.ndarray,
        return_cache: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Ejecuta el forward propagation.

        Parameters
        ----------
        x:
            Lote de entrada con forma ``(N, 784)``.
        return_cache:
            Si es ``True``, devuelve también el cache intermedio.

        Returns
        -------
        np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]
            Probabilidades con forma ``(N, 10)`` o la tupla
            ``(probabilidades, cache)``.

        Raises
        ------
        ValueError
            Si ``x`` no tiene la forma esperada.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.5."
        )

    def predict(self, x: np.ndarray) -> np.ndarray | int:
        """Predice la clase de cada muestra.

        Parameters
        ----------
        x:
            Lote ``(N, 784)`` o una sola muestra ``(784,)``.

        Returns
        -------
        np.ndarray | int
            Arreglo de enteros ``(N,)`` o un entero si la entrada es 1D.
            Los valores están en ``[0, 9]``.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.5."
        )

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Devuelve las probabilidades por clase.

        Parameters
        ----------
        x:
            Lote ``(N, 784)`` o una sola muestra ``(784,)``.

        Returns
        -------
        np.ndarray
            Probabilidades con forma ``(N, 10)`` o ``(10,)``.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 6.5."
        )

    def save(self, filepath: str = "models/model.npz") -> None:
        """Guarda pesos, sesgos y metadatos en formato ``.npz``.

        No usa ``pickle`` ni guarda objetos ejecutables.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 7."
        )

    @classmethod
    def load(cls, filepath: str = "models/model.npz") -> "NeuralNetwork":
        """Carga un modelo guardado en formato ``.npz``.

        Raises
        ------
        FileNotFoundError
            Si la ruta no existe.
        ValueError
            Si faltan claves o las formas no coinciden.
        """
        raise NotImplementedError(
            "Pendiente de implementación por el Integrante 2. "
            "Ver docs/CONTRATO_INTEGRACION.md, sección 7."
        )

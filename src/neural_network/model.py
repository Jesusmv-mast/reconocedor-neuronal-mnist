"""Modelo de red neuronal de una capa oculta, implementado con NumPy.

Contrato: ``docs/CONTRATO_INTEGRACION.md``, secciones 5, 6.5 y 7.
Responsable: Integrante 2.

Convención del contrato:
``X: (N, 784)``, ``W1: (784, H)``, ``b1: (H,)``,
``W2: (H, 10)``, ``b2: (10,)`` y ``A2: (N, 10)``.
"""
 
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.neural_network.activations import get_activation, softmax

FORMAT_VERSION = 1


class NeuralNetwork:
    """Red neuronal densa de una capa oculta.

    Arquitectura: ``input_size -> hidden_size -> output_size``, con ReLU
    (configurable) en la capa oculta y Softmax en la salida.
    """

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
            Activación de la capa oculta. Por defecto ``"relu"``.
        seed:
            Semilla opcional para una inicialización reproducible.

        Raises
        ------
        ValueError
            Si alguna dimensión no es positiva o la activación no existe.
        """
        if input_size <= 0:
            raise ValueError("input_size debe ser positivo.")
        if hidden_size <= 0:
            raise ValueError("hidden_size debe ser positivo.")
        if output_size <= 0:
            raise ValueError("output_size debe ser positivo.")
    
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.hidden_activation = str(hidden_activation).strip().lower()

        (
            self._hidden_activation,
            self._hidden_activation_derivative,
        ) = get_activation(self.hidden_activation)

        rng = np.random.default_rng(seed)

        # He para ReLU; Xavier para otras activaciones.
        if self.hidden_activation == "relu":
            scale_input = np.sqrt(2.0 / self.input_size)
            scale_hidden = np.sqrt(2.0 / self.hidden_size)
        else:
            scale_input = np.sqrt(1.0 / self.input_size)
            scale_hidden = np.sqrt(1.0 / self.hidden_size)

        self.W1 = rng.standard_normal(
            (self.input_size, self.hidden_size)
        ) * scale_input
        self.b1 = np.zeros(self.hidden_size, dtype=np.float64)

        self.W2 = rng.standard_normal(
            (self.hidden_size, self.output_size)
        ) * scale_hidden
        self.b2 = np.zeros(self.output_size, dtype=np.float64)

    def _validate_batch(self, x: np.ndarray) -> np.ndarray:
        """Valida y convierte un lote de entrada ``(N, input_size)``."""
        x = np.asarray(x, dtype=np.float64)

        if x.ndim != 2:
            raise ValueError(
                "La entrada debe ser un arreglo 2D con forma "
                f"(N, {self.input_size}); se recibió un arreglo con "
                f"{x.ndim} dimensiones."
            )
        if x.shape[1] != self.input_size:
            raise ValueError(
                "La entrada tiene una dimensión de características "
                f"incorrecta: {x.shape[1]}; se esperaba {self.input_size}."
            )

        return x

    def forward(
        self,
        x: np.ndarray,
        return_cache: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Ejecuta el forward propagation.

        Parameters
        ----------
        x:
            Lote de entrada con forma ``(N, input_size)``.
        return_cache:
            Si es ``True``, devuelve también los valores intermedios
            necesarios para backpropagation.

        Returns
        -------
        np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]
            Probabilidades con forma ``(N, output_size)`` o la tupla
            ``(probabilidades, cache)`` cuando ``return_cache=True``.

        Raises
        ------
        ValueError
            Si ``x`` no tiene la forma esperada.
        """
        x = self._validate_batch(x)

        z1 = x @ self.W1 + self.b1
        a1 = self._hidden_activation(z1)

        z2 = a1 @ self.W2 + self.b2
        a2 = softmax(z2)

        if not return_cache:
            return a2

        cache = {
            "a0": x,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
        }

        return a2, cache

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Devuelve las probabilidades por clase.

        Parameters
        ----------
        x:
            Lote ``(N, input_size)`` o una sola muestra ``(input_size,)``.

        Returns
        -------
        np.ndarray
            Probabilidades con forma ``(N, output_size)`` o
            ``(output_size,)`` para una sola muestra.
        """
        x = np.asarray(x, dtype=np.float64)

        if x.ndim == 1:
            if x.shape[0] != self.input_size:
                raise ValueError(
                    "La muestra tiene una dimensión incorrecta: "
                    f"{x.shape[0]}; se esperaba {self.input_size}."
                )
            return self.forward(x.reshape(1, -1))[0]

        if x.ndim == 2:
            return self.forward(x)

        raise ValueError(
            "predict_proba espera un arreglo 1D o 2D; "
            f"se recibió uno con {x.ndim} dimensiones."
        )

    def predict(self, x: np.ndarray) -> np.ndarray | int:
        """Predice la clase de cada muestra.

        Parameters
        ----------
        x:
            Lote ``(N, input_size)`` o una sola muestra ``(input_size,)``.

        Returns
        -------
        np.ndarray | int
            Arreglo de enteros ``(N,)`` con valores en ``[0, output_size)``
            o un entero si la entrada es 1D.
        """
        x = np.asarray(x, dtype=np.float64)

        if x.ndim == 1:
            return int(np.argmax(self.predict_proba(x)))

        probabilities = self.predict_proba(x)
        return np.argmax(probabilities, axis=1)

    def save(self, filepath: str = "models/model.npz") -> None:
        """Guarda pesos, sesgos y metadatos en un archivo ``.npz``.

        El archivo se crea con ``numpy.savez`` y no contiene objetos
        ejecutables ni requiere ``pickle``.

        Parameters
        ----------
        filepath:
            Ruta de destino. Por defecto ``models/model.npz``.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            str(path),
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            input_size=np.int64(self.input_size),
            hidden_size=np.int64(self.hidden_size),
            output_size=np.int64(self.output_size),
            hidden_activation=np.array(self.hidden_activation),
            format_version=np.int64(FORMAT_VERSION),
        )

    @classmethod
    def load(cls, filepath: str = "models/model.npz") -> "NeuralNetwork":
        """Carga un modelo guardado en formato ``.npz``.

        Parameters
        ----------
        filepath:
            Ruta del archivo ``.npz``. Por defecto ``models/model.npz``.

        Returns
        -------
        NeuralNetwork
            Instancia reconstruida con los parámetros y metadatos guardados.

        Raises
        ------
        FileNotFoundError
            Si la ruta no existe.
        ValueError
            Si el archivo está corrupto, faltan claves, la versión no es
            compatible o las formas no coinciden.
        """
        path = Path(filepath)

        if not path.is_file():
            raise FileNotFoundError(f"No se encontró el modelo: {path}")

        required_keys = (
            "W1",
            "b1",
            "W2",
            "b2",
            "input_size",
            "hidden_size",
            "output_size",
            "hidden_activation",
            "format_version",
        )

        try:
            with np.load(path, allow_pickle=False) as data:
                missing = [
                    key for key in required_keys if key not in data.files
                ]
                if missing:
                    raise ValueError(
                        "Faltan claves en el archivo del modelo: "
                        + ", ".join(sorted(missing))
                        + "."
                    )

                W1 = np.array(data["W1"], dtype=np.float64)
                b1 = np.array(data["b1"], dtype=np.float64)
                W2 = np.array(data["W2"], dtype=np.float64)
                b2 = np.array(data["b2"], dtype=np.float64)

                input_size = int(np.asarray(data["input_size"]).item())
                hidden_size = int(np.asarray(data["hidden_size"]).item())
                output_size = int(np.asarray(data["output_size"]).item())
                format_version = int(
                    np.asarray(data["format_version"]).item()
                )

                activation_value = np.asarray(
                    data["hidden_activation"]
                ).item()
                if isinstance(activation_value, bytes):
                    activation_value = activation_value.decode("utf-8")
                hidden_activation = str(activation_value)

        except FileNotFoundError:
            raise
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(
                f"No se pudo cargar el modelo desde {path}: {exc}"
            ) from exc

        if format_version != FORMAT_VERSION:
            raise ValueError(
                "Versión de formato no compatible: "
                f"{format_version}; se esperaba {FORMAT_VERSION}."
            )

        expected_shapes = {
            "W1": (input_size, hidden_size),
            "b1": (hidden_size,),
            "W2": (hidden_size, output_size),
            "b2": (output_size,),
        }
        arrays = {
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2,
        }

        for name, expected_shape in expected_shapes.items():
            if arrays[name].shape != expected_shape:
                raise ValueError(
                    f"El parámetro {name} tiene forma "
                    f"{arrays[name].shape}; se esperaba {expected_shape}."
                )

        model = cls(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            hidden_activation=hidden_activation,
            seed=0,
        )
        model.W1 = W1
        model.b1 = b1
        model.W2 = W2
        model.b2 = b2

        return model

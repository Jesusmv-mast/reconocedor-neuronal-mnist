"""Carga y preprocesamiento del dataset MNIST.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.1.
Responsable: Integrante 1.

MNIST se obtiene de OpenML con ``fetch_openml`` (``mnist_784``, versión 1).
OpenML entrega las 70 000 muestras en el orden canónico: las primeras
60 000 son de entrenamiento y las últimas 10 000 de prueba.

La primera llamada descarga el dataset y lo cachea en ``<data_dir>/mnist.npz``;
las siguientes leen esa caché directamente.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

_NUM_TRAIN = 60_000
_NUM_TEST = 10_000
_CACHE_FILENAME = "mnist.npz"


def _validate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Verifica formas, píxeles en [0, 1] y etiquetas en [0, 9]."""
    for name, x, y, rows in (
        ("entrenamiento", x_train, y_train, _NUM_TRAIN),
        ("prueba", x_test, y_test, _NUM_TEST),
    ):
        if x.shape != (rows, 784) or y.shape != (rows,):
            raise ValueError(
                f"{name}: formas inesperadas {x.shape} y {y.shape}; "
                f"se esperaba ({rows}, 784) y ({rows},)."
            )
        if not np.all(np.isfinite(x)) or x.min() < 0.0 or x.max() > 1.0:
            raise ValueError(f"{name}: los píxeles deben estar en [0, 1].")
        if y.min() < 0 or y.max() > 9:
            raise ValueError(f"{name}: las etiquetas deben estar en [0, 9].")


def _load_from_openml(
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Descarga MNIST desde OpenML, lo normaliza y lo divide en train/test."""
    try:
        dataset = fetch_openml(
            name="mnist_784",
            version=1,
            as_frame=False,
            data_home=str(data_dir),
        )
    except OSError as exc:  # red caída, timeout, HTTP 4xx/5xx
        raise FileNotFoundError(
            f"No se pudo descargar MNIST desde OpenML: {exc}"
        ) from exc

    x = np.array(dataset.data, dtype=np.float32) / 255.0
    y = np.array(dataset.target, dtype=np.int64)

    return (
        x[:_NUM_TRAIN],
        y[:_NUM_TRAIN],
        x[_NUM_TRAIN:],
        y[_NUM_TRAIN:],
    )


def _read_cache(
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Devuelve el dataset cacheado, o ``None`` si falta o está corrupto."""
    if not cache_path.is_file():
        return None

    try:
        with np.load(cache_path, allow_pickle=False) as data:
            arrays = (
                data["x_train"],
                data["y_train"],
                data["x_test"],
                data["y_test"],
            )
        _validate(*arrays)
    except Exception:  # archivo truncado, clave ausente o datos inválidos
        return None
    return arrays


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
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    cache_path = data_path / _CACHE_FILENAME

    cached = _read_cache(cache_path)
    if cached is not None:
        return cached

    x_train, y_train, x_test, y_test = _load_from_openml(data_path)
    _validate(x_train, y_train, x_test, y_test)
    np.savez(
        cache_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    return x_train, y_train, x_test, y_test

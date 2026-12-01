"""Pruebas de ``src/data/dataset.py``.

No descargan MNIST: la descarga se sustituye por arreglos sintéticos y los
tamaños se reducen a unas pocas filas.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data import dataset

TRAIN_ROWS = 4
TEST_ROWS = 2


def _fake_splits():
    rng = np.random.default_rng(0)
    return (
        rng.random((TRAIN_ROWS, 784), dtype=np.float32),
        np.array([0, 1, 2, 3], dtype=np.int64),
        rng.random((TEST_ROWS, 784), dtype=np.float32),
        np.array([4, 5], dtype=np.int64),
    )


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)

        for patcher in (
            patch.object(dataset, "_NUM_TRAIN", TRAIN_ROWS),
            patch.object(dataset, "_NUM_TEST", TEST_ROWS),
            patch.object(dataset, "_load_from_openml", return_value=_fake_splits()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_devuelve_cuatro_arreglos_con_las_formas_del_contrato(self):
        x_train, y_train, x_test, y_test = dataset.load_mnist(self.data_dir)

        self.assertEqual(x_train.shape, (TRAIN_ROWS, 784))
        self.assertEqual(y_train.shape, (TRAIN_ROWS,))
        self.assertEqual(x_test.shape, (TEST_ROWS, 784))
        self.assertEqual(y_test.shape, (TEST_ROWS,))
        self.assertEqual(x_train.dtype, np.float32)
        self.assertEqual(y_train.dtype, np.int64)

    def test_la_segunda_llamada_usa_la_cache(self):
        dataset.load_mnist(self.data_dir)
        dataset.load_mnist(self.data_dir)

        self.assertEqual(dataset._load_from_openml.call_count, 1)

    def test_regenera_si_la_cache_esta_corrupta(self):
        dataset.load_mnist(self.data_dir)
        (self.data_dir / "mnist.npz").write_bytes(b"basura")

        x_train, *_ = dataset.load_mnist(self.data_dir)

        self.assertEqual(dataset._load_from_openml.call_count, 2)
        self.assertEqual(x_train.shape, (TRAIN_ROWS, 784))

    def test_propaga_el_error_si_no_hay_datos(self):
        dataset._load_from_openml.side_effect = FileNotFoundError("sin red")

        with self.assertRaises(FileNotFoundError):
            dataset.load_mnist(self.data_dir)

    def test_rechaza_pixeles_fuera_de_rango(self):
        x_train, y_train, x_test, y_test = _fake_splits()
        x_train[0, 0] = 2.0

        with self.assertRaises(ValueError):
            dataset._validate(x_train, y_train, x_test, y_test)

    def test_rechaza_pixeles_no_finitos(self):
        x_train, y_train, x_test, y_test = _fake_splits()
        x_train[0, 0] = np.nan

        with self.assertRaises(ValueError):
            dataset._validate(x_train, y_train, x_test, y_test)

    def test_rechaza_etiquetas_fuera_de_rango(self):
        x_train, y_train, x_test, y_test = _fake_splits()
        y_test[0] = 10

        with self.assertRaises(ValueError):
            dataset._validate(x_train, y_train, x_test, y_test)

    def test_rechaza_formas_incorrectas(self):
        x_train, y_train, x_test, y_test = _fake_splits()

        with self.assertRaises(ValueError):
            dataset._validate(x_train[:-1], y_train, x_test, y_test)


if __name__ == "__main__":
    unittest.main()

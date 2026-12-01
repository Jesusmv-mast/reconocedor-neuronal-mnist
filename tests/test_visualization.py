"""Pruebas de ``src/utils/visualization.py``.

Usan el backend ``Agg`` para no abrir ventanas.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.utils.visualization import plot_digit, plot_grid


def _digits(n: int = 16) -> np.ndarray:
    images = np.zeros((n, 784), dtype=np.float32)
    images[:, 300:400] = 1.0
    return images


class PlotDigitTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_dibuja_en_el_eje_y_usa_la_etiqueta(self):
        _, ax = plt.subplots()

        plot_digit(_digits(1)[0], label=3, ax=ax)

        self.assertEqual(len(ax.images), 1)
        self.assertEqual(ax.get_title(), "Etiqueta: 3")

    def test_acepta_matriz_de_28x28(self):
        _, ax = plt.subplots()

        plot_digit(_digits(1)[0].reshape(28, 28), ax=ax)

        self.assertEqual(ax.images[0].get_array().shape, (28, 28))

    def test_rechaza_tamano_incorrecto(self):
        with self.assertRaises(ValueError):
            plot_digit(np.zeros(783))


class PlotGridTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_guarda_la_figura(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "grid.png"

            plot_grid(_digits(16), labels=np.arange(16) % 10, save_path=str(path))

            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_rechaza_imagenes_insuficientes(self):
        with self.assertRaises(ValueError):
            plot_grid(_digits(15))

    def test_rechaza_una_imagen_suelta(self):
        with self.assertRaises(ValueError):
            plot_grid(np.zeros(784))


if __name__ == "__main__":
    unittest.main()

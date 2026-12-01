"""Pruebas de ``src/interface/app.py``.

Se prueba únicamente ``preprocess_canvas`` para que la suite funcione sin
pantalla. La ventana Tkinter se valida manualmente.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from src.interface.app import preprocess_canvas


def _image_with_line(
    background: int,
    stroke: int,
    points,
    width: int = 16,
    mode: str = "L",
) -> Image.Image:
    """Crea una imagen con una línea del color indicado."""
    color = (stroke, stroke, stroke) if mode == "RGB" else stroke
    image = Image.new(mode, (280, 280), color=background)
    ImageDraw.Draw(image).line(points, fill=color, width=width)
    return image


class PreprocessCanvasTest(unittest.TestCase):
    def test_lienzo_negro_vacio_devuelve_ceros(self):
        vector = preprocess_canvas(Image.new("L", (280, 280), color=0))

        self.assertEqual(vector.shape, (784,))
        self.assertEqual(vector.dtype, np.float64)
        np.testing.assert_array_equal(vector, np.zeros(784))

    def test_lienzo_blanco_vacio_tambien_devuelve_ceros(self):
        # Un fondo claro se invierte; sin trazo debe quedar vacío.
        vector = preprocess_canvas(Image.new("L", (280, 280), color=255))

        np.testing.assert_array_equal(vector, np.zeros(784))

    def test_trazo_blanco_sobre_negro(self):
        image = _image_with_line(0, 255, [(20, 140), (260, 140)], width=16)

        vector = preprocess_canvas(image)

        self.assertEqual(vector.shape, (784,))
        self.assertEqual(vector.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(vector)))
        self.assertGreaterEqual(float(vector.min()), 0.0)
        self.assertLessEqual(float(vector.max()), 1.0)
        self.assertGreater(int(np.count_nonzero(vector)), 0)

    def test_trazo_negro_sobre_blanco_se_invierte(self):
        image = _image_with_line(255, 0, [(20, 140), (260, 140)], width=16)

        vector = preprocess_canvas(image)

        self.assertGreater(int(np.count_nonzero(vector)), 0)
        self.assertGreater(float(vector.max()), 0.9)

    def test_acepta_imagen_rgb(self):
        image = _image_with_line(
            (255, 255, 255),
            0,
            [(140, 20), (140, 260)],
            width=16,
            mode="RGB",
        )

        vector = preprocess_canvas(image)

        self.assertEqual(vector.shape, (784,))
        self.assertGreater(int(np.count_nonzero(vector)), 0)

    def test_digito_queda_dentro_de_20x20_y_centrado(self):
        # Línea horizontal ancha: el lado mayor debe medir 20 px.
        image = _image_with_line(0, 255, [(20, 140), (260, 140)], width=16)

        grid = preprocess_canvas(image).reshape(28, 28)
        rows, cols = np.nonzero(grid)
        height = int(rows.max() - rows.min() + 1)
        width = int(cols.max() - cols.min() + 1)

        self.assertLessEqual(height, 20)
        self.assertLessEqual(width, 20)
        self.assertEqual(width, 20)

        # El centro del trazo debe quedar cerca del centro del lienzo 28x28.
        center_row = (rows.min() + rows.max()) / 2.0
        center_col = (cols.min() + cols.max()) / 2.0
        self.assertLessEqual(abs(center_row - 13.5), 1.0)
        self.assertLessEqual(abs(center_col - 13.5), 1.0)

    def test_conserva_la_proporcion_vertical(self):
        # Línea vertical: debe quedar más alta que ancha, sin deformarse.
        image = _image_with_line(0, 255, [(140, 20), (140, 260)], width=16)

        grid = preprocess_canvas(image).reshape(28, 28)
        rows, cols = np.nonzero(grid)
        height = int(rows.max() - rows.min() + 1)
        width = int(cols.max() - cols.min() + 1)

        self.assertGreater(height, width)
        self.assertLessEqual(height, 20)
        self.assertEqual(height, 20)

    def test_conserva_la_proporcion_horizontal(self):
        image = _image_with_line(0, 255, [(60, 140), (220, 140)], width=16)

        grid = preprocess_canvas(image).reshape(28, 28)
        rows, cols = np.nonzero(grid)
        height = int(rows.max() - rows.min() + 1)
        width = int(cols.max() - cols.min() + 1)

        self.assertGreater(width, height)
        self.assertLessEqual(width, 20)
        self.assertEqual(width, 20)

    def test_trazo_grande_no_confunde_el_fondo_negro(self):
        # Un rectángulo blanco grande sobre fondo negro sigue siendo un trazo
        # claro: no debe invertirse el lienzo.
        image = Image.new("L", (280, 280), color=0)
        ImageDraw.Draw(image).rectangle((40, 40, 240, 240), fill=255)

        grid = preprocess_canvas(image).reshape(28, 28)

        self.assertGreater(float(grid[14, 14]), 0.0)
        self.assertEqual(float(grid[0, 0]), 0.0)
        self.assertEqual(float(grid[27, 27]), 0.0)

    def test_rechaza_entradas_que_no_son_pil(self):
        with self.assertRaises(TypeError):
            preprocess_canvas(np.zeros((28, 28)))

        with self.assertRaises(TypeError):
            preprocess_canvas("no es una imagen")


if __name__ == "__main__":
    unittest.main()

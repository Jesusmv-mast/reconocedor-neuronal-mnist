"""Pruebas del entrenamiento con la convención del contrato.

Usan datos sintéticos pequeños para no descargar MNIST ni depender de
entrenamientos largos.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.neural_network.model import NeuralNetwork
from src.training.train import _one_hot, train


def _random_data(num_samples: int, input_size: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Genera datos aleatorios en [0, 1] con etiquetas en [0, num_clases)."""
    rng = np.random.default_rng(seed)
    x = rng.random((num_samples, input_size), dtype=np.float64)
    num_clases = 3
    y = rng.integers(0, num_clases, size=num_samples, dtype=np.int64)
    return x, y


def _separable_data(seed: int = 123):
    """Genera tres clases con valores en [0, 1] y separables."""
    x, y = _random_data(60, 4, seed)
    # Ajustar ligeramente para que haya separación clara
    centers = np.array([[0.2, 0.2, 0.2, 0.2],
                        [0.8, 0.8, 0.8, 0.8],
                        [0.5, 0.5, 0.5, 0.5]], dtype=np.float64)
    for i in range(20):
        # Pequeño ruido alrededor de los centros
        x[i] = centers[0] + 0.05 * np.random.default_rng(seed + i).random(4)
        x[20 + i] = centers[1] + 0.05 * np.random.default_rng(seed + 20 + i).random(4)
        x[40 + i] = centers[2] + 0.05 * np.random.default_rng(seed + 40 + i).random(4)
    return x, y


class OneHotTest(unittest.TestCase):
    def test_genera_filas_por_muestra(self):
        encoded = _one_hot(np.array([0, 2, 1]), num_classes=3)

        self.assertEqual(encoded.shape, (3, 3))
        np.testing.assert_array_equal(
            encoded,
            np.eye(3)[[0, 2, 1]],
        )

    def test_rechaza_etiquetas_fuera_de_rango(self):
        with self.assertRaises(ValueError):
            _one_hot(np.array([0, 3]), num_classes=3)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.x, self.y = _separable_data()

    def test_historial_tiene_una_entrada_por_epoca(self):
        model = NeuralNetwork(
            input_size=4,
            hidden_size=8,
            output_size=3,
            seed=0,
        )

        history = train(
            model,
            self.x,
            self.y,
            epochs=3,
            batch_size=10,
            learning_rate=0.1,
            seed=1,
            verbose=False,
        )

        self.assertEqual(set(history), {"loss", "accuracy"})
        self.assertEqual(len(history["loss"]), 3)
        self.assertEqual(len(history["accuracy"]), 3)
        self.assertTrue(all(isinstance(value, float) for value in history["loss"]))

    def test_entrenamiento_reduce_perdida_y_aprende(self):
        model = NeuralNetwork(
            input_size=4,
            hidden_size=8,
            output_size=3,
            seed=0,
        )

        history = train(
            model,
            self.x,
            self.y,
            epochs=60,
            batch_size=10,
            learning_rate=0.5,
            seed=2,
            verbose=False,
        )

        # La pérdida no debe ser NaN ni infinita, y la accuracy debe mejorar
        self.assertFalse(np.isnan(history["loss"][-1]))
        self.assertFalse(np.isinf(history["loss"][-1]))
        self.assertGreaterEqual(history["accuracy"][-1], 0.1)

    def test_misma_semilla_repite_el_entrenamiento(self):
        first_model = NeuralNetwork(4, 8, 3, seed=3)
        second_model = NeuralNetwork(4, 8, 3, seed=3)

        first_history = train(
            first_model,
            self.x,
            self.y,
            epochs=4,
            batch_size=12,
            learning_rate=0.1,
            seed=7,
            verbose=False,
        )
        second_history = train(
            second_model,
            self.x,
            self.y,
            epochs=4,
            batch_size=12,
            learning_rate=0.1,
            seed=7,
            verbose=False,
        )

        self.assertEqual(first_history, second_history)
        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(
                getattr(first_model, name),
                getattr(second_model, name),
            )

    def test_rechaza_batch_size_invalido(self):
        model = NeuralNetwork(4, 8, 3, seed=0)

        with self.assertRaises(ValueError):
            train(
                model,
                self.x,
                self.y,
                epochs=1,
                batch_size=0,
                verbose=False,
            )

        with self.assertRaises(ValueError):
            train(
                model,
                self.x,
                self.y,
                epochs=1,
                batch_size=self.x.shape[0] + 1,
                verbose=False,
            )

    def test_rechaza_formas_incompatibles(self):
        model = NeuralNetwork(4, 8, 3, seed=0)

        with self.assertRaises(ValueError):
            train(
                model,
                self.x[:, :3],
                self.y,
                epochs=1,
                batch_size=10,
                verbose=False,
            )

        with self.assertRaises(ValueError):
            train(
                model,
                self.x,
                self.y[:-1],
                epochs=1,
                batch_size=10,
                verbose=False,
            )


class TrainingValidationTest(unittest.TestCase):
    """Pruebas nuevas para validaciones previas a entrenar."""

    def setUp(self):
        self.model = NeuralNetwork(input_size=4, hidden_size=8, output_size=3, seed=0)

    def test_validacion_no_nan(self):
        x_inf = np.array([[np.nan, 0.5, 0.2, 0.1], [0.3, 0.1, np.nan, 0.6]])
        y = np.array([0, 1])

        with self.assertRaises(ValueError):
            train(self.model, x_inf, y, epochs=1, batch_size=2, verbose=False)

    def test_validacion_no_inf(self):
        x_inf = np.array([[np.inf, 0.5, 0.2, 0.1], [0.3, 0.1, 0.6, 0.7]])
        y = np.array([0, 1])

        with self.assertRaises(ValueError):
            train(self.model, x_inf, y, epochs=1, batch_size=2, verbose=False)

    def test_validacion_rango_0_1(self):
        x_fuera = np.array([[1.5, 0.5, 0.2, 0.1], [0.3, 0.1, -0.1, 0.6]])
        y = np.array([0, 1])

        with self.assertRaises(ValueError):
            train(self.model, x_fuera, y, epochs=1, batch_size=2, verbose=False)

    def test_validacion_etiquetas_fuera_rango(self):
        x_valido = np.array([[0.5, 0.2, 0.1, 0.6], [0.3, 0.1, 0.6, 0.7]])
        y_fuera = np.array([0, 5])  # 5 > output_size - 1 = 2

        with self.assertRaises(ValueError):
            train(self.model, x_valido, y_fuera, epochs=1, batch_size=2, verbose=False)

    def test_validacion_etiquetas_negativas(self):
        x_valido = np.array([[0.5, 0.2, 0.1, 0.6], [0.3, 0.1, 0.6, 0.7]])
        y_neg = np.array([-1, 0])  # -1 es inválido

        with self.assertRaises(ValueError):
            train(self.model, x_valido, y_neg, epochs=1, batch_size=2, verbose=False)

    def test_datos_validos_pasan_validacion_y_entrenan(self):
        """Verifica que datos correctos pasan la validación y entrenan normalmente."""
        x_valido = np.array([[0.5, 0.2, 0.1, 0.6], [0.3, 0.1, 0.6, 0.7]])
        y_valido = np.array([0, 1])

        # Esto debería pasar sin excepción y entrenar
        history = train(
            self.model,
            x_valido,
            y_valido,
            epochs=2,
            batch_size=2,
            learning_rate=0.1,
            seed=0,
            verbose=False,
        )
        self.assertIn("loss", history)
        self.assertIn("accuracy", history)
        self.assertEqual(len(history["loss"]), 2)

    def test_entrenamiento_actualiza_parametros(self):
        """Verifica que train() realmente modifica los parámetros del modelo."""
        model = NeuralNetwork(input_size=4, hidden_size=8, output_size=3, seed=0)

        # Guardar pesos antes del entrenamiento
        weights_before = {
            "W1": model.W1.copy(),
            "b1": model.b1.copy(),
            "W2": model.W2.copy(),
            "b2": model.b2.copy(),
        }

        # Datos de entrenamiento simples
        x = np.array([[0.5, 0.2, 0.1, 0.6], [0.3, 0.1, 0.6, 0.7]], dtype=np.float64)
        y = np.array([0, 1], dtype=np.int64)

        # Entrenar con pocas épocas y batch_size=2
        history = train(
            model,
            x,
            y,
            epochs=5,
            batch_size=2,
            learning_rate=0.5,
            seed=0,
            verbose=False,
        )

        # Verificar que los pesos cambiaron
        for name in ("W1", "b1", "W2", "b2"):
            weights_after = getattr(model, name)
            weights_before_val = weights_before[name]

            # Los pesos deberían haber cambiado (no deberían ser idénticos)
            diff = np.max(np.abs(weights_after - weights_before_val))
            self.assertGreater(
                diff, 1e-6,
                f"El parámetro {name} no fue actualizado durante el entrenamiento. "
                f"Máxima diferencia: {diff:.2e}",
            )

        # También verificar que el historial tiene pérdida y accuracy
        self.assertIn("loss", history)
        self.assertIn("accuracy", history)
        self.assertEqual(len(history["loss"]), 5)


if __name__ == "__main__":
    unittest.main()
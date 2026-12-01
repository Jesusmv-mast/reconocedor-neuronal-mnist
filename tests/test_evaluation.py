"""Pruebas de ``src/evaluation/evaluate.py``.

Usan datos sintéticos y un modelo falso para no depender de MNIST ni de
entrenamientos largos. La integración con el modelo real se omite si el
archivo no está disponible.
"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import src.evaluation.evaluate as evaluate_module
from src.evaluation.evaluate import (
    confusion_matrix,
    evaluate,
    per_class_metrics,
)
from src.neural_network.model import NeuralNetwork

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL_PATH = PROJECT_ROOT / "models" / "modelo_entrenado_mnist.npz"
REAL_DATA_PATH = PROJECT_ROOT / "data"


class _FakeModel:
    """Modelo mínimo que devuelve predicciones prefijadas."""

    def __init__(self, predictions, input_size=2, output_size=3):
        self.predictions = np.asarray(predictions, dtype=np.int64)
        self.input_size = input_size
        self.output_size = output_size
        self.predict_calls = 0

    def predict(self, x):
        self.predict_calls += 1
        return self.predictions.copy()


class ConfusionMatrixTest(unittest.TestCase):
    def test_caso_conocido(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 0, 2])

        matrix = confusion_matrix(y_true, y_pred, num_classes=3)

        expected = np.array(
            [
                [1, 1, 0],
                [0, 2, 0],
                [1, 0, 1],
            ]
        )
        np.testing.assert_array_equal(matrix, expected)

    def test_forma_por_defecto_es_10x10(self):
        matrix = confusion_matrix(np.arange(10), np.arange(10))

        self.assertEqual(matrix.shape, (10, 10))
        self.assertTrue(np.issubdtype(matrix.dtype, np.integer))

    def test_filas_suman_el_total_real_de_cada_clase(self):
        y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
        y_pred = np.array([0, 1, 1, 0, 1, 2, 2, 0, 1])

        matrix = confusion_matrix(y_true, y_pred, num_classes=3)

        np.testing.assert_array_equal(
            matrix.sum(axis=1),
            np.bincount(y_true, minlength=3),
        )

    def test_rechaza_longitudes_distintas(self):
        with self.assertRaises(ValueError):
            confusion_matrix(np.array([0, 1]), np.array([0]))

    def test_rechaza_etiquetas_fuera_de_rango(self):
        with self.assertRaises(ValueError):
            confusion_matrix(np.array([0, 10]), np.array([0, 0]))

        with self.assertRaises(ValueError):
            confusion_matrix(np.array([0, 1]), np.array([0, -1]))

    def test_rechaza_arreglos_2d(self):
        with self.assertRaises(ValueError):
            confusion_matrix(np.zeros((2, 2)), np.zeros((2, 2)))

    def test_rechaza_etiquetas_no_enteras(self):
        with self.assertRaises(ValueError):
            confusion_matrix(
                np.array([0.0, 1.0]),
                np.array([0, 1]),
            )

    def test_rechaza_num_classes_invalido(self):
        with self.assertRaises(ValueError):
            confusion_matrix(np.array([0]), np.array([0]), num_classes=0)


class PerClassMetricsTest(unittest.TestCase):
    def test_metricas_calculables_a_mano(self):
        y_true = np.array([0, 0, 1, 1, 2])
        y_pred = np.array([0, 1, 1, 2, 2])

        metrics = per_class_metrics(y_true, y_pred, num_classes=3)

        np.testing.assert_allclose(
            metrics["precision"],
            np.array([1.0, 0.5, 0.5]),
        )
        np.testing.assert_allclose(
            metrics["recall"],
            np.array([0.5, 0.5, 1.0]),
        )
        np.testing.assert_allclose(
            metrics["f1"],
            np.array([2.0 / 3.0, 0.5, 2.0 / 3.0]),
        )
        np.testing.assert_array_equal(
            metrics["support"],
            np.array([2, 2, 1]),
        )

    def test_clase_ausente_no_produce_division_por_cero(self):
        metrics = per_class_metrics(
            np.array([0, 0]),
            np.array([0, 1]),
            num_classes=3,
        )

        self.assertTrue(np.all(np.isfinite(metrics["precision"])))
        self.assertTrue(np.all(np.isfinite(metrics["recall"])))
        self.assertTrue(np.all(np.isfinite(metrics["f1"])))
        np.testing.assert_array_equal(
            metrics["support"],
            np.array([2, 0, 0]),
        )


class EvaluateTest(unittest.TestCase):
    def test_devuelve_accuracy_matriz_y_predicciones(self):
        x_test = np.zeros((3, 2))
        y_test = np.array([0, 2, 2])
        model = _FakeModel([0, 1, 2])

        results = evaluate(model, x_test, y_test)

        self.assertAlmostEqual(results["accuracy"], 2.0 / 3.0)
        np.testing.assert_array_equal(results["y_pred"], np.array([0, 1, 2]))
        np.testing.assert_array_equal(
            results["confusion_matrix"],
            np.array(
                [
                    [1, 0, 0],
                    [0, 0, 0],
                    [0, 1, 1],
                ]
            ),
        )
        self.assertEqual(model.predict_calls, 1)

    def test_incluye_metricas_por_clase_y_promedios(self):
        results = evaluate(
            _FakeModel([0, 1, 2]),
            np.zeros((3, 2)),
            np.array([0, 2, 2]),
        )

        np.testing.assert_allclose(
            results["precision"],
            np.array([1.0, 0.0, 1.0]),
        )
        self.assertAlmostEqual(results["macro_precision"], 1.0)
        self.assertAlmostEqual(results["macro_recall"], 0.75)
        self.assertAlmostEqual(results["macro_f1"], 5.0 / 6.0)
        self.assertAlmostEqual(results["weighted_precision"], 1.0)
        np.testing.assert_array_equal(
            results["support"],
            np.array([1, 0, 2]),
        )

    def test_rechaza_x_test_con_dimensiones_incorrectas(self):
        with self.assertRaises(ValueError):
            evaluate(_FakeModel([0]), np.zeros(2), np.array([0]))

        with self.assertRaises(ValueError):
            evaluate(_FakeModel([0]), np.zeros((1, 3)), np.array([0]))

    def test_rechaza_cantidad_de_muestras_distinta(self):
        with self.assertRaises(ValueError):
            evaluate(_FakeModel([0]), np.zeros((2, 2)), np.array([0]))

    def test_rechaza_predicciones_con_forma_incorrecta(self):
        with self.assertRaises(ValueError):
            evaluate(_FakeModel([0, 1]), np.zeros((3, 2)), np.array([0, 1, 2]))


class MainTest(unittest.TestCase):
    def test_genera_reporte_matriz_y_ejemplos(self):
        # Split sintético: 12 imágenes de 784 valores con un único error.
        x_train = np.zeros((4, 784))
        y_train = np.zeros(4, dtype=np.int64)
        x_test = np.zeros((12, 784))
        y_test = np.tile(np.arange(3, dtype=np.int64), 4)
        predictions = y_test.copy()
        predictions[3] = 2  # La muestra real 0 se predice como 2.
        model = _FakeModel(predictions, input_size=784, output_size=3)

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp) / "results"
            with patch.object(
                evaluate_module,
                "load_mnist",
                return_value=(x_train, y_train, x_test, y_test),
            ), patch.object(
                evaluate_module.NeuralNetwork,
                "load",
                return_value=model,
            ) as load_mock:
                with redirect_stdout(io.StringIO()):
                    evaluate_module.main(
                        model_path="modelo-falso.npz",
                        data_dir=tmp,
                        results_dir=str(results_dir),
                    )

            load_mock.assert_called_once_with("modelo-falso.npz")

            report = (results_dir / "evaluation.txt").read_text(encoding="utf-8")
            self.assertIn("Exactitud: 0.9167", report)
            self.assertIn("Métricas por clase", report)
            self.assertIn("Matriz de confusión", report)

            for filename in (
                "evaluation.txt",
                "confusion_matrix.png",
                "correct_examples.png",
                "incorrect_examples.png",
            ):
                path = results_dir / filename
                self.assertTrue(path.is_file(), f"falta {filename}")
                self.assertGreater(path.stat().st_size, 0)


@unittest.skipUnless(
    REAL_MODEL_PATH.is_file(),
    "el modelo entrenado no está disponible",
)
class RealModelIntegrationTest(unittest.TestCase):
    def test_carga_el_modelo_real_y_predice(self):
        model = NeuralNetwork.load(str(REAL_MODEL_PATH))

        self.assertEqual(model.input_size, 784)
        self.assertEqual(model.hidden_size, 128)
        self.assertEqual(model.output_size, 10)

        probabilities = model.predict_proba(np.zeros((2, 784)))
        self.assertEqual(probabilities.shape, (2, 10))
        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(2),
            rtol=1e-10,
        )

    @unittest.skipUnless(
        (REAL_DATA_PATH / "mnist.npz").is_file(),
        "la caché de MNIST no está disponible",
    )
    def test_evaluacion_real_sobre_cien_muestras(self):
        model = NeuralNetwork.load(str(REAL_MODEL_PATH))
        _, _, x_test, y_test = evaluate_module.load_mnist(str(REAL_DATA_PATH))

        results = evaluate(model, x_test[:100], y_test[:100])

        self.assertEqual(results["y_pred"].shape, (100,))
        self.assertGreater(results["accuracy"], 0.80)


if __name__ == "__main__":
    unittest.main()

"""Pruebas del modelo, activaciones, pérdida, backpropagation y SGD.

No descargan MNIST ni entrenan sobre el dataset completo: usan datos
sintéticos pequeños y semillas fijas.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.neural_network.activations import (
    get_activation,
    relu_derivative,
    softmax,
)
from src.neural_network.backpropagation import backward
from src.neural_network.loss import cross_entropy, cross_entropy_gradient
from src.neural_network.model import FORMAT_VERSION, NeuralNetwork
from src.neural_network.optimizer import SGD


class ActivationTest(unittest.TestCase):
    def test_softmax_suma_uno_por_fila(self):
        z = np.array([[1000.0, 1001.0, 1002.0], [1.0, 2.0, 3.0]])

        probabilities = softmax(z)

        self.assertEqual(probabilities.shape, z.shape)
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(
            np.sum(probabilities, axis=1),
            np.ones(2),
        )

    def test_softmax_acepta_un_vector(self):
        probabilities = softmax(np.array([1.0, 2.0, 3.0]))

        self.assertEqual(probabilities.shape, (3,))
        self.assertAlmostEqual(float(np.sum(probabilities)), 1.0)

    def test_relu_derivada_en_cero_es_cero(self):
        values = relu_derivative(np.array([-1.0, 0.0, 2.0]))

        np.testing.assert_array_equal(values, np.array([0.0, 0.0, 1.0]))

    def test_get_activation_devuelve_par_y_rechaza_desconocidas(self):
        activation, derivative = get_activation("relu")

        self.assertTrue(callable(activation))
        self.assertTrue(callable(derivative))
        with self.assertRaises(ValueError):
            get_activation("tanh-inventada")


class LossTest(unittest.TestCase):
    def test_cross_entropy_calcula_la_media(self):
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_pred = np.array([[0.8, 0.2], [0.3, 0.7]])

        loss = cross_entropy(y_true, y_pred)

        expected = -np.mean(np.log([0.8, 0.7]))
        self.assertAlmostEqual(loss, float(expected), places=12)

    def test_cross_entropy_gradient_esta_promediado(self):
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_pred = np.array([[0.8, 0.2], [0.3, 0.7]])

        gradient = cross_entropy_gradient(y_true, y_pred)

        np.testing.assert_allclose(
            gradient,
            (y_pred - y_true) / 2.0,
        )

    def test_cross_entropy_rechaza_formas_distintas(self):
        with self.assertRaises(ValueError):
            cross_entropy(
                np.zeros((2, 3)),
                np.zeros((2, 2)),
            )


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.model = NeuralNetwork(
            input_size=4,
            hidden_size=5,
            output_size=3,
            hidden_activation="relu",
            seed=7,
        )
        self.rng = np.random.default_rng(123)
        self.x = self.rng.random((6, 4))

    def test_parametros_tienen_las_formas_del_contrato(self):
        self.assertEqual(self.model.W1.shape, (4, 5))
        self.assertEqual(self.model.b1.shape, (5,))
        self.assertEqual(self.model.W2.shape, (5, 3))
        self.assertEqual(self.model.b2.shape, (3,))

    def test_forward_devuelve_probabilidades_por_filas(self):
        probabilities = self.model.forward(self.x)

        self.assertEqual(probabilities.shape, (6, 3))
        np.testing.assert_allclose(
            np.sum(probabilities, axis=1),
            np.ones(6),
        )

    def test_forward_devuelve_cache_con_las_claves_del_contrato(self):
        probabilities, cache = self.model.forward(
            self.x,
            return_cache=True,
        )

        self.assertEqual(probabilities.shape, (6, 3))
        self.assertEqual(
            set(cache),
            {"a0", "z1", "a1", "z2", "a2"},
        )
        self.assertEqual(cache["a0"].shape, (6, 4))
        self.assertEqual(cache["z1"].shape, (6, 5))
        self.assertEqual(cache["a1"].shape, (6, 5))
        self.assertEqual(cache["z2"].shape, (6, 3))
        self.assertEqual(cache["a2"].shape, (6, 3))

    def test_predict_devuelve_etiquetas_para_lote_y_muestra(self):
        labels = self.model.predict(self.x)
        single_label = self.model.predict(self.x[0])

        self.assertEqual(labels.shape, (6,))
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))
        self.assertTrue(np.all((labels >= 0) & (labels < 3)))
        self.assertIsInstance(single_label, int)
        self.assertIn(single_label, (0, 1, 2))

    def test_predict_proba_acepta_lote_y_muestra(self):
        batch = self.model.predict_proba(self.x)
        single = self.model.predict_proba(self.x[0])

        self.assertEqual(batch.shape, (6, 3))
        self.assertEqual(single.shape, (3,))
        self.assertAlmostEqual(float(np.sum(single)), 1.0)

    def test_forward_rechaza_dimensiones_incorrectas(self):
        with self.assertRaises(ValueError):
            self.model.forward(self.rng.random((6, 5)))

        with self.assertRaises(ValueError):
            self.model.forward(self.x[0])

    def test_misma_semilla_produce_los_mismos_pesos(self):
        first = NeuralNetwork(4, 5, 3, seed=11)
        second = NeuralNetwork(4, 5, 3, seed=11)

        np.testing.assert_array_equal(first.W1, second.W1)
        np.testing.assert_array_equal(first.b1, second.b1)
        np.testing.assert_array_equal(first.W2, second.W2)
        np.testing.assert_array_equal(first.b2, second.b2)

    def test_save_y_load_reconstruyen_el_modelo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "model.npz"

            self.model.save(str(path))

            self.assertTrue(path.is_file())

            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(int(data["input_size"]), 4)
                self.assertEqual(int(data["hidden_size"]), 5)
                self.assertEqual(int(data["output_size"]), 3)
                self.assertEqual(
                    int(data["format_version"]),
                    FORMAT_VERSION,
                )
                self.assertEqual(
                    str(data["hidden_activation"].item()),
                    "relu",
                )

            loaded = NeuralNetwork.load(str(path))

            for name in ("W1", "b1", "W2", "b2"):
                np.testing.assert_array_equal(
                    getattr(self.model, name),
                    getattr(loaded, name),
                )

            np.testing.assert_allclose(
                self.model.predict_proba(self.x),
                loaded.predict_proba(self.x),
            )

    def test_load_falla_si_el_archivo_no_existe(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                NeuralNetwork.load(str(Path(tmp) / "no-existe.npz"))

    def test_load_falla_si_faltan_claves(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "incompleto.npz"
            np.savez(
                path,
                W1=self.model.W1,
                b1=self.model.b1,
                W2=self.model.W2,
                b2=self.model.b2,
            )

            with self.assertRaises(ValueError):
                NeuralNetwork.load(str(path))

    def test_load_falla_si_las_formas_no_coinciden(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forma-incorrecta.npz"
            np.savez(
                path,
                W1=np.zeros((5, 4)),
                b1=np.zeros(5),
                W2=np.zeros((5, 3)),
                b2=np.zeros(3),
                input_size=4,
                hidden_size=5,
                output_size=3,
                hidden_activation="relu",
                format_version=FORMAT_VERSION,
            )

            with self.assertRaises(ValueError):
                NeuralNetwork.load(str(path))


class BackpropagationTest(unittest.TestCase):
    def test_gradientes_tienen_las_formas_del_contrato(self):
        model = NeuralNetwork(3, 4, 2, seed=5)
        rng = np.random.default_rng(9)
        x = rng.random((5, 3))
        y_true = np.eye(2)[np.array([0, 1, 1, 0, 1])]

        gradients = backward(model, x, y_true)

        self.assertEqual(gradients["W1"].shape, (3, 4))
        self.assertEqual(gradients["b1"].shape, (4,))
        self.assertEqual(gradients["W2"].shape, (4, 2))
        self.assertEqual(gradients["b2"].shape, (2,))

    def test_gradiente_de_w1_coincide_con_diferencias_finitas(self):
        model = NeuralNetwork(3, 4, 2, seed=11)
        rng = np.random.default_rng(5)
        x = rng.random((5, 3))
        y_true = np.eye(2)[np.array([0, 1, 1, 0, 1])]

        gradients = backward(model, x, y_true)

        original = model.W1[0, 1]
        epsilon = 1e-6

        def loss_at(value):
            model.W1[0, 1] = value
            return cross_entropy(y_true, model.forward(x))

        loss_plus = loss_at(original + epsilon)
        loss_minus = loss_at(original - epsilon)
        model.W1[0, 1] = original

        numeric = (loss_plus - loss_minus) / (2.0 * epsilon)
        self.assertAlmostEqual(
            float(gradients["W1"][0, 1]),
            float(numeric),
            places=5,
        )


class SGDTest(unittest.TestCase):
    def test_step_actualiza_todos_los_parametros(self):
        model = NeuralNetwork(3, 4, 2, seed=1)
        gradients = {
            name: np.ones_like(getattr(model, name))
            for name in ("W1", "b1", "W2", "b2")
        }
        before = {
            name: getattr(model, name).copy()
            for name in ("W1", "b1", "W2", "b2")
        }

        SGD(learning_rate=0.5).step(model, gradients)

        for name in ("W1", "b1", "W2", "b2"):
            np.testing.assert_allclose(
                getattr(model, name),
                before[name] - 0.5,
            )

    def test_step_valida_las_claves(self):
        model = NeuralNetwork(3, 4, 2, seed=1)

        with self.assertRaises(KeyError):
            SGD().step(model, {"W1": np.zeros((3, 4))})

    def test_step_valida_las_formas(self):
        model = NeuralNetwork(3, 4, 2, seed=1)
        gradients = {
            "W1": np.zeros((1, 1)),
            "b1": np.zeros(4),
            "W2": np.zeros((4, 2)),
            "b2": np.zeros(2),
        }

        with self.assertRaises(ValueError):
            SGD().step(model, gradients)


if __name__ == "__main__":
    unittest.main()

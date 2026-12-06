"""Cálculo manual de gradientes mediante retropropagación.

Contrato: ``docs/CONTRATO_INTEGRACION.md``, sección 6.6.
Responsable: Integrante 2.

Convención del contrato:
``X: (N, 784)``, ``W1: (784, H)``, ``b1: (H,)``,
``W2: (H, 10)``, ``b2: (10,)`` y ``A2: (N, 10)``.
"""
 
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.neural_network.activations import get_activation
from src.neural_network.loss import cross_entropy_gradient

if TYPE_CHECKING:
    from src.neural_network.model import NeuralNetwork


def backward(
    model: "NeuralNetwork",
    x: np.ndarray,
    y_true: np.ndarray,
    cache: dict | None = None,
) -> dict[str, np.ndarray]:
    """Calcula los gradientes de ``W1``, ``b1``, ``W2`` y ``b2``.

    Parameters
    ----------
    model:
        Instancia de ``NeuralNetwork`` con los pesos actuales.
    x:
        Lote de entrada con forma ``(N, input_size)``.
    y_true:
        Etiquetas one-hot con forma ``(N, output_size)``.
    cache:
        Cache opcional de un forward previo. Si es ``None``, se ejecuta el
        forward internamente.

    Returns
    -------
    dict[str, np.ndarray]
        Diccionario con las claves ``"W1"``, ``"b1"``, ``"W2"`` y ``"b2"``,
        con las mismas formas que los parámetros del modelo. Los gradientes
        ya están promediados por el tamaño del lote.
    """
    x = np.asarray(x, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if cache is None:
        _, cache = model.forward(x, return_cache=True)

    try:
        a0 = np.asarray(cache["a0"], dtype=np.float64)
        z1 = np.asarray(cache["z1"], dtype=np.float64)
        a1 = np.asarray(cache["a1"], dtype=np.float64)
        a2 = np.asarray(cache["a2"], dtype=np.float64)
    except KeyError as exc:
        raise ValueError(
            "El cache debe contener las claves 'a0', 'z1', 'a1' y 'a2'."
        ) from exc

    if a0.shape != x.shape:
        raise ValueError(
            "El cache no corresponde a la entrada recibida: "
            f"{a0.shape} frente a {x.shape}."
        )
    if y_true.shape != a2.shape:
        raise ValueError(
            "y_true y la salida del modelo deben tener la misma forma; "
            f"se recibieron {y_true.shape} y {a2.shape}."
        )
    if a0.shape[0] == 0:
        raise ValueError("El lote no puede estar vacío.")

    _, activation_derivative = get_activation(model.hidden_activation)

    # Softmax + Cross-Entropy ya entrega dZ2 promediado por el lote.
    dz2 = cross_entropy_gradient(y_true, a2) # error de salida

    dw2 = a1.T @ dz2    # cuanto contribuyo cada neurona oculta al error de salida
    db2 = np.sum(dz2, axis=0)   # suma los errores del lote para el sesgo de salida

    da1 = dz2 @ model.W2.T      # propaga el error desde la salida hacia la capa oculta.
    dz1 = da1 * activation_derivative(z1)   # filtra ese error mediante la derivada de ReLU: donde ReLU había dado cero, el gradiente no pasa
    dw1 = a0.T @ dz1    # dW1 y db1 son los gradientes de la primera capa
    db1 = np.sum(dz1, axis=0)

    return {
        "W1": dw1,
        "b1": db1,
        "W2": dw2,
        "b2": db2,
    }

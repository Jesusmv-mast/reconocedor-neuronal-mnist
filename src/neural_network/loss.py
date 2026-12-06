"""Función de pérdida Cross-Entropy multiclase y su gradiente.

Contrato: ``docs/CONTRATO_INTEGRACION.md``, sección 6.4.
Responsable: Integrante 2.

Convención: ``y_true`` y ``y_pred`` tienen forma ``(N, 10)``, con las
muestras en las filas.
"""

from __future__ import annotations

import numpy as np
 

def _validate_shapes(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Valida que las etiquetas y las predicciones tengan la misma forma."""
    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true y y_pred deben tener la misma forma; "
            f"se recibieron {y_true.shape} y {y_pred.shape}."
        )
    if y_true.ndim != 2:
        raise ValueError(
            "y_true y y_pred deben ser arreglos 2D con forma (N, clases); "
            f"se recibió un arreglo con {y_true.ndim} dimensiones."
        )
    if y_true.shape[0] == 0:
        raise ValueError("El lote no puede estar vacío.")


def cross_entropy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-12,
) -> float:
    """Calcula la Cross-Entropy media de un lote.

    Parameters
    ----------
    y_true:
        Etiquetas one-hot con forma ``(N, 10)``.
    y_pred:
        Probabilidades Softmax con forma ``(N, 10)``.
    epsilon:
        Valor mínimo aplicado a ``y_pred`` para evitar ``log(0)``.

    Returns
    -------
    float
        Pérdida media del lote.
    """
    if epsilon <= 0.0:
        raise ValueError("epsilon debe ser positivo.")

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    _validate_shapes(y_true, y_pred)

    y_pred = np.clip(y_pred, epsilon, 1.0)
    losses = -np.sum(y_true * np.log(y_pred), axis=1)

    return float(np.mean(losses))


def cross_entropy_gradient(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Calcula el gradiente de Softmax + Cross-Entropy respecto a los logits.

    Parameters
    ----------
    y_true:
        Etiquetas one-hot con forma ``(N, 10)``.
    y_pred:
        Probabilidades Softmax con forma ``(N, 10)``.

    Returns
    -------
    np.ndarray
        Gradiente con forma ``(N, 10)``, ya promediado entre el tamaño del
        lote: ``(y_pred - y_true) / N``. Backpropagation no debe volver a
        dividir entre ``N``.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    _validate_shapes(y_true, y_pred)

    return (y_pred - y_true) / y_true.shape[0]

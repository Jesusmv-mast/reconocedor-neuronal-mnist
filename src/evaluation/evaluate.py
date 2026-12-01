"""Evaluación del modelo entrenado y generación de métricas.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.9.
Responsable: Integrante 3.

Este módulo no entrena ni modifica la red: solo carga el modelo guardado,
predice sobre el conjunto de prueba y genera reportes en ``results/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Backend sin ventana: permite guardar PNG en cualquier entorno.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import load_mnist
from src.neural_network.model import NeuralNetwork
from src.utils.visualization import plot_digit

# El artefacto real del Integrante 2 (el contrato antiguo decía model.npz).
DEFAULT_MODEL_PATH = "models/modelo_entrenado_mnist.npz"
DEFAULT_DATA_DIR = "data"
DEFAULT_RESULTS_DIR = "results"

_METRIC_NAMES = ("precision", "recall", "f1")


def _validate_labels(
    name: str,
    values: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Valida etiquetas 1D enteras dentro de ``[0, num_classes - 1]``."""
    labels = np.asarray(values)

    if labels.ndim != 1:
        raise ValueError(
            f"{name} debe ser un arreglo 1D; se recibió uno de {labels.ndim}D."
        )
    if labels.size == 0:
        raise ValueError(f"{name} no puede estar vacío.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} debe contener etiquetas enteras.")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError(
            f"{name} contiene valores fuera del rango "
            f"[0, {num_classes - 1}]."
        )

    return labels.astype(np.int64, copy=False)


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray:
    """Construye la matriz de confusión.

    Convención del contrato: filas = clase real, columnas = clase predicha.
    ``matriz[i, j]`` cuenta las muestras reales ``i`` predichas como ``j``.

    Parameters
    ----------
    y_true:
        Etiquetas reales con forma ``(N,)``.
    y_pred:
        Etiquetas predichas con forma ``(N,)``.
    num_classes:
        Número de clases. Por defecto 10.

    Returns
    -------
    np.ndarray
        Matriz ``(num_classes, num_classes)`` de enteros.
    """
    if not isinstance(num_classes, (int, np.integer)) or num_classes <= 0:
        raise ValueError("num_classes debe ser un entero positivo.")

    true_labels = _validate_labels("y_true", y_true, num_classes)
    pred_labels = _validate_labels("y_pred", y_pred, num_classes)

    if true_labels.size != pred_labels.size:
        raise ValueError(
            "y_true y y_pred deben tener la misma cantidad de muestras; "
            f"se recibieron {true_labels.size} y {pred_labels.size}."
        )

    # Un solo bincount sobre pares (real, predicho) evita bucles en Python.
    flat = true_labels * num_classes + pred_labels
    counts = np.bincount(flat, minlength=num_classes**2)
    return counts.reshape(num_classes, num_classes).astype(np.int64)


def _metrics_from_confusion(
    matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calcula precisión, recall, F1 y soporte a partir de la matriz."""
    true_positives = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.int64)  # Muestras reales por clase.
    predicted = matrix.sum(axis=0).astype(np.float64)  # Predicciones por clase.

    # División segura: una clase sin predicciones o sin muestras vale 0.
    precision = np.divide(
        true_positives,
        predicted,
        out=np.zeros_like(true_positives),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positives,
        support.astype(np.float64),
        out=np.zeros_like(true_positives),
        where=support > 0,
    )
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(true_positives),
        where=denominator > 0,
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }


def per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> dict[str, np.ndarray]:
    """Devuelve las métricas por clase.

    Returns
    -------
    dict[str, np.ndarray]
        Arreglos de forma ``(num_classes,)`` para ``"precision"``,
        ``"recall"``, ``"f1"`` y ``"support"``.
    """
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    return _metrics_from_confusion(matrix)


def _averages(
    metrics: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, float]]:
    """Calcula promedios macro (clases presentes) y ponderado por soporte."""
    support = metrics["support"].astype(np.float64)
    present = support > 0
    total = float(support.sum())

    if np.any(present):
        macro = {
            name: float(np.mean(metrics[name][present]))
            for name in _METRIC_NAMES
        }
    else:
        macro = {name: 0.0 for name in _METRIC_NAMES}

    if total > 0:
        weighted = {
            name: float(np.sum(metrics[name] * support) / total)
            for name in _METRIC_NAMES
        }
    else:
        weighted = {name: 0.0 for name in _METRIC_NAMES}

    return macro, weighted


def evaluate(
    model: NeuralNetwork,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, object]:
    """Evalúa el modelo sobre el conjunto de prueba.

    No reentrena ni modifica los pesos: solo llama a ``model.predict()``.

    Parameters
    ----------
    model:
        Modelo entrenado.
    x_test:
        Imágenes de prueba con forma ``(N, 784)``.
    y_test:
        Etiquetas reales con forma ``(N,)``.

    Returns
    -------
    dict[str, object]
        Claves del contrato (``accuracy``, ``confusion_matrix``, ``y_pred``)
        más métricas por clase y promedios macro/ponderado.
    """
    x = np.asarray(x_test)
    y = np.asarray(y_test)

    if x.ndim != 2:
        raise ValueError(
            "x_test debe ser un arreglo 2D con forma (N, 784); "
            f"se recibió uno de {x.ndim}D."
        )
    if x.shape[0] == 0:
        raise ValueError("x_test no puede estar vacío.")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "x_test y y_test deben tener la misma cantidad de muestras; "
            f"se recibieron {x.shape[0]} y {y.shape[0]}."
        )

    input_size = int(getattr(model, "input_size", x.shape[1]))
    if x.shape[1] != input_size:
        raise ValueError(
            "x_test tiene una dimensión de características incorrecta: "
            f"{x.shape[1]}; se esperaba {input_size}."
        )

    y_pred = np.asarray(model.predict(x))
    if y_pred.ndim != 1 or y_pred.size != y.shape[0]:
        raise ValueError(
            "model.predict() debe devolver un arreglo 1D con una "
            f"predicción por muestra; se recibió {y_pred.shape}."
        )

    num_classes = int(getattr(model, "output_size", 10))
    matrix = confusion_matrix(y, y_pred, num_classes)
    metrics = _metrics_from_confusion(matrix)
    macro, weighted = _averages(metrics)

    return {
        "accuracy": float(np.mean(y_pred == y)),
        "confusion_matrix": matrix,
        "y_pred": y_pred,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "support": metrics["support"],
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "macro_f1": macro["f1"],
        "weighted_precision": weighted["precision"],
        "weighted_recall": weighted["recall"],
        "weighted_f1": weighted["f1"],
    }


def _format_report(
    results: dict[str, object],
    model_path: str,
    num_samples: int,
) -> str:
    """Construye el reporte de texto con resumen, métricas y matriz."""
    accuracy = float(results["accuracy"])
    matrix = np.asarray(results["confusion_matrix"])
    support = np.asarray(results["support"])
    num_classes = matrix.shape[0]

    lines = [
        "Evaluación del modelo",
        "=" * 62,
        f"Modelo: {model_path}",
        f"Muestras de prueba: {num_samples}",
        f"Exactitud: {accuracy:.4f} ({accuracy * 100.0:.2f} %)",
        "",
        "Métricas por clase",
        "-" * 62,
        f"{'Clase':>7} {'Precisión':>11} {'Recall':>9} {'F1':>9} {'Soporte':>9}",
    ]

    for digit in range(num_classes):
        lines.append(
            f"{digit:>7d} "
            f"{float(results['precision'][digit]):>11.4f} "
            f"{float(results['recall'][digit]):>9.4f} "
            f"{float(results['f1'][digit]):>9.4f} "
            f"{int(support[digit]):>9d}"
        )

    lines += [
        "",
        "Promedios",
        "-" * 62,
        f"{'Macro':<12} "
        f"{float(results['macro_precision']):>11.4f} "
        f"{float(results['macro_recall']):>9.4f} "
        f"{float(results['macro_f1']):>9.4f}",
        f"{'Ponderado':<12} "
        f"{float(results['weighted_precision']):>11.4f} "
        f"{float(results['weighted_recall']):>9.4f} "
        f"{float(results['weighted_f1']):>9.4f}",
        "",
        "Matriz de confusión (filas = real, columnas = predicho)",
        "-" * 62,
        "      " + "".join(f"{digit:>7d}" for digit in range(num_classes)),
    ]

    for digit in range(num_classes):
        values = "".join(f"{int(value):>7d}" for value in matrix[digit])
        lines.append(f"{digit:>5d} {values}")

    return "\n".join(lines)


def _save_confusion_matrix_plot(
    matrix: np.ndarray,
    path: Path,
) -> None:
    """Guarda la matriz de confusión como mapa de calor."""
    num_classes = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title("Matriz de confusión")

    # Escribir el conteo dentro de cada celda, con contraste legible.
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(num_classes):
        for col in range(num_classes):
            value = int(matrix[row, col])
            color = "white" if value > threshold else "black"
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_example_grid(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    indices: np.ndarray,
    path: Path,
    title: str,
    max_items: int = 8,
) -> bool:
    """Guarda una cuadrícula con ejemplos; devuelve False si no hay ejemplos."""
    if indices.size == 0:
        return False

    # Tomar ejemplos repartidos por todo el conjunto, no solo los primeros.
    count = min(max_items, indices.size)
    positions = np.linspace(0, indices.size - 1, count, dtype=int)
    selected = indices[positions]

    n_cols = 4
    n_rows = int(np.ceil(count / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 2.3, n_rows * 2.9),
        squeeze=False,
    )
    for ax in axes.ravel():
        ax.axis("off")

    for ax, index in zip(axes.ravel(), selected):
        plot_digit(x_test[index], ax=ax)
        ax.set_title(
            f"real {int(y_test[index])} / pred {int(y_pred[index])}",
            fontsize=9,
        )

    fig.suptitle(title)
    # h_pad separa los títulos de la fila inferior de las imágenes superiores.
    fig.tight_layout(h_pad=1.6, rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def _save_prediction_examples(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    results_dir: Path,
) -> list[Path]:
    """Guarda las cuadrículas de aciertos y errores; devuelve las rutas."""
    correct = np.flatnonzero(y_test == y_pred)
    incorrect = np.flatnonzero(y_test != y_pred)
    saved: list[Path] = []

    correct_path = results_dir / "correct_examples.png"
    if _save_example_grid(
        x_test,
        y_test,
        y_pred,
        correct,
        correct_path,
        "Predicciones correctas",
    ):
        saved.append(correct_path)

    incorrect_path = results_dir / "incorrect_examples.png"
    if _save_example_grid(
        x_test,
        y_test,
        y_pred,
        incorrect,
        incorrect_path,
        "Predicciones incorrectas",
    ):
        saved.append(incorrect_path)

    return saved


def main(
    model_path: str = DEFAULT_MODEL_PATH,
    data_dir: str = DEFAULT_DATA_DIR,
    results_dir: str = DEFAULT_RESULTS_DIR,
) -> None:
    """Carga el modelo, evalúa el conjunto de prueba y guarda los resultados."""
    model = NeuralNetwork.load(model_path)

    # Solo se usan las 10 000 imágenes de prueba; el entrenamiento se ignora.
    _, _, x_test, y_test = load_mnist(data_dir)

    results = evaluate(model, x_test, y_test)
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = _format_report(results, model_path, int(y_test.size))
    print(report)

    report_path = output_dir / "evaluation.txt"
    report_path.write_text(report + "\n", encoding="utf-8")

    matrix_path = output_dir / "confusion_matrix.png"
    _save_confusion_matrix_plot(
        np.asarray(results["confusion_matrix"]),
        matrix_path,
    )

    example_paths = _save_prediction_examples(
        x_test,
        y_test,
        np.asarray(results["y_pred"]),
        output_dir,
    )

    print(f"\nResultados guardados en: {output_dir.resolve()}")
    print(f"  Reporte: {report_path.name}")
    print(f"  Matriz:  {matrix_path.name}")
    for path in example_paths:
        print(f"  Ejemplos: {path.name}")


if __name__ == "__main__":
    main()

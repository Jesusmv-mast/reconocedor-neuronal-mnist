"""Exporta los pesos del modelo a un archivo JS para el demo web.

Uso:
    python tools/export_web_weights.py

Genera ``docs/model_weights.js`` con W1, b1, W2 y b2 codificados en base64
como float32 little-endian. El demo del navegador los decodifica y ejecuta
el forward pass en JavaScript.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "modelo_entrenado_mnist.npz"
OUTPUT_PATH = ROOT / "docs" / "model_weights.js"
KEYS = ("W1", "b1", "W2", "b2")


def main() -> None:
    if not MODEL_PATH.is_file():
        raise SystemExit(f"No se encontró el modelo: {MODEL_PATH}")

    with np.load(MODEL_PATH, allow_pickle=False) as data:
        payload: dict[str, str] = {}
        shapes: dict[str, tuple[int, ...]] = {}
        for key in KEYS:
            array = np.asarray(data[key], dtype="<f4")
            payload[key] = base64.b64encode(array.tobytes()).decode("ascii")
            shapes[key] = tuple(array.shape)

    OUTPUT_PATH.write_text(
        "window.MNIST_MODEL=" + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    size_kb = OUTPUT_PATH.stat().st_size / 1024
    print(f"Escrito: {OUTPUT_PATH} ({size_kb:.0f} KB)")
    for key in KEYS:
        print(f"  {key}: {shapes[key]}")


if __name__ == "__main__":
    main()

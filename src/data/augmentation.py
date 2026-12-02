"""Data augmentation y normalización geométrica para MNIST.

Objetivo: reducir el *domain shift* entre las imágenes de MNIST (ya
centradas por centro de masa) y los dibujos hechos en la interfaz, que
pasan por ``preprocess_canvas()`` (recorte por bounding box, escalado a
una caja de 20x20 y centrado en un lienzo de 28x28).

Todo el procesamiento de imagen usa únicamente NumPy y Pillow (PIL), que
forman parte del stack permitido por el contrato. No se depende de scipy
ni de ninguna librería de deep learning.

Dos utilidades principales:

* ``normalize_geometry``: replica el pipeline geométrico de
  ``preprocess_canvas()`` sobre imágenes de MNIST, para que el modelo
  entrene viendo la misma geometría que verá en inferencia.
* ``augment_batch``: aplica de forma aleatoria rotación leve,
  desplazamiento, zoom y variación de grosor a un lote de imágenes.

Todas las imágenes se manejan como vectores ``(N, 784)`` con valores en
``[0, 1]`` (trazo claro sobre fondo oscuro).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

MNIST_SIZE = 28
DIGIT_BOX = 20

# Probabilidades de cada transformación en una copia aumentada.
_P_ROTATE = 0.70
_P_SHIFT = 0.70
_P_ZOOM = 0.60
_P_THICKNESS = 0.45

_MAX_ANGLE = 15.0
_MAX_SHIFT = 3
_ZOOM_RANGE = (0.85, 1.15)


def _as_image_vector(vector: np.ndarray) -> np.ndarray:
    """Convierte un vector (784,) en una matriz (28, 28) float32 en [0, 1]."""
    image = np.asarray(vector, dtype=np.float32).reshape(MNIST_SIZE, MNIST_SIZE)
    return np.clip(image, 0.0, 1.0)


def _to_pil(image: np.ndarray) -> Image.Image:
    """Convierte una matriz float en [0, 1] a una imagen PIL en escala de grises."""
    pixels = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def _from_pil(image: Image.Image) -> np.ndarray:
    """Convierte una imagen PIL en escala de grises a matriz float en [0, 1]."""
    return np.asarray(image, dtype=np.float32) / 255.0


def normalize_geometry(images: np.ndarray) -> np.ndarray:
    """Replica el pipeline geométrico de ``preprocess_canvas()``.

    Para cada imagen: recorta por ``getbbox()``, escala el lado más largo a
    20 px conservando la proporción (LANCZOS) y la pega centrada en un
    lienzo negro de 28x28. Devuelve ``(N, 784)`` en ``[0, 1]``.

    Parameters
    ----------
    images:
        Arreglo ``(N, 784)`` con valores en ``[0, 1]``.

    Returns
    -------
    np.ndarray
        Arreglo ``(N, 784)`` de ``float32`` con la geometría normalizada.
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 2 or images.shape[1] != MNIST_SIZE * MNIST_SIZE:
        raise ValueError(
            "normalize_geometry espera un arreglo (N, 784); "
            f"se recibió {images.shape}."
        )

    normalized = np.zeros_like(images, dtype=np.float32)

    for index, vector in enumerate(images):
        image = _to_pil(_as_image_vector(vector))
        bounding_box = image.getbbox()
        if bounding_box is None:
            continue

        digit = image.crop(bounding_box)
        width, height = digit.size
        scale = DIGIT_BOX / float(max(width, height))
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        digit = digit.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

        canvas = Image.new("L", (MNIST_SIZE, MNIST_SIZE), color=0)
        canvas.paste(
            digit,
            ((MNIST_SIZE - new_width) // 2, (MNIST_SIZE - new_height) // 2),
        )

        normalized[index] = _from_pil(canvas).reshape(-1)

    return normalized


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rota la imagen un ángulo leve sin cambiar su tamaño (Pillow)."""
    rotated = _to_pil(image).rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=0,
    )
    return _from_pil(rotated)


def _shift(image: np.ndarray, shift_y: int, shift_x: int) -> np.ndarray:
    """Desplaza la imagen en x/y rellenando con fondo negro."""
    shifted = np.zeros_like(image)
    height, width = image.shape

    dst_y0 = max(0, shift_y)
    dst_y1 = min(height, height + shift_y)
    dst_x0 = max(0, shift_x)
    dst_x1 = min(width, width + shift_x)

    src_y0 = max(0, -shift_y)
    src_y1 = src_y0 + (dst_y1 - dst_y0)
    src_x0 = max(0, -shift_x)
    src_x1 = src_x0 + (dst_x1 - dst_x0)

    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]

    return shifted


def _zoom(image: np.ndarray, factor: float) -> np.ndarray:
    """Aplica zoom con Pillow y vuelve a centrar la imagen en 28x28."""
    size = max(1, int(round(MNIST_SIZE * factor)))
    zoomed = _from_pil(
        _to_pil(image).resize(
            (size, size),
            Image.Resampling.BILINEAR,
        )
    )

    out = np.zeros((MNIST_SIZE, MNIST_SIZE), dtype=np.float32)

    # Recortar si el zoom agrandó la imagen.
    if size >= MNIST_SIZE:
        top = (size - MNIST_SIZE) // 2
        left = (size - MNIST_SIZE) // 2
        out[:] = zoomed[top:top + MNIST_SIZE, left:left + MNIST_SIZE]
        return out

    # Centrar si el zoom achicó la imagen.
    top = (MNIST_SIZE - size) // 2
    left = (MNIST_SIZE - size) // 2
    out[top:top + size, left:left + size] = zoomed
    return out


def _thickness(image: np.ndarray, mode: str) -> np.ndarray:
    """Engrosa (``max``) o adelgaza (``min``) el trazo con filtros 3x3."""
    pil_image = _to_pil(image)
    if mode == "max":
        pil_image = pil_image.filter(ImageFilter.MaxFilter(size=3))
    elif mode == "min":
        pil_image = pil_image.filter(ImageFilter.MinFilter(size=3))
    else:
        raise ValueError("mode debe ser 'max' o 'min'.")
    return _from_pil(pil_image)


def augment_batch(
    images: np.ndarray,
    labels: np.ndarray,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera una copia aumentada de un lote de imágenes.

    Cada imagen recibe, de forma independiente y con cierta probabilidad,
    una rotación leve (-15°..15°), un desplazamiento de ±3 px, un zoom de
    0.85x..1.15x y/o una variación de grosor (MaxFilter o MinFilter 3x3).

    Parameters
    ----------
    images:
        Arreglo ``(N, 784)`` con valores en ``[0, 1]``.
    labels:
        Etiquetas ``(N,)`` que se mantienen sin cambios.
    seed:
        Semilla opcional para reproducibilidad.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(imagenes_aumentadas, etiquetas)`` con las mismas formas de
        entrada; imágenes en ``[0, 1]`` y aplanadas a 784.
    """
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels)

    if images.ndim != 2 or images.shape[1] != MNIST_SIZE * MNIST_SIZE:
        raise ValueError(
            "augment_batch espera imágenes (N, 784); "
            f"se recibió {images.shape}."
        )
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError(
            "labels debe tener forma (N,) y coincidir con images; "
            f"se recibieron {labels.shape} y {images.shape}."
        )

    rng = np.random.default_rng(seed)
    augmented = np.empty_like(images, dtype=np.float32)

    for index in range(images.shape[0]):
        image = _as_image_vector(images[index])

        if rng.random() < _P_ROTATE:
            angle = float(rng.uniform(-_MAX_ANGLE, _MAX_ANGLE))
            image = _rotate(image, angle)

        if rng.random() < _P_SHIFT:
            shift_y = int(rng.integers(-_MAX_SHIFT, _MAX_SHIFT + 1))
            shift_x = int(rng.integers(-_MAX_SHIFT, _MAX_SHIFT + 1))
            image = _shift(image, shift_y, shift_x)

        if rng.random() < _P_ZOOM:
            factor = float(rng.uniform(*_ZOOM_RANGE))
            image = _zoom(image, factor)

        if rng.random() < _P_THICKNESS:
            mode = "max" if rng.random() < 0.5 else "min"
            image = _thickness(image, mode)

        augmented[index] = np.clip(image, 0.0, 1.0).reshape(-1)

    return augmented, labels.copy()


def build_augmented_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    copies: int = 1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye un dataset aumentado: originales + ``copies`` versiones.

    Parameters
    ----------
    images:
        Arreglo ``(N, 784)`` ya normalizado geométricamente.
    labels:
        Etiquetas ``(N,)``.
    copies:
        Número de versiones aumentadas por imagen original (1 o 2).
    seed:
        Semilla base; cada copia usa una semilla derivada.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(X, y)`` con ``(copies + 1) * N`` muestras.
    """
    if copies < 0:
        raise ValueError("copies no puede ser negativo.")

    image_parts = [np.asarray(images, dtype=np.float32)]
    label_parts = [np.asarray(labels)]

    for copy_index in range(copies):
        copy_seed = None if seed is None else seed + copy_index + 1
        augmented_images, augmented_labels = augment_batch(
            images,
            labels,
            seed=copy_seed,
        )
        image_parts.append(augmented_images)
        label_parts.append(augmented_labels)

    return np.concatenate(image_parts, axis=0), np.concatenate(label_parts, axis=0)

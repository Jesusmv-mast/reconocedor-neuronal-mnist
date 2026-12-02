"""Interfaz gráfica Tkinter para dibujar un dígito y predecirlo.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.10.
Responsable: Integrante 3.

La interfaz solo carga el modelo y llama a sus métodos públicos. No contiene
capas, pesos, forward propagation ni entrenamiento.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

from src.neural_network.model import NeuralNetwork

# El artefacto real del Integrante 2 (el contrato antiguo decía model.npz).
DEFAULT_MODEL_PATH = "models/modelo_entrenado_mnist.npz"

CANVAS_SIZE = 280  # Área de dibujo en píxeles.
BRUSH_WIDTH = 16  # Grosor del trazo antes de reducir a 28x28.
MNIST_SIZE = 28
DIGIT_BOX = 20  # El trazo ocupa como máximo 20x20, como en MNIST.


def preprocess_canvas(image: Image.Image) -> np.ndarray:
    """Convierte el dibujo del lienzo a un vector compatible con MNIST.

    Pipeline: escala de grises, inversión si el fondo es claro, recorte del
    trazo, escalado proporcional a 20x20, centrado en 28x28, normalización
    a ``[0, 1]`` y aplanado a ``(784,)``.

    Parameters
    ----------
    image:
        Imagen del lienzo (preferiblemente ``PIL.Image.Image``).

    Returns
    -------
    np.ndarray
        Vector ``(784,)`` de ``float64`` en ``[0, 1]``. Si el lienzo está
        vacío devuelve un vector de ceros.

    Raises
    ------
    TypeError
        Si ``image`` no es una imagen de Pillow.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(
            "preprocess_canvas espera una PIL.Image.Image; "
            f"se recibió {type(image).__name__}."
        )

    # MNIST usa trazo claro sobre fondo oscuro.
    grayscale = image.convert("L")
    pixels = np.asarray(grayscale, dtype=np.float64)

    # Mirar el borde evita que un trazo grande cambie la decisión de fondo.
    border = np.concatenate(
        (pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1])
    )
    if border.size and float(np.median(border)) > 127.0:
        # Fondo claro (trazo negro sobre papel blanco): invertir.
        grayscale = ImageOps.invert(grayscale)

    # getbbox() devuelve el rectángulo que contiene el trazo, o None si está vacío.
    bounding_box = grayscale.getbbox()
    if bounding_box is None:
        return np.zeros(MNIST_SIZE * MNIST_SIZE, dtype=np.float64)

    digit = grayscale.crop(bounding_box)
    width, height = digit.size

    # Escalar el lado más largo a 20 px conservando la proporción.
    scale = DIGIT_BOX / float(max(width, height))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    digit = digit.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # Pegar centrado sobre un lienzo negro de 28x28.
    canvas = Image.new("L", (MNIST_SIZE, MNIST_SIZE), color=0)
    canvas.paste(
        digit,
        ((MNIST_SIZE - new_width) // 2, (MNIST_SIZE - new_height) // 2),
    )

    # Normalizar a [0, 1] y aplanar a 784 valores.
    vector = np.asarray(canvas, dtype=np.float64).reshape(-1) / 255.0
    return vector


class DigitRecognizerApp:
    """Aplicación de escritorio para reconocer dígitos manuscritos."""

    def __init__(
        self,
        model: NeuralNetwork,
        master=None,
    ) -> None:
        """Inicializa la ventana, el lienzo y guarda el modelo cargado."""
        self.model = model
        self.master = master if master is not None else tk.Tk()

        # winfo_toplevel permite aceptar tanto Tk/Toplevel como un Frame.
        window = self.master.winfo_toplevel()
        window.title("Reconocedor de dígitos MNIST")
        window.resizable(False, False)

        # Imagen en memoria: se dibuja aquí y se muestra en el Canvas.
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.photo = ImageTk.PhotoImage(self.image)
        self._last_point: tuple[int, int] | None = None

        self.digit_var = tk.StringVar(value="–")
        self.confidence_var = tk.StringVar(value="Confianza: —")
        self.status_var = tk.StringVar(
            value="Dibuja un dígito del 0 al 9."
        )

        self._build_ui()
        self._draw_probability_placeholder()

    def _build_ui(self) -> None:
        """Construye los widgets de la ventana."""
        main = ttk.Frame(self.master, padding=14)
        main.grid(row=0, column=0)

        # Columna izquierda: lienzo y botones.
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="n")

        self.canvas = tk.Canvas(
            left,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack()
        self._canvas_item = self.canvas.create_image(
            CANVAS_SIZE // 2,
            CANVAS_SIZE // 2,
            image=self.photo,
            anchor="center",
        )

        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        buttons = ttk.Frame(left)
        buttons.pack(pady=(10, 0))
        ttk.Button(
            buttons,
            text="Predecir",
            command=self.predict_digit,
        ).pack(side="left", padx=4)
        ttk.Button(
            buttons,
            text="Limpiar",
            command=self.clear_canvas,
        ).pack(side="left", padx=4)
        ttk.Button(
            buttons,
            text="Guardar",
            command=self.save_drawing,
        ).pack(side="left", padx=4)

        ttk.Label(
            left,
            textvariable=self.status_var,
            foreground="#555555",
        ).pack(pady=(8, 0))

        # Columna derecha: resultado y probabilidades.
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="n", padx=(18, 0))

        ttk.Label(
            right,
            text="Dígito reconocido",
            font=("Helvetica", 12),
        ).pack()
        tk.Label(
            right,
            textvariable=self.digit_var,
            font=("Helvetica", 56, "bold"),
            fg="#1d4ed8",
        ).pack()
        ttk.Label(
            right,
            textvariable=self.confidence_var,
        ).pack(pady=(0, 12))

        ttk.Label(
            right,
            text="Probabilidades por clase",
            font=("Helvetica", 11, "bold"),
        ).pack()
        self.probability_canvas = tk.Canvas(
            right,
            width=310,
            height=260,
            bg="white",
            highlightthickness=1,
            highlightbackground="#d1d5db",
        )
        self.probability_canvas.pack(pady=(6, 0))

    def _on_press(self, event) -> None:
        """Inicia un trazo nuevo en el punto presionado."""
        self._last_point = None
        self._draw_segment(event.x, event.y)

    def _on_drag(self, event) -> None:
        """Continúa el trazo mientras se mueve el mouse."""
        self._draw_segment(event.x, event.y)

    def _on_release(self, _event) -> None:
        """Cierra el trazo actual."""
        self._last_point = None

    def _draw_segment(self, x: int, y: int) -> None:
        """Dibuja una línea blanca sobre la imagen del lienzo."""
        # Mantener el punto dentro del área de dibujo.
        x = int(np.clip(x, 0, CANVAS_SIZE - 1))
        y = int(np.clip(y, 0, CANVAS_SIZE - 1))
        radius = BRUSH_WIDTH / 2.0

        if self._last_point is None:
            # Primer punto: un círculo para que el trazo tenga extremo redondo.
            self.draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=255,
            )
        else:
            last_x, last_y = self._last_point
            self.draw.line(
                (last_x, last_y, x, y),
                fill=255,
                width=BRUSH_WIDTH,
                joint="curve",
            )
            self.draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=255,
            )

        self._last_point = (x, y)
        self._refresh_canvas_image()

    def _refresh_canvas_image(self) -> None:
        """Actualiza la imagen visible del Canvas."""
        self.photo = ImageTk.PhotoImage(self.image)
        self.canvas.itemconfigure(self._canvas_item, image=self.photo)

    def clear_canvas(self) -> None:
        """Limpia el lienzo de dibujo y los resultados anteriores."""
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self._last_point = None
        self._refresh_canvas_image()

        self.digit_var.set("–")
        self.confidence_var.set("Confianza: —")
        self.status_var.set("Lienzo limpio. Dibuja un dígito del 0 al 9.")
        self._draw_probability_placeholder()

    def save_drawing(self) -> None:
        """Guarda el dibujo actual del canvas a un archivo PNG.

        Abre un diálogo para elegir la ubicación y nombre del archivo.
        Verifica que el canvas tenga trazos antes de guardar.
        """
        # Verificar que haya algún trazo en el canvas
        import numpy as np
        pixels = np.asarray(self.image, dtype=np.float64)
        if not np.any(pixels > 0):
            messagebox.showwarning(
                "Lienzo vacío",
                "No hay ningún trazo en el canvas para guardar.",
                parent=self.master,
            )
            return

        # Abrir diálogo para elegir ubicación y nombre
        filepath = filedialog.asksaveasfilename(
            title="Guardar dibujo",
            defaultextension=".png",
            filetypes=[
                ("Archivo PNG", "*.png"),
                ("Todos los archivos", "*.*"),
            ],
            initialdir=r"C:\2 SEM 2026\Estructura de datos II\Proyecto-feria\reconocedor-neuronal-mnist",
        )

        # Si el usuario canceló el diálogo, no hacer nada
        if not filepath:
            return

        # Guardar la imagen
        try:
            self.image.save(filepath)
            self.status_var.set(f"Dibujo guardado: {filepath}")
        except Exception as exc:
            messagebox.showerror(
                "Error al guardar",
                f"No se pudo guardar el dibujo:\n{exc}",
                parent=self.master,
            )


    def predict_digit(self) -> None:
        """Procesa el dibujo y muestra la predicción del modelo."""
        vector = preprocess_canvas(self.image)

        # Un vector de ceros significa que no hay trazo.
        if not np.any(vector):
            self.status_var.set(
                "El lienzo está vacío. Dibuja un dígito primero."
            )
            messagebox.showwarning(
                "Lienzo vacío",
                "Dibuja un dígito antes de predecir.",
                parent=self.master,
            )
            return

        try:
            probabilities = np.asarray(
                self.model.predict_proba(vector),
                dtype=np.float64,
            ).reshape(-1)
        except Exception as exc:  # Mostrar cualquier fallo del modelo al usuario.
            self.status_var.set("No se pudo obtener la predicción.")
            messagebox.showerror(
                "Error de predicción",
                f"No se pudo obtener la predicción:\n{exc}",
                parent=self.master,
            )
            return

        if probabilities.size == 0:
            self.status_var.set("El modelo devolvió una salida vacía.")
            return

        predicted = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted])

        self.digit_var.set(str(predicted))
        self.confidence_var.set(f"Confianza: {confidence * 100.0:.1f} %")
        self._draw_probabilities(probabilities, predicted)
        self.status_var.set("Predicción realizada con el modelo cargado.")

    def _draw_probability_placeholder(self) -> None:
        """Muestra un texto mientras todavía no hay predicción."""
        self.probability_canvas.delete("all")
        self.probability_canvas.create_text(
            155,
            130,
            text="Sin predicción todavía",
            fill="#9ca3af",
            font=("Helvetica", 10),
        )

    def _draw_probabilities(
        self,
        probabilities: np.ndarray,
        predicted: int,
    ) -> None:
        """Dibuja una barra horizontal por cada clase."""
        self.probability_canvas.delete("all")

        bar_x0 = 34
        bar_x1 = 248
        bar_width = bar_x1 - bar_x0

        for index, probability in enumerate(probabilities):
            value = float(np.clip(probability, 0.0, 1.0))
            y0 = 10 + index * 24
            y1 = y0 + 16
            center_y = (y0 + y1) / 2.0

            # Etiqueta de la clase.
            self.probability_canvas.create_text(
                26,
                center_y,
                text=str(index),
                anchor="e",
                font=("Helvetica", 9),
            )

            # Fondo de la barra y relleno proporcional a la probabilidad.
            self.probability_canvas.create_rectangle(
                bar_x0,
                y0,
                bar_x1,
                y1,
                fill="#e5e7eb",
                outline="",
            )
            filled_width = bar_width * value
            if filled_width > 0:
                color = "#2563eb" if index == predicted else "#93c5fd"
                self.probability_canvas.create_rectangle(
                    bar_x0,
                    y0,
                    bar_x0 + filled_width,
                    y1,
                    fill=color,
                    outline="",
                )

            # Porcentaje a la derecha.
            self.probability_canvas.create_text(
                bar_x1 + 6,
                center_y,
                text=f"{value * 100.0:.1f}%",
                anchor="w",
                font=("Helvetica", 9),
            )

    def run(self) -> None:
        """Inicia el bucle principal de la interfaz."""
        self.master.mainloop()


def main(model_path: str = DEFAULT_MODEL_PATH) -> None:
    """Carga el modelo guardado y lanza la interfaz gráfica."""
    try:
        model = NeuralNetwork.load(model_path)
    except (FileNotFoundError, ValueError) as exc:
        # Sin ventana principal, se usa una raíz oculta para el mensaje.
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Modelo no disponible",
            "No se pudo cargar el modelo entrenado:\n"
            f"{model_path}\n\n{exc}",
            parent=root,
        )
        root.destroy()
        return

    print(f"Modelo cargado: {model_path}")
    app = DigitRecognizerApp(model)
    app.run()


if __name__ == "__main__":
    main()

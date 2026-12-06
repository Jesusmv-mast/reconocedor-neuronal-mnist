"""Interfaz gráfica Tkinter para dibujar un dígito y predecirlo.

Contrato: docs/CONTRATO_INTEGRACION.md, sección 6.10.
Responsable: Integrante 3.

La interfaz solo carga el modelo y llama a sus métodos públicos. No contiene
capas, pesos, forward propagation ni entrenamiento.

La ventana es redimensionable y admite pantalla completa (F11). El lienzo y el
panel de probabilidades se adaptan al tamaño disponible para que la aplicación
se vea bien tanto en una ventana pequeña como a pantalla completa.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

from src.neural_network.model import NeuralNetwork

# El artefacto real del Integrante 2 (el contrato antiguo decía model.npz).
DEFAULT_MODEL_PATH = "models/modelo_entrenado_mnist.npz"

# Resolución interna del dibujo. Se dibuja a esta resolución y luego se escala
# para mostrarlo; así el trazo se ve nítido incluso en pantalla completa.
CANVAS_SIZE = 560
BRUSH_WIDTH = 32  # Grosor del trazo en la resolución interna.
MNIST_SIZE = 28
DIGIT_BOX = 20  # El trazo ocupa como máximo 20x20, como en MNIST.

# Paleta de la interfaz: fondo oscuro con acentos morados.
BG = "#0d0a13"
CARD = "#171220"
CARD_ALT = "#211a2e"
BORDER = "#342a47"
TEXT = "#f5efff"
MUTED = "#a795c4"
ACCENT = "#a855f7"
ACCENT_DARK = "#7e22ce"
ACCENT_LIGHT = "#c084fc"
BAR_TRACK = "#2b2338"
BAR_OTHER = "#7c5aa6"
CANVAS_BG = "#08060d"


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
        self.window = self.master.winfo_toplevel()
        self.window.title("Reconocedor de dígitos MNIST")
        self.window.configure(bg=BG)
        self.window.resizable(True, True)
        self.window.minsize(820, 580)
        self._center_window(1180, 780)

        # Imagen en memoria: se dibuja aquí y se muestra escalada en el Canvas.
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.photo = ImageTk.PhotoImage(self.image)
        self._last_point: tuple[int, int] | None = None

        # Escalado del lienzo para convertir coordenadas del mouse.
        self._display_side = 0
        self._offset_x = 0.0
        self._offset_y = 0.0

        # Última predicción, para redibujar al cambiar el tamaño de la ventana.
        self._probabilities: np.ndarray | None = None
        self._predicted_digit: int | None = None

        self._fullscreen = False

        self.digit_var = tk.StringVar(value="–")
        self.confidence_var = tk.StringVar(value="Confianza: —")
        self.status_var = tk.StringVar(
            value="Dibuja un dígito del 0 al 9."
        )

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()
        self._draw_probability_placeholder()

    # ------------------------------------------------------------------
    # Ventana y estilos
    # ------------------------------------------------------------------
    def _center_window(self, width: int, height: int) -> None:
        """Coloca la ventana centrada con un tamaño inicial razonable."""
        screen_width = self.window.winfo_screenwidth()
        screen_height = self.window.winfo_screenheight()

        # Dejar margen para barras del sistema y no exceder la pantalla.
        width = min(width, max(820, screen_width - 80))
        height = min(height, max(580, screen_height - 120))
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 2 - 20)

        self.window.geometry(f"{width}x{height}+{x}+{y}")

    def _configure_styles(self) -> None:
        """Define una apariencia limpia y consistente para los widgets."""
        style = ttk.Style(self.window)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("App.TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)

        style.configure(
            "Header.TLabel",
            background=BG,
            foreground=ACCENT_LIGHT,
            font=("Helvetica", 20, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=BG,
            foreground=MUTED,
            font=("Helvetica", 10),
        )
        style.configure(
            "FieldTitle.TLabel",
            background=CARD,
            foreground=MUTED,
            font=("Helvetica", 9, "bold"),
        )
        style.configure(
            "Status.TLabel",
            background=CARD,
            foreground=MUTED,
            font=("Helvetica", 9),
        )

        style.configure(
            "Primary.TButton",
            background=ACCENT,
            foreground="white",
            borderwidth=0,
            focusthickness=0,
            padding=(22, 11),
            font=("Helvetica", 11, "bold"),
        )
        style.map(
            "Primary.TButton",
            background=[
                ("active", ACCENT_DARK),
                ("pressed", ACCENT_DARK),
                ("disabled", "#4c3a63"),
            ],
            foreground=[("disabled", "#b9a8cf")],
        )

        style.configure(
            "Secondary.TButton",
            background=CARD_ALT,
            foreground=TEXT,
            borderwidth=0,
            focusthickness=0,
            padding=(16, 11),
            font=("Helvetica", 10),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#3a2e4f"), ("pressed", "#3a2e4f")],
        )

        style.configure(
            "Ghost.TButton",
            background=BG,
            foreground=MUTED,
            borderwidth=0,
            focusthickness=0,
            padding=(12, 8),
            font=("Helvetica", 9),
        )
        style.map(
            "Ghost.TButton",
            background=[("active", CARD_ALT), ("pressed", CARD_ALT)],
        )

        style.configure("TSeparator", background=BORDER)

    # ------------------------------------------------------------------
    # Construcción de la interfaz
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        """Construye los widgets de la ventana con un diseño responsivo."""
        self.window.rowconfigure(0, weight=1)
        self.window.columnconfigure(0, weight=1)

        main = ttk.Frame(self.window, style="App.TFrame", padding=(20, 16, 20, 20))
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=5)
        main.columnconfigure(1, weight=4)
        main.rowconfigure(1, weight=1)

        self._build_header(main)

        left_card = ttk.Frame(main, style="Card.TFrame", padding=16)
        left_card.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        left_card.rowconfigure(1, weight=1)
        left_card.columnconfigure(0, weight=1)
        self._build_drawing_panel(left_card)

        right_card = ttk.Frame(main, style="Card.TFrame", padding=20)
        right_card.grid(row=1, column=1, sticky="nsew", padx=(10, 0))
        right_card.columnconfigure(0, weight=1)
        right_card.rowconfigure(5, weight=1)
        self._build_result_panel(right_card)

    def _build_header(self, parent: ttk.Frame) -> None:
        """Cabecera con el título, la ayuda y el botón de pantalla completa."""
        header = ttk.Frame(parent, style="App.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        header.columnconfigure(0, weight=1)

        titles = ttk.Frame(header, style="App.TFrame")
        titles.grid(row=0, column=0, sticky="w")
        ttk.Label(
            titles,
            text="Reconocedor de dígitos MNIST",
            style="Header.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            titles,
            text="Dibuja un número del 0 al 9 y pulsa «Predecir». "
            "F11: pantalla completa · Esc: salir · Enter: predecir",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        self.fullscreen_button = ttk.Button(
            header,
            text="⛶  Pantalla completa",
            style="Secondary.TButton",
            command=self.toggle_fullscreen,
        )
        self.fullscreen_button.grid(row=0, column=1, sticky="e", padx=(16, 0))

    def _build_drawing_panel(self, parent: ttk.Frame) -> None:
        """Lienzo de dibujo y botones de acción."""
        ttk.Label(
            parent,
            text="LIENZO DE DIBUJO",
            style="FieldTitle.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Marco con borde fino alrededor del lienzo negro.
        canvas_border = tk.Frame(parent, bg=BORDER, highlightthickness=0)
        canvas_border.grid(row=1, column=0, sticky="nsew")
        canvas_border.rowconfigure(0, weight=1)
        canvas_border.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_border,
            bg=CANVAS_BG,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)
        self._canvas_item = self.canvas.create_image(
            CANVAS_SIZE // 2,
            CANVAS_SIZE // 2,
            image=self.photo,
            anchor="center",
        )

        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        buttons = ttk.Frame(parent, style="Card.TFrame")
        buttons.grid(row=2, column=0, pady=(14, 0))
        ttk.Button(
            buttons,
            text="Predecir",
            style="Primary.TButton",
            command=self.predict_digit,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            buttons,
            text="Limpiar",
            style="Secondary.TButton",
            command=self.clear_canvas,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            buttons,
            text="Guardar PNG",
            style="Secondary.TButton",
            command=self.save_drawing,
        ).pack(side="left")

        ttk.Label(
            parent,
            textvariable=self.status_var,
            style="Status.TLabel",
        ).grid(row=3, column=0, pady=(10, 0))

    def _build_result_panel(self, parent: ttk.Frame) -> None:
        """Resultado de la predicción y barras de probabilidad."""
        ttk.Label(
            parent,
            text="DÍGITO RECONOCIDO",
            style="FieldTitle.TLabel",
        ).grid(row=0, column=0, sticky="ew")

        tk.Label(
            parent,
            textvariable=self.digit_var,
            font=("Helvetica", 76, "bold"),
            bg=CARD,
            fg=ACCENT_LIGHT,
        ).grid(row=1, column=0, sticky="ew", pady=(4, 0))

        tk.Label(
            parent,
            textvariable=self.confidence_var,
            font=("Helvetica", 12),
            bg=CARD,
            fg=MUTED,
        ).grid(row=2, column=0, sticky="ew")

        ttk.Separator(parent, orient="horizontal").grid(
            row=3, column=0, sticky="ew", pady=16
        )

        ttk.Label(
            parent,
            text="PROBABILIDADES POR CLASE",
            style="FieldTitle.TLabel",
        ).grid(row=4, column=0, sticky="ew")

        probability_border = tk.Frame(parent, bg=BORDER, highlightthickness=0)
        probability_border.grid(row=5, column=0, sticky="nsew", pady=(8, 0))
        probability_border.rowconfigure(0, weight=1)
        probability_border.columnconfigure(0, weight=1)

        self.probability_canvas = tk.Canvas(
            probability_border,
            bg=CARD,
            highlightthickness=0,
            height=260,
        )
        self.probability_canvas.grid(
            row=0, column=0, sticky="nsew", padx=1, pady=1
        )
        self.probability_canvas.bind(
            "<Configure>", self._on_probability_configure
        )

    def _bind_shortcuts(self) -> None:
        """Atajos de teclado para pantalla completa y acciones rápidas."""
        self.window.bind("<F11>", self.toggle_fullscreen)
        self.window.bind("<Escape>", self._on_escape)
        self.window.bind("<Return>", lambda _event: self.predict_digit())

    # ------------------------------------------------------------------
    # Pantalla completa
    # ------------------------------------------------------------------
    def toggle_fullscreen(self, _event=None) -> None:
        """Alterna entre pantalla completa y ventana normal."""
        self._fullscreen = not self._fullscreen
        self.window.attributes("-fullscreen", self._fullscreen)
        if self._fullscreen:
            self.fullscreen_button.configure(text="Salir de pantalla completa")
            self.status_var.set(
                "Pantalla completa. Pulsa Esc o F11 para volver a la ventana."
            )
        else:
            self.fullscreen_button.configure(text="⛶  Pantalla completa")
            self.status_var.set("Vista normal. Puedes redimensionar la ventana.")

    def _on_escape(self, _event=None) -> None:
        """Salir de pantalla completa con Esc (sin cerrar la aplicación)."""
        if self._fullscreen:
            self.toggle_fullscreen()

    # ------------------------------------------------------------------
    # Lienzo: dibujo y escalado
    # ------------------------------------------------------------------
    def _on_canvas_configure(self, event) -> None:
        """Recalcula el tamaño cuadrado del lienzo al redimensionar."""
        if event.width <= 1 or event.height <= 1:
            return

        margin = 12
        side = max(40, min(event.width, event.height) - 2 * margin)
        self._display_side = side
        self._offset_x = (event.width - side) / 2.0
        self._offset_y = (event.height - side) / 2.0

        self.canvas.coords(
            self._canvas_item, event.width / 2.0, event.height / 2.0
        )
        self._render_canvas_image()

    def _render_canvas_image(self) -> None:
        """Escala la imagen interna al tamaño cuadrado visible."""
        if self._display_side <= 0:
            return

        side = max(1, int(self._display_side))
        displayed = self.image.resize((side, side), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(displayed)
        self.canvas.itemconfigure(self._canvas_item, image=self.photo)

    def _event_to_image(self, x: int, y: int) -> tuple[int, int] | None:
        """Convierte coordenadas del mouse a la resolución interna del dibujo."""
        if self._display_side <= 0:
            return None

        image_x = (x - self._offset_x) / self._display_side * CANVAS_SIZE
        image_y = (y - self._offset_y) / self._display_side * CANVAS_SIZE

        if not (0 <= image_x < CANVAS_SIZE and 0 <= image_y < CANVAS_SIZE):
            return None

        return int(image_x), int(image_y)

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
        """Dibuja una línea blanca sobre la imagen interna del lienzo."""
        point = self._event_to_image(x, y)
        if point is None:
            # Fuera del cuadrado de dibujo: no unir trazos con saltos.
            self._last_point = None
            return

        image_x, image_y = point
        radius = BRUSH_WIDTH / 2.0

        if self._last_point is None:
            # Primer punto: un círculo para que el trazo tenga extremo redondo.
            self.draw.ellipse(
                (
                    image_x - radius,
                    image_y - radius,
                    image_x + radius,
                    image_y + radius,
                ),
                fill=255,
            )
        else:
            last_x, last_y = self._last_point
            self.draw.line(
                (last_x, last_y, image_x, image_y),
                fill=255,
                width=BRUSH_WIDTH,
                joint="curve",
            )
            self.draw.ellipse(
                (
                    image_x - radius,
                    image_y - radius,
                    image_x + radius,
                    image_y + radius,
                ),
                fill=255,
            )

        self._last_point = (image_x, image_y)
        self._render_canvas_image()

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------
    def clear_canvas(self) -> None:
        """Limpia el lienzo de dibujo y los resultados anteriores."""
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self._last_point = None
        self._render_canvas_image()

        self._probabilities = None
        self._predicted_digit = None
        self.digit_var.set("–")
        self.confidence_var.set("Confianza: —")
        self.status_var.set("Lienzo limpio. Dibuja un dígito del 0 al 9.")
        self._draw_probability_placeholder()

    def save_drawing(self) -> None:
        """Guarda el dibujo actual del canvas a un archivo PNG.

        Abre un diálogo para elegir la ubicación y nombre del archivo.
        Verifica que el canvas tenga trazos antes de guardar.
        """
        # Verificar que haya algún trazo en el canvas.
        pixels = np.asarray(self.image, dtype=np.float64)
        if not np.any(pixels > 0):
            messagebox.showwarning(
                "Lienzo vacío",
                "No hay ningún trazo en el canvas para guardar.",
                parent=self.window,
            )
            return

        # Abrir diálogo para elegir ubicación y nombre.
        filepath = filedialog.asksaveasfilename(
            title="Guardar dibujo",
            defaultextension=".png",
            filetypes=[
                ("Archivo PNG", "*.png"),
                ("Todos los archivos", "*.*"),
            ],
            initialdir=str(Path(__file__).resolve().parent.parent.parent),
        )

        # Si el usuario canceló el diálogo, no hacer nada.
        if not filepath:
            return

        # Guardar la imagen.
        try:
            self.image.save(filepath)
            self.status_var.set(f"Dibujo guardado: {filepath}")
        except Exception as exc:
            messagebox.showerror(
                "Error al guardar",
                f"No se pudo guardar el dibujo:\n{exc}",
                parent=self.window,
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
                parent=self.window,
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
                parent=self.window,
            )
            return

        if probabilities.size == 0:
            self.status_var.set("El modelo devolvió una salida vacía.")
            return

        predicted = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted])

        self._probabilities = probabilities
        self._predicted_digit = predicted

        self.digit_var.set(str(predicted))
        self.confidence_var.set(f"Confianza: {confidence * 100.0:.1f} %")
        self._draw_probabilities(probabilities, predicted)
        self.status_var.set("Predicción realizada con el modelo cargado.")

    # ------------------------------------------------------------------
    # Probabilidades
    # ------------------------------------------------------------------
    def _on_probability_configure(self, _event=None) -> None:
        """Redibuja las barras cuando cambia el tamaño del panel."""
        if self._probabilities is None:
            self._draw_probability_placeholder()
        elif self._predicted_digit is not None:
            self._draw_probabilities(
                self._probabilities, self._predicted_digit
            )

    def _probability_area(self) -> tuple[int, int]:
        """Devuelve un tamaño válido para dibujar dentro del panel."""
        width = max(self.probability_canvas.winfo_width(), 220)
        height = max(self.probability_canvas.winfo_height(), 120)
        return width, height

    def _draw_probability_placeholder(self) -> None:
        """Muestra un texto mientras todavía no hay predicción."""
        self.probability_canvas.delete("all")
        width, height = self._probability_area()
        self.probability_canvas.create_text(
            width / 2,
            height / 2,
            text="Sin predicción todavía",
            fill=MUTED,
            font=("Helvetica", 10),
        )

    def _draw_probabilities(
        self,
        probabilities: np.ndarray,
        predicted: int,
    ) -> None:
        """Dibuja una barra horizontal por cada clase."""
        self.probability_canvas.delete("all")

        width, height = self._probability_area()

        label_space = 28
        value_space = 58
        bar_x0 = label_space + 8
        bar_x1 = max(bar_x0 + 20, width - value_space)
        bar_width = bar_x1 - bar_x0

        # Repartir la altura disponible entre las 10 clases.
        row_height = height / 10.0
        bar_height = min(26.0, max(8.0, row_height - 6.0))

        for index, probability in enumerate(probabilities):
            value = float(np.clip(probability, 0.0, 1.0))
            center_y = row_height * (index + 0.5)
            y0 = center_y - bar_height / 2.0
            y1 = center_y + bar_height / 2.0

            # Etiqueta de la clase.
            self.probability_canvas.create_text(
                label_space,
                center_y,
                text=str(index),
                anchor="e",
                font=("Helvetica", 10, "bold" if index == predicted else "normal"),
                fill=ACCENT_LIGHT if index == predicted else MUTED,
            )

            # Fondo de la barra y relleno proporcional a la probabilidad.
            self.probability_canvas.create_rectangle(
                bar_x0,
                y0,
                bar_x1,
                y1,
                fill=BAR_TRACK,
                outline="",
            )
            filled_width = bar_width * value
            if filled_width > 0:
                color = ACCENT if index == predicted else BAR_OTHER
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
                bar_x1 + 8,
                center_y,
                text=f"{value * 100.0:.1f}%",
                anchor="w",
                font=("Helvetica", 9),
                fill=ACCENT_LIGHT if index == predicted else MUTED,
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

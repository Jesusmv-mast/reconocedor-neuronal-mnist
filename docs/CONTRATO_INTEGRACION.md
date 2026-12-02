# Contrato de Integración

**Proyecto:** Reconocedor Neuronal de Dígitos Manuscritos mediante una Red Neuronal
**Dataset:** MNIST
**Stack permitido:** Python, NumPy, Matplotlib, Tkinter y Pillow (+ `scikit-learn` únicamente para la carga de MNIST vía `fetch_openml`; es una dependencia preexistente del proyecto, no introducida por el data augmentation)
**Versión del contrato:** 1.0
**Estado:** acordado para el desarrollo paralelo de los 3 integrantes

---

## 1. Propósito

Este documento define la interfaz común entre los módulos del proyecto. Su objetivo es que los tres integrantes puedan trabajar en paralelo sin bloquearse y que las piezas se integren sin reescribir responsabilidades ajenas.

El contrato fija:

- Qué archivo pertenece a cada integrante.
- Qué funciones y clases debe exponer cada archivo.
- Qué forma, tipo y rango tienen las entradas y salidas.
- Cómo se guarda y se carga el modelo.
- Qué reglas no se pueden romper durante la integración.

Los nombres y firmas indicados aquí son el acuerdo mínimo. Se pueden **agregar** funciones auxiliares, pero no se debe cambiar el comportamiento de las funciones públicas sin comunicarlo al grupo y actualizar este documento.

---

## 2. Restricciones académicas

Queda prohibido usar para construir o entrenar la red neuronal:

- TensorFlow
- Keras
- PyTorch

La red neuronal, el forward propagation, la función de pérdida, la retropropagación y la actualización de parámetros deben implementarse **manualmente con Python y NumPy**.

Usos permitidos:

- **NumPy:** cálculo matricial, inicialización, entrenamiento y persistencia.
- **Matplotlib:** visualización de imágenes, curvas de pérdida y matriz de confusión.
- **Tkinter:** interfaz gráfica de escritorio.
- **Pillow (PIL):** procesamiento del dibujo realizado en el lienzo.
- **Biblioteca estándar de Python:** archivos, rutas, tiempo, tipos, etc.

No se permite delegar el entrenamiento ni la inferencia a una biblioteca de deep learning.

---

## 3. Estructura y propiedad de archivos

| Archivo | Responsable | Propósito |
|---|---|---|
| `src/data/dataset.py` | Integrante 1 | Descarga, carga y preprocesamiento de MNIST |
| `src/data/augmentation.py` | Integrante 1 | Data augmentation (rotación/shift/zoom/grosor) para mitigar el domain shift |
| `src/utils/visualization.py` | Integrante 1 | Utilidades de visualización |
| `src/neural_network/model.py` | Integrante 2 | Definición del modelo, forward y persistencia |
| `src/neural_network/activations.py` | Integrante 2 | Funciones de activación y derivadas |
| `src/neural_network/loss.py` | Integrante 2 | Cross-Entropy y su gradiente |
| `src/neural_network/backpropagation.py` | Integrante 2 | Cálculo de gradientes |
| `src/neural_network/optimizer.py` | Integrante 2 | Actualización de pesos y sesgos |
| `src/training/train.py` | Integrante 2 | Bucle de entrenamiento y guardado |
| `src/evaluation/evaluate.py` | Integrante 3 | Métricas y matriz de confusión |
| `src/interface/app.py` | Integrante 3 | Interfaz Tkinter e inferencia |
| `models/` | Integrante 2 (escritura) / Integrante 3 (lectura) | Parámetros entrenados |
| `results/` | Integrante 3 | Métricas y gráficas generadas |
| `data/` | Integrante 1 | Datos de MNIST |
| `tests/` | Todos | Pruebas de integración |

**Regla:** cada integrante modifica únicamente sus archivos. Si necesita un cambio en un archivo ajeno, lo solicita a su responsable.

---

## 4. Convenciones de datos

### 4.1 Formato de MNIST

`load_mnist()` devuelve cuatro arreglos de NumPy:

```python
x_train, y_train, x_test, y_test = load_mnist()
```

| Variable | Forma esperada | Tipo | Contenido |
|---|---|---|---|
| `x_train` | `(60000, 784)` | `np.float64` o `np.float32` | Píxeles aplanados y normalizados en `[0.0, 1.0]` |
| `y_train` | `(60000,)` | `np.int64` | Etiquetas enteras en `[0, 9]` |
| `x_test` | `(10000, 784)` | `np.float64` o `np.float32` | Píxeles aplanados y normalizados en `[0.0, 1.0]` |
| `y_test` | `(10000,)` | `np.int64` | Etiquetas enteras en `[0, 9]` |

### 4.2 Reglas de los datos

- Cada imagen original de `28 x 28` se aplana en el orden estándar de NumPy (`reshape(-1)`), produciendo 784 valores.
- La normalización es `pixel / 255.0`. No se aplica media ni desviación estándar en esta versión.
- Las etiquetas **no** se convierten a one-hot en `dataset.py`. Se mantienen como enteros `0..9`.
- El one-hot encoding es responsabilidad de la capa de entrenamiento o de la función de pérdida, no del dataset.
- No se deben devolver valores `NaN` ni `Inf`.
- El dataset no debe mezclar filas de entrenamiento con filas de prueba.
- La descarga se realiza una sola vez en `data/`. Si los archivos ya existen, se reutilizan.

### 4.3 One-hot interno

Cuando un módulo necesite one-hot, usará:

```python
y_one_hot = np.eye(10, dtype=np.float64)[y]
```

Forma resultante: `(N, 10)`. Esta conversión es interna del entrenamiento y no forma parte del contrato de `load_mnist()`.

### 4.4 Reproducibilidad

- Toda función que inicialice pesos o mezcle datos debe aceptar una semilla opcional (`seed`) o usar una semilla documentada.
- El entrenamiento debe poder repetirse con la misma semilla.
- Las pruebas deben usar datos pequeños y semillas fijas para no depender de la descarga completa.

---

## 5. Arquitectura de la red

### 5.1 Capas

Arquitectura inicial:

```text
Entrada (784) -> Capa oculta configurable (H) -> Salida (10)
```

- `H` por defecto: **128**.
- Activación de la capa oculta: **ReLU**.
- Activación de la salida: **Softmax**.
- Pérdida: **Cross-Entropy multiclase**.
- Optimizador inicial: **SGD**.

Los valores por defecto son un punto de partida. Se pueden ajustar experimentalmente sin cambiar las firmas públicas.

### 5.2 Parámetros

| Parámetro | Forma | Inicialización |
|---|---|---|
| `W1` | `(784, H)` | He / Xavier adaptado a ReLU, con semilla |
| `b1` | `(H,)` | Ceros |
| `W2` | `(H, 10)` | He / Xavier adaptado a ReLU, con semilla |
| `b2` | `(10,)` | Ceros |

Convención de forma: `Z = X @ W + b`, donde `X` tiene forma `(N, 784)`.

### 5.3 Forward propagation

```text
Z1 = X @ W1 + b1
A1 = ReLU(Z1)
Z2 = A1 @ W2 + b2
A2 = Softmax(Z2)        # probabilidades por clase, forma (N, 10)
```

`A2` debe sumar 1 por fila (con tolerancia numérica).

### 5.4 Cache para retropropagación

`forward()` puede devolver opcionalmente un diccionario `cache` con:

| Clave | Forma | Significado |
|---|---|---|
| `a0` | `(N, 784)` | Entrada |
| `z1` | `(N, H)` | Salida lineal de la capa oculta |
| `a1` | `(N, H)` | Activación ReLU |
| `z2` | `(N, 10)` | Salida lineal final |
| `a2` | `(N, 10)` | Probabilidades Softmax |

El cache solo se usa durante entrenamiento. En inferencia se puede omitir para ahorrar memoria.

---

## 6. Contrato de módulos

### 6.1 `src/data/dataset.py` — Integrante 1

#### `load_mnist`

```python
def load_mnist(data_dir: str = "data") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ...
```

**Entrada:**

- `data_dir`: carpeta donde se almacenan o buscan los archivos de MNIST. Por defecto `data/`.

**Salida:**

- `x_train`: `(60000, 784)`, valores en `[0, 1]`.
- `y_train`: `(60000,)`, enteros `0..9`.
- `x_test`: `(10000, 784)`, valores en `[0, 1]`.
- `y_test`: `(10000,)`, enteros `0..9`.

**Responsabilidades:**

- Descargar MNIST si no existe localmente.
- Cargar los archivos sin depender de frameworks de deep learning.
- Aplanar cada imagen de `28 x 28` a 784.
- Normalizar píxeles entre 0 y 1.
- Mantener etiquetas enteras.

**Errores esperados:**

- `FileNotFoundError` si no hay datos y la descarga no está disponible.
- `ValueError` si los archivos tienen formas o rangos inesperados.

**Prohibido:** devolver imágenes 2D, etiquetas one-hot o datos sin normalizar.

---

### 6.1.1 `src/data/augmentation.py` — Integrante 1

Módulo de **data augmentation** usado solo durante el entrenamiento. Su
propósito es mitigar el *domain shift* entre MNIST (centrado por centro de
masa) y los dibujos de usuario que pasan por `preprocess_canvas()`. Usa
únicamente NumPy y Pillow; no depende de scipy ni de frameworks de deep
learning.

```python
def normalize_geometry(images: np.ndarray) -> np.ndarray: ...
def augment_batch(
    images: np.ndarray,
    labels: np.ndarray,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...
def build_augmented_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    copies: int = 1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...
```

**Responsabilidades:**

- `normalize_geometry`: replica la geometría de `preprocess_canvas()`
  (recorte por bounding box, escalado a 20x20 y centrado en 28x28).
- `augment_batch`: aplica de forma probabilística rotación leve
  (-15°..15°), desplazamiento de ±3 px, zoom de 0.85x..1.15x y variación de
  grosor (`MaxFilter`/`MinFilter` 3x3), devolviendo `(N, 784)` en `[0, 1]`.
- `build_augmented_dataset`: concatena los originales con `copies` versiones
  aumentadas (con `copies=1` el dataset pasa de 60.000 a 120.000 muestras).

**Prohibido:** usarlo en inferencia o modificar con él `preprocess_canvas()`.

---

### 6.2 `src/utils/visualization.py` — Integrante 1

#### `plot_digit`

```python
def plot_digit(image: np.ndarray, label: int | None = None, ax=None) -> None:
    ...
```

**Entrada:**

- `image`: vector de 784 valores o arreglo 2D de `28 x 28`.
- `label`: etiqueta opcional para el título.
- `ax`: eje de Matplotlib opcional.

**Salida:** ninguna. Dibuja la imagen en el eje indicado o en uno nuevo.

#### `plot_grid`

```python
def plot_grid(
    images: np.ndarray,
    labels: np.ndarray | None = None,
    n_rows: int = 4,
    n_cols: int = 4,
    save_path: str | None = None,
) -> None:
    ...
```

**Entrada:**

- `images`: arreglo `(N, 784)` o `(N, 28, 28)`.
- `labels`: etiquetas opcionales `(N,)`.
- `n_rows`, `n_cols`: tamaño de la cuadrícula.
- `save_path`: ruta opcional para guardar la figura.

**Salida:** ninguna. Muestra o guarda la cuadrícula.

**Regla:** este módulo no carga MNIST ni entrena modelos. Solo recibe arreglos ya preparados.

---

### 6.3 `src/neural_network/activations.py` — Integrante 2

```python
def relu(z: np.ndarray) -> np.ndarray: ...
def relu_derivative(z: np.ndarray) -> np.ndarray: ...
def sigmoid(z: np.ndarray) -> np.ndarray: ...
def sigmoid_derivative(z: np.ndarray) -> np.ndarray: ...
def softmax(z: np.ndarray) -> np.ndarray: ...
def get_activation(name: str) -> tuple[Callable, Callable]: ...
```

**Reglas:**

- Todas las funciones trabajan por lotes: `z` puede ser `(N, D)`.
- `softmax` opera por filas (`axis=1`) y debe ser numéricamente estable (restar el máximo por fila).
- `relu_derivative(0)` se define como `0`.
- `get_activation("relu")` devuelve `(relu, relu_derivative)`.
- `get_activation` debe lanzar `ValueError` para nombres no soportados.

La salida del modelo usa `softmax` directamente; no se debe aplicar otra activación después.

---

### 6.4 `src/neural_network/loss.py` — Integrante 2

#### `cross_entropy`

```python
def cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-12) -> float:
    ...
```

**Entrada:**

- `y_true`: one-hot `(N, 10)`.
- `y_pred`: probabilidades `(N, 10)`.
- `epsilon`: valor mínimo para evitar `log(0)`.

**Salida:** un `float` con la pérdida media del lote.

**Regla:** `y_pred` debe recortarse a `[epsilon, 1.0]` antes de aplicar el logaritmo.

#### `cross_entropy_gradient`

```python
def cross_entropy_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ...
```

**Entrada:** `y_true` one-hot `(N, 10)` y `y_pred` softmax `(N, 10)`.

**Salida:** gradiente respecto a los logits `Z2`, forma `(N, 10)`, **ya promediado entre el tamaño del lote**:

```text
dZ2 = (y_pred - y_true) / N
```

`backpropagation.py` no debe volver a dividir entre `N`.

---

### 6.5 `src/neural_network/model.py` — Integrante 2

#### Clase `NeuralNetwork`

```python
class NeuralNetwork:
    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 128,
        output_size: int = 10,
        hidden_activation: str = "relu",
        seed: int | None = None,
    ) -> None: ...

    def forward(self, x: np.ndarray, return_cache: bool = False): ...
    def predict(self, x: np.ndarray) -> np.ndarray: ...
    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...
    def save(self, filepath: str = "models/model.npz") -> None: ...
    @classmethod
    def load(cls, filepath: str = "models/model.npz") -> "NeuralNetwork": ...
```

**Responsabilidades:**

- Inicializar `W1`, `b1`, `W2`, `b2` con las formas del contrato.
- Implementar el forward propagation completo.
- Exponer `predict()` para inferencia.
- Guardar y cargar parámetros en formato `.npz`.

#### `forward`

- **Entrada:** `x` con forma `(N, 784)`.
- **Salida:** si `return_cache=False`, probabilidades `(N, 10)`; si `return_cache=True`, `(probabilidades, cache)`.
- Debe validar que `x.shape[1] == input_size`.
- No debe modificar pesos.

#### `predict`

- **Entrada:** `x` con forma `(N, 784)` o `(784,)`.
- **Salida:**
  - Si `x` es 2D: arreglo de enteros `(N,)` con valores `0..9`.
  - Si `x` es 1D: un entero de Python o `np.int64` con valor `0..9`.
- Internamente usa `argmax` sobre las probabilidades.
- No debe devolver one-hot ni probabilidades.

#### `predict_proba`

- **Entrada:** `x` con forma `(N, 784)` o `(784,)`.
- **Salida:** probabilidades `(N, 10)` o `(10,)` respectivamente.
- Es la función que usa la interfaz si necesita mostrar confianza.

#### `save`

- Guarda `W1`, `b1`, `W2`, `b2` y metadatos en un archivo `.npz`.
- Crea la carpeta destino si no existe.
- No usa `pickle`, no guarda objetos Python ejecutables y no guarda estado del optimizador en la versión 1.

#### `load`

- Carga un `.npz` con `allow_pickle=False`.
- Reconstruye una instancia de `NeuralNetwork` con las dimensiones y activación guardadas.
- Lanza `FileNotFoundError` si la ruta no existe.
- Lanza `ValueError` si faltan claves o las formas no coinciden.

---

### 6.6 `src/neural_network/backpropagation.py` — Integrante 2

```python
def backward(
    model: NeuralNetwork,
    x: np.ndarray,
    y_true: np.ndarray,
    cache: dict | None = None,
) -> dict[str, np.ndarray]:
    ...
```

**Entrada:**

- `model`: instancia de `NeuralNetwork` con pesos actuales.
- `x`: lote `(N, 784)`.
- `y_true`: one-hot `(N, 10)`.
- `cache`: cache opcional de un forward previo. Si es `None`, la función ejecuta el forward.

**Salida:** diccionario con las claves y formas:

| Clave | Forma |
|---|---|
| `W1` | `(784, H)` |
| `b1` | `(H,)` |
| `W2` | `(H, 10)` |
| `b2` | `(10,)` |

**Fórmulas de referencia:**

```text
dZ2 = (A2 - Y) / N
dW2 = A1.T @ dZ2
db2 = sum(dZ2, axis=0)
dA1 = dZ2 @ W2.T
dZ1 = dA1 * relu_derivative(Z1)
dW1 = X.T @ dZ1
db1 = sum(dZ1, axis=0)
```

Los gradientes deben corresponder al promedio del lote, igual que la pérdida.

---

### 6.7 `src/neural_network/optimizer.py` — Integrante 2

```python
class SGD:
    def __init__(self, learning_rate: float = 0.1) -> None: ...
    def step(self, model: NeuralNetwork, gradients: dict[str, np.ndarray]) -> None: ...
```

**Responsabilidad:**

- Actualizar los parámetros del modelo con la regla:

```text
param = param - learning_rate * gradiente
```

- No debe crear copias del modelo ni devolver un modelo nuevo; modifica `model` in-place.
- Debe validar que existan las claves `W1`, `b1`, `W2`, `b2`.

Se pueden agregar otros optimizadores en el futuro, pero SGD es el mínimo obligatorio.

---

### 6.8 `src/training/train.py` — Integrante 2

```python
def train(
    model: NeuralNetwork,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.1,
    seed: int | None = None,
    verbose: bool = True,
) -> dict[str, list[float]]:
    ...

def main(output_path: str = "models/modelo_entrenado_mnist.npz") -> None: ...
```

**Responsabilidades:**

- Convertir `y_train` a one-hot internamente.
- Mezclar los índices en cada época de forma reproducible.
- Recorrer el dataset en mini-lotes.
- Ejecutar forward, cálculo de pérdida, backward y actualización.
- Devolver el historial de entrenamiento.
- En `main()`, cargar MNIST, normalizar su geometría con
  `normalize_geometry()`, generar el dataset aumentado con
  `build_augmented_dataset()` (60.000 → 120.000 muestras), entrenar 20
  épocas y guardar el modelo en `output_path` (por defecto
  `models/modelo_entrenado_mnist.npz`).

**Salida de `train`:**

```python
{
    "loss": [float, ...],      # una entrada por época
    "accuracy": [float, ...],  # accuracy de entrenamiento por época
}
```

**Reglas:**

- No evaluar con `x_test` durante el entrenamiento para evitar fuga de datos.
- `batch_size` debe ser positivo y menor o igual al número de muestras.
- El último lote puede ser más pequeño.
- No guardar el modelo dentro de `train()` salvo que se indique explícitamente; el guardado corresponde a `main()` o al llamador.
- No descargar MNIST aquí; se usa `load_mnist()`.

---

### 6.9 `src/evaluation/evaluate.py` — Integrante 3

```python
def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray: ...

def evaluate(
    model: NeuralNetwork,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, object]: ...

def main(
    model_path: str = "models/modelo_entrenado_mnist.npz",
    data_dir: str = "data",
    results_dir: str = "results",
) -> None: ...
```

**Responsabilidades:**

- Cargar el modelo entrenado (en `main`).
- Obtener predicciones con `model.predict(x_test)`.
- Calcular accuracy y matriz de confusión.
- Guardar resultados en `results/`.

**Salida de `evaluate`:**

```python
{
    "accuracy": float,                 # entre 0.0 y 1.0
    "confusion_matrix": np.ndarray,    # (10, 10), enteros
    "y_pred": np.ndarray,              # (N,), enteros 0..9
}
```

**Convención de la matriz de confusión:**

- Filas: clase real (`y_true`).
- Columnas: clase predicha (`y_pred`).
- `matriz[i, j]` = cantidad de muestras reales `i` predichas como `j`.
- La diagonal representa los aciertos.

**Salidas de `main`:**

- `results/evaluation.txt`: accuracy y matriz de confusión en texto.
- `results/confusion_matrix.png`: gráfica generada con Matplotlib.

**Reglas:**

- No reentrenar el modelo.
- No modificar los parámetros cargados.
- No mezclar datos de entrenamiento con datos de prueba.

---

### 6.10 `src/interface/app.py` — Integrante 3

```python
def preprocess_canvas(image) -> np.ndarray: ...

class DigitRecognizerApp:
    def __init__(self, model: NeuralNetwork, master=None) -> None: ...
    def clear_canvas(self) -> None: ...
    def predict_digit(self) -> None: ...
    def run(self) -> None: ...

def main(model_path: str = "models/modelo_entrenado_mnist.npz") -> None: ...
```

**Responsabilidades:**

- Crear una ventana con Tkinter.
- Permitir dibujar un dígito con el mouse sobre un lienzo.
- Limpiar el lienzo.
- Convertir el dibujo a un vector de 784 valores compatible con MNIST.
- Usar `model.predict()` o `model.predict_proba()` para inferir.
- Mostrar el dígito predicho y, opcionalmente, la confianza.

**`preprocess_canvas`:**

- **Entrada:** imagen del lienzo, preferiblemente `PIL.Image.Image`.
- **Salida:** vector `(784,)` de valores `float` en `[0.0, 1.0]`.
- **Pipeline recomendado:**
  1. Convertir a escala de grises (`L`).
  2. Invertir colores si el lienzo es negro con trazo blanco, para que el dígito quede claro sobre fondo oscuro como MNIST.
  3. Recortar el área del trazo con `getbbox()`.
  4. Redimensionar conservando la proporción para que quepa en `20 x 20`.
  5. Pegar centrado en un lienzo negro de `28 x 28`.
  6. Normalizar dividiendo entre `255.0`.
  7. Aplanar con `reshape(784)`.
- Si el lienzo está vacío, debe devolver un vector de ceros o lanzar una excepción controlada; la interfaz debe mostrar un mensaje y no predecir.

**Reglas:**

- La interfaz **no** implementa capas, pesos, forward ni entrenamiento.
- La interfaz solo carga el modelo y llama a sus métodos públicos.
- La ventana no debe bloquearse durante la predicción; una imagen individual debe ser rápida.
- Si el modelo no existe, se debe mostrar un error claro al usuario.

---

## 7. Persistencia del modelo

### 7.1 Archivo

Ruta por defecto de `NeuralNetwork.save()` / `NeuralNetwork.load()`:

```text
models/model.npz
```

Artefacto entregado para la integración:

```text
models/modelo_entrenado_mnist.npz
```

La evaluación y la interfaz usan el artefacto entregado por defecto. La clase
`NeuralNetwork` conserva `models/model.npz` como valor por defecto de sus
métodos para no alterar el módulo del Integrante 2.

Formato: `numpy.savez` (no `pickle`, no `.pkl`, no `joblib`, no frameworks).

### 7.2 Claves obligatorias

| Clave | Tipo | Descripción |
|---|---|---|
| `W1` | `ndarray` | Pesos de entrada a oculta, `(784, H)` |
| `b1` | `ndarray` | Sesgos de oculta, `(H,)` |
| `W2` | `ndarray` | Pesos de oculta a salida, `(H, 10)` |
| `b2` | `ndarray` | Sesgos de salida, `(10,)` |
| `input_size` | escalar entero | 784 |
| `hidden_size` | escalar entero | H usado |
| `output_size` | escalar entero | 10 |
| `hidden_activation` | escalar string | `"relu"` en la versión 1 |
| `format_version` | escalar entero | `1` |

### 7.3 Reglas

- `np.load(..., allow_pickle=False)` es obligatorio al cargar.
- El archivo debe poder cargarse en otra máquina con la misma versión del contrato.
- No se guardan objetos Python, funciones, clases ni estado de Tkinter.
- El estado del optimizador no forma parte de la versión 1.
- Si en el futuro cambia el formato, se incrementa `format_version` y se documenta la migración.

---

## 8. Flujo de integración

```text
┌─────────────────────────────┐
│ Integrante 1                │
│ load_mnist()                │
│ x_train, y_train,           │
│ x_test, y_test              │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Integrante 2                │
│ NeuralNetwork + train()     │
│ models/model.npz            │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Integrante 3                │
│ evaluate() + app.py         │
│ results/ + predicción GUI   │
└─────────────────────────────┘
```

Dependencias:

1. Integrante 2 puede avanzar con datos sintéticos mientras Integrante 1 termina el dataset.
2. Integrante 1 puede validar sus formas y rangos sin depender del modelo.
3. Integrante 3 puede avanzar con un modelo "falso" o un `.npz` de prueba, pero la integración final usa `models/modelo_entrenado_mnist.npz`.
4. La interfaz consume el modelo mediante `NeuralNetwork.load()` y `predict()`; nunca reconstruye la red.

> **Nota:** `train.main()` guarda por defecto en
> `models/modelo_entrenado_mnist.npz` (y acepta `--output` para escribir en
> una ruta separada); es el artefacto entregado y consumido por la
> evaluación y la interfaz. `models/model.npz` queda como guardado base
> histórico de la clase.

---

## 9. Reglas de integración

1. **No cambiar firmas públicas** sin avisar al grupo y actualizar este documento.
2. **No duplicar lógica:** la red se implementa una sola vez en `src/neural_network/`.
3. **No usar frameworks de deep learning** en ningún archivo.
4. **No mezclar responsabilidades:** dataset no entrena, evaluación no entrena, interfaz no implementa la red.
5. **Validar formas y rangos** en las fronteras entre módulos.
6. **No usar estado global mutable** para pesos, datos o configuración.
7. **Semillas explícitas** para inicialización y mezcla de datos.
8. **Manejo de errores claro:** rutas inexistentes, archivos corruptos, dimensiones incorrectas y lienzo vacío.
9. **Rutas relativas a la raíz del repositorio:** `data/`, `models/`, `results/`.
10. **Formato de modelo único:** `.npz` con las claves de la sección 7.
11. **La interfaz solo consume el modelo:** no reimplementa forward propagation.
12. **Los tests no deben descargar MNIST** ni depender de entrenamientos largos; usar datos sintéticos o un subconjunto local pequeño.
13. **No subir `.venv/`, datos pesados ni modelos generados** al repositorio; coordinar `.gitignore` antes de hacer commits.
14. **No hacer commits ni cambios de ramas** como parte de este contrato; cada integrante sigue el flujo acordado por el grupo.

---

## 10. Criterios de aceptación por módulo

### Dataset

- [ ] `load_mnist()` devuelve exactamente 4 arreglos.
- [ ] Formas `(60000, 784)`, `(60000,)`, `(10000, 784)`, `(10000,)`.
- [ ] Valores de píxeles en `[0, 1]`.
- [ ] Etiquetas enteras en `[0, 9]`.
- [ ] No hay `NaN` ni `Inf`.

### Red y entrenamiento

- [ ] `W1`, `b1`, `W2`, `b2` tienen las formas del contrato.
- [ ] `forward()` devuelve probabilidades que suman 1 por fila.
- [ ] `predict()` devuelve etiquetas `0..9`.
- [ ] `backward()` devuelve las 4 claves con formas correctas.
- [ ] SGD actualiza los parámetros in-place.
- [ ] `train()` reduce la pérdida de forma razonable en un subconjunto pequeño.
- [ ] `model.save()` y `NeuralNetwork.load()` reconstruyen el mismo modelo.
- [ ] El `.npz` se carga con `allow_pickle=False`.

### Evaluación

- [ ] `evaluate()` devuelve accuracy, matriz de confusión y predicciones.
- [ ] La matriz es `(10, 10)` y sus filas suman el total de muestras reales de cada clase.
- [ ] `main()` escribe `results/evaluation.txt` y `results/confusion_matrix.png`.
- [ ] No se reentrena el modelo durante la evaluación.

### Interfaz

- [ ] Se puede dibujar y limpiar el lienzo.
- [ ] `preprocess_canvas()` devuelve `(784,)` en `[0, 1]`.
- [ ] La predicción mostrada proviene de `model.predict()` o `model.predict_proba()`.
- [ ] La interfaz informa si el modelo no existe o si el lienzo está vacío.
- [ ] No hay lógica de red neuronal en `app.py`.

---

## 11. Decisiones técnicas comunicadas al grupo

1. **La normalización se hace una sola vez** en `dataset.py`; los demás módulos asumen `[0, 1]`.
2. **Las etiquetas se mantienen enteras** en el dataset; el one-hot se genera dentro del entrenamiento.
3. **El gradiente de Cross-Entropy ya viene promediado** por el tamaño del lote; backpropagation no vuelve a dividir.
4. **La matriz de confusión usa filas = real, columnas = predicho.**
5. **El modelo se guarda como `.npz`**, nunca como `.pkl`.
6. **La interfaz debe imitar MNIST:** fondo negro, trazo blanco, dígito centrado y escalado a `28 x 28`, con el trazo ocupando aproximadamente `20 x 20`.
7. **Los valores por defecto** (`H=128`, `batch_size=64`, `learning_rate=0.1`) son iniciales y ajustables. `train()` conserva `epochs=10` como valor por defecto, pero `main()` entrena con `epochs=20` y data augmentation.
8. **Los stubs actuales no contienen lógica**; son solo firmas y documentación para fijar la interfaz.
9. **El artefacto entrenado entregado para la integración** se llama `models/modelo_entrenado_mnist.npz`; `NeuralNetwork.save()`/`load()` conservan `models/model.npz` como valor por defecto de la clase.

---

## 12. Acuerdos pendientes de validación con el grupo

| Tema | Valor propuesto | Responsable de confirmar |
|---|---|---|
| Tamaño de capa oculta definitivo | 128 | Integrante 2 |
| Número de épocas definitivo | 20 (con data augmentation; `train()` conserva 10 por defecto) | Integrante 2 |
| Learning rate definitivo | 0.1 | Integrante 2 |
| Batch size definitivo | 64 | Integrante 2 |
| Data augmentation | `src/data/augmentation.py`: rotación, shift, zoom y grosor | Integrante 1 |
| Nombres exactos de archivos de resultados | `evaluation.txt`, `confusion_matrix.png` | Integrante 3 |
| Nombre del modelo entregado | `models/modelo_entrenado_mnist.npz` | Integrante 2 (entrega) / Integrante 3 (consumo) |
| Estrategia de centrado del dibujo | recorte + escala a 20x20 + centrado en 28x28 | Integrante 3 |
| Inclusión de `.venv/` en `.gitignore` | sí, antes de commits | Todo el grupo |
| Contenido de `requirements.txt` | numpy, matplotlib, pillow, scikit-learn | Todo el grupo |

Cualquier cambio en esta tabla debe reflejarse también en el documento de plan de trabajo y en el código correspondiente.

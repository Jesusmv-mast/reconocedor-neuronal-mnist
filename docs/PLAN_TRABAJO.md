# Plan de Trabajo

**Proyecto:** Reconocedor Neuronal de Dígitos Manuscritos mediante una Red Neuronal
**Dataset:** MNIST
**Equipo:** 3 integrantes
**Documento base:** `docs/CONTRATO_INTEGRACION.md`
**Estado:** planificación inicial para desarrollo paralelo

---

## 1. Objetivo general

Construir un reconocedor de dígitos manuscritos que:

1. Cargue y preprocese MNIST.
2. Entrene una red neuronal de una capa oculta implementada manualmente con Python y NumPy.
3. Guarde los parámetros entrenados en `models/`.
4. Evalúe el modelo con accuracy y matriz de confusión.
5. Permita dibujar un dígito en una interfaz Tkinter y mostrar la predicción.

**Restricción académica:** no se permite TensorFlow, Keras ni PyTorch. La red, el entrenamiento y la retropropagación son manuales.

**Stack de librerías:** Python, NumPy, Matplotlib, Tkinter y Pillow. Se usa además `scikit-learn` únicamente para descargar MNIST vía `fetch_openml` (dependencia preexistente del proyecto). El data augmentation usa solo NumPy y Pillow.

---

## 2. Resumen de asignaciones

| Integrante | Frente | Archivos principales | Entregable clave |
|---|---|---|---|
| Integrante 1 | Dataset y preprocesamiento | `src/data/dataset.py`, `src/data/augmentation.py`, `src/utils/visualization.py` | `load_mnist()` funcional, data augmentation y utilidades de visualización |
| Integrante 2 | Red neuronal y entrenamiento | `src/neural_network/*`, `src/training/train.py` | Modelo entrenado entregado como `models/modelo_entrenado_mnist.npz` (guardado base: `models/model.npz`) |
| Integrante 3 | Evaluación e interfaz | `src/evaluation/evaluate.py`, `src/interface/app.py` | Métricas en `results/` e interfaz funcional |

---

## 3. Integrante 1 — Dataset y preprocesamiento

### 3.1 Archivos bajo su responsabilidad

```text
src/data/dataset.py
src/data/augmentation.py
src/utils/visualization.py
data/                     (solo lectura/escritura de MNIST)
```

### 3.2 Objetivo

Entregar datos de MNIST listos para entrenamiento e inferencia, con formas y rangos estables, y utilidades para inspeccionarlos visualmente.

### 3.3 Tareas

1. **Investigar la carga de MNIST sin frameworks de deep learning.**
   - Opciones válidas: archivos IDX originales, un subconjunto local, o una fuente que devuelva arreglos de NumPy.
   - No usar TensorFlow, Keras ni PyTorch.
   - No descargar nada durante esta fase de planificación.

2. **Implementar `load_mnist(data_dir="data")`.**
   - Descargar si los archivos no existen.
   - Guardar los archivos en `data/`.
   - Devolver `x_train, y_train, x_test, y_test`.
   - Formas: `(60000, 784)`, `(60000,)`, `(10000, 784)`, `(10000,)`.
   - Aplanar `28 x 28` a 784.
   - Normalizar píxeles a `[0, 1]`.
   - Mantener etiquetas enteras `0..9`.

3. **Validar los datos.**
   - Verificar formas, tipos y rangos.
   - Verificar que no haya `NaN` ni `Inf`.
   - Verificar que las etiquetas estén en `[0, 9]`.
   - Documentar cuántas muestras hay por clase si se desea.

4. **Implementar `src/utils/visualization.py`.**
   - `plot_digit(image, label=None, ax=None)`.
   - `plot_grid(images, labels=None, n_rows=4, n_cols=4, save_path=None)`.
   - Aceptar imágenes 1D de 784 o 2D de `28 x 28`.
   - No cargar MNIST dentro de este módulo.

5. **Implementar `src/data/augmentation.py`.**
   - `normalize_geometry(images)`: replica la geometría de `preprocess_canvas()`.
   - `augment_batch(images, labels, seed=None)`: rotación ±15°, shift ±3 px, zoom 0.85x-1.15x y variación de grosor.
   - `build_augmented_dataset(images, labels, copies=1, seed=None)`.
   - Usar solo NumPy y Pillow (sin scipy ni frameworks de deep learning).
   - Objetivo: mitigar el domain shift entre MNIST y los dibujos de usuario.

6. **Crear pruebas básicas en `tests/`.**
   - `load_mnist()` devuelve 4 arreglos.
   - Formas y rangos correctos.
   - `plot_digit` y `plot_grid` no fallan con datos sintéticos.
   - Las pruebas no deben descargar el dataset completo.

### 3.4 Dependencias

- **No depende de nadie** para empezar.
- Entrega datos a Integrante 2.
- Entrega visualizaciones a Integrante 3 si se necesitan para la documentación o la interfaz.

### 3.5 Criterios de aceptación

- [ ] `load_mnist()` devuelve exactamente 4 arreglos.
- [ ] Formas y tipos según el contrato.
- [ ] Píxeles en `[0, 1]`.
- [ ] Etiquetas enteras en `[0, 9]`.
- [ ] `plot_digit()` y `plot_grid()` funcionan con datos sintéticos.
- [ ] `src/data/augmentation.py` funciona usando solo NumPy y Pillow.
- [ ] No se usan frameworks prohibidos.
- [ ] No se suben los datos pesados al repositorio.

---

## 4. Integrante 2 — Red neuronal y entrenamiento

### 4.1 Archivos bajo su responsabilidad

```text
src/neural_network/model.py
src/neural_network/activations.py
src/neural_network/loss.py
src/neural_network/backpropagation.py
src/neural_network/optimizer.py
src/training/train.py
models/                   (escritura del modelo entrenado)
```

### 4.2 Objetivo

Implementar desde cero una red neuronal `784 -> H -> 10`, entrenarla con MNIST (normalizando su geometría y aplicando data augmentation) y guardar sus parámetros en `models/modelo_entrenado_mnist.npz`.

### 4.3 Tareas

1. **Implementar activaciones.**
   - `relu`, `relu_derivative`, `sigmoid`, `sigmoid_derivative`.
   - `softmax` numéricamente estable por filas.
   - `get_activation(name)`.

2. **Implementar la pérdida.**
   - `cross_entropy(y_true, y_pred, epsilon=1e-12)`.
   - `cross_entropy_gradient(y_true, y_pred)` ya promediado por lote.
   - Documentar que `y_true` es one-hot.

3. **Implementar el modelo.**
   - Clase `NeuralNetwork`.
   - Pesos `W1 (784, H)`, `b1 (H,)`, `W2 (H, 10)`, `b2 (10,)`.
   - Inicialización reproducible con `seed`.
   - `forward(x, return_cache=False)`.
   - `predict(x)` con etiquetas `0..9`.
   - `predict_proba(x)`.
   - `save()` y `NeuralNetwork.load()` en `.npz`.

4. **Implementar backpropagation.**
   - `backward(model, x, y_true, cache=None)`.
   - Devolver `{"W1", "b1", "W2", "b2"}` con las formas correctas.
   - Usar el gradiente de Cross-Entropy ya promediado.

5. **Implementar el optimizador.**
   - Clase `SGD(learning_rate=0.1)`.
   - `step(model, gradients)` actualiza in-place.

6. **Implementar el entrenamiento.**
   - `train(model, x_train, y_train, epochs=10, batch_size=64, learning_rate=0.1, seed=None, verbose=True)` (el valor por defecto de `train()` sigue siendo 10).
   - One-hot interno.
   - Mezcla reproducible por época.
   - Mini-lotes.
   - Historial `{"loss": [...], "accuracy": [...]}`.
   - `main()` normaliza la geometría de MNIST, genera el dataset aumentado (60.000 → 120.000 muestras), entrena 20 épocas y guarda en `models/modelo_entrenado_mnist.npz` (acepta `--output` para otra ruta).

7. **Validar numéricamente.**
   - Gradientes con diferencias finitas en un lote pequeño.
   - `forward` produce probabilidades que suman 1.
   - El modelo sobreajusta un subconjunto muy pequeño (prueba de sanidad).
   - `save`/`load` reconstruyen el mismo modelo.

8. **Crear pruebas en `tests/`.**
   - Formas de parámetros.
   - Forward y softmax.
   - Backprop con datos sintéticos.
   - Actualización de SGD.
   - Persistencia `.npz` con `allow_pickle=False`.

### 4.4 Dependencias

- Necesita de Integrante 1: `load_mnist()` y el formato de datos.
- Puede avanzar con datos sintéticos mientras el dataset no esté listo.
- Entrega a Integrante 3: `models/modelo_entrenado_mnist.npz` y la clase `NeuralNetwork`.

### 4.5 Criterios de aceptación

- [ ] La arquitectura es `784 -> H -> 10`.
- [ ] Forward propagation correcto.
- [ ] Cross-Entropy estable.
- [ ] Backpropagation devuelve las 4 claves.
- [ ] SGD actualiza pesos y sesgos.
- [ ] `train()` reduce la pérdida en un subconjunto pequeño.
- [ ] `main()` entrena 20 épocas con data augmentation y guarda `models/modelo_entrenado_mnist.npz`.
- [ ] `models/model.npz` se guarda y se carga sin `pickle`; el artefacto entregado `models/modelo_entrenado_mnist.npz` existe y se carga correctamente.
- [ ] `predict()` devuelve dígitos `0..9`.
- [ ] No se usan frameworks prohibidos.

---

## 5. Integrante 3 — Evaluación e interfaz

### 5.1 Archivos bajo su responsabilidad

```text
src/evaluation/evaluate.py
src/interface/app.py
results/                  (métricas y gráficas)
```

### 5.2 Objetivo

Medir el rendimiento del modelo entrenado y ofrecer una interfaz gráfica que permita dibujar un dígito y obtener una predicción usando el modelo existente.

### 5.3 Tareas

1. **Implementar evaluación.**
   - `confusion_matrix(y_true, y_pred, num_classes=10)`.
   - `evaluate(model, x_test, y_test)` con accuracy, matriz, predicciones y precisión/recall/F1 por clase.
   - `main(model_path="models/modelo_entrenado_mnist.npz", data_dir="data", results_dir="results")`.
   - Guardar `results/evaluation.txt`, `results/confusion_matrix.png` y ejemplos de aciertos/errores.
   - No reentrenar el modelo.

2. **Implementar la interfaz Tkinter.**
   - Ventana principal.
   - Lienzo para dibujar con el mouse.
   - Botón **Predecir**.
   - Botón **Limpiar**.
   - Etiqueta para mostrar el dígito, la confianza y las probabilidades de las 10 clases.
   - Manejo de errores si el modelo no existe o el lienzo está vacío.

3. **Implementar `preprocess_canvas`.**
   - Convertir a escala de grises.
   - Invertir si es necesario.
   - Recortar el trazo.
   - Redimensionar conservando proporción a `20 x 20`.
   - Centrar en un lienzo negro de `28 x 28`.
   - Normalizar a `[0, 1]`.
   - Aplanar a `(784,)`.

4. **Conectar interfaz y modelo.**
   - Cargar el modelo con `NeuralNetwork.load()`.
   - Usar `model.predict_proba()` (o `model.predict()`) sobre el vector `(784,)`.
   - No implementar capas ni forward en `app.py`.

5. **Crear pruebas.**
   - `confusion_matrix` con un caso pequeño conocido.
   - `evaluate` con un modelo simulado o datos sintéticos.
   - `preprocess_canvas` con una imagen sintética.
   - La interfaz no se prueba necesariamente en CI; se valida manualmente.

### 5.4 Dependencias

- Necesita de Integrante 2: `NeuralNetwork` y `models/modelo_entrenado_mnist.npz`.
- Necesita de Integrante 1: datos de prueba y posiblemente utilidades de visualización.
- Puede avanzar con un `.npz` de prueba o un modelo simulado mientras el entrenamiento real no esté listo.

### 5.5 Criterios de aceptación

- [ ] `evaluate()` calcula accuracy y matriz de confusión.
- [ ] `evaluate()` incluye precisión, recall y F1 por clase.
- [ ] La matriz es `(10, 10)` con filas = real y columnas = predicho.
- [ ] `main()` genera el reporte, la matriz y ejemplos de aciertos/errores en `results/`.
- [ ] La interfaz permite dibujar, limpiar y predecir.
- [ ] La interfaz muestra las probabilidades de las 10 clases.
- [ ] `preprocess_canvas()` devuelve `(784,)` en `[0, 1]`.
- [ ] La predicción se obtiene del modelo cargado, no de lógica duplicada.
- [ ] Se informa al usuario si falta el modelo o el lienzo está vacío.
- [ ] No se usan frameworks prohibidos.

---

## 6. Hitos de integración

| Hito | Contenido | Responsable principal | Depende de |
|---|---|---|---|
| H1 | Contrato y estructura de archivos | Todo el grupo | Nada |
| H2 | `load_mnist()` validado | Integrante 1 | H1 |
| H3 | Forward + activaciones + pérdida | Integrante 2 | H1 |
| H4 | Backprop + SGD + entrenamiento | Integrante 2 | H3 |
| H5 | Modelo entregado en `models/modelo_entrenado_mnist.npz` | Integrante 2 | H2, H4 |
| H6 | Evaluación y matriz de confusión | Integrante 3 | H5 |
| H7 | Interfaz conectada al modelo | Integrante 3 | H5 |
| H8 | Integración final y pruebas completas | Todo el grupo | H2–H7 |

### Orden recomendado

1. H1: revisar y aceptar el contrato.
2. H2 y H3 en paralelo.
3. H4 y H5.
4. H6 y H7 en paralelo.
5. H8: integración, documentación y presentación.

---

## 7. Reglas de coordinación

1. **Cada integrante trabaja solo en sus archivos.** Los cambios en archivos ajenos se solicitan al responsable.
2. **No cambiar firmas públicas** sin actualizar `docs/CONTRATO_INTEGRACION.md`.
3. **No duplicar la red neuronal** en evaluación o interfaz.
4. **No usar TensorFlow, Keras ni PyTorch.**
5. **No descargar MNIST ni entrenar modelos completos** durante la fase de planificación.
6. **No hacer commits ni cambios de ramas** como parte de esta planificación; el flujo de Git se acuerda aparte.
7. **Usar semillas fijas** en pruebas y ejemplos.
8. **Mantener los datos pesados y `.venv/` fuera de Git.** Coordinar `.gitignore`.
9. **Documentar cualquier decisión nueva** en el contrato o en este plan.
10. **Avisar bloqueos de integración** en cuanto aparezcan, sin esperar a la entrega final.

---

## 8. Riesgos y mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Formas de datos inconsistentes | Errores en cadena | Validar `(N, 784)` y etiquetas `0..9` en cada frontera |
| Gradiente mal promediado | Entrenamiento inestable | Gradiente de pérdida ya dividido por `N`; documentado |
| El dibujo de Tkinter no se parece a MNIST | Predicciones malas en la GUI | Invertir, recortar, escalar a 20x20 y centrar en 28x28 |
| Modelo no guardado o ruta incorrecta | Evaluación e interfaz fallan | Artefacto único `models/modelo_entrenado_mnist.npz` para evaluación/interfaz y error claro |
| Entrenamiento lento en Python puro | Retraso del equipo | Empezar con subconjuntos pequeños y vectorizar con NumPy |
| `.venv/` o datos pesados en Git | Repositorio inflado | Acordar `.gitignore` antes de commits |
| Cambios de firma sin aviso | Bloqueos entre integrantes | Contrato escrito y revisión en cada hito |
| Uso accidental de frameworks prohibidos | Incumplimiento académico | Revisión de imports en cada entrega |

---

## 9. Definition of Done del proyecto

El proyecto se considera terminado cuando:

- [ ] `load_mnist()` entrega los 4 arreglos con formas y rangos correctos.
- [ ] La red `784 -> H -> 10` entrena y mejora respecto a una línea base.
- [ ] `models/modelo_entrenado_mnist.npz` existe y se carga con `allow_pickle=False`.
- [ ] `evaluate()` reporta accuracy y matriz de confusión.
- [ ] La interfaz permite dibujar, limpiar y predecir.
- [ ] La predicción de la interfaz usa el modelo entrenado.
- [ ] Las pruebas básicas pasan.
- [ ] No hay imports de TensorFlow, Keras ni PyTorch.
- [ ] La documentación está actualizada.
- [ ] El repositorio no contiene `.venv/`, datos pesados ni modelos generados innecesarios.

---

## 10. Archivos de apoyo ya creados

Los siguientes archivos existen como **stubs sin lógica** para fijar el contrato:

```text
src/data/dataset.py
src/utils/visualization.py
src/neural_network/model.py
src/neural_network/activations.py
src/neural_network/loss.py
src/neural_network/backpropagation.py
src/neural_network/optimizer.py
src/training/train.py
src/evaluation/evaluate.py
src/interface/app.py
```

Cada stub contiene docstrings, firmas y `NotImplementedError`. No contienen implementación de la red ni del entrenamiento.

Los archivos `__init__.py` de los paquetes están vacíos y solo permiten importaciones limpias desde la raíz del repositorio.

**Forma recomendada de ejecutar módulos desde la raíz:**

```bash
python -m src.training.train
python -m src.evaluation.evaluate
python -m src.interface.app
```

No ejecutar los archivos con rutas directas como `python src/training/train.py`, porque las importaciones absolutas `src.*` requieren que la raíz del repositorio esté en `sys.path`.

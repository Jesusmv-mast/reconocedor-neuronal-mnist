# Reconocedor Neuronal de Dígitos Manuscritos

Red neuronal densa implementada **desde cero con NumPy** para reconocer dígitos
manuscritos del 0 al 9. El proyecto incluye entrenamiento, evaluación, interfaz de
escritorio y una demo web que ejecuta el modelo real en el navegador.

[Demo web](https://jesusmv-mast.github.io/reconocedor-neuronal-mnist/) ·
[Repositorio](https://github.com/Jesusmv-mast/reconocedor-neuronal-mnist) ·
[Documentación](docs/)

![Vista previa de la página web](docs/assets/preview.png)

---

## Tabla de contenido

- [Descripción](#descripción)
- [Características](#características)
- [Resultados](#resultados)
- [Arquitectura](#arquitectura)
- [Stack tecnológico](#stack-tecnológico)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Instalación](#instalación)
- [Uso](#uso)
  - [Demo web](#demo-web)
  - [Interfaz de escritorio](#interfaz-de-escritorio)
  - [Entrenamiento](#entrenamiento)
  - [Evaluación](#evaluación)
  - [Pruebas automáticas](#pruebas-automáticas)
- [Dataset y preprocesamiento](#dataset-y-preprocesamiento)
- [El problema del domain gap](#el-problema-del-domain-gap)
- [Documentación adicional](#documentación-adicional)
- [Equipo](#equipo)

---

## Descripción

El usuario dibuja un dígito en un lienzo y el sistema lo clasifica del 0 al 9. La red
recibe una imagen de **28×28 píxeles** aplanada a **784 valores**, la procesa en una capa
oculta de **128 neuronas** y devuelve **10 probabilidades**, una por cada dígito.

La idea central del proyecto es que **todo el modelo está implementado a mano**:
capas, activación ReLU, Softmax, Cross-Entropy, backpropagation y SGD. No se usan
TensorFlow, Keras ni PyTorch. La única dependencia de machine learning es
`scikit-learn`, y se utiliza únicamente para descargar el dataset MNIST.

Además de entrenar el modelo, el proyecto resuelve un problema real: la diferencia
entre las imágenes de MNIST y los dibujos que hace una persona en la interfaz. Esa
diferencia se conoce como **domain gap** o **domain shift**.

---

## Características

- Red neuronal densa `784 → 128 → 10` implementada con NumPy.
- Forward pass con ReLU y Softmax.
- Backpropagation con gradiente de Softmax + Cross-Entropy.
- Entrenamiento con SGD, mini-lotes y semilla reproducible.
- Normalización geométrica de las imágenes para reducir el domain gap.
- Aumento de datos con rotación, desplazamiento, zoom y grosor.
- Interfaz gráfica en Tkinter para dibujar y predecir.
- Demo web que ejecuta el modelo real en el navegador.
- Evaluación con exactitud, matriz de confusión y métricas por clase.
- 79 pruebas automáticas.
- Materiales de exposición, tríptico y guion de diapositivas en `docs/`.

---

## Resultados

| Métrica | Resultado |
|---|---:|
| Exactitud en test crudo de MNIST | **97,29 %** |
| Exactitud en test normalizado | **98,01 %** |
| Dibujos reales acertados | **42/42** |
| Incluyendo el dibujo adicional | **43/43** |
| Pruebas automáticas | **79** |
| Parámetros del modelo | **101.770** |

> **Importante:** el **98,01 %** corresponde al test de MNIST pasado por el mismo
> preprocesamiento determinista que usa la interfaz. No es la exactitud sobre dibujos
> reales. La prueba cualitativa con dibujos reales es **42/42**. El número oficial del
> reporte es **97,29 %** sobre el test crudo.

### El modelo anterior y el actual

| Modelo | Test crudo | Test normalizado |
|---|---:|---:|
| Modelo anterior | 97,67 % | 83,96 % |
| Modelo actual | 97,29 % | **98,01 %** |

La caída del modelo anterior de **97,67 % a 83,96 %** al normalizar el test demuestra
el domain gap: el problema no era la capacidad de la red, sino la diferencia de
geometría entre entrenamiento e inferencia.

---

## Arquitectura

```text
Entrada          Capa oculta         Salida
784 píxeles  →   128 neuronas   →    10 dígitos
```

- **Entrada:** 28×28 = 784 valores en el rango `[0, 1]`.
- **Capa oculta:** 128 neuronas con activación **ReLU**.
- **Salida:** 10 neuronas con **Softmax**.
- **Inicialización:** He para ReLU, semilla fija `42`.
- **Pérdida:** Cross-Entropy.
- **Optimizador:** SGD con tasa de aprendizaje `0.1`.

### Conteo de parámetros

```text
W1: 784 × 128 = 100.352
b1:             128
W2: 128 × 10  =   1.280
b2:              10
──────────────────────
Total         = 101.770
```

### Hiperparámetros de entrenamiento

| Parámetro | Valor |
|---|---:|
| Épocas | 20 |
| Tamaño de lote | 64 |
| Tasa de aprendizaje | 0,1 |
| Semilla | 42 |
| Imágenes de entrenamiento | 120.000 |
| Iteraciones por época | 1.875 |
| Actualizaciones totales | 37.500 |
| Pérdida | 0,6393 → 0,1120 |
| Cross-Entropy final | 0,1062 |

---

## Stack tecnológico

| Herramienta | Uso |
|---|---|
| **Python** | Lenguaje principal |
| **NumPy** | Matrices, álgebra lineal, red neuronal y gradientes |
| **Pillow** | Carga, recorte, escalado y conversión de imágenes |
| **Tkinter** | Interfaz gráfica de escritorio |
| **Matplotlib** | Gráficas y matriz de confusión |
| **scikit-learn** | Solo `fetch_openml` para descargar MNIST |
| **HTML / CSS / JavaScript** | Página web y demo interactivo |

Sin TensorFlow, sin Keras y sin PyTorch.

---

## Estructura del proyecto

```text
reconocedor-neuronal-mnist/
├── src/
│   ├── data/              Carga de MNIST y aumento de datos
│   ├── neural_network/    Modelo, activaciones, pérdida, backprop y SGD
│   ├── training/          Bucle de entrenamiento
│   ├── evaluation/        Métricas, matriz de confusión y reportes
│   ├── interface/         Interfaz Tkinter
│   └── utils/             Utilidades de visualización
├── tests/                 79 pruebas automáticas
├── docs/                  Página web, demo y materiales de exposición
│   ├── index.html
│   ├── styles.css
│   ├── script.js
│   ├── inference.js
│   ├── model_weights.js   Pesos exportados para la demo web
│   └── assets/
├── tools/
│   └── export_web_weights.py
├── models/                Modelos entrenados (no versionados)
├── results/               Reportes y gráficas generadas (no versionados)
├── data/                  Caché de MNIST (no versionada)
└── requirements.txt
```

> `models/*.npz`, `results/` y `data/` están en `.gitignore`. El repositorio no
> incluye el modelo entrenado ni el dataset. La demo web sí incluye los pesos
> exportados en `docs/model_weights.js`, por eso funciona sin el archivo `.npz`.

---

## Instalación

### Requisitos

- Python **3.10 o superior** (probado con Python 3.14.7).
- Tkinter incluido en la instalación estándar de Python.
- Conexión a internet la primera vez, para descargar MNIST.

### Crear el entorno virtual e instalar dependencias

En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

En Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Uso

### Demo web

La demo está publicada en:

```text
https://jesusmv-mast.github.io/reconocedor-neuronal-mnist/
```

También se puede ejecutar localmente:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --directory docs
```

Abre `http://localhost:8000` y dibuja un dígito.

La demo ejecuta el **forward pass real** en JavaScript usando los pesos de
`docs/model_weights.js`. No necesita servidor ni Python para predecir.

Si vuelves a entrenar el modelo, regenera los pesos web con:

```powershell
.\.venv\Scripts\python.exe tools\export_web_weights.py
```

### Interfaz de escritorio

```powershell
.\.venv\Scripts\python.exe -m src.interface.app
```

La interfaz carga por defecto:

```text
models/modelo_entrenado_mnist.npz
```

Si el modelo no existe, primero entrénalo con el comando de la siguiente sección.

### Entrenamiento

```powershell
.\.venv\Scripts\python.exe -m src.training.train
```

El entrenamiento:

1. Descarga MNIST si no está en caché.
2. Normaliza la geometría de las imágenes.
3. Genera 120.000 imágenes aumentadas.
4. Entrena durante 20 épocas.
5. Guarda el modelo en `models/modelo_entrenado_mnist.npz`.

Para indicar otra ruta de salida:

```powershell
.\.venv\Scripts\python.exe -m src.training.train --output models/mi_modelo.npz
```

### Evaluación

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate
```

La evaluación genera en `results/`:

- `evaluation.txt`: exactitud, métricas por clase y matriz de confusión.
- `confusion_matrix.png`: mapa de calor de la matriz.
- `correct_examples.png`: ejemplos correctos.
- `incorrect_examples.png`: ejemplos incorrectos.

### Pruebas automáticas

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Resultado esperado:

```text
Ran 79 tests
OK
```

Las pruebas no descargan MNIST ni entrenan el modelo completo: usan datos sintéticos
pequeños y semillas fijas.

---

## Dataset y preprocesamiento

### MNIST

- 70.000 imágenes de dígitos manuscritos.
- 60.000 para entrenamiento.
- 10.000 para prueba.
- Cada imagen es de 28×28 píxeles en escala de grises.
- Los píxeles se normalizan de `[0, 255]` a `[0, 1]`.
- Cada imagen se aplana a un vector de 784 valores.

El conjunto de prueba se mantiene aislado: solo se usa para evaluar, nunca para
entrenar ni para ajustar hiperparámetros.

### Preprocesamiento del dibujo

1. Convertir a escala de grises.
2. Detectar el fondo y invertir si es claro.
3. Recortar el rectángulo mínimo que contiene el trazo.
4. Escalar el lado más largo a 20 píxeles, conservando la proporción.
5. Centrar el dígito en un lienzo negro de 28×28.
6. Normalizar a `[0, 1]` y aplanar a 784 valores.

El entrenamiento aplica exactamente la misma geometría a MNIST mediante
`normalize_geometry`. Ese es el "espejo" que reduce el domain gap.

---

## El problema del domain gap

**Síntoma:** el modelo funcionaba bien con MNIST, pero fallaba con los dibujos de la
interfaz.

**Causa:** MNIST tiene dígitos centrados, con trazo relativamente fino y tamaño
estandarizado. Un dibujo real puede estar desplazado, ser más grueso, tener otro
tamaño o estar sobre fondo blanco. La red aprendía una geometría y recibía otra.

**Solución:**

1. **Normalizar la geometría del entrenamiento** igual que la del dibujo.
2. **Aumentar los datos** con rotaciones, desplazamientos, zoom y cambios de grosor.

**Resultado:** el modelo actual mantiene **97,29 %** en test crudo y alcanza
**98,01 %** en test normalizado; además acierta **42/42** dibujos reales.

---

## Documentación adicional

- [P1 — Contexto y datos](docs/P1_Contexto_Datos_Explicacion.md)
- [P2 — Modelo](docs/P2_Modelo_Explicacion.md)
- [P2 — Guion de exposición](docs/P2_Guion_Exposicion.md)
- [P3 — Dominio y resultados](docs/P3_Dominio_Resultados_Explicacion.md)
- [Contenido del tríptico](docs/Triptico_Contenido.md)
- [Guion de diapositivas](docs/Guion_Diapositivas.md)
- [Documentación de la página web](docs/WEB_README.md)

---

## Equipo

| Integrante | Carrera |
|---|---|
| Luis Eduardo Vargas Pantoja | Informática |
| Charles Jesús Morales Velasco | Sistemas |
| Miguel Ruiz Loayza | Informática |

**Tutor:** Ing. Juan Carlos Peinado Pereira

**Universidad:** Universidad Autónoma Gabriel René Moreno  
**Materia:** Estructura de Datos II  
**Gestión:** 2026

---

## Repositorio y demo

- **Código:** https://github.com/Jesusmv-mast/reconocedor-neuronal-mnist
- **Demo web:** https://jesusmv-mast.github.io/reconocedor-neuronal-mnist/

Proyecto académico desarrollado para la materia **Estructura de Datos II** de la
Universidad Autónoma Gabriel René Moreno.

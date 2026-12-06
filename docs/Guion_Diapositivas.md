# Guion de diapositivas — Reconocedor Neuronal de Dígitos Manuscritos

Material de apoyo para armar una presentación nueva. Está pensado para una
exposición de **12 a 15 minutos**, con opción de versión corta de 10 diapositivas.

---

## 1. Datos para la portada

### Texto principal

**Título:**
Reconocedor Neuronal de Dígitos Manuscritos

**Subtítulo:**
Una red neuronal implementada desde cero con NumPy

**Universidad:**
Universidad Autónoma Gabriel René Moreno

**Materia:**
Estructura de Datos II

**Equipo:**

- Luis Eduardo Vargas Pantoja — Informática
- Charles Jesús Morales Velasco — Sistemas
- Miguel Ruiz Loayza — Informática

**Tutor:**
Ing. Juan Carlos Peinado Pereira

**Gestión:**
2026

**Repositorio:**
`https://github.com/Jesusmv-mast/reconocedor-neuronal-mnist`

### Distribución sugerida de la portada

```text
┌──────────────────────────────────────────────────────────────┐
│  UAGRM · ESTRUCTURA DE DATOS II                   2026      │
│                                                              │
│  Reconocedor Neuronal                                        │
│  de Dígitos Manuscritos                                      │
│  Una red implementada desde cero con NumPy                   │
│                                                              │
│  Equipo:                                                     │
│  Luis Eduardo Vargas Pantoja — Informática                   │
│  Charles Jesús Morales Velasco — Sistemas                    │
│  Miguel Ruiz Loayza — Informática                            │
│                                                              │
│  Tutor: Ing. Juan Carlos Peinado Pereira                     │
│                                                              │
│  [QR pequeño]   github.com/Jesusmv-mast/reconocedor-...      │
└──────────────────────────────────────────────────────────────┘
```

**Visual sugerido:** fondo oscuro lila, una cuadrícula de 28×28 píxeles y una
red de nodos conectados. El QR puede ir abajo a la derecha, pequeño, y repetirse
grande en la diapositiva final.

---

## 2. Orden recomendado — 16 diapositivas

### Diapositiva 1 — Portada

**Texto en pantalla**

- Reconocedor Neuronal de Dígitos Manuscritos
- Una red neuronal desde cero con NumPy
- UAGRM · Estructura de Datos II · 2026
- Nombres del equipo y tutor
- Repositorio y QR

**Visual:** portada limpia, con el título grande y los nombres en dos columnas o
en una lista corta. No llenar de texto.

**Qué decir:**
"Presentamos un reconocedor de dígitos manuscritos: el usuario dibuja un número
y una red neuronal implementada completamente desde cero con NumPy lo clasifica
del 0 al 9."

---

### Diapositiva 2 — El reto

**Texto en pantalla**

- El usuario dibuja un dígito en un lienzo.
- El sistema debe reconocerlo del 0 al 9.
- No basta con acertar en MNIST: tiene que funcionar con dibujos reales.
- Además, la red debe estar hecha desde cero, sin frameworks.

**Visual:** a la izquierda, un dibujo tosco de un "7"; a la derecha, la predicción
`7 — 98,2 %`. Fondo con cuadrícula.

**Qué decir:**
"El reto tiene dos partes. La primera es clasificar dígitos. La segunda es que
funcione con dibujos hechos por una persona, que no se parecen del todo a las
imágenes de MNIST."

---

### Diapositiva 3 — Objetivos

**Texto en pantalla**

**Objetivo general**
- Implementar y evaluar un reconocedor de dígitos manuscritos desde cero.

**Objetivos específicos**
- Cargar y preprocesar MNIST.
- Construir una red 784 → 128 → 10.
- Implementar forward, backpropagation y SGD.
- Crear una interfaz para dibujar y predecir.
- Resolver la diferencia entre MNIST y los dibujos reales.
- Verificar el sistema con pruebas automáticas.

**Visual:** lista corta con íconos o checks. No más de seis puntos.

**Qué decir:**
"No solo queríamos que el modelo predijera: queríamos entender y controlar cada
operación, y comprobar que funcionara en un caso real."

---

### Diapositiva 4 — Desde cero: stack y organización

**Texto en pantalla**

- **NumPy:** toda la red, las matrices y los gradientes.
- **Pillow:** imágenes, recorte, escalado y conversión.
- **Tkinter:** interfaz gráfica.
- **Matplotlib:** gráficas y matriz de confusión.
- **scikit-learn:** solo para descargar MNIST.

**Sin TensorFlow, sin Keras, sin PyTorch.**

**Visual:** logos pequeños de las herramientas y un árbol simplificado:

```text
src/
├── data/            carga y aumento
├── neural_network/  modelo, ReLU, softmax, pérdida, backprop
├── training/        bucle de entrenamiento
├── evaluation/      métricas y gráficas
└── interface/       ventana Tkinter
```

**Qué decir:**
"La única dependencia de machine learning es scikit-learn, y se usa únicamente
para bajar el dataset. La red está implementada a mano con NumPy."

---

### Diapositiva 5 — Datos y preprocesamiento

**Texto en pantalla**

**MNIST**
- 70.000 imágenes de 28×28 píxeles.
- 60.000 para entrenamiento.
- 10.000 para prueba.
- Cada imagen se aplana a 784 valores entre 0 y 1.

**Preprocesamiento del dibujo**
1. Escala de grises.
2. Invertir si el fondo es claro.
3. Recortar el trazo.
4. Escalar el lado más largo a 20 píxeles.
5. Centrar en un lienzo de 28×28.
6. Aplanar a 784 valores.

**Visual:** pipeline horizontal con seis miniaturas: dibujo original → grises →
recorte → 20 px → centrado → vector.

**Qué decir:**
"El preprocesamiento es el puente entre lo que dibuja una persona y lo que la red
aprendió a ver. Sin este paso, el modelo recibiría datos con otra geometría."

---

### Diapositiva 6 — La arquitectura

**Texto en pantalla**

```text
Entrada        Capa oculta        Salida
784            128                10
píxeles        neuronas           dígitos 0–9
```

- Activación oculta: **ReLU**.
- Salida: **Softmax**.
- Inicialización: **He**, semilla fija 42.
- Total: **101.770 parámetros**.

**Desglose**
```text
784 × 128 = 100.352   (W1)
      128 =     128   (b1)
128 × 10  =   1.280   (W2)
       10 =      10   (b2)
Total     = 101.770
```

**Visual:** diagrama de tres columnas con nodos. La capa oculta debe verse más
densa. Poner los números grandes.

**Qué decir:**
"La red tiene una sola capa oculta. No es una red enorme: con 101.770 parámetros
ya puede aprender patrones útiles, y sigue siendo completamente explicable."

---

### Diapositiva 7 — Forward pass: de píxeles a probabilidades

**Texto en pantalla**

```text
z1 = X · W1 + b1
a1 = ReLU(z1)

z2 = a1 · W2 + b2
ŷ  = Softmax(z2)
```

- `X`: lote de imágenes, forma `(N, 784)`.
- `a1`: activaciones ocultas, forma `(N, 128)`.
- `ŷ`: probabilidades, forma `(N, 10)`.
- Se guarda una **caché** con los valores intermedios.

**Visual:** flujo de matrices con formas:

```text
(64, 784) → (64, 128) → (64, 10)
```

**Qué decir:**
"El forward transforma la imagen en diez probabilidades. ReLU permite aprender
relaciones no lineales y Softmax convierte los valores finales en una
distribución que suma uno."

---

### Diapositiva 8 — Backpropagation: cómo aprende

**Texto en pantalla**

```text
dZ2 = (ŷ − y) / N

dW2 = a1ᵀ · dZ2
db2 = suma(dZ2)

dA1 = dZ2 · W2ᵀ
dZ1 = dA1 ⊙ ReLU'(z1)
dW1 = Xᵀ · dZ1
db1 = suma(dZ1)
```

- El error se reparte desde la salida hacia la entrada.
- La derivada de ReLU filtra el gradiente.
- El `/N` se aplica **una sola vez**.
- Se valida con **diferencias finitas**.

**Visual:** cadena de bloques de derecha a izquierda: salida → capa oculta →
entrada, con flechas y los gradientes.

**Qué decir:**
"Backpropagation calcula cuánto contribuyó cada peso al error. La combinación de
Softmax con Cross-Entropy simplifica la derivada a una resta, y la prueba de
diferencias finitas confirma que los gradientes están bien calculados."

---

### Diapositiva 9 — Entrenamiento con SGD

**Texto en pantalla**

**Ciclo por lote**
1. Forward.
2. Pérdida Cross-Entropy.
3. Backward.
4. Actualización: `W ← W − α · dW`.

**Configuración**
- 20 épocas.
- Lotes de 64.
- Tasa de aprendizaje: 0,1.
- Semilla: 42.
- 120.000 imágenes aumentadas.

**Números**
- 1.875 iteraciones por época.
- 37.500 actualizaciones de pesos.
- Pérdida: **0,6393 → 0,1120**.
- Cross-Entropy final: **0,1062**.

**Visual:** curva de pérdida descendente y un diagrama del ciclo.

**Qué decir:**
"El entrenamiento repite el mismo ciclo sobre mini-lotes. Con 20 épocas la
pérdida baja de 0,64 a 0,11; el modelo queda listo y no necesita entrenar
durante horas."

---

### Diapositiva 10 — El hallazgo: domain gap

**Texto en pantalla**

**El problema**
- El modelo acertaba mucho en MNIST.
- Pero fallaba con los dibujos de la interfaz.
- No era un error de código: era un cambio de geometría.

**Evidencia**

| Modelo | Test crudo | Test normalizado |
|---|---:|---:|
| Anterior (v1) | 97,67 % | **83,96 %** |
| Actual (v3) | 97,29 % | **98,01 %** |

- Dibujos reales: **31/42 → 42/42**.

**Visual:** dos imágenes lado a lado: un dígito de MNIST centrado y fino, y un
dibujo grueso, torcido y desplazado. Poner la caída de 97,67 % a 83,96 % en grande.

**Qué decir:**
"Este fue el problema más interesante. El modelo anterior perdía casi 14 puntos
solo por cambiar la geometría del test. Eso demuestra que el problema no era la
red, sino la diferencia entre los datos de entrenamiento y los datos reales."

---

### Diapositiva 11 — La solución: misma geometría + aumento

**Texto en pantalla**

**1. Normalizar la geometría**
- Aplicar a MNIST el mismo pipeline que al dibujo:
  recortar, escalar a 20 px y centrar en 28×28.

**2. Aumentar los datos**
- Rotación: ±15°, probabilidad 0,70.
- Desplazamiento: ±3 px, probabilidad 0,70.
- Zoom: 0,85×–1,15×, probabilidad 0,60.
- Grosor: filtros 3×3, probabilidad 0,45.
- 60.000 → **120.000** imágenes de entrenamiento.

**Visual:** una imagen original y cuatro variaciones aumentadas. Mostrar el
"espejo" entre preprocesamiento de la interfaz y entrenamiento.

**Qué decir:**
"La solución fue entrenar con la misma geometría que usa la interfaz y añadir
variaciones parecidas a las que hace una persona al dibujar."

---

### Diapositiva 12 — Resultados

**Texto en pantalla**

**Cifras principales**

- **98,01 %** en test normalizado.
- **97,29 %** en test crudo (reporte oficial).
- **42/42** dibujos reales acertados.
- **43/43** incluyendo el dibujo adicional.
- **79** pruebas automáticas.

**Aclaración importante**
- El 98,01 % usa el mismo preprocesamiento determinista de producción.
- No usa etiquetas.
- No reentrena.
- No elige casos favorables.

**Visual:** cuatro tarjetas grandes con los números. Abajo, una nota pequeña con
la aclaración.

**Qué decir:**
"El número más conservador es 97,29 %. El 98,01 % representa mejor el uso real,
porque el dibujo del usuario siempre pasa por esa misma normalización. Y en la
prueba cualitativa, el modelo actual acierta los 42 dibujos."

---

### Diapositiva 13 — Errores y análisis

**Texto en pantalla**

**Matriz de confusión**
- La diagonal son los aciertos.
- La clase más difícil: **9** (F1 ≈ 0,9465).
- Confusiones principales:
  - 9 → 7: 28 casos.
  - 9 → 4: 13 casos.
  - 9 → 5: 11 casos.
  - 3 → 5: 11 casos.
  - 3 → 2: 10 casos.

**Qué significa**
- Los errores ocurren entre formas parecidas.
- No es un fallo aleatorio: es una limitación de la forma del trazo.

**Visual:** `results/confusion_matrix.png` o una versión simplificada con la
diagonal resaltada.

**Qué decir:**
"El modelo no falla al azar. Confunde dígitos que se parecen cuando se escriben
rápido, sobre todo el 9 con el 7 y el 4. Eso es coherente con la forma de los
números."

---

### Diapositiva 14 — Demo e interfaz

**Texto en pantalla**

**Interfaz de escritorio**
- Lienzo de 280×280.
- Pincel grueso.
- Predicción, confianza y barras por dígito.

**Demo web**
- El mismo modelo real corre en el navegador.
- Forward pass implementado en JavaScript.
- Pesos exportados desde el archivo `.npz`.
- URL y QR del proyecto.

**Visual:** captura de la interfaz de Tkinter y captura del demo web. Si se
presenta en vivo, dejar esta diapositiva como respaldo.

**Qué decir:**
"El modelo no se queda en un cuaderno: está conectado a una interfaz donde se
puede dibujar y ver la predicción. La versión web ejecuta el modelo real en el
navegador, sin servidor."

---

### Diapositiva 15 — Conclusiones, limitaciones y futuro

**Texto en pantalla**

**Conclusiones**
- Se puede construir una red funcional desde cero con NumPy.
- La geometría de los datos importa tanto como la arquitectura.
- Normalizar + aumentar resolvió el domain gap.
- Las pruebas y la semilla fija hacen el proyecto reproducible.

**Limitaciones**
- Es una red densa, no convolucional.
- El 9 sigue siendo el dígito más difícil.
- No está pensada para producción a gran escala.

**Trabajo futuro**
- Probar una CNN.
- Ampliar el dataset con más dibujos reales.
- Calibrar la confianza.
- Mejorar la interfaz y el despliegue.

**Visual:** dos columnas: "logros" y "siguientes pasos". No saturar.

**Qué decir:**
"El proyecto demuestra que se puede entender y construir una red neuronal sin
cajas negras. La siguiente mejora natural sería una red convolucional, pero para
el objetivo académico esta arquitectura ya cumple."

---

### Diapositiva 16 — Cierre

**Texto en pantalla**

**Gracias**

- Equipo:
  - Luis Eduardo Vargas Pantoja
  - Charles Jesús Morales Velasco
  - Miguel Ruiz Loayza
- Tutor: Ing. Juan Carlos Peinado Pereira
- Repositorio: `github.com/Jesusmv-mast/reconocedor-neuronal-mnist`
- QR grande del proyecto

**Visual:** fondo lila oscuro, QR centrado o a la derecha, nombres pequeños.

**Qué decir:**
"Gracias. El código y la página están disponibles en el repositorio y en el QR.
Quedamos atentos a sus preguntas."

---

## 3. Versión corta — 10 diapositivas

Si el tiempo es de 8 a 10 minutos, usar esta selección:

1. Portada.
2. El reto.
3. Desde cero: stack y organización.
4. Datos y preprocesamiento.
5. Arquitectura 784 → 128 → 10.
6. Forward + backpropagation en una sola diapositiva.
7. Entrenamiento con SGD.
8. Domain gap: el problema.
9. Solución + resultados.
10. Demo, conclusiones y cierre con QR.

En la versión corta, sacrificar primero los detalles de backpropagation y la
matriz de confusión; conservar siempre el domain gap y los resultados.

---

## 4. Diseño visual recomendado

- Formato **16:9**.
- Fondo principal: `#090510`.
- Lila principal: `#c4b5fd`.
- Violeta: `#8b5cf6`.
- Rosa de acento: `#f0abfc`.
- Texto: `#f5f2ff`.
- Títulos: 40–52 pt.
- Cuerpo: 20–24 pt.
- Una idea por diapositiva.
- Máximo 5 viñetas; mejor 3.
- Números grandes para los resultados: 72–96 pt.
- Capturas con borde redondeado y sombra suave.
- Mismo QR en portada y cierre.

**Regla:** la diapositiva no es el guion. El texto debe ser una pista; lo que se
explica va en la voz.

---

## 5. Datos duros para copiar rápido

| Dato | Valor |
|---|---|
| Imágenes MNIST | 70.000 |
| Entrenamiento | 60.000 |
| Prueba | 10.000 |
| Tamaño de imagen | 28×28 = 784 píxeles |
| Arquitectura | 784 → 128 → 10 |
| Parámetros | 101.770 |
| Épocas | 20 |
| Lote | 64 |
| Tasa de aprendizaje | 0,1 |
| Semilla | 42 |
| Entrenamiento aumentado | 120.000 imágenes |
| Iteraciones por época | 1.875 |
| Actualizaciones totales | 37.500 |
| Pérdida inicial | 0,6393 |
| Pérdida final de entrenamiento | 0,1120 |
| Cross-Entropy final | 0,1062 |
| Exactitud test crudo | 97,29 % |
| Exactitud test normalizado | 98,01 % |
| Dibujos reales | 42/42 |
| Con dibujo adicional | 43/43 |
| Pruebas automáticas | 79 |
| Modelo anterior, test crudo | 97,67 % |
| Modelo anterior, test normalizado | 83,96 % |
| F1 más bajo | 9 ≈ 0,9465 |

---

## 6. Preguntas probables del jurado

**¿Por qué no usaron TensorFlow o PyTorch?**
Porque el objetivo era implementar y entender el modelo desde cero. Con NumPy se
ve cada operación; un framework oculta el cálculo.

**¿scikit-learn entrena algo?**
No. Solo se usa `fetch_openml` para descargar MNIST. El entrenamiento, las capas
y los gradientes son propios.

**¿Por qué 128 neuronas?**
Es un equilibrio entre capacidad y costo. Con 128 el modelo aprende bien sin
volverse lento ni sobreajustar.

**¿Por qué ReLU?**
Es rápida y no satura en valores positivos, así que el gradiente fluye mejor que
con sigmoide.

**¿Por qué Softmax?**
Porque hay 10 clases excluyentes y Softmax entrega una distribución de
probabilidad válida.

**¿Cómo saben que el backward está bien?**
Con una prueba de diferencias finitas que compara el gradiente analítico con uno
numérico y exige coincidencia hasta cinco decimales.

**¿El 98,01 % es hacer trampa?**
No. Es el mismo modelo evaluado con el test pasado por el mismo preprocesamiento
determinista que usa la interfaz. No usa etiquetas ni reentrena.

**¿Por qué el reporte dice 97,29 %?**
Porque el reporte usa el test crudo, que es el número más conservador. El 98,01 %
usa el test normalizado y representa mejor el uso real.

**¿Qué pasa si el usuario no dibuja nada?**
El sistema detecta que no hay trazo y no llama al modelo. No se rompe.

**¿Cuál es la mayor limitación?**
Es una red densa, no convolucional, y el dígito 9 sigue siendo el más difícil.
Una CNN sería la mejora natural.

---

## 7. Reparto sugerido por partes

- **P1 — Contexto y datos:** stack, MNIST, preprocesamiento y aislamiento del test.
- **P2 — Modelo:** arquitectura, forward, backpropagation y SGD.
- **P3 — Dominio y resultados:** domain gap, normalización, aumento, resultados y errores.

La introducción, la demo y el cierre pueden quedar a cargo de quien tenga menos
carga técnica, para equilibrar los tiempos.

---

## 8. Frases clave para recordar

- "La única dependencia de machine learning es para descargar el dataset; el modelo está hecho desde cero con NumPy."
- "El conjunto de prueba nunca se toca durante el entrenamiento."
- "Entrenamos con la misma geometría con la que vamos a predecir."
- "El problema no era la red, era el formato de los datos."
- "El 97,29 % es el número conservador; el 98,01 % refleja el uso real."
- "El modelo no falla al azar: confunde formas que se parecen."

# P1 — Contexto y datos: explicación para exposición

## Introducción

Esta parte explica **con qué está construido** el proyecto y **de dónde salen los
datos**. Es la base sobre la que se apoya todo lo demás: si el stack y el preproceso no
están bien, la red neuronal más sofisticada del mundo daría resultados pobres.

El proyecto es un reconocedor de dígitos manuscritos. El usuario dibuja un número en
una ventana, el sistema lo convierte al mismo formato con el que se entrenó la red y
devuelve una predicción del 0 al 9.

---

## 03 · Stack (tecnologías usadas)

### Qué contiene el proyecto

El archivo `requirements.txt` declara solo cuatro dependencias:

```
numpy
matplotlib
pillow
scikit-learn
```

**No hay TensorFlow, no hay Keras y no hay PyTorch.** Ese es el punto central de esta
diapositiva.

### Para qué sirve cada una

- **NumPy** es el motor numérico. Aporta los arreglos multidimensionales y las
  operaciones de álgebra lineal (producto de matrices, sumas, exponenciales). Toda la
  red neuronal está hecha con NumPy: capas, activaciones, gradientes y actualización de
  pesos.
- **Matplotlib** se usa para generar gráficas, por ejemplo las curvas del entrenamiento
  o las visualizaciones de la evaluación. No interviene en el cálculo del modelo.
- **Pillow** (PIL) se usa para manejar imágenes: leer, recortar, escalar, rotar y
  convertir el dibujo del lienzo al formato de MNIST.
- **scikit-learn** se usa **solo para una cosa**: descargar el dataset MNIST con
  `fetch_openml`. No se usa para entrenar, ni para evaluar, ni para construir la red.

Tkinter, la librería de la interfaz gráfica, **no aparece en requirements** porque viene
incluida en la biblioteca estándar de Python.

### La idea que hay que transmitir

El proyecto está hecho **desde cero**, a propósito. La red neuronal no se apoya en un
framework que oculte las cuentas: cada multiplicación de matrices, cada ReLU, cada
Softmax y cada gradiente está escrito a mano. Eso permite entender y explicar
exactamente qué pasa en cada paso.

La única dependencia de aprendizaje automático es scikit-learn, y se usa únicamente para
bajar el dataset. La lógica del modelo es cien por ciento propia.

**Frase para la exposición:** "La única dependencia de machine learning es para bajar el
dataset; el modelo está implementado completamente desde cero con NumPy."

### El árbol de `src/`

El código está separado por responsabilidades:

```
src/
├── data/             carga y aumento del dataset
├── neural_network/   la red: modelo, activaciones, pérdida, backprop, optimizador
├── training/         el bucle de entrenamiento
├── evaluation/       métricas y gráficas sobre el conjunto de prueba
├── interface/        la ventana Tkinter
└── utils/            utilidades comunes
```

Esta separación es importante: cada módulo tiene una sola tarea y se puede probar por
separado. La interfaz, por ejemplo, no contiene capas ni pesos; solo carga el modelo y
llama a sus métodos públicos.

---

## 04 · Dataset

### Qué es MNIST

MNIST es un conjunto de **70.000 imágenes** de dígitos manuscritos, cada una de 28×28
píxeles en escala de grises. Está dividido en:

- **60.000 imágenes de entrenamiento**, con sus etiquetas.
- **10.000 imágenes de prueba**, con sus etiquetas.

Es el dataset clásico para aprender clasificación de imágenes: pequeño, limpio y fácil
de interpretar.

### Cómo se carga

La función principal es `load_mnist`. Su lógica es:

1. **Buscar la caché.** Si ya existe el archivo `data/mnist.npz`, lo lee directamente y
   lo devuelve. Así no se descarga el dataset cada vez que se ejecuta el programa.
2. **Si no hay caché, descargar.** Usa `fetch_openml` para traer `mnist_784`, versión 1.
   OpenML entrega las 70.000 muestras en un orden fijo: las primeras 60.000 son de
   entrenamiento y las últimas 10.000 son de prueba.
3. **Normalizar los píxeles.** Cada píxel viene como un entero entre 0 y 255. Se divide
   entre 255 para que quede en el rango **0 a 1**. Eso estabiliza el entrenamiento:
   valores muy grandes harían que las activaciones y los gradientes se dispararan.
4. **Separar entrenamiento y prueba.** Se toman las primeras 60.000 filas para
   entrenamiento y las últimas 10.000 para prueba.
5. **Guardar la caché.** El resultado se escribe en `data/mnist.npz` para la próxima
   ejecución.

### Las constantes y las formas

El código fija dos constantes: 60.000 para entrenamiento y 10.000 para prueba. Como
consecuencia, las formas de los datos son:

```
x_train: (60.000, 784)   imágenes aplanadas, valores en [0, 1]
y_train: (60.000,)       etiquetas enteras de 0 a 9

x_test:  (10.000, 784)
y_test:  (10.000,)
```

Cada imagen de 28×28 se **aplana** a un vector de 784 valores. Eso es lo que la red
espera como entrada.

### La validación

Antes de aceptar los datos, el programa verifica:

- Que las formas sean exactamente las esperadas.
- Que no haya valores NaN ni infinitos.
- Que todos los píxeles estén entre 0 y 1.
- Que todas las etiquetas estén entre 0 y 9.

Si algo falla, lanza un error en vez de entrenar con datos corruptos. Es una defensa
temprana: mejor fallar al cargar que producir un modelo silenciosamente malo.

La caché también se valida. Si el archivo existe pero está corrupto o incompleto, se
descarta y se vuelve a descargar.

### Las etiquetas y el one-hot

El dataset guarda las etiquetas como **números enteros** (0, 1, 2, …, 9). La conversión
a formato one-hot no ocurre aquí, sino en el módulo de entrenamiento: en `train.py`, en
la función `_one_hot`, que transforma cada etiqueta en un vector de diez posiciones con
un 1 en la clase correcta. Esa conversión es necesaria para calcular la Cross-Entropy.

Separar ambas cosas es intencional: el dataset permanece simple y la conversión se hace
justo donde se necesita.

### El aislamiento del conjunto de prueba

Este es un punto que vale la pena destacar. El conjunto de prueba es **sagrado**: no se
usa para entrenar ni para ajustar nada. Durante el entrenamiento, la función que carga
los datos **descarta explícitamente** las variables de prueba; solo conserva las de
entrenamiento.

El único lugar del proyecto que usa el conjunto de prueba es el módulo de evaluación,
que lo carga para medir el rendimiento final del modelo. Nada más lo toca.

**Frase para la exposición:** "El conjunto de prueba nunca se toca durante el
entrenamiento. Solo se usa al final, para medir qué tan bien generaliza el modelo."

**¿Por qué es importante?** Porque si se usara el test para entrenar o para elegir
hiperparámetros, el modelo estaría "haciendo trampa": memorizaría esos datos y la
precisión reportada sería falsa. Mantenerlo aislado garantiza que la evaluación sea
honesta.

---

## 05 · Preproceso

### El problema que resuelve

Hay una diferencia entre cómo se ven los datos de MNIST y cómo dibuja una persona:

- Las imágenes de MNIST ya están normalizadas: el dígito está centrado, ocupa un tamaño
  estándar y el trazo es claro sobre fondo oscuro.
- Una persona dibuja en un lienzo de 280×280, con un pincel grueso, en cualquier
  posición, con cualquier tamaño, y a veces sobre fondo blanco.

Si el dibujo se pasa a la red tal cual, no se parece a lo que la red vio al entrenar. El
preproceso elimina esa diferencia.

### El proceso, paso a paso

La función `preprocess_canvas` convierte el dibujo en un vector de 784 valores
compatible con MNIST. Sus pasos son:

1. **Convertir a escala de grises.** El lienzo puede ser RGB o en blanco y negro; se
   reduce a una sola capa de intensidad.
2. **Detectar el color del fondo y, si hace falta, invertir.** MNIST usa **trazo claro
   sobre fondo oscuro**. Si el usuario dibujó negro sobre blanco, la imagen se invierte
   para que coincida.
3. **Recortar el trazo.** Se busca el rectángulo mínimo que contiene el dibujo y se
   recorta.
4. **Escalar a 20 píxeles.** El lado más largo del recorte se lleva a 20 píxeles,
   **conservando la proporción**.
5. **Centrar en un lienzo de 28×28.** El dígito se pega en el centro de un lienzo negro,
   dejando un margen alrededor.
6. **Normalizar y aplanar.** Se divide entre 255 para quedar en 0–1 y se aplana a 784
   valores.

### La decisión del fondo: por qué se mira el borde

Para saber si el fondo es claro u oscuro, el programa **no** analiza la imagen completa:
mira únicamente el **borde** (la primera y la última fila, la primera y la última
columna) y toma la **mediana** de esos píxeles.

¿Por qué el borde? Porque el trazo suele estar en el centro, así que el borde representa
el fondo. ¿Por qué la mediana y no la media? Porque la mediana es **robusta a valores
extremos**. Si el usuario dibuja un trazo muy grande que llega hasta el borde, la media
se vería arrastrada por esos píxeles claros y podría confundir la decisión; la mediana
no. Hay incluso un test que dibuja un rectángulo blanco grande y comprueba que el
programa no invierta la imagen por error.

### Por qué 20 píxeles y por qué centrar

En MNIST, los dígitos están normalizados para caber en una caja de **20×20** dentro del
lienzo de 28×28. Eso deja un margen de 4 píxeles por lado. Replicar esa convención hace
que el dibujo del usuario se parezca lo más posible a las imágenes de entrenamiento.

También es clave **conservar la proporción**: si se estirara el dibujo para llenar un
cuadrado, un "1" delgado se volvería ancho y la red lo interpretaría mal. Por eso se
escala el lado más largo y el otro se ajusta en proporción.

El escalado usa **LANCZOS**, un método de interpolación de alta calidad que produce
bordes más suaves y limpios al reducir la imagen.

### El caso del lienzo vacío

Si el usuario pulsa "predecir" sin dibujar nada, el programa no falla: detecta que no
hay trazo y devuelve un vector de 784 ceros. La red producirá alguna predicción, pero el
sistema no se rompe. Es una decisión de robustez.

### El espejo en el entrenamiento

Este es el detalle más importante de esta diapositiva. No basta con preprocesar el
dibujo del usuario; hay que **entrenar a la red con imágenes que tengan esa misma
geometría**.

Por eso existe `normalize_geometry`: aplica exactamente el mismo pipeline (recorte por
caja mínima, escala a 20 píxeles conservando proporción, centrado en 28×28) a las
imágenes de MNIST antes de entrenar.

Así, la red ve en entrenamiento el mismo tipo de imagen que verá cuando el usuario
dibuje. A esa diferencia entre datos de entrenamiento y datos reales se le llama
**domain shift**, y este espejo la reduce.

**Frase para la exposición:** "Entrenamos con la misma geometría con la que vamos a
predecir; así el dibujo del usuario y las imágenes de MNIST se parecen."

### Las pruebas automáticas

La función de preproceso está cubierta por pruebas que verifican, entre otras cosas:

- Un lienzo negro vacío devuelve ceros.
- Un lienzo blanco vacío también devuelve ceros (primero se invierte y luego queda
  vacío).
- Un trazo blanco sobre negro se conserva.
- Un trazo negro sobre blanco se invierte correctamente.
- Se aceptan imágenes en color (RGB).
- El dígito queda dentro de una caja de 20×20 y centrado en el lienzo de 28×28.
- Se conserva la proporción en trazos verticales y horizontales.
- Un trazo grande no confunde la detección del fondo.
- Se rechazan entradas que no son imágenes de Pillow.

Estas pruebas garantizan que el preproceso sea estable y que cambios futuros no rompan
el formato que espera la red.

---

## Resumen final

- **Stack:** solo NumPy, Matplotlib, Pillow y scikit-learn; nada de frameworks de deep
  learning. La red está hecha desde cero y scikit-learn solo se usa para descargar
  MNIST.
- **Dataset:** MNIST con 60.000 imágenes de entrenamiento y 10.000 de prueba,
  normalizadas a 0–1, aplanadas a 784 y cacheadas en disco. El conjunto de prueba queda
  aislado y solo lo usa la evaluación.
- **Preproceso:** el dibujo se pasa a grises, se invierte si el fondo es claro, se
  recorta, se escala a 20 píxeles conservando proporción y se centra en 28×28. El
  entrenamiento aplica exactamente la misma geometría para evitar el domain shift.

## Posibles preguntas del jurado

- **¿Por qué no usaron TensorFlow o PyTorch?** Porque el objetivo era implementar y
  entender el modelo desde cero. Con NumPy se ve cada operación; con un framework se
  oculta.
- **¿Entonces scikit-learn no entrena nada?** Correcto. Solo se usa `fetch_openml` para
  descargar el dataset. El entrenamiento es propio.
- **¿Por qué normalizan los píxeles a 0–1?** Para que las activaciones y los gradientes
  se mantengan en rangos estables y el entrenamiento converja mejor.
- **¿Por qué el conjunto de prueba está separado?** Para medir la generalización de
  forma honesta; si se usara en entrenamiento, la métrica estaría inflada.
- **¿Por qué miran el borde y no toda la imagen para el fondo?** Porque el borde
  representa el fondo y la mediana es robusta a un trazo grande que llegue hasta allí.
- **¿Por qué 20 píxeles y centrado?** Porque así están normalizados los dígitos de
  MNIST; replicar esa geometría hace que el dibujo del usuario se parezca a los datos de
  entrenamiento.
- **¿Qué pasa si el usuario no dibuja nada?** Se devuelve un vector de ceros y el
  programa sigue funcionando sin errores.

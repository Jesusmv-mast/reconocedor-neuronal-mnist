# P2 — Modelo: explicación para exposición

## Introducción

Esta parte cubre el corazón matemático del reconocedor de dígitos: la red neuronal.
La red recibe una imagen de 28×28 píxeles, la procesa y devuelve la probabilidad de que
sea cada uno de los dígitos del 0 al 9. Todo está implementado desde cero con NumPy,
sin librerías de aprendizaje automático.

La arquitectura es una red densa de una sola capa oculta:

```
Entrada (784)  →  Capa oculta (128)  →  Salida (10)
```

Los 784 valores de entrada son los píxeles de la imagen (28 × 28). Las 128 neuronas
del medio forman la capa oculta. Las 10 salidas corresponden a los dígitos 0–9.

---

## 06 · Arquitectura

### Qué hace el constructor

El constructor de la clase (`__init__`) tiene una sola responsabilidad: **definir la
forma de la red y crear sus parámetros iniciales**. Recibe el tamaño de entrada, el
tamaño de la capa oculta, el tamaño de salida, la función de activación y una semilla.

Primero valida que ninguna dimensión sea cero o negativa. Después guarda las
dimensiones y prepara la función de activación junto con su derivada, porque ambas se
usarán más adelante: la activación en el recorrido hacia adelante y la derivada en el
recorrido hacia atrás.

### Los cuatro parámetros: W1, b1, W2, b2

La red aprende ajustando cuatro arreglos de números:

- **W1** son los pesos que conectan los 784 píxeles con las 128 neuronas ocultas.
  Tiene forma (784, 128). Cada número indica cuánto influye un píxel en una neurona.
- **b1** es el sesgo de la capa oculta, uno por neurona, forma (128,). Funciona como
  un umbral: desplaza el punto en el que la neurona se activa.
- **W2** son los pesos que conectan las 128 neuronas ocultas con las 10 salidas.
  Tiene forma (128, 10).
- **b2** es el sesgo de salida, uno por clase, forma (10,). Representa la preferencia
  base de cada dígito antes de mirar la imagen.

En total son **101.770 parámetros**, que se obtienen sumando:

```
784 × 128  = 100.352   (W1)
           +    128    (b1)
128 × 10   =  1.280    (W2)
           +     10    (b2)
──────────────────────
Total      = 101.770
```

Ese conteo no está impreso en el programa: se calcula a partir de las formas. Es un
número importante porque indica la capacidad del modelo: cuántos valores va a ajustar
durante el entrenamiento. Al guardar el modelo se guardan exactamente estos cuatro
arreglos.

### La inicialización: He y Xavier

Los pesos no pueden empezar en cero (todas las neuronas aprenderían lo mismo) ni con
valores arbitrariamente grandes (las activaciones se dispararían). Se inicializan con
números aleatorios de una distribución normal, pero **escalados según el tamaño de la
capa**. A eso se le llama inicialización.

- **He** se usa cuando la activación es ReLU. Escala los pesos con la raíz de 2
  dividido entre el número de entradas. El factor 2 compensa que ReLU apaga
  aproximadamente la mitad de las neuronas.
- **Xavier** (o su variante LeCun) se usa para otras activaciones y escala con la raíz
  de 1 dividido entre el número de entradas.

La idea es que la señal no se amplifique ni se apague al pasar de una capa a otra.

El generador aleatorio usa una **semilla fija** (42). Eso significa que la secuencia de
números es siempre la misma y, por tanto, el entrenamiento es reproducible: correrlo
dos veces da exactamente el mismo resultado. No son números verdaderamente aleatorios,
sino una secuencia determinista que empieza en un punto fijo.

### El test de formas

Hay una prueba automática que crea una red pequeña (4 → 5 → 3) y comprueba que W1, b1,
W2 y b2 tengan exactamente las formas esperadas. Sirve para garantizar que la
arquitectura respeta el contrato acordado entre todos los módulos del proyecto.

**Idea clave para la exposición:** la arquitectura define cuántas neuronas hay y crea
los 101.770 números que la red va a aprender. Las formas de las matrices están
verificadas por pruebas automáticas.

---

## 07 · Forward (propagación hacia adelante)

### Qué es

El forward es el recorrido desde la imagen hasta las probabilidades. Recibe un lote de
imágenes y devuelve, para cada una, diez probabilidades que suman uno.

Se calcula en cuatro pasos:

1. **Combinación lineal de la entrada:** `z1 = x·W1 + b1`. Multiplica los píxeles por
   los pesos y suma el sesgo. El resultado tiene forma (N, 128), donde N es el número
   de imágenes del lote.
2. **Activación ReLU:** `a1 = ReLU(z1)`. ReLU deja pasar los valores positivos y
   convierte los negativos en cero. Esta es la no linealidad de la red: sin ella, dos
   capas seguidas serían equivalentes a una sola y la red no podría aprender patrones
   complejos.
3. **Segunda combinación lineal:** `z2 = a1·W2 + b2`. Lleva las 128 características
   ocultas a 10 valores, uno por clase. A esos valores se les llama logits.
4. **Softmax:** `a2 = softmax(z2)`. Convierte los logits en probabilidades.

Con un lote de 64 imágenes, las formas son: entrada (64, 784), capa oculta (64, 128) y
salida (64, 10).

### Qué es ReLU

ReLU significa unidad lineal rectificada. Su regla es muy simple: si el valor es
positivo, lo deja igual; si es negativo, lo vuelve cero. Es barata de calcular y evita
que el gradiente se desvanezca en los valores positivos. Su derivada vale uno donde el
valor era positivo y cero donde era negativo.

### Qué es Softmax

Softmax toma los diez logits y los transforma en probabilidades aplicando la
exponencial y dividiendo entre la suma total. Gracias a eso, cada valor queda entre
cero y uno y todos juntos suman uno. Conserva el orden: el logit más grande sigue
siendo el más probable. Así el modelo puede decir, por ejemplo, "es un 7 con 92 por
ciento de confianza".

El cálculo se hace de forma **numéricamente estable**: antes de aplicar la exponencial
se le resta a cada fila su valor máximo. Eso no cambia el resultado matemático, pero
evita que la exponencial se desborde cuando los valores son grandes. Sin ese ajuste,
un logit de 1000 produciría infinito y el cálculo se rompería.

### La caché

El forward puede guardar los valores intermedios en una estructura llamada caché. La
caché contiene la entrada original, la pre-activación de la capa oculta, la activación
oculta, los logits de salida y las probabilidades finales.

¿Por qué se guardan? Porque el paso siguiente, el backward, necesita exactamente esos
valores para calcular los gradientes. Si no se guardaran, habría que volver a hacer
todo el forward. Guardarlos ahorra cómputo y garantiza que ambos pasos usen los mismos
números.

Una prueba automática verifica que la caché contenga exactamente las cinco claves
esperadas y con las formas correctas.

**Idea clave para la exposición:** el forward transforma la imagen en probabilidades
pasando por una capa oculta con ReLU y una salida con Softmax, y guarda los valores
intermedios para poder entrenar después.

---

## 08 · Backpropagation (retropropagación)

### Qué es

El backward hace el camino inverso. Una vez que el forward produjo una predicción, el
backward mide el error y calcula **cuánto tiene que cambiar cada peso** para reducir ese
error. A esos cambios se les llama gradientes.

### El punto de partida: dZ2

El error en la salida se calcula como la diferencia entre la predicción y la etiqueta
real, dividida entre el tamaño del lote:

```
dZ2 = (predicción − etiqueta) / N
```

Esta fórmula tan simple sale de combinar Softmax con Cross-Entropy: la derivada de una
cancela la de la otra y queda solo la resta. Es una de las razones por las que esa
combinación se usa tanto en clasificación.

El detalle importante es que el **/N ya está incluido aquí**. Backpropagation no vuelve
a dividir entre N. Si lo hiciera, los gradientes quedarían N veces más pequeños y el
aprendizaje sería lentísimo.

### La cadena de cálculos

Con dZ2 ya calculado, se obtienen los gradientes en orden, de la salida hacia la
entrada:

- **dW2** indica cuánto contribuyó cada neurona oculta al error de salida.
- **db2** suma los errores del lote para el sesgo de salida.
- **dA1** propaga el error desde la salida hacia la capa oculta.
- **dZ1** filtra ese error con la derivada de ReLU: donde ReLU había dado cero, el
  gradiente no pasa.
- **dW1** indica cuánto contribuyó cada píxel al error de la capa oculta.
- **db1** suma los errores del lote para el sesgo oculto.

Es una reacción en cadena: cada paso usa el resultado del anterior y lo adapta a las
dimensiones de la capa correspondiente.

### La derivada de ReLU

La derivada de ReLU vale uno donde la pre-activación era positiva y cero donde era
negativa. En cero se define como cero por convenio. Se aplica sobre la pre-activación,
no sobre la salida, porque la derivada depende del valor antes de la activación.

### Cómo se comprueba que está bien

Hay una prueba de **diferencias finitas**. Consiste en tomar un peso, cambiarlo un
poquito hacia arriba y hacia abajo, medir cómo cambia la pérdida y estimar la derivada
de forma numérica:

```
gradiente numérico ≈ [pérdida(w + ε) − pérdida(w − ε)] / (2ε)
```

Luego se compara ese valor con el gradiente calculado a mano y se exige que coincidan
hasta cinco decimales. Si la derivación tuviera un error de signo o una matriz mal
transpuesta, esta prueba fallaría. Es la validación más fuerte de todo el módulo.

**Idea clave para la exposición:** el backward reparte la culpa del error desde la
salida hacia la entrada y calcula el ajuste de cada peso. La fórmula de dZ2 es simple
porque Softmax y Cross-Entropy se simplifican juntas, y el /N se aplica una sola vez.

---

## 09 · SGD (descenso de gradiente estocástico)

### Los conceptos básicos

- Una **época** es una pasada completa por todos los datos de entrenamiento.
- Un **lote** (batch) es un subconjunto de datos que se procesa junto.
- Una **iteración** es el procesamiento de un lote: forward, pérdida, backward y
  actualización de pesos.

### El bucle de entrenamiento

En cada época, el programa primero **mezcla** los índices de las imágenes. Esto es
importante porque, si siempre se procesaran en el mismo orden, el aprendizaje se vería
sesgado por ese orden. Después recorre los datos en lotes de 64.

Para cada lote hace siempre la misma secuencia:

1. **Forward:** calcula las probabilidades y guarda la caché.
2. **Pérdida:** mide el error con Cross-Entropy.
3. **Backward:** calcula los gradientes reutilizando la caché.
4. **Actualización:** el optimizador modifica los pesos.

Al final de la época se calcula la pérdida media y la exactitud (proporción de
predicciones correctas), se guardan en un historial y se imprimen en pantalla.

### Cómo actualiza los pesos el optimizador

La regla de SGD es:

```
peso nuevo = peso actual − tasa de aprendizaje × gradiente
```

Cada peso se mueve un pequeño paso en la dirección opuesta al gradiente, que es la
dirección en la que la pérdida disminuye. La **tasa de aprendizaje** controla el tamaño
de ese paso: si es muy grande, el entrenamiento se vuelve inestable; si es muy pequeña,
aprende demasiado lento. En este proyecto vale 0.1.

El optimizador también valida que estén los cuatro gradientes y que sus formas
coincidan con las de los parámetros antes de tocar nada.

### La configuración real del entrenamiento

El entrenamiento no usa MNIST tal cual. Primero **normaliza la geometría** de cada
imagen: recorta el dígito, lo escala a 20 píxeles y lo centra. Esto hace que el formato
de entrenamiento coincida con el de la interfaz donde el usuario dibuja.

Después **aumenta el dataset**: por cada imagen crea una copia con rotación,
desplazamiento, zoom y grosor. Así se pasa de 60.000 a **120.000 muestras**. El aumento
mejora la capacidad de generalizar, porque la red ve variaciones parecidas a las que
hará una persona al dibujar.

Los hiperparámetros son:

- 20 épocas
- lotes de 64
- tasa de aprendizaje 0.1
- semilla 42

Con 120.000 muestras y lotes de 64, cada época tiene **1.875 iteraciones** (120.000
dividido entre 64). En total, 20 épocas son **37.500 actualizaciones de pesos**.

### Los números de la pérdida

Durante el entrenamiento, la pérdida impresa baja de **0.6393 a 0.1120**. Ese valor es
el promedio de los lotes de la última época y solo se muestra en pantalla: no se guarda
en el archivo del modelo.

Después, al medir la Cross-Entropy final sobre todo el conjunto aumentado con los pesos
definitivos, se obtiene **0.1062**. No es idéntico a 0.1120, y es normal: son dos formas
distintas de medir. El 0.1120 se calcula lote a lote durante el entrenamiento, con los
pesos de cada momento; el 0.1062 se calcula una sola vez al final, con los pesos
definitivos y sobre todos los datos. Que estén cerca confirma que el entrenamiento fue
coherente.

### Por qué 20 épocas

No hay una fórmula exacta; es un valor elegido empíricamente. Con 20 épocas la pérdida
ya bajó de 0.64 a 0.11 y el modelo clasifica bien. Más épocas mejorarían muy poco y
costarían mucho más tiempo, además de aumentar el riesgo de sobreajuste (memorizar el
entrenamiento y perder generalización). Como el dataset está aumentado, cada época ya
ve bastante variedad y no hacen falta muchas pasadas.

**Idea clave para la exposición:** el entrenamiento repite el ciclo forward → pérdida →
backward → actualización sobre mini-lotes mezclados. Con 20 épocas, lotes de 64 y una
tasa de 0.1, la red pasa de una pérdida de 0.64 a 0.11 y queda lista para guardarse.

---

## Resumen final

- **Arquitectura:** red 784 → 128 → 10 con 101.770 parámetros, inicializados con He
  para ReLU, de forma reproducible gracias a la semilla.
- **Forward:** transforma píxeles en probabilidades con una capa oculta ReLU y una
  salida Softmax, guardando valores intermedios en la caché.
- **Backward:** calcula los gradientes repartiendo el error desde la salida hacia la
  entrada; dZ2 es (predicción − etiqueta)/N y se valida con diferencias finitas.
- **SGD:** entrena con 20 épocas, lotes de 64 y tasa 0.1 sobre 120.000 imágenes
  aumentadas; son 1.875 iteraciones por época y 37.500 actualizaciones en total.

## Posibles preguntas del jurado

- **¿Por qué 128 neuronas?** Es un compromiso entre capacidad y costo. Con 128 la red
  aprende bien sin volverse lenta ni sobreajustar.
- **¿Por qué ReLU y no sigmoide?** ReLU es más rápida y no satura en valores positivos,
  así que el gradiente fluye mejor en redes con muchas entradas.
- **¿Por qué Softmax y no otra salida?** Porque el problema tiene 10 clases excluyentes
  y Softmax da una distribución de probabilidad válida.
- **¿Por qué el /N solo una vez?** Porque la pérdida es un promedio; su derivada ya
  incluye el 1/N. Dividir dos veces encogería los gradientes.
- **¿Cómo saben que el backward está bien?** Por la prueba de diferencias finitas, que
  compara el gradiente analítico con uno numérico hasta cinco decimales.
- **¿Qué pasa si entreno más épocas?** La mejora es marginal y crece el riesgo de
  sobreajuste; por eso se eligieron 20.

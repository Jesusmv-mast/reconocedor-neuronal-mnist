# P3 — Dominio y resultados: explicación para exposición

## Introducción

Esta parte cuenta **el problema más interesante del proyecto** y cómo se resolvió.

La red podía aprender muy bien con MNIST, pero al principio fallaba con los dibujos que
hacía una persona en la interfaz. Ese fenómeno se llama **domain gap** o **domain
shift**: la diferencia entre los datos con los que se entrena y los datos con los que se
usa el modelo en la vida real.

La solución tuvo dos piezas: **normalizar la geometría** de las imágenes de
entrenamiento para que se parezcan a los dibujos, y **aumentar los datos** con
variaciones (rotación, desplazamiento, zoom y grosor). El resultado: el modelo pasó de
acertar 31 de 42 dibujos a acertar los 42, y la exactitud sobre el test normalizado subió
de 83,96 % a 98,01 %.

---

## El problema que tuvimos (y cómo se resolvió)

### El síntoma

El modelo se entrenaba con MNIST y obtenía una exactitud alta en el test de MNIST. Pero
cuando se probaba con dibujos hechos a mano en la interfaz, fallaba más de lo esperado.
No era un error de código: era un problema de **distribución de datos**.

### La causa

MNIST y los dibujos del usuario **no se parecen lo suficiente**:

- Las imágenes de MNIST ya vienen **centradas por centro de masa**, con un grosor de
  trazo relativamente fino y un tamaño estandarizado.
- Un dibujo en la interfaz se hace en un lienzo de **280×280**, con un **pincel grueso**,
  en **cualquier posición**, con **cualquier tamaño**, y a veces sobre **fondo blanco**.

Aunque el preproceso convertía el dibujo a 28×28, la **geometría** resultante no era la
misma que la de MNIST. La red había aprendido patrones sobre una geometría y en
inferencia veía otra. Eso es exactamente el domain gap.

### La evidencia que lo demuestra

Se tomaron dos modelos:

- **v1:** entrenado con MNIST **sin normalizar la geometría**.
- **v3:** entrenado con MNIST **normalizado y aumentado**.

Y se evaluaron de dos formas: con el test **crudo** (tal como viene MNIST) y con el test
**normalizado** (pasado por el mismo pipeline que usa el dibujo del usuario).

| Modelo | Test crudo | Test normalizado |
|---|---|---|
| v1 | 97,67 % | **83,96 %** |
| v3 | 97,29 % | **98,01 %** |

La lectura es contundente:

- El **v1 rinde muy bien con el test crudo** (97,67 %), pero **se desploma a 83,96 %**
  cuando las imágenes pasan por la geometría que ve el usuario. Ahí está el domain gap:
  perdió casi 14 puntos por un cambio de formato, no por falta de aprendizaje.
- El **v3 mantiene el rendimiento** en ambos casos (97,29 % crudo y 98,01 %
  normalizado), porque fue entrenado viendo esa misma geometría.

En los dibujos reales el contraste es todavía más claro: **v1 acierta 31 de 42** y
**v3 acierta 42 de 42** (43 de 43 contando el dibujo manual adicional
`mi_dibujo_9.png`).

### La solución, en dos pasos

1. **Normalizar la geometría del entrenamiento.** Se aplicó a MNIST el mismo pipeline
   que usa el dibujo del usuario: recortar por caja mínima, escalar el lado más largo a
   20 píxeles conservando la proporción y centrar en un lienzo de 28×28. Así la red
   entrena con la misma "forma" de imagen que verá en inferencia.
2. **Aumentar los datos.** Además de normalizar, se generaron copias con rotaciones
   leves, desplazamientos, zoom y cambios de grosor. Eso enseña a la red a ser tolerante
   a las variaciones naturales del trazo humano y reduce el sobreajuste.

**Frase para la exposición:** "El problema no era la red, era el formato de los datos.
Entrenábamos con una geometría y predecíamos con otra. Lo resolvimos entrenando con la
misma geometría y añadiendo variaciones."

### Un matiz importante (para no exagerar)

El **83,96 %** no es la precisión del v1 con dibujos reales: es el v1 evaluado sobre el
**test de MNIST normalizado**. Sirve para demostrar el domain gap de forma controlada,
porque es el mismo conjunto de imágenes, solo que con otra geometría. La prueba con
dibujos reales es la de 31/42 contra 42/42.

---

## 10 · Domain gap en el código

### Cómo predice la interfaz

La función `predict_digit` de la aplicación hace exactamente esto:

1. **Preprocesa** el dibujo con `preprocess_canvas`, que lo convierte a un vector de 784
   valores compatible con MNIST.
2. **Comprueba que no esté vacío.** Si el vector es todo ceros, avisa al usuario y no
   llama al modelo.
3. **Pide las probabilidades** con `predict_proba` y las aplana a un vector de 10.
4. **Elige la clase** con `argmax` y toma la probabilidad de esa clase como
   **confianza**.
5. **Muestra** el dígito, el porcentaje de confianza y el gráfico de probabilidades.

La clave está en el primer paso: la interfaz **siempre** pasa el dibujo por el mismo
preproceso. Por eso el entrenamiento debe usar esa misma geometría.

### La normalización geométrica

`normalize_geometry` es la función que replica ese pipeline sobre las imágenes de
MNIST. Para cada imagen:

1. La convierte a imagen de Pillow.
2. Busca la caja mínima que contiene el trazo.
3. Recorta.
4. Escala el lado más largo a 20 píxeles conservando la proporción.
5. La pega centrada en un lienzo negro de 28×28.
6. La devuelve aplanada a 784 y normalizada a 0–1.

Es el **espejo** exacto de `preprocess_canvas`. Esa es la pieza que elimina el domain
gap geométrico.

### La evaluación

La función `evaluate` mide el rendimiento **sin reentrenar ni modificar los pesos**.
Solo llama a `model.predict` y compara las predicciones con las etiquetas reales.

Calcula:

- **Exactitud (accuracy):** proporción de predicciones correctas.
- **Matriz de confusión:** cuántas veces cada clase real se predijo como cada clase.
- **Precisión, recall y F1 por clase.**
- **Promedios macro y ponderado.**

### El comando para reproducir el 98,01 %

```powershell
.\.venv\Scripts\python.exe -c "import numpy as np; from src.data.dataset import load_mnist; from src.data.augmentation import normalize_geometry; from src.neural_network.model import NeuralNetwork; m=NeuralNetwork.load('models/modelo_entrenado_mnist.npz'); _,_,x,y=load_mnist(); x=normalize_geometry(x); p=m.predict(x); print(float(np.mean(p==y)))"
```

El resultado es **0.9801**, es decir, **98,01 %**.

Para reproducir el 83,96 % del v1 se cambia la ruta del modelo por
`models/modelo_entrenado_mnist_v1_backup.npz` y se mantiene la misma normalización.

**Qué demuestra este comando:** que el 98,01 % no es un número inventado ni un ajuste
sobre el test; es el modelo v3 evaluado con el test pasado por la misma geometría que
usa la interfaz. No se usan etiquetas para preprocesar ni se entrena nada.

---

## 11 · Augmentation (aumento de datos)

### Qué es

El aumento de datos consiste en **fabricar variaciones artificiales** de las imágenes de
entrenamiento. No se consiguen imágenes nuevas de verdad: se transforman las existentes
de forma controlada, manteniendo la etiqueta correcta.

Es como si a la red le mostráramos el mismo dígito escrito de muchas maneras distintas,
para que aprenda lo esencial y no dependa de detalles accidentales.

### Qué transformaciones se aplican

Cada imagen puede recibir, de forma independiente y con cierta probabilidad:

- **Rotación leve:** entre −15° y +15°, con probabilidad 0,70.
- **Desplazamiento:** hasta ±3 píxeles en horizontal y vertical, con probabilidad 0,70.
- **Zoom:** entre 0,85× y 1,15×, con probabilidad 0,60.
- **Grosor:** engrosa o adelgaza el trazo con filtros 3×3, con probabilidad 0,45.

Las probabilidades hacen que no todas las imágenes se transformen igual: unas solo
rotan, otras solo se desplazan, otras combinan varias. Eso genera variedad realista.

### Cómo funciona

`augment_batch` recorre las imágenes una por una. Para cada una decide, con el
generador aleatorio, qué transformaciones aplicar. Al final devuelve un lote del mismo
tamaño, con las **etiquetas sin cambios**.

`build_augmented_dataset` construye el dataset completo: conserva los originales y
añade una copia aumentada por imagen. Con `copies=1`, las 60.000 imágenes se convierten
en **120.000**. Cada copia usa una semilla derivada, así que las variaciones son
distintas pero reproducibles.

### Dónde se usa

Solo en el **entrenamiento**, nunca en el test. El flujo es:

1. Cargar MNIST.
2. Normalizar la geometría con `normalize_geometry`.
3. Generar el dataset aumentado con `build_augmented_dataset`.
4. Entrenar con las 120.000 muestras.

El test se queda intacto y solo se normaliza en el momento de evaluar, para medir la
generalización.

### Por qué ayuda

- Reduce el **domain gap**: la red ve dibujos con pequeñas variaciones parecidas a las
  de una persona.
- Reduce el **sobreajuste**: al ver más variedad, memoriza menos y generaliza mejor.
- Enseña **invariancias** útiles: que un dígito sigue siendo el mismo aunque esté un
  poco girado, desplazado o más grueso.

### Nota sobre las pruebas

No hay pruebas automáticas dedicadas exclusivamente al aumento de datos. Se ejerce
durante el entrenamiento real (`main`). Si se quisiera endurecer, se podría añadir
cobertura que verifique formas, rangos y que las etiquetas no cambien.

---

## 12 · Resultados

### Cómo se evalúa

`evaluate` recibe el modelo y el conjunto de prueba, y devuelve un diccionario con:

- `accuracy`: exactitud global.
- `confusion_matrix`: matriz de 10×10.
- `y_pred`: las predicciones.
- Métricas por clase: precisión, recall, F1 y soporte.
- Promedios macro y ponderado.

La exactitud se calcula como el promedio de aciertos: `mean(y_pred == y_true)`.

### La matriz de confusión

Se construye sin bucles lentos: se combina cada par (real, predicho) en un solo índice
y se cuenta con `bincount`. El resultado es una matriz donde:

- Las **filas** son la clase real.
- Las **columnas** son la clase predicha.
- La **diagonal** son los aciertos.

Además se guarda como **mapa de calor** con Matplotlib, con el número escrito en cada
celda y contraste automático para que se lea bien.

### Los artefactos que se generan

Al ejecutar la evaluación se guardan en `results/`:

- `evaluation.txt`: el reporte en texto con exactitud, métricas y matriz.
- `confusion_matrix.png`: el mapa de calor.
- Ejemplos de predicciones correctas e incorrectas.

### Los números

- **97,29 % crudo:** el modelo evaluado sobre el test de MNIST tal como viene. Es el
  número guardado en `results/evaluation.txt`.
- **98,01 % normalizado:** el mismo modelo, pero con el test pasado por
  `normalize_geometry`, la misma geometría que usa la interfaz.

### ¿Por qué el 98,01 % no es hacer trampa?

Porque la normalización es un **preprocesamiento determinista** que se aplica igual en
entrenamiento y en inferencia. No usa las etiquetas, no entrena de nuevo y no elige
casos favorables. Es exactamente lo que ocurre en producción: el dibujo del usuario
siempre pasa por ese pipeline.

De hecho, el número "oficial" del reporte es el **97,29 % crudo**, que es el más
conservador. El 98,01 % es una medición adicional sobre el test normalizado, que
representa mejor el uso real.

### Qué errores comete

La matriz muestra que la mayoría de confusiones son entre dígitos parecidos:

- El **9** es la clase más difícil: a veces se confunde con 4 o con 7.
- El **3** se confunde con 5 y con 8.
- El **7** se confunde con 2 y con 9.

La clase con peor F1 es el 9 (alrededor de 0,95), y las mejores son el 1 y el 6. Esto es
esperable: son formas que se parecen cuando se escriben rápido.

### Las verificaciones

- La suite tiene **79 pruebas** automáticas.
- En los **42 dibujos** de prueba, el modelo v3 acierta **42 de 42**.
- Contando el dibujo manual adicional, acierta **43 de 43**.

---

## Cómo contarlo en 60 segundos

"Al principio el modelo funcionaba muy bien con MNIST pero fallaba con los dibujos de la
interfaz. Descubrimos que era un problema de dominio: entrenábamos con una geometría y
predecíamos con otra. La prueba está en que el modelo viejo bajaba de 97,67 % a 83,96 %
solo con cambiarle la geometría al test. Lo resolvimos en dos pasos: normalizar la
geometría del entrenamiento igual que la del dibujo, y aumentar los datos con rotación,
desplazamiento, zoom y grosor. Con eso el modelo nuevo mantiene 97,29 % crudo y sube a
98,01 % normalizado, y pasa de acertar 31 de 42 dibujos a acertar los 42."

---

## Resumen final

- **Domain gap:** la diferencia entre MNIST y los dibujos del usuario hacía que el
  modelo fallara aunque su exactitud en MNIST fuera alta. El v1 caía de 97,67 % a
  83,96 % al normalizar el test.
- **Solución:** normalizar la geometría del entrenamiento y aumentar los datos con
  rotación, desplazamiento, zoom y grosor.
- **Resultado:** 97,29 % crudo y 98,01 % normalizado; 42/42 dibujos reales acertados
  (43/43 con el adicional).
- **Evaluación:** exactitud, matriz de confusión y métricas por clase, guardadas como
  reporte y mapa de calor en `results/`.

## Posibles preguntas del jurado

- **¿El 98,01 % está medido sobre el test o sobre los dibujos?** Sobre el test de MNIST
  normalizado. Los dibujos son la prueba cualitativa: 42/42.
- **¿Por qué el reporte dice 97,29 % y ustedes hablan de 98,01 %?** Porque el reporte
  usa el test crudo y el 98,01 % usa el test normalizado, que refleja mejor el uso real.
- **¿No es contaminar el test normalizarlo?** No: es el mismo preprocesamiento
  determinista que se aplica en producción. No usa etiquetas ni reentrena.
- **¿Qué hace exactamente el aumento de datos?** Genera copias transformadas de las
  imágenes de entrenamiento, manteniendo la etiqueta, para que la red sea tolerante a
  variaciones del trazo.
- **¿Por qué el v1 bajó tanto?** Porque aprendió una geometría distinta a la que veía en
  inferencia. Es el domain gap en su forma más clara.
- **¿Qué dígitos confunde más?** El 9 con 4 y 7, y el 3 con 5 y 8, que son formas
  parecidas.

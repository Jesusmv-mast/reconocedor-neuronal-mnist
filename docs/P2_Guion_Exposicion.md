# P2 — Guion de exposición (modelo)

Duración objetivo: **8–9 minutos**.
Convención: lo que está entre corchetes `[...]` son indicaciones para ti, no se dice.
El resto se dice tal cual o parecido.

---

## Antes de empezar (checklist de 30 segundos)

- [ ] Ten abiertos: `model.py`, `activations.py`, `backpropagation.py`, `loss.py`, `optimizer.py`, `train.py` y `tests/test_neural_network.py`.
- [ ] Ten a la vista la diapositiva de la arquitectura (784 → 128 → 10).
- [ ] Respira. Habla más lento de lo que crees necesario.
- [ ] Si te trabas, vuelve a la idea general: "entra la imagen, se transforma, sale una probabilidad, y el error se reparte hacia atrás".

---

## Apertura (20 segundos)

> "Buenos días. A mí me toca la parte del **modelo**: la red neuronal en sí. Voy a explicar cuatro cosas: cómo está construida, cómo hace la predicción, cómo aprende del error y cómo se entrena. Todo está implementado desde cero con NumPy, sin frameworks de deep learning."

[Pausa breve. Mira al jurado, no a la pantalla.]

---

## 06 · Arquitectura (2 minutos)

> "La red tiene tres partes: **entrada, capa oculta y salida**. La entrada son **784 valores**, que son los píxeles de una imagen de 28 por 28. La capa oculta tiene **128 neuronas**. Y la salida tiene **10**, una por cada dígito del 0 al 9."

[Mostrar el esquema o `model.py:29-92`. Señalar las tres capas con el dedo o el puntero.]

> "En el constructor se crean los cuatro parámetros que la red va a aprender: **W1 y b1** conectan la entrada con la capa oculta, y **W2 y b2** conectan la capa oculta con la salida."

> "W1 es una matriz de **784 por 128**: cada píxel tiene un peso hacia cada neurona oculta. b1 es un sesgo por neurona, o sea 128 valores. W2 es de **128 por 10**, y b2 tiene 10 valores, uno por clase."

[Mostrar `model.py:84-92`. Señalar las formas.]

> "Si sumamos todos esos números, la red tiene **101.770 parámetros**. Ese número no está impreso en el código: se calcula multiplicando las dimensiones. Es la cantidad de valores que se van a ajustar durante el entrenamiento."

[Opcional: escribir en la diapositiva 784·128 + 128 + 128·10 + 10 = 101.770.]

> "Un detalle importante: los pesos no empiezan en cero ni en valores cualquiera. Se inicializan con números aleatorios **escalados** según el tamaño de la capa. Para ReLU se usa la inicialización **He**, que divide entre la raíz del número de entradas. La idea es que la señal no se dispare ni se apague al pasar de una capa a otra. Y como usamos una **semilla fija**, el entrenamiento es reproducible: si lo corremos otra vez, da exactamente lo mismo."

> "Finalmente, hay una prueba automática que verifica que las formas de las cuatro matrices sean las correctas. Eso garantiza que la arquitectura cumple el contrato del proyecto."

[Transición]
> "Bien, ya tenemos la estructura. Ahora veamos cómo se usa para predecir."

---

## 07 · Forward (1 minuto 45)

> "El **forward** es el recorrido desde la imagen hasta las probabilidades. Se hace en cuatro pasos."

[Mostrar `model.py:140-144`. Ir señalando cada línea mientras hablas.]

> "Primero, **z1 igual a x por W1 más b1**. Es una combinación lineal: multiplicamos los píxeles por los pesos y sumamos el sesgo. Si el lote tiene 64 imágenes, esto devuelve una matriz de 64 por 128."

> "Segundo, **a1 igual a ReLU de z1**. ReLU es muy simple: si el valor es positivo lo deja igual, si es negativo lo vuelve cero. Esa es la no linealidad de la red. Sin ella, dos capas seguidas serían equivalentes a una sola y la red no podría aprender patrones complejos."

> "Tercero, **z2 igual a a1 por W2 más b2**. Ahora pasamos de 128 características a 10 valores, uno por clase. A esos valores se les llama **logits**."

> "Y cuarto, **a2 igual a Softmax de z2**. Softmax convierte esos 10 números en **probabilidades que suman uno**. Así podemos decir 'es un 7 con 92 por ciento de confianza'."

> "Softmax se calcula de forma **numéricamente estable**: antes de aplicar la exponencial le restamos a cada fila su valor máximo. Eso no cambia el resultado matemático, pero evita que la exponencial se desborde cuando los números son grandes."

[Mostrar `activations.py:75-77`.]

> "Y hay un detalle de eficiencia: el forward puede guardar los valores intermedios en una **caché**. Guarda la entrada, z1, a1, z2 y las probabilidades. ¿Para qué? Porque el siguiente paso, el backward, necesita exactamente esos valores. Si no los guardáramos, tendríamos que volver a calcular todo el forward."

[Mostrar `model.py:149-155`. Luego el test `test_neural_network.py:116-131`.]
> "Una prueba verifica que la caché tenga exactamente esas cinco claves y con las formas correctas."

[Transición]
> "Entonces, el forward ya nos da una predicción. Pero, ¿cómo sabe la red si se equivocó y cuánto corregir? Ahí entra el backward."

---

## 08 · Backpropagation (2 minutos 15)

> "El **backward** hace el camino inverso. Mide el error en la salida y calcula **cuánto tiene que cambiar cada peso** para reducirlo. A esos cambios se les llama **gradientes**."

[Mostrar `backpropagation.py:82-91`. Ir línea por línea.]

> "Todo empieza con **dZ2**, el error en la salida. Se calcula como la predicción menos la etiqueta real, dividido entre el tamaño del lote."

> "Esa fórmula tan simple sale de combinar Softmax con Cross-Entropy: la derivada de una cancela la de la otra y queda solo la resta. Y ojo con un detalle: **el dividido entre N ya está aquí**. El backward no vuelve a dividir. Si lo hiciera, los gradientes quedarían N veces más pequeños y el aprendizaje sería lentísimo."

[Mostrar `loss.py:65-89`, señalar la línea del return.]

> "Con dZ2 ya calculado, vamos hacia atrás. **dW2** dice cuánto contribuyó cada neurona oculta al error de salida. **db2** suma los errores del lote para el sesgo de salida."

> "Luego **dA1** propaga el error desde la salida hacia la capa oculta. **dZ1** filtra ese error con la derivada de ReLU: donde ReLU había dado cero, el gradiente no pasa. Y **dW1** y **db1** son los gradientes de la primera capa."

> "Es una reacción en cadena: cada paso usa el resultado del anterior y lo adapta a las dimensiones de su capa."

[Mostrar `activations.py:22-27`.]
> "La derivada de ReLU vale uno donde el valor era positivo y cero donde era negativo. Por eso se aplica sobre z1, que es el valor antes de la activación."

> "¿Y cómo sabemos que todo esto está bien? Con una prueba de **diferencias finitas**. Tomamos un peso, lo movemos un poquito hacia arriba y hacia abajo, medimos cómo cambia la pérdida y estimamos la derivada de forma numérica. Luego comparamos ese valor con el gradiente calculado a mano y exigimos que coincidan hasta **cinco decimales**. Si hubiera un error de signo o una matriz mal transpuesta, esta prueba fallaría."

[Mostrar `test_neural_network.py:254-278`.]
> "Es la validación más fuerte de todo el módulo."

[Transición]
> "Ya tenemos los gradientes: sabemos en qué dirección corregir. Ahora falta aplicarlos."

---

## 09 · SGD (2 minutos)

> "El **SGD**, descenso de gradiente estocástico, es el que actualiza los pesos usando esos gradientes. Y lo hace por **mini-lotes**."

[Mostrar `train.py:167-213`. Señalar el bucle de épocas y el de lotes.]

> "Una **época** es una pasada completa por todos los datos. En cada época primero **mezclamos** los índices, para que el orden no sesgue el aprendizaje. Después recorremos los datos en lotes de 64."

> "Y para cada lote se repite siempre la misma secuencia de cuatro pasos: **forward**, para calcular las probabilidades; **loss**, para medir el error; **backward**, para calcular los gradientes; y **step**, para actualizar los pesos."

[Mostrar `train.py:180-193`. Contar con los dedos los cuatro pasos.]

> "La actualización es simplemente: **peso nuevo igual a peso actual menos la tasa de aprendizaje por el gradiente**. Cada peso se mueve un pequeño paso en la dirección que reduce la pérdida. La tasa de aprendizaje controla el tamaño de ese paso."

[Mostrar `optimizer.py:68-82`.]
> "El optimizador también valida que estén los cuatro gradientes y que sus formas coincidan antes de tocar nada."

> "La configuración real es: **20 épocas, lotes de 64 y tasa de aprendizaje 0.1**. Pero antes de entrenar, las imágenes pasan por dos procesos: se **normaliza la geometría** para que se parezcan a los dibujos del usuario, y se **aumentan** con rotación, desplazamiento, zoom y grosor. Así pasamos de 60.000 a **120.000 muestras**."

[Mostrar `train.py:237-247`.]
> "Con 120.000 muestras y lotes de 64, cada época tiene **1.875 iteraciones**. En total, 20 épocas son **37.500 actualizaciones de pesos**."

> "Y los resultados se ven en la pérdida: baja de **0.6393 a 0.1120** durante el entrenamiento. Ese valor solo se imprime, no se guarda. Después, midiendo la Cross-Entropy final sobre todo el conjunto aumentado, obtenemos **0.1062**. No es idéntico, y es normal: uno es el promedio de los lotes durante la última época y el otro es una medición final con los pesos definitivos."

> "¿Por qué 20 épocas? Porque es un valor empírico. Con 20 la pérdida ya bajó de 0.64 a 0.11 y el modelo clasifica bien. Más épocas mejorarían muy poco y costarían mucho más tiempo, con riesgo de sobreajuste."

[Transición]
> "Y con eso termina el entrenamiento: los pesos quedan listos y se guardan en un archivo."

---

## Cierre (30 segundos)

> "En resumen: la arquitectura define una red de 784 a 128 a 10 con 101.770 parámetros. El forward transforma la imagen en probabilidades usando ReLU y Softmax. El backward reparte el error desde la salida hacia la entrada y calcula los gradientes. Y el SGD actualiza los pesos por mini-lotes hasta que la pérdida baja de 0.64 a 0.11. Todo implementado desde cero con NumPy. Gracias."

[Pausa. Deja que pregunten.]

---

## Tabla de tiempos

| Bloque | Tiempo | Idea que debe quedar |
|---|---|---|
| Apertura | 0:20 | Qué cubre P2 |
| 06 Arquitectura | 2:00 | 784→128→10, 101.770 parámetros, He, semilla |
| 07 Forward | 1:45 | z1 → ReLU → z2 → Softmax, caché |
| 08 Backward | 2:15 | dZ2, cadena de gradientes, /N, diferencias finitas |
| 09 SGD | 2:00 | épocas, lotes, update, 1.875 iteraciones, loss |
| Cierre | 0:30 | Resumen en cuatro frases |

Total aproximado: **8:50**.

---

## Frases de rescate (si te quedas en blanco)

- "Volviendo a la idea general: la red transforma la imagen en una probabilidad y aprende del error."
- "Lo importante de esta línea es que calcula cuánto contribuyó cada peso al error."
- "Si se perdieron en la fórmula, quédense con esto: el gradiente indica en qué dirección corregir."
- "Ese detalle lo pueden ver en el código, pero la idea es que el entrenamiento sea estable."
- "Y esto está validado por una prueba automática."

---

## Posibles preguntas y respuestas cortas

**¿Por qué 128 neuronas?**
> "Es un equilibrio entre capacidad y costo. Con 128 aprende bien sin volverse lenta ni sobreajustar."

**¿Por qué ReLU y no sigmoide?**
> "ReLU es más rápida y no satura en valores positivos, así que el gradiente fluye mejor."

**¿Por qué Softmax?**
> "Porque son 10 clases excluyentes y necesitamos probabilidades que sumen uno."

**¿Por qué el /N solo una vez?**
> "Porque la pérdida es un promedio; su derivada ya incluye el 1/N. Dividir dos veces encogería los gradientes."

**¿Cómo saben que el backward está bien?**
> "Con diferencias finitas: comparamos el gradiente analítico con uno numérico hasta cinco decimales."

**¿Qué pasa si entreno más épocas?**
> "La mejora es marginal y crece el riesgo de sobreajuste; por eso elegimos 20."

**¿Por qué la pérdida no llega a cero?**
> "Porque cero sería memorizar perfecto; un valor bajo pero no nulo indica que generaliza."

**¿Qué es un parámetro?**
> "Un número que la red aprende; los 101.770 de W1, b1, W2 y b2."

**¿Qué es un gradiente?**
> "La dirección y magnitud en la que hay que cambiar un peso para reducir la pérdida."

---

## Consejos finales

1. **No leas el código línea por línea.** El código es apoyo; la explicación es tuya.
2. **Señala con el dedo o el puntero** la línea de la que hablas.
3. **Di las formas en voz alta** ("64 por 128") cuando expliques matrices; ayuda a que se imaginen el flujo.
4. **Repite los tres números estrella:** 784→128→10, 101.770 y 1.875 iteraciones por época.
5. **Si te preguntan algo que no sabes**, di: "Ese detalle no lo profundizamos, pero lo reviso y te confirmo". Es mejor que inventar.
6. **Practica una vez cronometrado.** Si te pasas de 10 minutos, recorta el ejemplo de las formas y la parte de por qué 20 épocas.

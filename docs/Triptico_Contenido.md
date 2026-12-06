# Tríptico — Contenido listo para pegar

> Formato: A4 horizontal, doble cara, 6 paneles.
> `[LOGO ...]`, `[QR]` y `[Nombres]` son espacios que se reemplazan al final.

---

## CARA EXTERIOR

### Panel 1 — Contraportada

**Título:** Pruébalo tú mismo

`[QR]`

**Escanea para probar el reconocedor**

**Equipo**
[Nombres del equipo]

**Contacto**
[correo@universidad.edu]
[github.com/usuario/proyecto]

`[LOGO UNIVERSIDAD]`  `[LOGO INSTITUTO]`

---

### Panel 2 — Portada

**(Franja superior con los 3 logos)**
`[LOGO UNIVERSIDAD]`  `[LOGO INSTITUTO]`  `[LOGO PROYECTO]`

**Título:**
Reconocedor Neuronal de Dígitos Manuscritos

**Subtítulo:**
Una red neuronal entrenada desde cero con NumPy

**Bajada:**
Dibuja un dígito del 0 al 9 y el sistema lo reconoce al instante.

**Etiqueta:**
MNIST · 784 → 128 → 10

---

### Panel 3 — Solapa

**Título:** El reto

**Texto:**
La red aprendía con MNIST, pero fallaba con los dibujos reales. El modelo anterior caía de **97,67 %** a **83,96 %** al cambiar la geometría de las imágenes.

**Dato grande:**
83,96 % → 98,01 %

**Línea de cierre:**
La solución: normalizar la geometría y aumentar los datos.

---

## CARA INTERIOR

### Panel 4 — ¿Qué es?

**Título:** ¿Qué es?

**Viñetas:**
- Dibujas un dígito en pantalla y la red devuelve la predicción con su nivel de confianza.
- Red **784 → 128 → 10** implementada desde cero, sin TensorFlow, Keras ni PyTorch.
- **60.000** imágenes de entrenamiento y **10.000** de prueba del dataset MNIST.

**Franja de stack:**
Python · NumPy · Pillow · Tkinter

**Dato de apoyo:**
120.000 muestras tras el aumento de datos.

---

### Panel 5 — ¿Cómo funciona?

**Título:** ¿Cómo funciona?

**Diagrama:**
784 → 128 → 10

**Tres pasos:**
1. **Forward:** la imagen se convierte en 784 números y pasa por ReLU y Softmax.
2. **Backward:** el error se reparte hacia atrás y calcula los gradientes.
3. **SGD:** los pesos se ajustan para reducir la pérdida.

**Dato grande:**
101.770 parámetros

**Línea de apoyo:**
20 épocas · lotes de 64 · 1.875 iteraciones por época

---

### Panel 6 — Resultados

**Título:** Resultados

**Números grandes:**
- **97,29 %** — test crudo de MNIST
- **98,01 %** — test con la geometría de los dibujos
- **42/42** — dibujos reales acertados

**Dato de apoyo:**
79 pruebas automáticas

**Línea de cierre:**
Entrenado con la misma geometría con la que dibuja el usuario.

---

## Pie de página (opcional, en todos los paneles)

Proyecto de Estructura de Datos II · [Universidad] · [Año]

---

## Notas de montaje

- **Portada:** los 3 logos en una franja de ~12 mm de alto, alineados y con la misma altura óptica.
- **Contraportada:** QR de al menos 3 × 3 cm, sin texto encima.
- **Jerarquía:** número grande + etiqueta corta + una línea. Nada de párrafos.
- **Colores:** toma del banner 1 color principal y 1 de acento; úsalos en títulos y datos, no en todo.
- **Fondo:** un patrón sutil de dígitos, una cuadrícula o una red de puntos le da profundidad sin quitar legibilidad.

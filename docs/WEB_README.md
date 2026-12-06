# Página web del proyecto (para el QR)

Sitio estático del proyecto, hecho con **HTML, CSS y JavaScript** separados:

```
docs/
├── index.html        → estructura
├── styles.css        → diseño (paleta lila)
├── script.js         → menú, animaciones, copiar comandos, demo y red neuronal
├── inference.js      → forward pass del modelo en JavaScript
└── model_weights.js  → pesos del modelo (generado, ~530 KB)
```

No usa frameworks ni dependencias externas. Se puede abrir con doble clic y
también publicar en internet.

## 1. Verla ahora

Doble clic en `docs/index.html`.

O con un servidor local (recomendado para probar el botón de copiar):

```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --directory docs
```

Abre `http://localhost:8000`.

## 2. Qué editar

### Colores
En `styles.css`, al inicio, dentro de `:root`:

```css
--lilac: #c4b5fd;
--lilac-2: #a78bfa;
--pink: #f0abfc;
--grad: linear-gradient(115deg, #ede9fe, #c4b5fd 45%, #f0abfc);
```

Cambia esos valores por los de tu banner. El resto se adapta solo.

### Datos del proyecto
En `index.html`:

- Repositorio: ya está puesto
  `https://github.com/Jesusmv-mast/reconocedor-neuronal-mnist`
  (aparece en el botón del hero, el nav, el footer y el bloque de comandos).
- Equipo: ya están los tres nombres y las carreras.
- Universidad: ya está "Universidad Autónoma Gabriel René Moreno".
- Comandos de ejecución: ya están los reales del proyecto.

### Logos (opcional)
La página no usa imágenes externas para que cargue siempre. Si quieres poner los
3 logos:

1. Crea `docs/assets/` y guarda ahí los PNG o SVG.
2. En el footer de `index.html`, antes de `<div class="footer-links">`, agrega:

```html
<div class="partners">
  <img src="assets/logo-universidad.png" alt="Universidad" />
  <img src="assets/logo-instituto.png" alt="Instituto" />
  <img src="assets/logo-proyecto.png" alt="Proyecto" />
</div>
```

3. En `styles.css`:

```css
.partners { display: flex; flex-wrap: wrap; gap: 18px; align-items: center; }
.partners img { max-height: 38px; width: auto; }
```

### Red neuronal animada
Está en `script.js` (canvas del hero). Si quieres menos o más nodos, cambia
`maxNodes` y `density` en el objeto `config`.

### Demo interactivo
La tarjeta del hero **no es un mockup**: puedes dibujar un dígito con el mouse o
el dedo y el modelo real predice en el navegador.

- El lienzo está en `index.html` (`#drawCanvas`).
- El preprocesado (recorte, centrado a 28×28 y normalización) está en `script.js`.
- El forward pass (784 → 128 → 10 + softmax) está en `inference.js`.
- Los pesos están en `model_weights.js`, exportados desde el `.npz`.

Si vuelves a entrenar el modelo, regenera los pesos:

```powershell
.\.venv\Scripts\python.exe tools\export_web_weights.py
```

Esto sobrescribe `docs/model_weights.js`. Después recarga la página con
`Ctrl + F5`.

## 3. Publicarla

### Opción A — GitHub Pages (recomendada)

1. Sube el proyecto a GitHub (este mismo repo).
2. **Settings → Pages**.
3. *Source*: **Deploy from a branch**.
4. Branch: `main` y carpeta **`/docs`**. Guarda.
5. En 1–2 minutos:
   `https://jesusmv-mast.github.io/reconocedor-neuronal-mnist/`

### Opción B — Netlify Drop

1. Entra a `https://app.netlify.com/drop`.
2. Arrastra la carpeta `docs`.
3. Te da una URL al instante (puedes conservarla creando cuenta).

## 4. Generar el QR

Con la URL publicada:

1. Genera el QR con **nivel de corrección H** y **margen de 4 módulos**.
2. Descárgalo en **SVG** (o PNG de al menos 1000 px).
3. Tamaños: tríptico **3,5–4 cm**; banner **20–30 cm**.
4. Pruébalo con 2 o 3 celulares y, si puedes, en impresión de prueba.

El mismo QR sirve para banner y tríptico.

## 5. Checklist

- [ ] La página se ve bien en celular y escritorio.
- [ ] El demo reconoce un dígito dibujado con mouse y con el dedo.
- [ ] Los botones de GitHub funcionan.
- [ ] El botón "Copiar" de los comandos funciona (mejor con servidor local).
- [ ] Los nombres y carreras están correctos.
- [ ] El QR apunta a la URL publicada, no a un archivo local.
- [ ] El QR se escanea desde la distancia real de uso.

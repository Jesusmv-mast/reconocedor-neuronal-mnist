/* ============================================================
   Reconocedor Neuronal de Dígitos · MNIST
   Interacciones: menú, animaciones, copiar comandos y red neuronal
   ============================================================ */

(function () {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------------- Año del footer ---------------- */
  const year = document.getElementById("year");
  if (year) year.textContent = new Date().getFullYear();

  /* ---------------- Menú móvil ---------------- */
  const toggle = document.getElementById("navToggle");
  const links = document.getElementById("navLinks");

  if (toggle && links) {
    const setOpen = (open) => {
      links.classList.toggle("open", open);
      toggle.setAttribute("aria-expanded", String(open));
      toggle.setAttribute("aria-label", open ? "Cerrar menú" : "Abrir menú");
    };

    toggle.addEventListener("click", () => {
      setOpen(!links.classList.contains("open"));
    });

    links.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => setOpen(false));
    });

    document.addEventListener("click", (event) => {
      if (!links.contains(event.target) && !toggle.contains(event.target)) {
        setOpen(false);
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") setOpen(false);
    });
  }

  /* ---------------- Animación de aparición ---------------- */
  const revealItems = document.querySelectorAll(".reveal");

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("visible");

          // Si es el bloque de barras, anima los valores.
          if (entry.target.classList.contains("bars")) {
            entry.target.querySelectorAll(".fill").forEach((fill) => {
              const value = parseFloat(fill.dataset.value || "0");
              fill.style.width = value + "%";
            });
          }

          observer.unobserve(entry.target);
        });
      },
      { threshold: 0.14 }
    );

    revealItems.forEach((el) => observer.observe(el));
  } else {
    revealItems.forEach((el) => el.classList.add("visible"));
  }

  /* ---------------- Copiar comandos ---------------- */
  document.querySelectorAll("[data-copy]").forEach((button) => {
    button.addEventListener("click", async () => {
      const block = button.closest(".code-wrap");
      const code = block ? block.querySelector("code") : null;
      if (!code) return;

      const text = code.innerText;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          const area = document.createElement("textarea");
          area.value = text;
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          document.execCommand("copy");
          document.body.removeChild(area);
        }
        button.textContent = "Copiado";
        button.classList.add("copied");
        setTimeout(() => {
          button.textContent = "Copiar";
          button.classList.remove("copied");
        }, 1800);
      } catch (error) {
        button.textContent = "No se pudo";
        setTimeout(() => (button.textContent = "Copiar"), 1800);
      }
    });
  });

  /* ---------------- Demo interactivo (modelo real) ---------------- */
  const drawCanvas = document.getElementById("drawCanvas");

  if (drawCanvas) {
    const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
    const clearButton = document.getElementById("clearCanvas");
    const hint = document.getElementById("drawHint");
    const predDigit = document.getElementById("predDigit");
    const predConfidence = document.getElementById("predConfidence");
    const probRows = Array.from(document.querySelectorAll("#probBars .pc-row"));
    const probFills = probRows.map((row) => row.querySelector("i"));

    const SIZE = 280;
    const BRUSH = 16;
    const BACKGROUND = "#000000";

    let model = null;
    let drawing = false;
    let lastX = 0;
    let lastY = 0;

    try {
      if (window.MNISTInference && window.MNIST_MODEL) {
        model = window.MNISTInference.loadModel(window.MNIST_MODEL);
      }
    } catch (error) {
      console.error("No se pudo cargar el modelo:", error);
    }

    const resetResult = () => {
      if (predDigit) predDigit.textContent = "?";
      if (predConfidence) predConfidence.textContent = "sin dibujo";
      probRows.forEach((row, index) => {
        row.classList.remove("active");
        probFills[index].style.width = "0%";
      });
    };

    const resetCanvas = () => {
      drawCtx.fillStyle = BACKGROUND;
      drawCtx.fillRect(0, 0, SIZE, SIZE);
      drawCtx.lineWidth = BRUSH;
      drawCtx.lineCap = "round";
      drawCtx.lineJoin = "round";
      drawCtx.strokeStyle = "#ffffff";
      drawCtx.fillStyle = "#ffffff";
      if (hint) hint.classList.remove("hidden");
      resetResult();
    };

    const pointerPosition = (event) => {
      const rect = drawCanvas.getBoundingClientRect();
      return {
        x: ((event.clientX - rect.left) / rect.width) * SIZE,
        y: ((event.clientY - rect.top) / rect.height) * SIZE,
      };
    };

    const startStroke = (event) => {
      if (event.button !== undefined && event.button !== 0) return;
      event.preventDefault();
      drawing = true;

      if (drawCanvas.setPointerCapture) {
        try {
          drawCanvas.setPointerCapture(event.pointerId);
        } catch (error) {
          /* ignorar */
        }
      }

      const point = pointerPosition(event);
      lastX = point.x;
      lastY = point.y;

      drawCtx.beginPath();
      drawCtx.arc(point.x, point.y, BRUSH / 2, 0, Math.PI * 2);
      drawCtx.fill();

      if (hint) hint.classList.add("hidden");
    };

    const moveStroke = (event) => {
      if (!drawing) return;
      event.preventDefault();
      const point = pointerPosition(event);

      drawCtx.beginPath();
      drawCtx.moveTo(lastX, lastY);
      drawCtx.lineTo(point.x, point.y);
      drawCtx.stroke();

      lastX = point.x;
      lastY = point.y;
    };

    const endStroke = (event) => {
      if (!drawing) return;
      drawing = false;
      if (drawCanvas.releasePointerCapture) {
        try {
          drawCanvas.releasePointerCapture(event.pointerId);
        } catch (error) {
          /* ignorar */
        }
      }
      predictDigit();
    };

    const vectorFromCanvas = () => {
      const pixels = drawCtx.getImageData(0, 0, SIZE, SIZE).data;
      let minX = SIZE;
      let minY = SIZE;
      let maxX = -1;
      let maxY = -1;

      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          const value = pixels[(y * SIZE + x) * 4];
          if (value > 24) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }

      if (maxX < minX || maxY < minY) return null;

      const boxWidth = maxX - minX + 1;
      const boxHeight = maxY - minY + 1;
      const scale = 20 / Math.max(boxWidth, boxHeight);
      const newWidth = Math.max(1, Math.round(boxWidth * scale));
      const newHeight = Math.max(1, Math.round(boxHeight * scale));

      const cropped = document.createElement("canvas");
      cropped.width = newWidth;
      cropped.height = newHeight;
      const croppedCtx = cropped.getContext("2d");
      croppedCtx.imageSmoothingEnabled = true;
      croppedCtx.imageSmoothingQuality = "high";
      croppedCtx.drawImage(
        drawCanvas,
        minX,
        minY,
        boxWidth,
        boxHeight,
        0,
        0,
        newWidth,
        newHeight
      );

      const small = document.createElement("canvas");
      small.width = 28;
      small.height = 28;
      const smallCtx = small.getContext("2d", { willReadFrequently: true });
      smallCtx.fillStyle = "#000000";
      smallCtx.fillRect(0, 0, 28, 28);
      smallCtx.drawImage(
        cropped,
        Math.floor((28 - newWidth) / 2),
        Math.floor((28 - newHeight) / 2)
      );

      const smallPixels = smallCtx.getImageData(0, 0, 28, 28).data;
      const vector = new Float32Array(784);
      let maxValue = 0;

      for (let i = 0; i < 784; i++) {
        const value = smallPixels[i * 4] / 255;
        if (value > maxValue) maxValue = value;
        vector[i] = value < 0.06 ? 0 : value;
      }

      return maxValue < 0.1 ? null : vector;
    };

    const predictDigit = () => {
      if (!model) {
        if (predConfidence) predConfidence.textContent = "modelo no disponible";
        return;
      }

      const vector = vectorFromCanvas();
      if (!vector) {
        resetResult();
        return;
      }

      const result = window.MNISTInference.forward(model, vector);

      if (predDigit) predDigit.textContent = String(result.digit);
      if (predConfidence) {
        predConfidence.textContent =
          (result.confidence * 100).toFixed(1).replace(".", ",") + " %";
      }

      probRows.forEach((row, index) => {
        const probability = result.probabilities[index];
        row.classList.toggle("active", index === result.digit);
        probFills[index].style.width = (probability * 100).toFixed(2) + "%";
      });
    };

    drawCanvas.addEventListener("pointerdown", startStroke);
    drawCanvas.addEventListener("pointermove", moveStroke);
    drawCanvas.addEventListener("pointerup", endStroke);
    drawCanvas.addEventListener("pointercancel", endStroke);

    if (clearButton) {
      clearButton.addEventListener("click", resetCanvas);
    }

    resetCanvas();
  }

  /* ---------------- Red neuronal animada del hero ---------------- */
  const canvas = document.getElementById("neuralCanvas");
  const hero = document.querySelector(".hero");

  if (canvas && hero) {
    const ctx = canvas.getContext("2d");
    let width = 0;
    let height = 0;
    let nodes = [];
    let frame = null;

    const config = {
      maxNodes: 68,
      density: 17000,
      linkDistance: 132,
      speed: 0.18,
    };

    const createNodes = () => {
      const count = Math.max(
        22,
        Math.min(config.maxNodes, Math.round((width * height) / config.density))
      );
      nodes = Array.from({ length: count }, () => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * config.speed,
        vy: (Math.random() - 0.5) * config.speed,
        r: Math.random() * 1.6 + 0.9,
      }));
    };

    const resize = () => {
      const rect = hero.getBoundingClientRect();
      width = rect.width;
      height = rect.height;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      createNodes();

      if (reduceMotion) draw(true);
    };

    const draw = (staticFrame) => {
      ctx.clearRect(0, 0, width, height);

      // Conexiones
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dist = Math.hypot(dx, dy);

          if (dist < config.linkDistance) {
            const alpha = (1 - dist / config.linkDistance) * 0.16;
            ctx.strokeStyle = `rgba(196, 181, 253, ${alpha})`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }

      // Nodos
      for (const node of nodes) {
        ctx.beginPath();
        ctx.fillStyle = "rgba(196, 181, 253, 0.55)";
        ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
        ctx.fill();
      }

      if (staticFrame) return;

      // Movimiento
      for (const node of nodes) {
        node.x += node.vx;
        node.y += node.vy;

        if (node.x < 0 || node.x > width) node.vx *= -1;
        if (node.y < 0 || node.y > height) node.vy *= -1;

        node.x = Math.max(0, Math.min(width, node.x));
        node.y = Math.max(0, Math.min(height, node.y));
      }

      frame = window.requestAnimationFrame(() => draw(false));
    };

    if (!reduceMotion) {
      draw(false);
    }

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        if (frame) window.cancelAnimationFrame(frame);
        resize();
        if (!reduceMotion) draw(false);
      }, 160);
    });

    resize();
  }
})();

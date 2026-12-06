/* ============================================================
   Inferencia de la red neuronal en JavaScript puro.
   Replica el forward pass de src/neural_network/model.py:
     z1 = x @ W1 + b1  -> ReLU
     z2 = a1 @ W2 + b2 -> Softmax
   Los pesos vienen de model_weights.js (float32 en base64).
   ============================================================ */

(function (global) {
  "use strict";

  const INPUT = 784;
  const HIDDEN = 128;
  const OUTPUT = 10;

  function decodeFloat32(base64) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Float32Array(bytes.buffer);
  }

  function loadModel(raw) {
    if (!raw || !raw.W1 || !raw.b1 || !raw.W2 || !raw.b2) {
      throw new Error("Faltan los pesos del modelo.");
    }
    return {
      W1: decodeFloat32(raw.W1), // (784, 128)
      b1: decodeFloat32(raw.b1), // (128,)
      W2: decodeFloat32(raw.W2), // (128, 10)
      b2: decodeFloat32(raw.b2), // (10,)
    };
  }

  function forward(model, input) {
    if (!input || input.length !== INPUT) {
      throw new Error("La entrada debe tener 784 valores.");
    }

    const { W1, b1, W2, b2 } = model;

    // Capa oculta: z1 = x @ W1 + b1, luego ReLU.
    const hidden = new Float32Array(HIDDEN);
    for (let j = 0; j < HIDDEN; j++) {
      let sum = b1[j];
      for (let i = 0; i < INPUT; i++) {
        sum += input[i] * W1[i * HIDDEN + j];
      }
      hidden[j] = sum > 0 ? sum : 0;
    }

    // Salida: z2 = a1 @ W2 + b2.
    const logits = new Float32Array(OUTPUT);
    for (let k = 0; k < OUTPUT; k++) {
      let sum = b2[k];
      for (let j = 0; j < HIDDEN; j++) {
        sum += hidden[j] * W2[j * OUTPUT + k];
      }
      logits[k] = sum;
    }

    // Softmax numéricamente estable.
    let maxLogit = -Infinity;
    for (let k = 0; k < OUTPUT; k++) {
      if (logits[k] > maxLogit) maxLogit = logits[k];
    }

    const probabilities = new Float32Array(OUTPUT);
    let total = 0;
    for (let k = 0; k < OUTPUT; k++) {
      const value = Math.exp(logits[k] - maxLogit);
      probabilities[k] = value;
      total += value;
    }
    for (let k = 0; k < OUTPUT; k++) {
      probabilities[k] /= total;
    }

    // Clase más probable.
    let digit = 0;
    for (let k = 1; k < OUTPUT; k++) {
      if (probabilities[k] > probabilities[digit]) digit = k;
    }

    return {
      probabilities,
      digit,
      confidence: probabilities[digit],
    };
  }

  global.MNISTInference = {
    loadModel,
    forward,
    INPUT,
    HIDDEN,
    OUTPUT,
  };
})(typeof window !== "undefined" ? window : globalThis);

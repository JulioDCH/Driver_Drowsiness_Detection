// Stage 4 temporal model (BiLSTM) and its preprocessing, reimplemented in plain
// JavaScript. Mirrors src/stage2_temporal_analysis/dataset.py and models.py;
// `node web/verify.js` checks it against the Keras predictions.
(function (root) {
  "use strict";

  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  // Keras LSTM, gate order i, f, c, o. Returns the last hidden state.
  function lstmLast(sequence, weights, reverse) {
    const [kernel, recurrent, bias] = weights;
    const units = recurrent.length;
    let h = new Array(units).fill(0);
    let c = new Array(units).fill(0);
    const steps = sequence.length;
    for (let s = 0; s < steps; s++) {
      const x = sequence[reverse ? steps - 1 - s : s];
      const z = bias.slice();
      for (let i = 0; i < x.length; i++) {
        const row = kernel[i];
        for (let j = 0; j < z.length; j++) z[j] += x[i] * row[j];
      }
      for (let i = 0; i < units; i++) {
        const row = recurrent[i];
        for (let j = 0; j < z.length; j++) z[j] += h[i] * row[j];
      }
      const nextH = new Array(units);
      for (let u = 0; u < units; u++) {
        const gi = sigmoid(z[u]);
        const gf = sigmoid(z[units + u]);
        const gc = Math.tanh(z[2 * units + u]);
        const go = sigmoid(z[3 * units + u]);
        c[u] = gf * c[u] + gi * gc;
        nextH[u] = go * Math.tanh(c[u]);
      }
      h = nextH;
    }
    return h;
  }

  function dense(input, weights, activation) {
    const [kernel, bias] = weights;
    const out = bias.slice();
    for (let i = 0; i < input.length; i++) {
      for (let j = 0; j < out.length; j++) out[j] += input[i] * kernel[i][j];
    }
    return out.map(activation);
  }

  function softmax(values) {
    const top = Math.max(...values);
    const exp = values.map((v) => Math.exp(v - top));
    const sum = exp.reduce((a, b) => a + b, 0);
    return exp.map((v) => v / sum);
  }

  // window: array of `sequence_length` rows of raw (unscaled) features.
  // Returns class probabilities (softmax) for a multi-class model, or a single
  // probability for a binary (sigmoid) model.
  function predictWindow(model, window) {
    const scaled = window.map((row) => row.map((v, k) => (v - model.mean[k]) / model.std[k]));
    const merged = lstmLast(scaled, model.forward, false).concat(
      lstmLast(scaled, model.backward, true)
    );
    const hidden = dense(merged, model.dense_hidden, (v) => Math.max(0, v));
    const logits = dense(hidden, model.dense_out, (v) => v);
    return logits.length > 1 ? softmax(logits) : sigmoid(logits[0]);
  }

  // Linear interpolation over missing values; edges take the nearest value.
  function interpolate(values) {
    const out = values.slice();
    const known = [];
    out.forEach((v, i) => { if (v !== null && !Number.isNaN(v)) known.push(i); });
    if (!known.length) return out.map(() => 0);
    let k = 0; // index in `known` of the first known position >= i
    for (let i = 0; i < out.length; i++) {
      while (k < known.length && known[k] < i) k++;
      if (k < known.length && known[k] === i) continue;
      if (k === 0) out[i] = out[known[0]];
      else if (k === known.length) out[i] = out[known[known.length - 1]];
      else {
        const a = known[k - 1], b = known[k];
        out[i] = out[a] + ((out[b] - out[a]) * (i - a)) / (b - a);
      }
    }
    return out;
  }

  // series: {ear, left_ear, right_ear, mar, detected} arrays, one value per frame.
  function framesToFeatures(series) {
    return {
      ear: interpolate(series.ear),
      left_ear: interpolate(series.left_ear),
      right_ear: interpolate(series.right_ear),
      mar: interpolate(series.mar),
      detected: series.detected.map((v) => (v ? 1 : 0)),
    };
  }

  function buildWindow(model, features, start) {
    const length = model.sequence_length;
    let closed = 0, seen = 0;
    for (let t = start; t < start + length; t++) {
      if (features.detected[t]) {
        seen++;
        if (features.ear[t] < model.ear_closed_threshold) closed++;
      }
    }
    if (!seen) return null;
    const perclos = closed / seen;
    const rows = [];
    for (let t = start; t < start + length; t++) {
      const row = model.features.map((name) => {
        if (name === "perclos") return perclos;
        if (name === "face_detected") return features.detected[t];
        return features[name][t];
      });
      rows.push(row);
    }
    return { rows, perclos };
  }

  // All windows of a series (stride from the model), with probability and level.
  function analyse(model, levels, series) {
    const features = framesToFeatures(series);
    const total = features.ear.length;
    const results = [];
    for (let start = 0; start + model.sequence_length <= total; start += model.stride) {
      const window = buildWindow(model, features, start);
      if (!window) continue;
      results.push({
        start,
        end: start + model.sequence_length,
        perclos: window.perclos,
        probability: predictWindow(model, window.rows),
      });
    }
    addLevels(levels, results, features, model.fps);
    return { features, windows: results };
  }

  function levelFor(levels, p) {
    if (p >= levels.danger) return "Peligro";
    if (p >= levels.caution) return "Precaución";
    return "Normal";
  }

  // Lengths (in seconds) of consecutive runs where mask[t] is true, in [from, to).
  function runs(mask, from, to, fps) {
    const out = [];
    let length = 0;
    for (let t = from; t < to; t++) {
      if (mask(t)) length++;
      else if (length) { out.push(length / fps); length = 0; }
    }
    if (length) out.push(length / fps);
    return out;
  }

  // Drowsiness evidence in the `gate.lookback_s` seconds before frame `end`:
  // eye closures >= closure_s (microsleep definition), PERCLOS, and yawns
  // (MAR > yawn_mar for >= yawn_s). Independent of the trained model.
  function evidenceAt(gate, features, end, fps) {
    const from = Math.max(0, end - Math.round(gate.lookback_s * fps));
    const closed = (t) => features.detected[t] && features.ear[t] < gate.ear_closed;
    let seen = 0, shut = 0;
    for (let t = from; t < end; t++) if (features.detected[t]) { seen++; if (closed(t)) shut++; }
    const closures = runs(closed, from, end, fps).filter((s) => s >= gate.closure_s).length;
    const yawns = runs((t) => features.detected[t] && features.mar[t] > gate.yawn_mar, from, end, fps)
      .filter((s) => s >= gate.yawn_s).length;
    const perclos = seen ? shut / seen : 0;
    // PERCLOS over a few seconds is dominated by single blinks: require some history.
    const perclosHigh = (end - from) / fps >= gate.perclos_min_s && perclos >= gate.perclos;
    const eyes = closures > 0 || perclosHigh;
    return { closures, yawns, perclos, perclosHigh, eyes, yawn: yawns > 0, any: eyes || yawns > 0 };
  }

  // Class order of the three-class model and the level each class maps to.
  const CLASS_LEVELS = ["Normal", "Precaución", "Peligro"]; // Awake, Yawning, Microsleep

  // Levels from the rolling mean (last N windows) of the model output, behind an
  // evidence gate: with no closure, yawn or high PERCLOS in the last minute the
  // level is Normal. Multi-class: the most probable class decides. Binary (old
  // Sprint 4 model): Sprint 5 thresholds, at least Precaución when there is evidence.
  function addLevels(levels, windows, features, fps = 25) {
    for (let i = 0; i < windows.length; i++) {
      const from = Math.max(0, i - levels.rolling_windows + 1);
      const count = i - from + 1;
      const multi = Array.isArray(windows[i].probability);
      let level;
      if (multi) {
        const mean = windows[i].probability.map(() => 0);
        for (let k = from; k <= i; k++) windows[k].probability.forEach((p, c) => { mean[c] += p / count; });
        windows[i].rolling = mean;
        level = CLASS_LEVELS[mean.indexOf(Math.max(...mean))];
      } else {
        let sum = 0;
        for (let k = from; k <= i; k++) sum += windows[k].probability;
        windows[i].rolling = sum / count;
        level = levelFor(levels, windows[i].rolling);
      }
      if (levels.gate && features) {
        const evidence = evidenceAt(levels.gate, features, windows[i].end, fps);
        windows[i].evidence = evidence;
        if (multi) {
          // Each level needs its own evidence (src/pipeline/alert_levels.py, rule "matched"):
          // Peligro = model says microsleep and the eyes show it; Precaución = model says
          // yawning or microsleep and a yawn was seen. A smile (narrowed eyes, closed
          // mouth) therefore stays Normal.
          const best = CLASS_LEVELS.indexOf(level);
          if (best === 2 && evidence.eyes) level = "Peligro";
          else if (best >= 1 && evidence.yawn) level = "Precaución";
          else level = "Normal";
        } else if (!evidence.any) level = "Normal";
        else if (level === "Normal") level = "Precaución";
      }
      windows[i].level = level;
    }
  }

  // Frame features from 478 MediaPipe landmarks already scaled to pixels.
  const LEFT_EYE = [33, 160, 158, 133, 153, 144];
  const RIGHT_EYE = [362, 385, 386, 263, 374, 380];
  const MOUTH_CORNERS = [61, 291];
  const MOUTH_PAIRS = [[82, 87], [13, 14], [312, 317]];
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

  function eyeAspectRatio(points, idx) {
    const p = idx.map((i) => points[i]);
    const horizontal = dist(p[0], p[3]);
    return horizontal ? (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * horizontal) : 0;
  }

  function frameFeatures(points) {
    const left = eyeAspectRatio(points, LEFT_EYE);
    const right = eyeAspectRatio(points, RIGHT_EYE);
    const width = dist(points[MOUTH_CORNERS[0]], points[MOUTH_CORNERS[1]]);
    const opening =
      MOUTH_PAIRS.reduce((sum, [u, l]) => sum + dist(points[u], points[l]), 0) / MOUTH_PAIRS.length;
    return { left_ear: left, right_ear: right, ear: (left + right) / 2, mar: width ? opening / width : 0 };
  }

  const api = { predictWindow, interpolate, framesToFeatures, buildWindow, analyse, addLevels,
    levelFor, frameFeatures, evidenceAt };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DrowsyModel = api;
})(typeof window !== "undefined" ? window : globalThis);

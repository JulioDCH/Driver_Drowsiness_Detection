// Web simulator: tabs, data tables, charts and the three test modes.
(function () {
  "use strict";

  const DATA = window.APP_DATA;
  const M = window.DrowsyModel;
  const MODEL = DATA.model;
  const LEVELS = DATA.levels;
  const FPS = MODEL.fps;
  const COLORS = {
    accent: "#2563eb", muted: "#9ca3af", line: "#e5e7eb", text: "#1f2937",
    Normal: "#16a34a", "Precaución": "#d97706", Peligro: "#dc2626",
  };

  const NAMES = { Awake: "Despierto", Yawning: "Bostezo", Microsleep: "Microsueño" };
  const CLASSES = MODEL.classes || ["Microsleep"];
  const CLASS_COLORS = [COLORS.Normal, COLORS["Precaución"], COLORS.Peligro];
  const DATASETS = { nitymed: "NITYMED", yawdd: "YawDD" };
  const $ = (selector) => document.querySelector(selector);
  const pct = (v, digits = 1) => (v === null || v === undefined ? "–" : (100 * v).toFixed(digits).replace(".", ",") + " %");
  const num = (v, digits = 3) => (v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits).replace(".", ","));
  const thousands = (v) => v.toLocaleString("es-ES");
  const seconds = (frames) => {
    const s = Math.floor(frames / FPS);
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };

  // ---------- Tabs ----------
  function setupTabs(buttonSelector, attribute, panelClass) {
    document.querySelectorAll(buttonSelector).forEach((button) => {
      button.addEventListener("click", () => {
        document.querySelectorAll(buttonSelector).forEach((b) => b.classList.toggle("active", b === button));
        document.querySelectorAll(panelClass).forEach((panel) => {
          panel.classList.toggle("active", panel.id === button.dataset[attribute]);
        });
        window.dispatchEvent(new Event("resize"));
      });
    });
  }
  setupTabs("nav button", "tab", ".tab");
  setupTabs(".segmented button", "mode", ".mode");

  document.querySelectorAll("[data-goto]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelector(`nav button[data-tab="${button.dataset.goto}"]`).click();
      window.scrollTo(0, 0);
    });
  });
  if (window.SINGLE_FILE) {
    const link = document.querySelector("#download-single");
    if (link) link.remove();
  }

  // Direct links: #data, #results, #try, #replay, #simulate, #live.
  function openFromHash() {
    const target = location.hash.slice(1);
    const mode = document.querySelector(`.segmented button[data-mode="${target}"]`);
    const tab = document.querySelector(`nav button[data-tab="${mode ? "try" : target}"]`);
    if (tab) tab.click();
    if (mode) mode.click();
  }
  // The browser jumps to the element whose id matches the hash; keep the header visible.
  window.addEventListener("load", () => setTimeout(() => window.scrollTo(0, 0), 0));
  window.addEventListener("hashchange", openFromHash);

  // ---------- Tables ----------
  function table(element, header, rows, options = {}) {
    const numeric = options.numeric || [];
    const head = "<tr>" + header.map((h, i) => `<th class="${numeric.includes(i) ? "num" : ""}">${h}</th>`).join("") + "</tr>";
    const body = rows.map((row) => {
      const cls = row.best ? ' class="best"' : "";
      return `<tr${cls}>` + row.cells.map((c, i) => `<td class="${numeric.includes(i) ? "num" : ""}">${c}</td>`).join("") + "</tr>";
    }).join("");
    element.innerHTML = head + body;
  }

  function fillProject() {
    $("#model-name").textContent = MODEL.name;
    $("#model-arch").textContent = MODEL.architecture;
    $("#model-params").textContent = thousands(MODEL.parameters);
  }

  function fillData() {
    const splits = ["train", "val", "test"];
    const classes = ["Open", "Closed", "no_yawn", "yawn"];
    const images = DATA.splits.images;
    const imageTotal = splits.reduce((s, k) => s + classes.reduce((t, c) => t + (images[k][c] || 0), 0), 0);
    $("#images-total").textContent = thousands(imageTotal);
    table($("#images-table"), ["Split", ...classes, "Total"], splits.map((s) => ({
      cells: [s, ...classes.map((c) => images[s][c] || 0), classes.reduce((t, c) => t + (images[s][c] || 0), 0)],
    })), { numeric: [1, 2, 3, 4, 5] });

    const videos = DATA.splits.videos;
    const yawdd = DATA.splits.yawdd;
    const nitymedTotal = splits.reduce((s, k) => s + (videos[k].Microsleep || 0) + (videos[k].Yawning || 0), 0);
    const yawddTotal = splits.reduce((s, k) => s + (yawdd[k].Awake || 0) + (yawdd[k].Yawning || 0), 0);
    $("#videos-total").textContent = nitymedTotal;
    $("#yawdd-total").textContent = yawddTotal;
    $("#yawdd-subjects").textContent = splits.reduce((s, k) => s + yawdd[k].subjects, 0);
    table($("#videos-table"), ["Split", "NITYMED microsueño", "NITYMED bostezo", "YawDD despierto", "YawDD bostezo", "Personas YawDD", "Ventanas"],
      splits.map((s) => ({
        cells: [s, videos[s].Microsleep || 0, videos[s].Yawning || 0, yawdd[s].Awake || 0, yawdd[s].Yawning || 0,
          yawdd[s].subjects, thousands(DATA.splits.windows[s] + yawdd[s].windows)],
      })), { numeric: [1, 2, 3, 4, 5, 6] });

    const ex = Object.values(DATA.extraction);
    const frames = ex.reduce((s, e) => s + e.frames, 0);
    const detected = ex.reduce((s, e) => s + e.frames * e.frame_detection_rate, 0);
    $("#frames-total").textContent = thousands(frames);
    $("#frames-detail").textContent =
      `fotogramas procesados en ambos datasets; cara detectada en el ${pct(detected / frames)} y ` +
      `${thousands(ex.reduce((s, e) => s + e.windows_covered, 0))} de ` +
      `${thousands(ex.reduce((s, e) => s + e.total_windows, 0))} ventanas con cara.`;

    table($("#test-videos-table"), ["Video", "Dataset", "Clase", "Situación", "Conductor", "Duración", "Cara detectada"],
      sortedVideos().map((v) => ({
        cells: [v.id, DATASETS[v.dataset], NAMES[v.category], situation(v), v.gender, seconds(v.frames), pct(v.face_detection_rate)],
      })), { numeric: [5, 6] });
  }

  function situation(v) {
    return { Normal: "conduce en silencio", Talking: "conduce hablando", Yawning: "bosteza",
      Microsleep: "microsueños" }[v.state] || NAMES[v.category];
  }

  function sortedVideos() {
    const order = { Awake: 0, Yawning: 1, Microsleep: 2 };
    return DATA.videos.slice().sort((a, b) => order[a.category] - order[b.category]
      || a.dataset.localeCompare(b.dataset) || a.id.localeCompare(b.id, "es", { numeric: true }));
  }

  function fillResults() {
    const taskNames = { eyes: "Ojos", mouth: "Boca", four_class: "4 clases" };
    const stage1 = DATA.stage1.slice().sort((a, b) => a.task.localeCompare(b.task) || a.name.localeCompare(b.name));
    table($("#stage1-table"), ["Tarea", "Modelo", "Accuracy", "F1 macro", "FNR", "FPR", "Latencia"],
      stage1.map((r) => ({
        cells: [taskNames[r.task], r.name.replace(/_(eyes|mouth|four_class)/, "").replace("mobilenetv2", "MobileNetV2")
          .replace("resnet50v2", "ResNet50V2").replace("_tuned", " (ajustado)"),
        pct(r.accuracy, 2), pct(r.macro_f1, 2), pct(r.fnr, 2), pct(r.fpr, 2),
        r.latency_ms ? num(r.latency_ms, 0) + " ms" : "–"],
      })), { numeric: [2, 3, 4, 5, 6] });

    const featureNames = {
      eyes: "ojos", eyes_mouth: "ojos + boca", eyes_mouth_pose: "ojos + boca + pose",
    };
    const modelNames = { bilstm: "BiLSTM", lstm: "LSTM", cnn: "1D-CNN", cnn_transformer: "CNN-Transformer", Umbrales: "Umbrales" };
    const label = (f) => f.replace(" + perclos", "").split(" ")[0];
    table($("#stage4-table"), ["Modelo", "Features", "Bal. acc. (CV)", "FNR (CV)", "FPR (CV)", "AUC (CV)", "Bal. acc. (test)", "FNR (test)"],
      DATA.stage4.map((r) => ({
        best: r.name === "stage4_ablation_eyes_mouth_perclos",
        cells: [modelNames[r.model] || r.model,
          r.name === "baseline" ? r.features : (featureNames[label(r.features)] || r.features) + (r.features.includes("perclos") ? " + PERCLOS" : ""),
          pct(r.cv.balanced_accuracy), pct(r.cv.fnr), pct(r.cv.fpr), num(r.cv.auc),
          r.test ? pct(r.test.balanced_accuracy) : "–", r.test ? pct(r.test.fnr) : "–"],
      })), { numeric: [2, 3, 4, 5, 6, 7] });

    const three = DATA.threeclass;
    const rows = [];
    [["cv", "Validación cruzada"], ["test", "Test"]].forEach(([key, label]) => {
      if (!three[key]) return;
      ["all", "nitymed", "yawdd"].forEach((part) => {
        const m = three[key][part];
        if (!m) return;
        rows.push({
          best: part === "all",
          cells: [label, part === "all" ? "Ambos" : DATASETS[part], m.videos, pct(m.balanced_accuracy),
            pct(m.recall.Awake), pct(m.recall.Yawning), pct(m.recall.Microsleep),
            pct(m.awake_false_alarm_rate)],
        });
      });
    });
    table($("#threeclass-table"), ["Evaluación", "Dataset", "Videos", "Bal. acc.", "Acierto despierto",
      "Acierto bostezo", "Acierto microsueño", "Despiertos con alarma"], rows, { numeric: [2, 3, 4, 5, 6, 7] });
  }

  let systemDone = false;
  function fillSystemTable() {
    if (systemDone) return;
    systemDone = true;
    const groups = {};
    sortedVideos().forEach((v) => {
      const key = `${DATASETS[v.dataset]} · ${NAMES[v.category]} (${situation(v)})`;
      const g = groups[key] || (groups[key] = { videos: 0, Normal: 0, "Precaución": 0, Peligro: 0, n: 0 });
      g.videos++;
      M.analyse(MODEL, LEVELS, v).windows.forEach((w) => { g[w.level]++; g.n++; });
    });
    table($("#system-table"), ["Videos de test", "Videos", "Normal", "Precaución", "Peligro"],
      Object.entries(groups).map(([key, g]) => ({
        cells: [key, g.videos, pct(g.Normal / g.n, 0), pct(g["Precaución"] / g.n, 0), pct(g.Peligro / g.n, 0)],
      })), { numeric: [1, 2, 3, 4] });
  }
  document.querySelector('nav button[data-tab="results"]').addEventListener("click", () => {
    $("#system-table").innerHTML = "<tr><td class='muted'>Calculando…</td></tr>";
    setTimeout(fillSystemTable, 30);
  });

  // ---------- Charts ----------
  function drawChart(canvas, options) {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width) return;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.clearRect(0, 0, width, height);
    const pad = { left: 36, right: 8, top: 6, bottom: 18 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    const { xMin, xMax, yMin, yMax } = options;
    const x = (v) => pad.left + ((v - xMin) / Math.max(1, xMax - xMin)) * plotW;
    const y = (v) => pad.top + (1 - (Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * plotH;

    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = COLORS.muted;
    ctx.strokeStyle = COLORS.line;
    ctx.lineWidth = 1;
    [yMin, (yMin + yMax) / 2, yMax].forEach((v) => {
      ctx.beginPath(); ctx.moveTo(pad.left, y(v)); ctx.lineTo(width - pad.right, y(v)); ctx.stroke();
      ctx.fillText(num(v, 2), 2, y(v) + 4);
    });
    const step = Math.max(1, Math.ceil((xMax - xMin) / FPS / 6)) * FPS;
    for (let t = Math.ceil(xMin / step) * step; t <= xMax; t += step) {
      ctx.fillText(seconds(t), x(t) - 10, height - 4);
    }
    (options.lines || []).forEach((line) => {
      ctx.strokeStyle = line.color;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(pad.left, y(line.y)); ctx.lineTo(width - pad.right, y(line.y)); ctx.stroke();
      ctx.setLineDash([]);
    });
    (options.series || []).forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.5;
      ctx.beginPath();
      let started = false;
      s.points.forEach(([px, py]) => {
        if (px < xMin || px > xMax || py === null || Number.isNaN(py)) { started = false; return; }
        if (!started) { ctx.moveTo(x(px), y(py)); started = true; } else ctx.lineTo(x(px), y(py));
      });
      ctx.stroke();
    });
    if (options.cursor !== undefined) {
      ctx.strokeStyle = COLORS.text;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x(options.cursor), pad.top); ctx.lineTo(x(options.cursor), pad.top + plotH); ctx.stroke();
    }
  }

  // Coloured bar: the level of each window from its end to the next window's end.
  function drawStrip(canvas, windows, range) {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width) return;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.clearRect(0, 0, width, height);
    const left = 36, right = 8;
    const x = (v) => left + ((v - range.xMin) / Math.max(1, range.xMax - range.xMin)) * (width - left - right);
    ctx.fillStyle = COLORS.line;
    ctx.fillRect(left, 4, width - left - right, height - 8);
    windows.forEach((w, i) => {
      const next = i + 1 < windows.length ? windows[i + 1].end : w.end + MODEL.stride;
      const from = Math.max(range.xMin, w.end), to = Math.min(range.xMax, next);
      if (to <= from) return;
      ctx.fillStyle = COLORS[w.level];
      ctx.fillRect(Math.floor(x(from)), 4, Math.ceil(x(to) - x(from)) + 1, height - 8);
    });
  }

  // ---------- Monitor (level + readings + charts), shared by the three modes ----------
  // Why the current level was chosen (evidence gate + model probability).
  function reason(w) {
    const e = w.evidence;
    if (e && !e.any) return "sin signos de somnolencia en el último minuto";
    if (w.level === "Normal" && e) {
      return e.yawn ? "boca abierta, pero el modelo no ve somnolencia"
        : "ojos entrecerrados sin bostezo: el modelo no lo confirma";
    }
    const parts = [];
    if (e && e.closures) parts.push(`${e.closures} cierre${e.closures > 1 ? "s" : ""} ≥ 0,5 s`);
    if (e && e.yawns) parts.push(`${e.yawns} bostezo${e.yawns > 1 ? "s" : ""}`);
    if (e && e.perclos >= LEVELS.gate.perclos && !e.closures && !e.yawns) parts.push(`PERCLOS ${pct(e.perclos, 0)}`);
    if (Array.isArray(w.rolling)) {
      const best = w.rolling.indexOf(Math.max(...w.rolling));
      parts.push(`modelo: ${NAMES[CLASSES[best]].toLowerCase()} ${num(w.rolling[best], 2)}`);
    } else parts.push(`prob. media ${num(w.rolling, 2)}`);
    return parts.join(" · ");
  }

  function createMonitor(container) {
    container.innerHTML = `
      <div class="status">
        <div>
          <div class="level"><div class="name">–</div><div class="detail">esperando datos</div></div>
          <div class="readings">
            <div class="reading"><div class="label">Tiempo</div><div class="value" data-r="time">–</div></div>
            <div class="reading"><div class="label">EAR</div><div class="value" data-r="ear">–</div></div>
            <div class="reading"><div class="label">MAR</div><div class="value" data-r="mar">–</div></div>
            <div class="reading"><div class="label">PERCLOS</div><div class="value" data-r="perclos">–</div></div>
            <div class="reading"><div class="label">P. despierto</div><div class="value" data-r="p0">–</div></div>
            <div class="reading"><div class="label">P. bostezo</div><div class="value" data-r="p1">–</div></div>
            <div class="reading"><div class="label">P. microsueño</div><div class="value" data-r="p2">–</div></div>
          </div>
          <div class="evidence">
            <span class="chip" data-e="closure">Ojos cerrados ≥ 0,5 s</span>
            <span class="chip" data-e="perclos">PERCLOS ≥ 10 %</span>
            <span class="chip" data-e="yawn">Bostezo visible</span>
          </div>
        </div>
        <div>
          <div class="chart"><div class="title">EAR, apertura de ojos (línea: ojo cerrado, EAR &lt; ${num(LEVELS.gate.ear_closed, 2)})</div><canvas data-c="ear"></canvas></div>
          <div class="chart"><div class="title">MAR, apertura de boca</div><canvas data-c="mar"></canvas></div>
          <div class="chart"><div class="title">Probabilidad media (12 s) de cada clase:
            <span style="color:${COLORS.Normal}">despierto</span>, <span style="color:${COLORS["Precaución"]}">bostezo</span> y
            <span style="color:${COLORS.Peligro}">microsueño</span></div><canvas data-c="p"></canvas></div>
          <div class="chart"><div class="title">Nivel a lo largo del tiempo</div><canvas class="strip" data-c="strip"></canvas></div>
          <div class="verdict" hidden></div>
        </div>
      </div>`;
    const read = (key) => container.querySelector(`[data-r="${key}"]`);
    const canvas = (key) => container.querySelector(`[data-c="${key}"]`);
    let last = null;

    function render(state) {
      last = state;
      const { features, windows, cursor, xMin = 0, xMax } = state;
      const end = Math.min(cursor, features.ear.length);
      const visible = windows.filter((w) => w.end <= end);
      const current = visible[visible.length - 1];
      const level = container.querySelector(".level");
      level.className = "level" + (current ? " " + current.level : "");
      level.querySelector(".name").textContent = current ? current.level : "–";
      level.querySelector(".detail").textContent = current ? reason(current) : "se necesitan 30 fotogramas";
      let t = Math.max(0, end - 1);
      while (t > 0 && !features.detected[t] && end - t < FPS) t--;
      read("time").textContent = seconds(end);
      read("ear").textContent = features.detected[t] ? num(features.ear[t]) : "sin cara";
      read("mar").textContent = features.detected[t] ? num(features.mar[t]) : "sin cara";
      read("perclos").textContent = current ? pct(current.perclos, 0) : "–";
      [0, 1, 2].forEach((c) => {
        read(`p${c}`).textContent = current ? num(current.rolling[c], 2) : "–";
      });
      const e = current && current.evidence;
      const chip = (key, on) => container.querySelector(`[data-e="${key}"]`).classList.toggle("on", !!on);
      chip("closure", e && e.closures > 0);
      chip("perclos", e && e.perclosHigh);
      chip("yawn", e && e.yawn);

      const range = { xMin, xMax: xMax ?? features.ear.length };
      const upTo = (values) => {
        const pts = [];
        for (let i = Math.max(0, Math.floor(range.xMin)); i < end; i++) pts.push([i, features.detected[i] ? values[i] : null]);
        return pts;
      };
      drawChart(canvas("ear"), { ...range, yMin: 0, yMax: 0.45, cursor: end,
        lines: [{ y: LEVELS.gate.ear_closed, color: COLORS.Peligro }],
        series: [{ points: upTo(features.ear), color: COLORS.accent }] });
      drawChart(canvas("mar"), { ...range, yMin: 0, yMax: 1, cursor: end,
        series: [{ points: upTo(features.mar), color: COLORS.accent }] });
      drawChart(canvas("p"), { ...range, yMin: 0, yMax: 1, cursor: end,
        series: CLASSES.map((_, c) => ({
          points: visible.map((w) => [w.end, w.rolling[c]]), color: CLASS_COLORS[c], width: 2,
        })) });

      drawStrip(canvas("strip"), visible, range);

      const verdict = container.querySelector(".verdict");
      verdict.hidden = !state.verdict;
      if (state.verdict) verdict.innerHTML = state.verdict;
    }

    window.addEventListener("resize", () => { if (last) render(last); });
    return { render };
  }

  // Video-level decision of the model (Sprint 4 protocol): class with the highest
  // mean probability over all windows. The level shares include the evidence gate.
  function videoVerdict(windows, truth) {
    if (!windows.length) return "No hay ventanas con cara.";
    const mean = CLASSES.map((_, c) => windows.reduce((s, w) => s + w.probability[c], 0) / windows.length);
    const best = mean.indexOf(Math.max(...mean));
    const predicted = NAMES[CLASSES[best]];
    const shares = { Normal: 0, "Precaución": 0, Peligro: 0 };
    windows.forEach((w) => { shares[w.level]++; });
    const spread = Object.entries(shares).map(([k, v]) => `${k} ${pct(v / windows.length, 0)}`).join(" · ");
    let text = `<b>Tiempo en cada nivel (sistema completo):</b> ${spread}.`;
    const sure = mean[best] >= 0.5 ? "" : " — poco seguro: ninguna clase pasa de 0,5";
    text += `<br><span class="muted small">Solo el modelo, sin la regla de evidencia: clase más probable
      ${predicted.toLowerCase()} (${num(mean[best], 2)})${sure}.`;
    if (truth) {
      const ok = truth === predicted;
      text += ` Clase real: <b>${truth}</b> — <b style="color:${ok ? COLORS.Normal : COLORS.Peligro}">${ok ? "acierto" : "error"}</b>.`;
    }
    return text + "</span>";
  }

  // ---------- Mode 1: replay test videos ----------
  function setupReplay() {
    const select = $("#replay-video");
    select.innerHTML = sortedVideos().map((v) =>
      `<option value="${v.id}">${NAMES[v.category]} (${situation(v)}) · ${DATASETS[v.dataset]} ${v.id} · ${seconds(v.frames)}</option>`
    ).join("");
    const monitor = createMonitor($("#replay-monitor"));
    const play = $("#replay-play");
    let state = null;
    let playing = false;
    let lastTime = 0;

    function load() {
      const video = DATA.videos.find((v) => v.id === select.value);
      const analysis = M.analyse(MODEL, LEVELS, video);
      state = { ...analysis, truth: NAMES[video.category] };
      state.cursor = state.features.ear.length;
      state.verdict = videoVerdict(state.windows, state.truth);
      stop();
      monitor.render(state);
    }
    function stop() { playing = false; play.textContent = "Reproducir"; }
    function frame(now) {
      if (!playing) return;
      const dt = (now - lastTime) / 1000;
      lastTime = now;
      state.cursor = Math.min(state.features.ear.length, state.cursor + dt * FPS * Number($("#replay-speed").value));
      finished();
      monitor.render(state);
      if (playing) requestAnimationFrame(frame);
    }
    function finished() {
      if (state.cursor >= state.features.ear.length) {
        state.verdict = videoVerdict(state.windows, state.truth);
        stop();
      } else state.verdict = null;
    }
    play.addEventListener("click", () => {
      if (playing) { stop(); return; }
      if (state.cursor >= state.features.ear.length) state.cursor = 0;
      playing = true;
      play.textContent = "Pausa";
      lastTime = performance.now();
      requestAnimationFrame(frame);
    });
    $("#replay-end").addEventListener("click", () => {
      state.cursor = state.features.ear.length;
      finished();
      monitor.render(state);
    });
    select.addEventListener("change", load);
    load();
  }

  // ---------- Mode 2: synthetic driver ----------
  const SLIDERS = [
    { key: "ear", label: "Apertura normal de ojos (EAR)", min: 0.22, max: 0.36, step: 0.01, format: (v) => num(v, 2) },
    { key: "blinks", label: "Parpadeos por minuto", min: 0, max: 30, step: 1, format: (v) => v },
    { key: "microsleeps", label: "Microsueños por minuto", min: 0, max: 8, step: 1, format: (v) => v },
    { key: "microsleepSeconds", label: "Duración del microsueño", min: 0.5, max: 4, step: 0.5, format: (v) => num(v, 1) + " s" },
    { key: "yawns", label: "Bostezos por minuto", min: 0, max: 6, step: 1, format: (v) => v },
    { key: "yawnSeconds", label: "Duración del bostezo", min: 2, max: 8, step: 1, format: (v) => v + " s" },
  ];
  // Calibrated on the real videos (see simulate.js): a 5/min x 3 s microsleep
  // pattern gives PERCLOS ~27 %, close to the median microsleep video (26 %).
  const PRESETS = {
    blinks: { ear: 0.3, blinks: 15, microsleeps: 0, microsleepSeconds: 3, yawns: 0, yawnSeconds: 5 },
    microsleep: { ear: 0.3, blinks: 10, microsleeps: 5, microsleepSeconds: 3, yawns: 0, yawnSeconds: 5 },
    yawns: { ear: 0.3, blinks: 15, microsleeps: 0, microsleepSeconds: 3, yawns: 3, yawnSeconds: 5 },
    mixed: { ear: 0.3, blinks: 10, microsleeps: 4, microsleepSeconds: 3, yawns: 2, yawnSeconds: 5 },
  };

  function setupSimulator() {
    const container = $("#sim-sliders");
    const values = { ...PRESETS[$("#sim-preset").value] };
    container.innerHTML = SLIDERS.map((s) => `
      <label>${s.label}: <output data-o="${s.key}"></output>
        <input type="range" data-s="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}">
      </label>`).join("");
    const monitor = createMonitor($("#sim-monitor"));

    function sync() {
      SLIDERS.forEach((s) => {
        container.querySelector(`[data-s="${s.key}"]`).value = values[s.key];
        container.querySelector(`[data-o="${s.key}"]`).textContent = s.format(values[s.key]);
      });
    }
    function run() {
      const analysis = M.analyse(MODEL, LEVELS, window.DrowsySim.synthesize(values, FPS));
      monitor.render({ ...analysis, cursor: analysis.features.ear.length,
        verdict: videoVerdict(analysis.windows, null) });
    }
    SLIDERS.forEach((s) => {
      container.querySelector(`[data-s="${s.key}"]`).addEventListener("input", (e) => {
        values[s.key] = Number(e.target.value);
        container.querySelector(`[data-o="${s.key}"]`).textContent = s.format(values[s.key]);
        run();
      });
    });
    $("#sim-preset").addEventListener("change", (e) => {
      Object.assign(values, PRESETS[e.target.value]);
      sync();
      run();
    });
    sync();
    run();
  }

  // ---------- Mode 3: camera or local video with MediaPipe in the browser ----------
  const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35";
  const LANDMARKER = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";
  const MAX_FRAMES = 5 * 60 * FPS;

  function setupLive() {
    const video = $("#live-video");
    const message = $("#live-message");
    const stopButton = $("#live-stop");
    const monitor = createMonitor($("#live-monitor"));
    let landmarker = null;
    let running = false;
    let stream = null;
    let series, windows, sinceWindow, lastSample, timestamp;

    async function loadLandmarker() {
      if (landmarker) return landmarker;
      message.textContent = "Cargando MediaPipe…";
      const vision = await import(`${MEDIAPIPE}/vision_bundle.mjs`);
      const files = await vision.FilesetResolver.forVisionTasks(`${MEDIAPIPE}/wasm`);
      const options = (delegate) => ({
        baseOptions: { modelAssetPath: LANDMARKER, delegate },
        runningMode: "VIDEO", numFaces: 2,
      });
      try {
        landmarker = await vision.FaceLandmarker.createFromOptions(files, options("GPU"));
      } catch (error) {
        landmarker = await vision.FaceLandmarker.createFromOptions(files, options("CPU"));
      }
      return landmarker;
    }

    function reset() {
      series = { ear: [], left_ear: [], right_ear: [], mar: [], detected: [] };
      windows = [];
      sinceWindow = 0;
      lastSample = -Infinity;
      timestamp = 0;
    }

    // The driver is the largest detected face, as in Sprint 3.
    function sample() {
      // VIDEO mode needs strictly increasing timestamps.
      timestamp = Math.max(timestamp + 1, Math.round(performance.now()));
      const result = landmarker.detectForVideo(video, timestamp);
      const faces = result.faceLandmarks || [];
      if (!faces.length) {
        ["ear", "left_ear", "right_ear", "mar"].forEach((k) => series[k].push(null));
        series.detected.push(0);
        return;
      }
      const area = (face) => {
        const xs = face.map((p) => p.x), ys = face.map((p) => p.y);
        return (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
      };
      const face = faces.reduce((a, b) => (area(b) > area(a) ? b : a));
      const w = video.videoWidth, h = video.videoHeight;
      const points = face.map((p) => [p.x * w, p.y * h, p.z * w]);
      const f = M.frameFeatures(points);
      ["ear", "left_ear", "right_ear", "mar"].forEach((k) => series[k].push(f[k]));
      series.detected.push(1);
    }

    function addWindow() {
      const total = series.ear.length;
      const start = total - MODEL.sequence_length;
      const slice = {};
      Object.keys(series).forEach((k) => { slice[k] = series[k].slice(start); });
      const window = M.buildWindow(MODEL, M.framesToFeatures(slice), 0);
      if (!window) return;
      windows.push({ start, end: total, perclos: window.perclos, probability: M.predictWindow(MODEL, window.rows) });
      M.addLevels(LEVELS, windows, M.framesToFeatures(series), FPS);
    }

    function loop() {
      if (!running) return;
      const now = stream ? performance.now() : video.currentTime * 1000;
      if (video.readyState >= 2 && !video.paused && now - lastSample >= 1000 / FPS) {
        lastSample = now;
        sample();
        sinceWindow++;
        if (series.ear.length >= MODEL.sequence_length && sinceWindow >= MODEL.stride) {
          sinceWindow = 0;
          addWindow();
        }
        if (series.ear.length > MAX_FRAMES) {
          const drop = series.ear.length - MAX_FRAMES;
          Object.keys(series).forEach((k) => series[k].splice(0, drop));
          windows = windows.map((w) => ({ ...w, start: w.start - drop, end: w.end - drop })).filter((w) => w.start >= 0);
        }
        const total = series.ear.length;
        monitor.render({
          features: M.framesToFeatures(series), windows, cursor: total,
          xMin: Math.max(0, total - 60 * FPS), xMax: Math.max(total, 60 * FPS),
          verdict: null,
        });
      }
      if (!stream && video.ended) { stop(); message.textContent = "Video terminado."; return; }
      requestAnimationFrame(loop);
    }

    async function start(source) {
      stop();
      try {
        await loadLandmarker();
        reset();
        if (source === "camera") {
          stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
          video.srcObject = stream;
        } else {
          video.srcObject = null;
          video.src = URL.createObjectURL(source);
        }
        await video.play();
        running = true;
        stopButton.disabled = false;
        message.textContent = "Analizando… mantén la cara visible y de frente.";
        requestAnimationFrame(loop);
      } catch (error) {
        message.textContent = "No se pudo iniciar: " + (error && error.message ? error.message : error) +
          ". Si abriste el archivo con doble clic, prueba con el servidor local (ver web/README.md).";
      }
    }

    function stop() {
      running = false;
      stopButton.disabled = true;
      if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
      video.pause();
      if (windows && windows.length) {
        monitor.render({
          features: M.framesToFeatures(series), windows, cursor: series.ear.length,
          xMin: Math.max(0, series.ear.length - 60 * FPS), xMax: Math.max(series.ear.length, 60 * FPS),
          verdict: videoVerdict(windows, null),
        });
      }
    }

    $("#live-camera").addEventListener("click", () => start("camera"));
    $("#live-file").addEventListener("change", (e) => { if (e.target.files[0]) start(e.target.files[0]); });
    stopButton.addEventListener("click", () => { stop(); message.textContent = "Detenido."; });
  }

  fillProject();
  fillData();
  fillResults();
  setupReplay();
  setupSimulator();
  setupLive();
  openFromHash();
})();

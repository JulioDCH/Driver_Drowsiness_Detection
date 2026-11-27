// Synthetic driver signals for the simulator tab. Levels are calibrated on the
// train+val NITYMED videos: median open-eye EAR ~0.28-0.31, frame-to-frame
// noise ~0.02, PERCLOS ~26 % in microsleep videos, yawn MAR peaks ~0.8.
(function (root) {
  "use strict";

  function seededRandom(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // 60 s of per-frame EAR/MAR. p: ear, blinks, microsleeps, microsleepSeconds,
  // yawns, yawnSeconds (rates per minute).
  function synthesize(p, fps = 25, seed = 7) {
    const random = seededRandom(seed);
    const n = 60 * fps;
    const gauss = () => Math.sqrt(-2 * Math.log(random() + 1e-12)) * Math.cos(2 * Math.PI * random());
    const ear = Array.from({ length: n }, () => p.ear + 0.02 * gauss());
    const mar = Array.from({ length: n }, () => 0.02 + Math.abs(0.008 * gauss()));
    // Evenly spread events with some jitter, so the rate per minute is exact.
    const events = (perMinute, length) => {
      const starts = [];
      const gap = n / Math.max(perMinute, 1);
      for (let k = 0; k < perMinute; k++) {
        const s = Math.floor(k * gap + random() * Math.max(1, gap - length));
        if (s < n) starts.push(s);
      }
      return starts;
    };
    events(p.blinks, 5).forEach((s) => {
      [0.6, 0.25, 0.2, 0.35, 0.7].forEach((f, i) => { if (s + i < n) ear[s + i] *= f; });
    });
    const sleepLength = Math.round(p.microsleepSeconds * fps);
    events(p.microsleeps, sleepLength).forEach((s) => {
      for (let i = 0; i < sleepLength && s + i < n; i++) {
        const depth = Math.min(1, Math.min(i, sleepLength - 1 - i) / 3);
        ear[s + i] = ear[s + i] * (1 - depth) + (0.07 + 0.02 * gauss()) * depth;
      }
    });
    const yawnLength = Math.round(p.yawnSeconds * fps);
    events(p.yawns, yawnLength).forEach((s) => {
      for (let i = 0; i < yawnLength && s + i < n; i++) {
        const shape = Math.pow(Math.sin((Math.PI * i) / yawnLength), 1.5);
        mar[s + i] += 0.8 * shape;
        ear[s + i] *= 1 - 0.35 * shape;
      }
    });
    return {
      ear,
      left_ear: ear.map((v) => v - 0.013),
      right_ear: ear.map((v) => v + 0.013),
      mar,
      detected: ear.map(() => 1),
    };
  }

  const api = { synthesize };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DrowsySim = api;
})(typeof window !== "undefined" ? window : globalThis);

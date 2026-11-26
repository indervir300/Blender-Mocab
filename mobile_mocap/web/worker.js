// Mocap Studio inference worker: runs ONE MediaPipe task (pose, hand or face) off the main thread.
// Three workers run in parallel, so a frame costs max(pose, hand, face) instead of their sum.
// Classic worker on purpose: the MediaPipe wasm loader uses importScripts(), which module workers forbid.

// Everything is wrapped in an IIFE: the MediaPipe bundle shares this global scope and declares
// short top-level names of its own (e.g. `P`), so nothing here may leak into it.
(() => {
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
importScripts("pack.js");
const P = self.MocapPack;

let task = null, kind = null, vision = null;

// jsDelivr serves .cjs with a non-JavaScript MIME type, which importScripts() rejects:
// fetch the CommonJS bundle and load it through a text/javascript Blob URL instead.
async function loadVision() {
  const src = await (await fetch(MP + "/vision_bundle.cjs")).text();
  self.module = { exports: {} };
  self.exports = self.module.exports;
  const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
  importScripts(url);
  URL.revokeObjectURL(url);
  return self.module.exports;
}

async function init(m) {
  kind = m.kind;
  vision = await loadVision();
  const files = await vision.FilesetResolver.forVisionTasks(MP + "/wasm");
  const cls = { pose: vision.PoseLandmarker, hand: vision.HandLandmarker, face: vision.FaceLandmarker }[kind];
  if (m.delegate === "CPU") {
    task = await cls.createFromOptions(files, P.taskOptions(kind, m.model, "CPU"));
    return "CPU";
  }
  try {
    task = await cls.createFromOptions(files, P.taskOptions(kind, m.model, "GPU"));
    return "GPU";
  } catch (e) {
    if (m.gpuOnly) throw e;
    task = await cls.createFromOptions(files, P.taskOptions(kind, m.model, "CPU"));
    return "CPU";
  }
}

self.onmessage = async e => {
  const m = e.data;
  if (m.type === "init") {
    try {
      const delegate = await init(m);
      self.postMessage({ type: "ready", kind, delegate });
    } catch (err) {
      self.postMessage({ type: "error", kind: m.kind, message: String((err && err.message) || err) });
    }
  } else if (m.type === "detect") {
    const t0 = performance.now();
    let data = null, error = null;
    try {
      data = P.pack[kind](task.detectForVideo(m.bitmap, m.ts));
    } catch (err) {
      error = String((err && err.message) || err);
    } finally {
      if (m.bitmap && m.bitmap.close) m.bitmap.close();
    }
    self.postMessage({ type: "result", id: m.id, kind, data, error, ms: performance.now() - t0 });
  } else if (m.type === "close") {
    try { if (task) task.close(); } catch (err) { /* ignore */ }
    self.close();
  }
};
})();

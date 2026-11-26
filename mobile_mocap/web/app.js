// Mocap Studio web client (v4): camera / video / demo -> MediaPipe -> Blender over WebSocket.
//
// Accuracy-first pipeline:
// * Every enabled model (pose, hands, face) runs on every processed frame.
// * Each model runs in its own Web Worker (GPU), in parallel: a frame costs the slowest model,
//   not the sum of all three. Falls back to the main thread per model when a worker can't use the GPU.
// * Hands are paired to the body wrists of the SAME frame (no left/right swaps).
// * Video files can be captured frame-exact: every source frame is tracked once and sent with its
//   exact media timestamp + source FPS, so Blender keys one keyframe per video frame.

const VERSION = "4.0.0";
const $ = id => document.getElementById(id);
const $$ = sel => Array.from(document.querySelectorAll(sel));
const video = $("video"), stage = $("stage"), hud = $("hud"), g = hud.getContext("2d");
$("ver").textContent = "v" + VERSION;

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODELS = "https://storage.googleapis.com/mediapipe-models/";
const MODEL_URL = {
  face: MODELS + "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
  hand: MODELS + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
  pose_full: MODELS + "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
  pose_heavy: MODELS + "pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
};
const KINDS = ["pose", "hand", "face"];
const KIND_LABEL = { pose: "Body", hand: "Hands", face: "Face" };
const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || !!(navigator.userAgentData && navigator.userAgentData.mobile);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const r4 = v => Math.round(v * 10000) / 10000;

// ======================================================================= Settings
const DEFAULTS = {
  mode: "FULL", trackBody: true, trackHands: true, trackFace: true, mirror: true,
  overlay: "all", recCountdown: 0, poseModel: "full", camRes: "720", camFps: "30",
  engine: "auto", videoFps: "auto",
};
const STORE = "mocap_studio_v4";
const S = Object.assign({}, DEFAULTS);
try {
  const saved = JSON.parse(localStorage.getItem(STORE) || "{}");
  for (const k of Object.keys(DEFAULTS)) if (k in saved) S[k] = saved[k];
} catch (e) { /* storage blocked */ }
if (!MODEL_URL["pose_" + S.poseModel]) S.poseModel = "full";
const save = () => { try { localStorage.setItem(STORE, JSON.stringify(S)); } catch (e) { /* ignore */ } };

const statusEl = $("status");
let lastStatus = "";
function setStatus(text, kind) {
  if (text === lastStatus && statusEl.dataset.kind === (kind || "")) return;
  lastStatus = text;
  statusEl.textContent = text;
  statusEl.dataset.kind = kind || "";
}

// ======================================================================= Blender link
let ws = null, wsOpen = false, pendingCalibrate = false, localChangeAt = 0;
let blender = { rec: false, frame: 0 };

function connectBlender() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  try {
    ws = new WebSocket(proto + "//" + location.host + "/ws");
  } catch (e) {
    setTimeout(connectBlender, 2000);
    return;
  }
  ws.onopen = () => {
    wsOpen = true;
    $("link").dataset.state = "ok";
    $("linkText").textContent = "Blender connected";
    send({ type: "cmd", cmd: "set_mode", mode: S.mode });
    send({ type: "cmd", cmd: "set_mirror", on: S.mirror });
  };
  ws.onmessage = ev => {
    try {
      const m = JSON.parse(ev.data);
      if (m.type === "status") onBlenderStatus(m);
    } catch (e) { /* ignore */ }
  };
  ws.onclose = () => {
    wsOpen = false;
    $("link").dataset.state = "warn";
    $("linkText").textContent = "Reconnecting…";
    setTimeout(connectBlender, 1200);
  };
  ws.onerror = () => {};
}

// Live frames are dropped when the socket backs up (latest pose wins); commands never are.
function send(obj) {
  const body = JSON.stringify(obj);
  if (ws && wsOpen && ws.readyState === 1) {
    if (obj.type === "cmd" || ws.bufferedAmount < 128 * 1024) ws.send(body);
  } else if (obj.type === "cmd") {
    fetch("/frame", { method: "POST", body, headers: { "Content-Type": "application/json" } }).catch(() => {});
  }
}

// Frame-exact capture: wait for the socket instead of dropping, preserving order with commands.
async function sendReliable(obj) {
  const body = JSON.stringify(obj);
  for (;;) {
    if (ws && wsOpen && ws.readyState === 1 && ws.bufferedAmount < 64 * 1024) { ws.send(body); return true; }
    if (exact.cancel) return false;
    await sleep(wsOpen ? 2 : 100);
  }
}

function onBlenderStatus(m) {
  blender = m;
  const rec = !!m.rec;
  $("recPill").hidden = !rec;
  $("recText").textContent = "REC " + m.frame;
  for (const b of $$('[data-act="rec"]')) {
    b.classList.toggle("is-on", rec);
    const l = b.querySelector("span:last-child");
    if (l) l.textContent = rec ? "Stop" : "Record";
  }
  $("rigText").textContent = m.rig || "No rig";
  $("linkText").textContent = m.rig ? "Blender live" : "Blender connected";
  if (performance.now() - localChangeAt > 1500) {
    if (m.mode && m.mode !== S.mode) setMode(m.mode, false);
    if (typeof m.mirror === "boolean" && m.mirror !== S.mirror) { S.mirror = m.mirror; save(); syncUI(); }
  }
  $("bRig").textContent = m.rig || "–";
  $("bTake").textContent = m.take || "live only";
  $("bFrame").textContent = m.frame;
  $("bRate").textContent = (m.fps || 0) + " /s";
  $("bSolve").textContent = m.solve_ms != null ? m.solve_ms + " ms" : "–";
  $("bParts").textContent = m.parts || "–";
}

// ======================================================================= Inference engines
// One engine per model kind. Each exposes detect(source, ts) -> Promise<{data, ms}>.
const engines = {}, loadingEng = {};
const ms = { pose: 0, hand: 0, face: 0, frame: 0 };

function needKind(kind) {
  if (kind === "pose") return S.trackBody;
  if (kind === "hand") return S.trackHands;
  return S.trackFace;
}
const modelFor = kind => (kind === "pose" ? MODEL_URL["pose_" + S.poseModel] : MODEL_URL[kind]);

function workerEngine(kind, model) {
  return new Promise((resolve, reject) => {
    let w;
    try { w = new Worker("worker.js"); } catch (e) { reject(e); return; }
    let pending = null, id = 0, closed = false;
    const fail = err => {
      clearTimeout(timer);
      closed = true;
      w.terminate();
      if (pending) { pending.rej(err); pending = null; }
      reject(err);
    };
    const timer = setTimeout(() => fail(new Error("worker init timeout")), 90000);
    w.onerror = e => { e.preventDefault(); fail(new Error(e.message || "worker failed")); };
    w.onmessage = e => {
      const m = e.data;
      if (m.type === "ready") {
        clearTimeout(timer);
        resolve({
          kind, model, where: "worker", delegate: m.delegate,
          async detect(bitmap, ts) {
            if (closed) { bitmap.close(); throw new Error("closed"); }
            return new Promise((res, rej) => {
              pending = { res, rej };
              w.postMessage({ type: "detect", id: ++id, bitmap, ts }, [bitmap]);
            });
          },
          close() {
            closed = true;
            if (pending) { pending.rej(new Error("closed")); pending = null; }
            w.postMessage({ type: "close" });
            setTimeout(() => w.terminate(), 1000);
          },
        });
      } else if (m.type === "error") {
        fail(new Error(m.message));
      } else if (m.type === "result" && pending) {
        const p = pending;
        pending = null;
        if (m.error) p.rej(new Error(m.error)); else p.res({ data: m.data, ms: m.ms });
      }
    };
    w.postMessage({ type: "init", kind, model, gpuOnly: true });
  });
}

let visionMain = null, visionFiles = null;
async function mainEngine(kind, model) {
  if (!visionMain) {
    visionMain = await import(MP + "/vision_bundle.mjs");
    visionFiles = await visionMain.FilesetResolver.forVisionTasks(MP + "/wasm");
  }
  const cls = { pose: visionMain.PoseLandmarker, hand: visionMain.HandLandmarker, face: visionMain.FaceLandmarker }[kind];
  let task, delegate = "GPU";
  try {
    task = await cls.createFromOptions(visionFiles, MocapPack.taskOptions(kind, model, "GPU"));
  } catch (e) {
    delegate = "CPU";
    task = await cls.createFromOptions(visionFiles, MocapPack.taskOptions(kind, model, "CPU"));
  }
  return {
    kind, model, where: "main", delegate,
    async detect(bitmap, ts) {
      const t0 = performance.now();
      try {
        return { data: MocapPack.pack[kind](task.detectForVideo(bitmap, ts)), ms: performance.now() - t0 };
      } finally {
        bitmap.close();
      }
    },
    close() { try { task.close(); } catch (e) { /* ignore */ } },
  };
}

async function ensureEngines() {
  const jobs = [];
  for (const kind of KINDS) {
    const want = needKind(kind), model = modelFor(kind), cur = engines[kind];
    if (cur && (!want || cur.model !== model)) { cur.close(); delete engines[kind]; }
    if (!want || engines[kind] || loadingEng[kind]) continue;
    loadingEng[kind] = (async () => {
      setStatus("Loading " + KIND_LABEL[kind].toLowerCase() + " model…");
      let eng = null;
      if (S.engine !== "main" && typeof Worker !== "undefined" && typeof OffscreenCanvas !== "undefined") {
        try { eng = await workerEngine(kind, model); } catch (e) { console.warn("[mocap] worker " + kind + " unavailable:", e.message); }
      }
      if (!eng) eng = await mainEngine(kind, model);
      if (!needKind(kind) || modelFor(kind) !== model) { eng.close(); return; }
      engines[kind] = eng;
      renderEngineInfo();
    })()
      .catch(e => setStatus("Could not load " + KIND_LABEL[kind] + " model: " + e.message, "bad"))
      .finally(() => { loadingEng[kind] = null; });
    jobs.push(loadingEng[kind]);
  }
  await Promise.all(jobs);
}

function resetEngines() {
  for (const k of KINDS) if (engines[k]) { engines[k].close(); delete engines[k]; }
  if (sourceKind === "camera" || sourceKind === "video") ensureEngines();
}

function renderEngineInfo() {
  const parts = KINDS.filter(k => engines[k]).map(k => KIND_LABEL[k] + " " + (engines[k].where === "worker" ? "worker" : "main") + "·" + engines[k].delegate);
  $("engineInfo").textContent = parts.length ? parts.join("  ") : "–";
}

// MediaPipe needs strictly increasing timestamps per task.
let lastTs = 0;
function nextTs(want) {
  lastTs = Math.max(lastTs + 1, Math.round(want !== undefined ? want : performance.now()));
  return lastTs;
}

// Grab the current frame once per active model (cheap GPU-side copies). Once grabbed, the source
// may move on (next seek / next camera frame) while the models are still working on this frame.
async function grabFrame(src) {
  const kinds = KINDS.filter(k => engines[k] && needKind(k))
    .sort((a, b) => (engines[a].where === "worker" ? 0 : 1) - (engines[b].where === "worker" ? 0 : 1));
  const bitmaps = await Promise.all(kinds.map(() => createImageBitmap(src)));
  return { kinds, bitmaps };
}

async function runFrame(grab, ts) {
  const { kinds, bitmaps } = grab;
  const t0 = performance.now();
  const settled = await Promise.allSettled(kinds.map((k, i) => {
    const eng = engines[k];
    if (!eng) { bitmaps[i].close(); return Promise.reject(new Error("closed")); }
    return eng.detect(bitmaps[i], ts);
  }));
  ms.frame = ms.frame * 0.85 + (performance.now() - t0) * 0.15;
  const res = { pose: null, hands: null, face: null, ran: new Set(kinds) };
  settled.forEach((r, i) => {
    const k = kinds[i];
    if (r.status !== "fulfilled") { if (r.reason && r.reason.message !== "closed") console.warn("[mocap]", k, r.reason); return; }
    ms[k] = ms[k] * 0.85 + r.value.ms * 0.15;
    if (k === "pose") res.pose = r.value.data;
    else if (k === "hand") res.hands = r.value.data;
    else res.face = r.value.data;
  });
  return res;
}

// ======================================================================= Packet building
// MediaPipe's metric "world" hand landmarks are reliable for large hands, but for small / distant
// hands (full-body shots) they hallucinate depth and over-curl fingers by 30-50 deg. The image-space
// landmarks (x, y + relative z) are measured, so small hands blend toward them, rescaled to metric.
function handPoints(h, vw, vh) {
  const span = Math.hypot((h.scr[27] - h.scr[0]) * vw, (h.scr[28] - h.scr[1]) * vh);   // wrist -> middle MCP, px
  const wt = Math.max(0, Math.min(1, (span - 40) / 100));
  const out = new Array(63);
  if (wt >= 1) { for (let j = 0; j < 63; j++) out[j] = r4(h.wld[j]); return out; }
  const img = new Float32Array(63);
  for (let j = 0; j < 21; j++) { img[j * 3] = h.scr[j * 3] * vw; img[j * 3 + 1] = h.scr[j * 3 + 1] * vh; img[j * 3 + 2] = h.scr[j * 3 + 2] * vw; }
  const len = (a, i, k) => Math.hypot(a[k * 3] - a[i * 3], a[k * 3 + 1] - a[i * 3 + 1], a[k * 3 + 2] - a[i * 3 + 2]);
  const sc = len(h.wld, 0, 9) / Math.max(1e-6, len(img, 0, 9));
  for (let j = 0; j < 21; j++) for (let c = 0; c < 3; c++) {
    const im = (img[j * 3 + c] - img[c]) * sc + h.wld[c];
    out[j * 3 + c] = r4(h.wld[j * 3 + c] * wt + im * (1 - wt));
  }
  return out;
}

function buildPacket(res, t, vw, vh) {
  const pkt = { type: "frame", t, mode: S.mode };
  const pose = res.pose;
  if (pose && S.trackBody) {
    const w = new Array(99), s = new Array(99), v = new Array(33);
    for (let i = 0; i < 33; i++) {
      w[i * 3] = r4(pose.wld[i * 3]); w[i * 3 + 1] = r4(pose.wld[i * 3 + 1]); w[i * 3 + 2] = r4(pose.wld[i * 3 + 2]);
      const x = pose.scr[i * 4], y = pose.scr[i * 4 + 1];
      s[i * 3] = r4(x); s[i * 3 + 1] = r4(y); s[i * 3 + 2] = r4(pose.scr[i * 4 + 2]);
      v[i] = (x > 0.01 && x < 0.99 && y > 0.01 && y < 0.99) ? Math.round(pose.scr[i * 4 + 3] * 100) / 100 : 0;
    }
    pkt.pose = { w, s, v, has_face: !!(res.face && S.trackFace) };
  }
  if (res.face && S.trackFace) {
    const b = {};
    res.face.names.forEach((n, i) => { b[n] = Math.round(res.face.scores[i] * 1000) / 1000; });
    pkt.face = { m: res.face.m, b };
  }
  const hands = res.hands;
  if (hands && hands.length && S.trackHands) {
    // MediaPipe labels assume a mirrored image; the raw (unmirrored) frame is tracked, so "Left" = subject's right.
    const keys = hands.map(h => (h.label === "Left" ? "R" : "L"));
    if (pose) {
      const vis = i => pose.scr[i * 4 + 3];
      if (vis(15) > 0.3 && vis(16) > 0.3) {
        const d2 = (h, i) => (h.scr[0] - pose.scr[i * 4]) ** 2 + (h.scr[1] - pose.scr[i * 4 + 1]) ** 2;
        if (hands.length === 1) keys[0] = d2(hands[0], 15) <= d2(hands[0], 16) ? "L" : "R";
        else {
          const lr = d2(hands[0], 15) + d2(hands[1], 16), rl = d2(hands[0], 16) + d2(hands[1], 15);
          keys[0] = lr <= rl ? "L" : "R";
          keys[1] = keys[0] === "L" ? "R" : "L";
        }
      }
    }
    const map = {}, hs = {};
    hands.forEach((h, i) => {
      let key = keys[i];
      if (key in map) key = key === "L" ? "R" : "L";
      map[key] = handPoints(h, vw || 1280, vh || 720);
      hs[key] = [r4(h.scr[0]), r4(h.scr[1]), r4(Math.hypot(h.scr[27] - h.scr[0], h.scr[28] - h.scr[1]))];
      h.side = key;
    });
    pkt.hands = map;
    pkt.hs = hs;
  }
  return pkt;
}

// ======================================================================= HUD
let W = 640, H = 480;
const view = { pose: null, hands: [], face: null };
const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const UPPER = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [15, 19], [16, 20], [15, 17], [16, 18]];
const LOWER = [[23, 25], [25, 27], [27, 29], [29, 31], [27, 31], [24, 26], [26, 28], [28, 30], [30, 32], [28, 32]];

function resize() {
  const r = stage.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  W = Math.max(2, Math.round(r.width));
  H = Math.max(2, Math.round(r.height));
  hud.width = Math.round(W * dpr);
  hud.height = Math.round(H * dpr);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
}
new ResizeObserver(resize).observe(stage);

function videoRect() {
  if (sourceKind === "demo") return { ox: 0, oy: 0, rw: W, rh: H };
  const vw = video.videoWidth || W, vh = video.videoHeight || H, va = vw / vh;
  if (va > W / H) { const rh = W / va; return { ox: 0, oy: (H - rh) / 2, rw: W, rh }; }
  const rw = H * va;
  return { ox: (W - rw) / 2, oy: 0, rw, rh: H };
}

function renderHUD() {
  g.clearRect(0, 0, W, H);
  $("chipBody").classList.toggle("on", !!view.pose);
  $("chipFace").classList.toggle("on", !!view.face);
  $("chipHandL").classList.toggle("on", view.hands.some(h => h.side === "L"));
  $("chipHandR").classList.toggle("on", view.hands.some(h => h.side === "R"));
  if (S.overlay === "none") return;
  const r = videoRect(), flip = sourceKind === "camera" && facingMode === "user";
  const X = x => r.ox + (flip ? 1 - x : x) * r.rw, Y = y => r.oy + y * r.rh;
  g.lineCap = g.lineJoin = "round";
  const p = view.pose;
  if (p) {
    const ok = i => p[i * 4 + 3] > 0.5;
    g.strokeStyle = "#e8ecf1";
    g.lineWidth = 2.5;
    g.beginPath();
    for (const [a, b] of S.mode === "FULL" ? UPPER.concat(LOWER) : UPPER) {
      if (!ok(a) || !ok(b)) continue;
      g.moveTo(X(p[a * 4]), Y(p[a * 4 + 1]));
      g.lineTo(X(p[b * 4]), Y(p[b * 4 + 1]));
    }
    g.stroke();
    for (let i = 11; i < 33; i++) {
      if (!ok(i) || (S.mode !== "FULL" && i > 24)) continue;
      g.fillStyle = i % 2 ? "#4f8cff" : "#f2b33d";      // odd = subject's left
      g.beginPath(); g.arc(X(p[i * 4]), Y(p[i * 4 + 1]), 3.5, 0, 6.283); g.fill();
    }
  }
  if (S.overlay !== "all") return;
  for (const h of view.hands) {
    const s = h.scr;
    g.strokeStyle = h.side === "L" ? "#4f8cff" : "#f2b33d";
    g.lineWidth = 1.8;
    g.beginPath();
    for (const [a, b] of HAND_LINKS) { g.moveTo(X(s[a * 3]), Y(s[a * 3 + 1])); g.lineTo(X(s[b * 3]), Y(s[b * 3 + 1])); }
    g.stroke();
  }
  if (view.face) {
    g.fillStyle = "rgba(232,236,241,0.75)";
    const f = view.face;
    for (let i = 0; i < f.length; i += 6) g.fillRect(X(f[i]) - 0.8, Y(f[i + 1]) - 0.8, 1.6, 1.6);
  }
}

// ======================================================================= Frame processing
let sourceKind = null, facingMode = "user", videoURL = null, loopToken = 0, busy = false;
let inFrames = 0, trackFrames = 0, statAt = performance.now();

async function processFrame(src, t, extra, tsWant, afterGrab) {
  const grab = await grabFrame(src);
  if (afterGrab) afterGrab();
  const res = await runFrame(grab, nextTs(tsWant));
  const pkt = buildPacket(res, t, src.videoWidth, src.videoHeight);
  if (extra) Object.assign(pkt, extra);
  if (pendingCalibrate) { pkt.calibrate = true; pendingCalibrate = false; }
  trackFrames++;
  view.pose = res.ran.has("pose") ? (res.pose ? res.pose.scr : null) : null;
  view.hands = res.ran.has("hand") ? (res.hands || []) : [];
  view.face = res.ran.has("face") && res.face ? res.face.pts : null;
  renderHUD();
  const parts = [];
  if (pkt.pose) parts.push(S.mode === "FULL" ? "Full body" : "Upper body");
  if (pkt.hands) parts.push("Hands " + Object.keys(pkt.hands).sort().join("+"));
  if (pkt.face) parts.push("Face");
  if (!exact.running) setStatus(parts.length ? "Tracking " + parts.join(" · ") : "No subject in frame", parts.length ? "ok" : "bad");
  return pkt;
}

function liveTick(t) {
  if (busy || exact.running) return;
  busy = true;
  processFrame(video, t)
    .then(pkt => { if (pkt.pose || pkt.face || pkt.hands || pkt.calibrate) send(pkt); })
    .catch(e => setStatus("Tracker error: " + e.message, "bad"))
    .finally(() => { busy = false; });
}

const vfps = { samples: [], lastPF: null, lastMT: null };
function noteVideoFrame(meta) {
  if (vfps.lastPF !== null && meta.presentedFrames - vfps.lastPF === 1 && meta.mediaTime > vfps.lastMT) {
    vfps.samples.push(meta.mediaTime - vfps.lastMT);
    if (vfps.samples.length > 90) vfps.samples.shift();
  }
  vfps.lastPF = meta.presentedFrames;
  vfps.lastMT = meta.mediaTime;
}

function startLiveLoop() {
  const token = ++loopToken;
  let lastPF = -1;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const onFrame = (now, meta) => {
      if (token !== loopToken) return;
      video.requestVideoFrameCallback(onFrame);
      if (lastPF >= 0 && meta.presentedFrames > lastPF) inFrames += meta.presentedFrames - lastPF; else inFrames++;
      lastPF = meta.presentedFrames;
      if (sourceKind === "video") noteVideoFrame(meta);
      if (sourceKind === "camera") liveTick(Math.round(performance.now()));
      else if (sourceKind === "video") liveTick(Math.round(meta.mediaTime * 1000));
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    let lastVT = -1;
    const tick = () => {
      if (token !== loopToken) return;
      requestAnimationFrame(tick);
      if (video.readyState < 2 || video.currentTime === lastVT) return;
      lastVT = video.currentTime;
      inFrames++;
      liveTick(sourceKind === "video" ? Math.round(video.currentTime * 1000) : Math.round(performance.now()));
    };
    tick();
  }
}

setInterval(() => {
  const now = performance.now(), dt = (now - statAt) / 1000;
  const inFps = Math.round(inFrames / dt), trFps = Math.round(trackFrames / dt);
  inFrames = 0; trackFrames = 0; statAt = now;
  $("fps").textContent = trFps;
  $("sIn").textContent = sourceKind ? inFps : "–";
  $("sTrack").textContent = sourceKind ? trFps : "–";
  $("sFrame").textContent = ms.frame ? ms.frame.toFixed(1) : "–";
  for (const k of KINDS) {
    const on = engines[k] && needKind(k) && sourceKind && sourceKind !== "demo";
    const v = on ? ms[k] : 0;
    $("m_" + k).style.width = Math.min(100, (v / 40) * 100) + "%";
    $("v_" + k).textContent = on ? v.toFixed(1) + " ms" : "–";
  }
}, 1000);

// ======================================================================= Sources
function stopSource() {
  loopToken++;
  exact.cancel = true;
  if (video.srcObject) { for (const tr of video.srcObject.getTracks()) tr.stop(); video.srcObject = null; }
  video.pause();
  video.removeAttribute("src");
  video.load();
  if (videoURL) { URL.revokeObjectURL(videoURL); videoURL = null; }
  $("videoBar").hidden = true;
  $("srcBadge").hidden = true;
  view.pose = null; view.hands = []; view.face = null;
  g.clearRect(0, 0, W, H);
  sourceKind = null;
}

function showIntro(on) { $("intro").hidden = !on; }
function setSourceButtons(disabled) { for (const b of $$("[data-src]")) b.disabled = disabled; }

let wakeLock = null;
async function keepAwake() {
  try { if ("wakeLock" in navigator && document.visibilityState === "visible") wakeLock = await navigator.wakeLock.request("screen"); } catch (e) { /* ignore */ }
}
document.addEventListener("visibilitychange", () => { if (sourceKind && document.visibilityState === "visible") keepAwake(); });

async function startCamera(mode) {
  stopSource();
  facingMode = mode || "user";
  stage.style.setProperty("--flip", facingMode === "user" ? "-1" : "1");
  setSourceButtons(true);
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      throw new Error("camera needs HTTPS: open the https:// address shown in Blender's Mocap panel");
    setStatus("Requesting camera…");
    const res = { "480": [640, 480], "720": [1280, 720], "1080": [1920, 1080] }[S.camRes] || [1280, 720];
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facingMode }, width: { ideal: res[0] }, height: { ideal: res[1] }, frameRate: { ideal: parseInt(S.camFps, 10) || 30 } },
    });
    video.srcObject = stream;
    video.loop = false;
    await video.play();
    if (video.videoWidth) stage.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
    showIntro(false);
    $("srcBadge").textContent = facingMode === "user" ? "Front camera" : "Rear camera";
    $("srcBadge").hidden = false;
    sourceKind = "camera";
    keepAwake();
    resize();
    await ensureEngines();
    startLiveLoop();
  } catch (err) {
    sourceKind = null;
    showIntro(true);
    setStatus("Could not start camera: " + (err && err.message ? err.message : err), "bad");
  } finally {
    setSourceButtons(false);
  }
}

// ---------------------------------------------------------------- video files
const fmt = sec => (!isFinite(sec) || sec < 0) ? "0:00" : Math.floor(sec / 60) + ":" + String(Math.floor(sec % 60)).padStart(2, "0");
let seeking = false;

function updateTransport() {
  if (sourceKind !== "video") return;
  $("vPlay").textContent = video.paused ? "Play" : "Pause";
  $("vCur").textContent = fmt(video.currentTime);
  $("vDur").textContent = fmt(video.duration);
  if (!seeking && video.duration > 0) { $("vSeek").max = video.duration; $("vSeek").value = video.currentTime; }
  const f = currentVideoFps();
  $("vFpsInfo").textContent = f ? f.toFixed(f % 1 ? 3 : 0) + " fps" : "measuring fps…";
}

async function startVideo(file) {
  if (!file) return;
  stopSource();
  stage.style.setProperty("--flip", "1");
  if (S.mirror) {   // recorded footage is not a mirror: the character should match the actor directly
    S.mirror = false; save(); syncUI();
    localChangeAt = performance.now();
    send({ type: "cmd", cmd: "set_mirror", on: false });
  }
  vfps.samples = []; vfps.lastPF = null;
  videoURL = URL.createObjectURL(file);
  video.src = videoURL;
  video.loop = $("vLoop").checked;
  video.playbackRate = parseFloat($("vSpeed").value) || 1;
  setStatus("Loading " + file.name + "…");
  try {
    await new Promise((res, rej) => {
      video.onloadeddata = () => res();
      video.onerror = () => rej(new Error("unsupported or unreadable video"));
    });
  } catch (err) {
    setStatus(err.message, "bad");
    stopSource();
    showIntro(true);
    return;
  } finally {
    video.onloadeddata = video.onerror = null;
  }
  if (video.videoWidth) stage.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
  showIntro(false);
  $("videoBar").hidden = false;
  $("srcBadge").textContent = file.name.length > 28 ? file.name.slice(0, 26) + "…" : file.name;
  $("srcBadge").hidden = false;
  sourceKind = "video";
  resize();
  await ensureEngines();
  startLiveLoop();
  await video.play().catch(() => {});
  updateTransport();
}

const COMMON_FPS = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 120];
function currentVideoFps() {
  if (S.videoFps !== "auto") return parseFloat(S.videoFps);
  if (vfps.samples.length < 8) return null;
  const s = vfps.samples.slice().sort((a, b) => a - b);
  const f = 1 / s[s.length >> 1];
  const snap = COMMON_FPS.reduce((a, b) => (Math.abs(b - f) < Math.abs(a - f) ? b : a));
  return Math.abs(snap - f) / f < 0.02 ? snap : Math.round(f * 100) / 100;
}

async function measureVideoFps() {
  let f = currentVideoFps();
  if (f) return f;
  const wasPaused = video.paused, t0 = video.currentTime;
  video.muted = true;
  await video.play().catch(() => {});
  const until = performance.now() + 2500;
  while (!(f = currentVideoFps()) && performance.now() < until) await sleep(50);
  if (wasPaused) video.pause();
  video.currentTime = t0;
  return f || 30;
}

function seekTo(t) {
  return new Promise(resolve => {
    let done = false;
    const fin = () => { if (done) return; done = true; video.removeEventListener("seeked", fin); resolve(); };
    video.addEventListener("seeked", fin);
    setTimeout(fin, 2000);
    video.currentTime = t;
  });
}

// Frame-exact capture: step through every source frame, track it once, send with its exact time.
const exact = { running: false, cancel: false };
async function exactCapture(record) {
  if (sourceKind !== "video" || exact.running) return;
  await ensureEngines();
  const fps = await measureVideoFps();
  const total = Math.max(1, Math.floor(video.duration * fps + 1e-6));
  exact.running = true;
  exact.cancel = false;
  busy = false;
  video.pause();
  $("vExact").hidden = true; $("vCancel").hidden = false;
  document.body.classList.add("capturing");
  const tsBase = lastTs + 1000;
  if (record) {
    await sendReliable({ type: "cmd", cmd: "new_take" });
    await sendReliable({ type: "cmd", cmd: "record_set", on: true });
  }
  const t0 = performance.now();
  const frameTime = k => Math.min(video.duration - 1e-3, (k + 0.5) / fps);
  let i = 0, nextSeek = seekTo(frameTime(0));
  for (; i < total && !exact.cancel; i++) {
    await nextSeek;
    if (exact.cancel) break;
    const t = Math.round((i * 1000) / fps);
    // the next frame decodes while the models track this one
    const pkt = await processFrame(video, t, { src_fps: fps, exact: true }, tsBase + (i * 1000) / fps,
      () => { nextSeek = i + 1 < total ? seekTo(frameTime(i + 1)) : Promise.resolve(); });
    if (!(await sendReliable(pkt))) break;
    const rate = (i + 1) / ((performance.now() - t0) / 1000);
    $("progress").style.width = ((i + 1) / total) * 100 + "%";
    setStatus("Frame-exact capture: frame " + (i + 1) + " / " + total + " · " + rate.toFixed(1) + " frames/s", "ok");
    updateTransport();
  }
  const cancelled = exact.cancel;
  exact.cancel = false;
  if (record) await sendReliable({ type: "cmd", cmd: "record_set", on: false });
  exact.running = false;
  $("vExact").hidden = false; $("vCancel").hidden = true;
  $("progress").style.width = "0%";
  document.body.classList.remove("capturing");
  setStatus((cancelled ? "Capture stopped at frame " : "Captured all ") + i + " frames at " + fps + " fps" + (record ? " into a new Blender take." : "."), cancelled ? "" : "ok");
}

// ---------------------------------------------------------------- demo actor
function demoHand(side, t, phase) {
  const s = side === "L" ? 1 : -1, pts = [], curl = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.6 + phase));
  pts.push([0, 0, 0]);
  for (let j = 1; j < 5; j++) pts.push([-s * (0.022 + 0.017 * j) + s * 0.012 * j * curl * 0.4, -0.012 * j, -0.010 * j * (0.5 + curl * 0.4)]);
  for (const x of [-0.03, -0.01, 0.01, 0.03]) {
    let y = -0.08, z = 0, a = 0;
    pts.push([s * x, y, z]);
    for (let k = 1; k < 4; k++) { a += curl * (0.45 + 0.1 * k); y -= 0.024 * Math.cos(a); z -= 0.024 * Math.sin(a); pts.push([s * x, y, z]); }
  }
  return pts;
}

function startDemo() {
  stopSource();
  showIntro(false);
  $("srcBadge").textContent = "Demo actor";
  $("srcBadge").hidden = false;
  sourceKind = "demo";
  const token = ++loopToken;
  setStatus("Demo actor streaming " + S.mode + " to Blender", "ok");
  const tick = () => {
    if (token !== loopToken || sourceKind !== "demo") return;
    requestAnimationFrame(tick);
    const now = performance.now(), t = now / 1000;
    const pkt = { type: "frame", t: Math.round(now), mode: S.mode };
    const scr = new Float32Array(33 * 4), w = new Array(99).fill(0), s = new Array(99).fill(0.5), v = new Array(33).fill(0.99);
    const setP = (i, x, y, z) => {
      w[i * 3] = x; w[i * 3 + 1] = y; w[i * 3 + 2] = z;
      const sx = 0.5 + x * 0.42, sy = 0.54 + y * 0.42;
      s[i * 3] = sx; s[i * 3 + 1] = sy;
      scr[i * 4] = sx; scr[i * 4 + 1] = sy; scr[i * 4 + 3] = 0.99;
    };
    for (let i = 0; i < 33; i++) setP(i, 0, 0, 0);
    const sw = 0.07 * Math.sin(t * 1.3);
    setP(23, 0.11, 0, 0); setP(24, -0.11, 0, 0); setP(11, 0.19 + sw, -0.46, 0); setP(12, -0.19 + sw, -0.46, 0);
    setP(13, 0.40, -0.38 - 0.15 * Math.sin(t * 2.1), -0.06); setP(15, 0.52, -0.56 - 0.18 * Math.sin(t * 3.1), -0.18);
    setP(19, 0.57, -0.62, -0.21); setP(17, 0.59, -0.58, -0.16);
    setP(14, -0.37, -0.24, -0.05); setP(16, -0.45, -0.15 - 0.14 * Math.cos(t * 1.8), -0.20);
    setP(20, -0.50, -0.20, -0.24); setP(18, -0.52, -0.17, -0.19);
    setP(25, 0.11, 0.42, -0.08 * Math.max(0, Math.sin(t * 1.3))); setP(27, 0.11, 0.82, 0.03); setP(29, 0.11, 0.86, 0.06); setP(31, 0.11, 0.86, -0.09);
    setP(26, -0.11, 0.42, -0.08 * Math.max(0, -Math.sin(t * 1.3))); setP(28, -0.11, 0.82, 0.03); setP(30, -0.11, 0.86, 0.06); setP(32, -0.11, 0.86, -0.09);
    setP(0, 0, -0.62, -0.1); setP(7, 0.07, -0.6, 0.02); setP(8, -0.07, -0.6, 0.02);
    if (S.trackBody) pkt.pose = { w, s, v, has_face: S.trackFace };
    if (S.trackFace) {
      const hy = 0.35 * Math.sin(t * 0.8), hx = -0.05 + 0.1 * Math.sin(t * 1.4), hz = 0.04 * Math.cos(t);
      const cy = Math.cos(hy), sy = Math.sin(hy), cx = Math.cos(hx), sx = Math.sin(hx), cz = Math.cos(hz), sz = Math.sin(hz);
      pkt.face = {
        m: [cy * cz + sy * sx * sz, cx * sz, -sy * cz + cy * sx * sz, 0, -cy * sz + sy * sx * cz, cx * cz, sy * sz + cy * sx * cz, 0, sy * cx, -sx, cy * cx, 0, 0, 0, -46, 1],
        b: { jawOpen: 0.35 + 0.35 * Math.sin(t * 2.4), mouthSmileLeft: 0.4, mouthSmileRight: 0.4, eyeBlinkLeft: (t % 4) < 0.15 ? 1 : 0, eyeBlinkRight: (t % 4) < 0.15 ? 1 : 0, browInnerUp: 0.3 + 0.3 * Math.sin(t * 1.9) },
      };
    }
    const hudHands = [];
    if (S.trackHands) {
      const hands = {}, hs = {};
      for (const [side, phase, wx, wy] of [["L", 0, 0.68 + 0.05 * Math.sin(t), 0.42], ["R", 1.2, 0.32 + 0.05 * Math.cos(t), 0.46]]) {
        const pts = demoHand(side, t, phase);
        hands[side] = pts.flat().map(r4);
        hs[side] = [wx, wy, 0.1];
        const sc = new Float32Array(63);
        pts.forEach((q, j) => { sc[j * 3] = wx + q[0] * 2.2 * H / W; sc[j * 3 + 1] = wy + q[1] * 2.2 + 0.08; });
        hudHands.push({ scr: sc, side });
      }
      pkt.hands = hands; pkt.hs = hs;
    }
    if (pendingCalibrate) { pkt.calibrate = true; pendingCalibrate = false; }
    send(pkt);
    view.pose = S.trackBody ? scr : null; view.hands = hudHands; view.face = null;
    inFrames++; trackFrames++;
    renderHUD();
  };
  tick();
}

// ======================================================================= UI wiring
function setMode(mode, notify = true) {
  S.mode = mode;
  S.trackFace = mode !== "HANDS";
  S.trackHands = mode !== "FACE";
  S.trackBody = mode === "FULL" || mode === "UPPER";
  save(); syncUI();
  if (notify) { localChangeAt = performance.now(); send({ type: "cmd", cmd: "set_mode", mode }); }
  if (sourceKind === "camera" || sourceKind === "video") ensureEngines();
}

function syncUI() {
  for (const b of $$("#modes button")) b.classList.toggle("on", b.dataset.mode === S.mode);
  $("T_body").checked = S.trackBody;
  $("T_hands").checked = S.trackHands;
  $("T_face").checked = S.trackFace;
  $("T_mirror").checked = S.mirror;
  for (const id of ["poseModel", "camRes", "camFps", "overlay", "engine", "videoFps"]) $(id).value = S[id];
  $("recCountdown").value = String(S.recCountdown);
}

function countdown(sec, done) {
  const el = $("countdown");
  if (sec <= 0) { done(); return; }
  el.hidden = false;
  el.textContent = sec;
  const iv = setInterval(() => {
    sec--;
    if (sec > 0) el.textContent = sec;
    else { clearInterval(iv); el.hidden = true; done(); }
  }, 1000);
}

const ACTIONS = {
  calib: () => countdown(sourceKind === "camera" ? 3 : 0, () => {
    pendingCalibrate = true;
    send({ type: "cmd", cmd: "calibrate" });
    setStatus("Calibrated: the current pose is the neutral pose", "ok");
  }),
  rec: () => {
    if (blender.rec) send({ type: "cmd", cmd: "record_set", on: false });
    else countdown(S.recCountdown, () => send({ type: "cmd", cmd: "record_set", on: true }));
  },
  take: () => send({ type: "cmd", cmd: "new_take" }),
  reset: () => send({ type: "cmd", cmd: "reset_pose" }),
  flip: () => startCamera(sourceKind === "camera" && facingMode === "user" ? "environment" : "user"),
  full: () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
  },
};
for (const b of $$("[data-act]")) b.addEventListener("click", () => ACTIONS[b.dataset.act]());

const SOURCES = {
  front: () => startCamera("user"),
  rear: () => startCamera("environment"),
  video: () => $("file").click(),
  demo: startDemo,
};
for (const b of $$("[data-src]")) b.addEventListener("click", () => SOURCES[b.dataset.src]());

for (const b of $$("#modes button")) b.onclick = () => setMode(b.dataset.mode, true);
const onTrackToggle = (key, id) => { $(id).onchange = e => { S[key] = e.target.checked; save(); if (sourceKind === "camera" || sourceKind === "video") ensureEngines(); }; };
onTrackToggle("trackBody", "T_body");
onTrackToggle("trackHands", "T_hands");
onTrackToggle("trackFace", "T_face");
$("T_mirror").onchange = e => {
  S.mirror = e.target.checked; save();
  localChangeAt = performance.now();
  send({ type: "cmd", cmd: "set_mirror", on: S.mirror });
};
$("poseModel").onchange = e => { S.poseModel = e.target.value; save(); if (sourceKind === "camera" || sourceKind === "video") ensureEngines(); };
$("engine").onchange = e => { S.engine = e.target.value; save(); resetEngines(); };
$("camRes").onchange = e => { S.camRes = e.target.value; save(); if (sourceKind === "camera") startCamera(facingMode); };
$("camFps").onchange = e => { S.camFps = e.target.value; save(); if (sourceKind === "camera") startCamera(facingMode); };
$("overlay").onchange = e => { S.overlay = e.target.value; save(); renderHUD(); };
$("videoFps").onchange = e => { S.videoFps = e.target.value; save(); updateTransport(); };
$("recCountdown").onchange = e => { S.recCountdown = parseInt(e.target.value, 10) || 0; save(); };

$("file").onchange = e => {
  const f = e.target.files && e.target.files[0];
  e.target.value = "";
  if (f) startVideo(f);
};
$("vPlay").onclick = () => { if (exact.running) return; if (video.paused) video.play().catch(() => {}); else video.pause(); updateTransport(); };
$("vRestart").onclick = () => { if (exact.running) return; video.currentTime = 0; video.play().catch(() => {}); };
$("vSpeed").onchange = e => { video.playbackRate = parseFloat(e.target.value) || 1; };
$("vLoop").onchange = e => { video.loop = e.target.checked; };
$("vSeek").oninput = () => { if (exact.running) return; seeking = true; video.currentTime = parseFloat($("vSeek").value) || 0; updateTransport(); };
$("vSeek").onchange = () => { seeking = false; };
$("vExact").onclick = () => exactCapture(true);
$("vCancel").onclick = () => { exact.cancel = true; };
$("vChange").onclick = () => $("file").click();
for (const ev of ["timeupdate", "play", "pause", "loadedmetadata"]) video.addEventListener(ev, updateTransport);

window.addEventListener("keydown", e => {
  if (e.target.closest && e.target.closest("input,select,textarea")) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "c") ACTIONS.calib();
  else if (k === "r") ACTIONS.rec();
  else if (k === "f") ACTIONS.full();
  else if (k === "m") $("T_mirror").click();
  else if (k === "h") { S.overlay = S.overlay === "none" ? "all" : "none"; save(); syncUI(); renderHUD(); }
  else if (k === " " && sourceKind === "video") { e.preventDefault(); $("vPlay").click(); }
  else if ("1234".includes(k) && k) setMode(["FULL", "UPPER", "HANDS", "FACE"][+k - 1], true);
});

let dragDepth = 0;
stage.addEventListener("dragenter", e => { e.preventDefault(); dragDepth++; $("drop").hidden = false; });
stage.addEventListener("dragover", e => e.preventDefault());
stage.addEventListener("dragleave", e => { e.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $("drop").hidden = true; });
stage.addEventListener("drop", e => {
  e.preventDefault();
  dragDepth = 0;
  $("drop").hidden = true;
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f && f.type.startsWith("video/")) startVideo(f);
  else if (f) setStatus("Drop a video file (MP4, WebM, MOV)", "bad");
});

syncUI();
resize();
connectBlender();
if (location.hash === "#demo") startDemo();

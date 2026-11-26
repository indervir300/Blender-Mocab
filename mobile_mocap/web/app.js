// Mocap Studio — Camera & Video Live Tracker Client (v3.1.0)
// Streams MediaPipe Pose + Hands + Face results to the Blender add-on over WebSocket.

const VERSION = "3.2.0";
const $ = id => document.getElementById(id);
const $$ = sel => Array.from(document.querySelectorAll(sel));
const statusEl = $("status"), video = $("video"), stage = $("stage");
const hudCanvas = $("hud"), hudCtx = hudCanvas.getContext("2d");

function setStatus(text, cls) {
  statusEl.textContent = text;
  statusEl.className = "rounded-xl border border-white/5 bg-ink-900/70 px-4 py-2.5 text-sm text-slate-300 " + (cls || "");
}
$("ver").textContent = "v" + VERSION;

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODELS = "https://storage.googleapis.com/mediapipe-models/";
const FACE_MODEL = MODELS + "face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const HAND_MODEL = MODELS + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const POSE_MODELS = {
  lite: MODELS + "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
  full: MODELS + "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
  heavy: MODELS + "pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
};
const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || (navigator.userAgentData && navigator.userAgentData.mobile);

// ======================================================================= Settings
const DEFAULTS = {
  mode: "FULL", trackBody: true, trackHands: true, trackFace: true, mirror: true,
  overlay: "all", recCountdown: 0, tab: "capture",
  profile: "balanced", poseModel: "lite", camRes: IS_MOBILE ? "480" : "720", camFps: "30",
};
let S = Object.assign({}, DEFAULTS);
try {
  const saved = JSON.parse(localStorage.getItem("mocap_studio_v31") || "{}");
  for (const k of Object.keys(DEFAULTS)) if (k in saved) S[k] = saved[k];
} catch (e) { /* storage blocked */ }
function save() { try { localStorage.setItem("mocap_studio_v31", JSON.stringify(S)); } catch (e) { /* ignore */ } }

// ======================================================================= Source State
// sourceKind: null | "camera" | "video" | "demo"
let sourceKind = null;
let facingMode = "user";
let videoObjectURL = null;
let autoStopRecOnVideoEnd = false;
let isSeeking = false;

// ======================================================================= Blender Bridge
let ws = null, wsConnected = false;
let blender = { rec: false, frame: 1, rig: "", mode: "", solve_ms: 0 };
let pendingCalibrate = false, localChangeAt = 0;

function connectBlender() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  try {
    ws = new WebSocket(proto + "//" + location.host + "/ws");
    ws.onopen = () => {
      wsConnected = true;
      $("wsdot").className = "dot ok";
      $("wstext").textContent = "Blender connected";
      sendToBlender({ type: "cmd", cmd: "set_mode", mode: S.mode });
      sendToBlender({ type: "cmd", cmd: "set_mirror", on: S.mirror });
    };
    ws.onmessage = ev => {
      try {
        const m = JSON.parse(ev.data);
        if (m.type === "status") onBlenderStatus(m);
      } catch (e) { /* ignore */ }
    };
    ws.onclose = () => {
      wsConnected = false;
      $("wsdot").className = "dot warn";
      $("wstext").textContent = "Reconnecting…";
      setTimeout(connectBlender, 1500);
    };
    ws.onerror = () => {};
  } catch (e) {
    setTimeout(connectBlender, 2000);
  }
}

function sendToBlender(obj) {
  const body = JSON.stringify(obj);
  if (ws && wsConnected && ws.readyState === 1) {
    if (ws.bufferedAmount < 192 * 1024 || obj.type === "cmd") ws.send(body);
  } else if (obj.type === "cmd") {
    fetch("/frame", { method: "POST", body, headers: { "Content-Type": "application/json" } }).catch(() => {});
  }
}

function onBlenderStatus(m) {
  blender = m;
  const rec = !!m.rec;
  $("pillRec").classList.toggle("hidden", !rec);
  $("rectext").textContent = "REC · F" + m.frame;
  for (const b of $$('[data-act="rec"]')) {
    b.classList.toggle("is-rec", rec);
    const l = b.querySelector(".rec-label");
    if (l) l.textContent = rec ? "Stop" : (b.closest(".fixed") ? "Rec" : "Record");
  }
  $("rigtext").textContent = m.rig ? m.rig : "None";
  $("wstext").textContent = m.rig ? "Blender live" : "Blender connected";
  if (performance.now() - localChangeAt > 1500) {
    if (m.mode && m.mode !== S.mode) setCaptureMode(m.mode, false);
    if (typeof m.mirror === "boolean" && m.mirror !== S.mirror) { S.mirror = m.mirror; save(); syncUI(); }
  }
  $("bsRig").textContent = m.rig || "–";
  $("bsMode").textContent = m.mode || "–";
  $("bsTake").textContent = m.take || "(live only)";
  $("bsFrame").textContent = m.frame;
  $("bsFps").textContent = (m.fps || 0) + " /s";
  $("bsParts").textContent = m.parts || "–";
  $("statSolve").textContent = m.solve_ms != null ? m.solve_ms : "–";
}

// ======================================================================= UI Wiring
function setCaptureMode(mode, notify = true) {
  S.mode = mode;
  if (mode === "FACE") { S.trackFace = true; S.trackHands = false; S.trackBody = false; }
  else if (mode === "HANDS") { S.trackFace = false; S.trackHands = true; S.trackBody = false; }
  else { S.trackFace = true; S.trackHands = true; S.trackBody = true; }
  save(); syncUI();
  if (notify) { localChangeAt = performance.now(); sendToBlender({ type: "cmd", cmd: "set_mode", mode }); }
  if (sourceKind === "camera" || sourceKind === "video") ensureTrackers();
}

const PROFILE_HELP = {
  quality: "Every enabled model runs on every frame. Highest accuracy.",
  balanced: "Lost targets re-search every 3rd frame. Smooth FPS with full tracking quality.",
  speed: "Alternates face and hands per frame when both are active for higher frame rates.",
};

function syncUI() {
  for (const b of $("modebar").children) b.classList.toggle("on", b.dataset.mode === S.mode);
  $("T_body").checked = S.trackBody;
  $("T_hands").checked = S.trackHands;
  $("T_face").checked = S.trackFace;
  $("T_mirror").checked = S.mirror;
  $("chipBody").classList.toggle("off", !S.trackBody);
  $("chipFace").classList.toggle("off", !S.trackFace);
  $("chipHandL").classList.toggle("off", !S.trackHands);
  $("chipHandR").classList.toggle("off", !S.trackHands);
  for (const b of $("profile").children) b.classList.toggle("on", b.dataset.v === S.profile);
  $("profileHelp").textContent = PROFILE_HELP[S.profile] || "";
  $("poseModel").value = S.poseModel;
  $("camRes").value = S.camRes;
  $("camFps").value = S.camFps;
  $("overlay").value = S.overlay;
  $("recCountdown").value = String(S.recCountdown);
  for (const t of $("tabs").children) t.classList.toggle("on", t.dataset.tab === S.tab);
  for (const p of $$(".tabpane")) {
    const on = p.dataset.pane === S.tab;
    p.classList.toggle("hidden", !on);
    p.classList.toggle("flex", on);
  }
}

for (const b of $("modebar").children) b.onclick = () => setCaptureMode(b.dataset.mode, true);
for (const t of $("tabs").children) t.onclick = () => { S.tab = t.dataset.tab; save(); syncUI(); };
$("T_body").onchange = e => { S.trackBody = e.target.checked; save(); syncUI(); if (sourceKind === "camera" || sourceKind === "video") ensureTrackers(); };
$("T_hands").onchange = e => { S.trackHands = e.target.checked; save(); syncUI(); if (sourceKind === "camera" || sourceKind === "video") ensureTrackers(); };
$("T_face").onchange = e => { S.trackFace = e.target.checked; save(); syncUI(); if (sourceKind === "camera" || sourceKind === "video") ensureTrackers(); };
$("T_mirror").onchange = e => {
  S.mirror = e.target.checked;
  save();
  localChangeAt = performance.now();
  sendToBlender({ type: "cmd", cmd: "set_mirror", on: S.mirror });
};
for (const b of $("profile").children) b.onclick = () => { S.profile = b.dataset.v; save(); syncUI(); };
$("overlay").onchange = e => { S.overlay = e.target.value; save(); };
$("recCountdown").onchange = e => { S.recCountdown = parseInt(e.target.value, 10) || 0; save(); };
$("poseModel").onchange = e => { S.poseModel = e.target.value; save(); reloadPose(); };
$("camRes").onchange = e => { S.camRes = e.target.value; save(); if (sourceKind === "camera") startCamera(facingMode); };
$("camFps").onchange = e => { S.camFps = e.target.value; save(); if (sourceKind === "camera") startCamera(facingMode); };

function countdown(sec, done) {
  const cd = $("countdown");
  if (sec <= 0) { done(); return; }
  cd.hidden = false; cd.textContent = sec;
  const iv = setInterval(() => {
    sec--;
    if (sec > 0) cd.textContent = sec;
    else { clearInterval(iv); cd.hidden = true; done(); }
  }, 900);
}

const ACTIONS = {
  calib: () => countdown(sourceKind === "video" ? 0 : 3, () => {
    pendingCalibrate = true;
    sendToBlender({ type: "cmd", cmd: "calibrate" });
    setStatus("Calibrated: current pose set as neutral zero.", "ok");
  }),
  rec: () => {
    if (blender.rec) {
      autoStopRecOnVideoEnd = false;
      sendToBlender({ type: "cmd", cmd: "record_set", on: false });
    } else {
      countdown(S.recCountdown, () => sendToBlender({ type: "cmd", cmd: "record_set", on: true }));
    }
  },
  take: () => sendToBlender({ type: "cmd", cmd: "new_take" }),
  reset: () => sendToBlender({ type: "cmd", cmd: "reset_pose" }),
  loadVideo: () => $("videoFileInput").click(),
  flip: () => {
    if (sourceKind === "camera") startCamera(facingMode === "user" ? "environment" : "user");
    else startCamera("user");
  },
  full: () => {
    const el = document.documentElement;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    else if (el.requestFullscreen) el.requestFullscreen().catch(() => {});
  },
};
for (const b of $$("[data-act]")) b.addEventListener("click", () => ACTIONS[b.dataset.act] && ACTIONS[b.dataset.act]());

window.addEventListener("keydown", e => {
  if (e.target.closest && e.target.closest("input,select,textarea")) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "c") ACTIONS.calib();
  else if (k === "r") ACTIONS.rec();
  else if (k === "f") ACTIONS.full();
  else if (k === "m") $("T_mirror").click();
  else if (k === "h") { S.overlay = S.overlay === "none" ? "all" : "none"; save(); syncUI(); }
  else if (k === " " && sourceKind === "video") { e.preventDefault(); toggleVideoPlay(); }
  else if ("1234".includes(k)) setCaptureMode(["FULL", "UPPER", "HANDS", "FACE"][+k - 1], true);
});
syncUI();

// ======================================================================= Canvas Sizing & HUD
let W = 640, H = 480;
const BONES = [[1, 2], [2, 3], [3, 4], [5, 6], [6, 7], [7, 8], [9, 10], [10, 11], [11, 12], [13, 14], [14, 15], [15, 16], [17, 18], [18, 19], [19, 20]];
const PALM = [[0, 1], [0, 5], [0, 17], [5, 9], [9, 13], [13, 17]];
const UPPER_LINKS = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [15, 19], [16, 20]];
const LOWER_LINKS = [[23, 25], [25, 27], [27, 31], [27, 29], [29, 31], [24, 26], [26, 28], [28, 32], [28, 30], [30, 32]];

function resize() {
  const r = stage.getBoundingClientRect();
  W = Math.max(2, Math.round(r.width));
  H = Math.max(2, Math.round(r.height));
  hudCanvas.width = W;
  hudCanvas.height = H;
}
new ResizeObserver(resize).observe(stage);

function getVideoRect() {
  // Exact letterboxed rect of object-contain video so HUD aligns 100% with video pixels
  const vw = video.videoWidth || W, vh = video.videoHeight || H;
  const va = vw / vh, sa = W / H;
  let rw, rh, ox, oy;
  if (va > sa) { rw = W; rh = W / va; ox = 0; oy = (H - rh) * 0.5; }
  else { rh = H; rw = H * va; ox = (W - rw) * 0.5; oy = 0; }
  return { ox, oy, rw, rh };
}

function drawBodyHUD(g, poseScr, flip, vr) {
  const px = i => vr.ox + (flip ? 1 - poseScr[i].x : poseScr[i].x) * vr.rw;
  const py = i => vr.oy + poseScr[i].y * vr.rh;
  const vis = i => (poseScr[i].visibility === undefined ? 1 : poseScr[i].visibility) >= 0.45;
  const links = S.mode === "FULL" ? UPPER_LINKS.concat(LOWER_LINKS) : UPPER_LINKS;
  g.lineCap = g.lineJoin = "round";
  g.strokeStyle = "rgba(34,211,238,0.28)"; g.lineWidth = 8;
  g.beginPath();
  for (const [a, b] of links) if (vis(a) && vis(b)) { g.moveTo(px(a), py(a)); g.lineTo(px(b), py(b)); }
  g.stroke();
  g.strokeStyle = "rgba(207,250,254,0.95)"; g.lineWidth = 2.6;
  g.stroke();
  if (vis(11) && vis(12) && vis(23) && vis(24)) {
    g.strokeStyle = "rgba(52,211,153,0.9)"; g.lineWidth = 2.6;
    g.beginPath();
    g.moveTo((px(23) + px(24)) / 2, (py(23) + py(24)) / 2);
    g.lineTo((px(11) + px(12)) / 2, (py(11) + py(12)) / 2);
    g.stroke();
  }
  const joints = S.mode === "FULL" ? [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32] : [0, 11, 12, 13, 14, 15, 16, 23, 24];
  for (const i of joints) {
    if (!vis(i)) continue;
    g.fillStyle = "#07090f"; g.beginPath(); g.arc(px(i), py(i), 4.5, 0, 6.3); g.fill();
    g.fillStyle = i % 2 ? "#34d399" : "#22d3ee"; g.beginPath(); g.arc(px(i), py(i), 3, 0, 6.3); g.fill();
  }
}

function drawHandHUD(g, lms, isRight, flip, vr) {
  const px = i => vr.ox + (flip ? 1 - lms[i].x : lms[i].x) * vr.rw;
  const py = i => vr.oy + lms[i].y * vr.rh;
  g.lineCap = "round";
  g.strokeStyle = isRight ? "rgba(196,181,253,0.95)" : "rgba(252,211,77,0.95)";
  g.lineWidth = 2;
  g.beginPath();
  for (const [a, b] of BONES.concat(PALM)) { g.moveTo(px(a), py(a)); g.lineTo(px(b), py(b)); }
  g.stroke();
  g.fillStyle = "#07090f";
  for (let i = 0; i < 21; i++) { g.beginPath(); g.arc(px(i), py(i), i % 4 === 0 ? 3 : 2.2, 0, 6.3); g.fill(); }
}

function drawFaceHUD(g, lms, flip, vr) {
  g.fillStyle = "rgba(125,211,252,0.85)";
  for (let i = 0; i < lms.length; i += 4) {
    const p = lms[i];
    g.fillRect(vr.ox + (flip ? 1 - p.x : p.x) * vr.rw - 0.9, vr.oy + p.y * vr.rh - 0.9, 1.8, 1.8);
  }
}

// ======================================================================= MediaPipe Trackers
let vision = null, visionFiles = null;
const trackers = { pose: null, face: null, hand: null };
const loading = { pose: null, face: null, hand: null };

async function ensureVision() {
  if (!vision) {
    vision = await import(MP + "/vision_bundle.mjs");
    visionFiles = await vision.FilesetResolver.forVisionTasks(MP + "/wasm");
  }
}

async function createTracker(kind) {
  await ensureVision();
  const opts = {
    pose: d => ({ baseOptions: { modelAssetPath: POSE_MODELS[S.poseModel] || POSE_MODELS.lite, delegate: d }, runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5 }),
    face: d => ({ baseOptions: { modelAssetPath: FACE_MODEL, delegate: d }, runningMode: "VIDEO", numFaces: 1, minFaceDetectionConfidence: 0.3, minFacePresenceConfidence: 0.3, minTrackingConfidence: 0.3, outputFacialTransformationMatrixes: true, outputFaceBlendshapes: true }),
    hand: d => ({ baseOptions: { modelAssetPath: HAND_MODEL, delegate: d }, runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 }),
  }[kind];
  const cls = { pose: vision.PoseLandmarker, face: vision.FaceLandmarker, hand: vision.HandLandmarker }[kind];
  try {
    return await cls.createFromOptions(visionFiles, opts("GPU"));
  } catch (e) {
    return await cls.createFromOptions(visionFiles, opts("CPU"));
  }
}

function needTracker(kind) {
  if (kind === "pose") return S.trackBody;
  if (kind === "face") return S.trackFace;
  return S.trackHands;
}

async function ensureTrackers() {
  const jobs = [];
  for (const kind of ["pose", "face", "hand"]) {
    if (!needTracker(kind) || trackers[kind] || loading[kind]) continue;
    setStatus("Loading " + { pose: "body", face: "face", hand: "hand" }[kind] + " AI model…");
    loading[kind] = createTracker(kind)
      .then(t => { trackers[kind] = t; })
      .catch(e => setStatus("Could not load " + kind + " model: " + e.message, "bad"))
      .finally(() => { loading[kind] = null; });
    jobs.push(loading[kind]);
  }
  await Promise.all(jobs);
}

function reloadPose() {
  if (trackers.pose) { try { trackers.pose.close(); } catch (e) { /* ignore */ } }
  trackers.pose = null;
  if (sourceKind === "camera" || sourceKind === "video") ensureTrackers();
}

// ======================================================================= Tracking Loop
const found = { pose: false, face: false, hand: false };
const ms = { pose: 0, face: 0, hand: 0, render: 0 };
const last = { faceLms: null, faceT: 0, hands: [], sides: [], handT: 0, poseScr: null, poseT: 0 };
const OFFS = { pose: 0, face: 1, hand: 2 };
let procIdx = 0, lastTs = 0;
let camFrames = 0, procFrames = 0, statAt = 0, lastPresented = -1, camFps = 0, trackFps = 0;
let loopToken = 0;

function shouldRun(kind) {
  if (!trackers[kind] || !needTracker(kind)) return false;
  if (S.profile === "quality") return true;
  const searchEvery = S.profile === "speed" ? 4 : 3;
  if (!found[kind]) return (procIdx + OFFS[kind]) % searchEvery === 0;
  if (S.profile === "speed" && kind !== "pose" && S.trackFace && S.trackHands && found.face && found.hand)
    return (procIdx % 2 === 0) === (kind === "face");
  return true;
}
const r4 = v => Math.round(v * 10000) / 10000;

function processFrame() {
  if (video.readyState < 2 || video.videoWidth === 0) return;
  const now = performance.now();
  const ts = lastTs = Math.max(Math.round(now), lastTs + 1);
  procIdx++; procFrames++;

  // For video files, use video.currentTime in ms when playing so Blender realtime recording
  // matches video playback timing accurately; otherwise monotonic performance.now().
  const pktTime = sourceKind === "video" ? Math.round(video.currentTime * 1000) : Math.round(now);
  const pkt = { type: "frame", t: pktTime, mode: S.mode };
  if (pendingCalibrate) { pkt.calibrate = true; pendingCalibrate = false; }
  let blendCount = 0;

  try {
    if (shouldRun("pose")) {
      const t0 = performance.now();
      const pr = trackers.pose.detectForVideo(video, ts);
      ms.pose = ms.pose * 0.85 + (performance.now() - t0) * 0.15;
      const scr = pr.landmarks && pr.landmarks[0], wld = pr.worldLandmarks && pr.worldLandmarks[0];
      found.pose = !!(scr && wld);
      if (found.pose) {
        last.poseScr = scr; last.poseT = now;
        const w = new Array(99), s = new Array(99), v = new Array(33);
        for (let i = 0; i < 33; i++) {
          const pw = wld[i], ps = scr[i];
          w[i * 3] = r4(pw.x); w[i * 3 + 1] = r4(pw.y); w[i * 3 + 2] = r4(pw.z);
          s[i * 3] = r4(ps.x); s[i * 3 + 1] = r4(ps.y); s[i * 3 + 2] = r4(ps.z);
          const inFrame = ps.x > 0.02 && ps.x < 0.98 && ps.y > 0.02 && ps.y < 0.98;
          v[i] = inFrame ? Math.round((ps.visibility === undefined ? 1 : ps.visibility) * 100) / 100 : 0;
        }
        pkt.pose = { w, s, v, has_face: S.trackFace && found.face };
      }
    }

    if (shouldRun("face")) {
      const t0 = performance.now();
      const fr = trackers.face.detectForVideo(video, ts);
      ms.face = ms.face * 0.85 + (performance.now() - t0) * 0.15;
      const lms = fr.faceLandmarks && fr.faceLandmarks[0];
      const mat = fr.facialTransformationMatrixes && fr.facialTransformationMatrixes[0];
      found.face = !!(lms && mat);
      if (found.face) {
        last.faceLms = lms; last.faceT = now;
        let b = null;
        const bs = fr.faceBlendshapes && fr.faceBlendshapes[0];
        if (bs && bs.categories) {
          b = {};
          for (const c of bs.categories) {
            if (c.categoryName === "_neutral") continue;
            b[c.categoryName] = Math.round(c.score * 1000) / 1000;
            blendCount++;
          }
        }
        pkt.face = { m: Array.from(mat.data), b };
      } else if (now - last.faceT > 250) {
        last.faceLms = null;
      }
    } else if (!S.trackFace) {
      last.faceLms = null;
    }

    if (shouldRun("hand")) {
      const t0 = performance.now();
      const hr = trackers.hand.detectForVideo(video, ts);
      ms.hand = ms.hand * 0.85 + (performance.now() - t0) * 0.15;
      const hands = hr.landmarks || [], wHands = hr.worldLandmarks || hands;
      const hd = hr.handedness || hr.handednesses || [];
      found.hand = hands.length > 0;
      last.hands = hands; last.handT = now;

      // Determine anatomical side ("L" or "R") for each detected hand.
      // When body pose is active and fresh, pair hand wrists directly against body wrists (15=L, 16=R)
      // so edge-on / small hands in full-body shots never swap Left and Right!
      const ps = (now - last.poseT < 300) ? last.poseScr : null;
      const keys = hands.map((h, i) => (hd[i] && hd[i][0] && hd[i][0].categoryName === "Left") ? "R" : "L");
      if (ps && ps[15] && ps[16] && (ps[15].visibility ?? 1) > 0.35 && (ps[16].visibility ?? 1) > 0.35) {
        const d2 = (a, b) => (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
        if (hands.length === 1) {
          keys[0] = d2(hands[0][0], ps[15]) <= d2(hands[0][0], ps[16]) ? "L" : "R";
        } else if (hands.length >= 2) {
          const costLR = d2(hands[0][0], ps[15]) + d2(hands[1][0], ps[16]);
          const costRL = d2(hands[0][0], ps[16]) + d2(hands[1][0], ps[15]);
          keys[0] = costLR <= costRL ? "L" : "R";
          keys[1] = keys[0] === "L" ? "R" : "L";
        }
      }
      last.sides = keys.map(k => k === "R");

      if (found.hand && S.trackHands) {
        const map = {}, hs = {};
        for (let i = 0; i < hands.length; i++) {
          let key = keys[i];
          if (key in map) key = key === "L" ? "R" : "L";
          const src = wHands[i] || hands[i], flat = new Array(63);
          for (let j = 0; j < 21; j++) {
            flat[j * 3] = r4(src[j].x); flat[j * 3 + 1] = r4(src[j].y); flat[j * 3 + 2] = r4(src[j].z);
          }
          map[key] = flat;
          const h = hands[i];
          hs[key] = [r4(h[0].x), r4(h[0].y), r4(Math.hypot(h[9].x - h[0].x, h[9].y - h[0].y))];
        }
        pkt.hands = map; pkt.hs = hs;
      }
    }
  } catch (e) {
    setStatus("Tracker error: " + e.message, "bad");
    return;
  }

  if (pkt.pose || pkt.face || pkt.hands || pkt.calibrate) sendToBlender(pkt);

  const parts = [];
  if (found.pose && S.trackBody) parts.push(S.mode === "FULL" ? "Full Body" : "Upper Body");
  if (found.face && S.trackFace) parts.push("Face (" + (blendCount || 52) + ")");
  if (found.hand && S.trackHands) parts.push("Hands ×" + last.hands.length);
  const prefix = sourceKind === "video" ? "Video Live Capture · " : "Streaming ";
  sayStatus(
    parts.length ? prefix + S.mode + " · " + parts.join(" + ") : "No subject detected in frame.",
    parts.length ? "ok" : "bad"
  );

  const t0 = performance.now();
  renderFrame(now);
  ms.render = ms.render * 0.85 + (performance.now() - t0) * 0.15;
}

let said = "";
function sayStatus(t, c) { if (said !== t) { said = t; setStatus(t, c); } }

function renderFrame(now) {
  const flip = sourceKind === "camera" && facingMode === "user";
  const fresh = (t, max) => now - t < max;
  const poseScr = fresh(last.poseT, 250) && S.trackBody ? last.poseScr : null;
  const faceLms = fresh(last.faceT, 250) && S.trackFace ? last.faceLms : null;
  const hands = fresh(last.handT, 250) ? last.hands : [];
  const sides = last.sides;

  const hasL = hands.some((h, i) => !sides[i]), hasR = hands.some((h, i) => sides[i]);
  $("chipBody").classList.toggle("on", !!poseScr);
  $("chipFace").classList.toggle("on", !!faceLms);
  $("chipHandL").classList.toggle("on", hasL && S.trackHands);
  $("chipHandR").classList.toggle("on", hasR && S.trackHands);

  hudCtx.clearRect(0, 0, W, H);
  if (S.overlay === "none") return;
  const vr = sourceKind === "demo" ? { ox: 0, oy: 0, rw: W, rh: H } : getVideoRect();
  if (poseScr) drawBodyHUD(hudCtx, poseScr, flip, vr);
  if (S.overlay === "all") {
    if (S.trackHands) hands.forEach((h, i) => drawHandHUD(hudCtx, h, sides[i], flip, vr));
    if (faceLms) drawFaceHUD(hudCtx, faceLms, flip, vr);
  }
}

function updateStats(now) {
  if (now - statAt < 1000) return;
  const dt = (now - statAt) / 1000;
  camFps = Math.round(camFrames / dt);
  trackFps = Math.round(procFrames / dt);
  camFrames = 0; procFrames = 0; statAt = now;
  $("fpsbadge").textContent = trackFps;
  $("statCam").textContent = camFps || "–";
  $("statTrack").textContent = trackFps;
  const set = (bar, val, v) => {
    const pct = Math.min(100, v / 33.3 * 100);
    $(bar).style.width = pct + "%";
    $(bar).classList.toggle("slow", v > 16.7);
    $(val).textContent = v ? v.toFixed(1) + " ms" : "–";
  };
  set("barPose", "valPose", trackers.pose && S.trackBody ? ms.pose : 0);
  set("barFace", "valFace", trackers.face && S.trackFace ? ms.face : 0);
  set("barHand", "valHand", trackers.hand && S.trackHands ? ms.hand : 0);
  set("barRender", "valRender", ms.render);
}

function startVideoLoop() {
  const token = ++loopToken;
  lastPresented = -1;
  statAt = performance.now();

  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const onFrame = (now, meta) => {
      if (token !== loopToken) return;
      if (meta && typeof meta.presentedFrames === "number") {
        if (lastPresented >= 0) camFrames += Math.max(1, meta.presentedFrames - lastPresented);
        lastPresented = meta.presentedFrames;
      } else {
        camFrames++;
      }
      if (sourceKind === "camera" || sourceKind === "video") processFrame();
      updateStats(performance.now());
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    let lastVT = -1;
    const tick = () => {
      if (token !== loopToken) return;
      requestAnimationFrame(tick);
      if ((sourceKind !== "camera" && sourceKind !== "video") || video.readyState < 2 || video.currentTime === lastVT) return;
      lastVT = video.currentTime;
      camFrames++;
      processFrame();
      updateStats(performance.now());
    };
    tick();
  }
}

// ======================================================================= Source Switching & Cleanup
function stopCurrentSource() {
  loopToken++;
  autoStopRecOnVideoEnd = false;
  if (video.srcObject) {
    for (const tr of video.srcObject.getTracks()) tr.stop();
    video.srcObject = null;
  }
  video.pause();
  video.removeAttribute("src");
  video.load();
  if (videoObjectURL) {
    URL.revokeObjectURL(videoObjectURL);
    videoObjectURL = null;
  }
  $("videoBar").hidden = true;
  $("sourceBadge").classList.add("hidden");
  hudCtx.clearRect(0, 0, W, H);
  sourceKind = null;
}

// ======================================================================= Camera Source
let wakeLock = null;
async function keepAwake() {
  try { if ("wakeLock" in navigator && document.visibilityState === "visible") wakeLock = await navigator.wakeLock.request("screen"); } catch (e) { /* ignore */ }
}
document.addEventListener("visibilitychange", () => { if (sourceKind && document.visibilityState === "visible") keepAwake(); });

async function startCamera(mode) {
  stopCurrentSource();
  facingMode = mode || "user";
  stage.style.setProperty("--flip", facingMode === "user" ? "-1" : "1");
  for (const id of ["start", "startRear", "startVideo", "startDemo"]) $(id).disabled = true;
  let step = "camera";
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      throw new Error("Camera API requires HTTPS. Open the https:// link shown in Blender's Mocap panel.");
    setStatus("Requesting camera…");
    const res = { "480": [640, 480], "720": [1280, 720], "1080": [1920, 1080] }[S.camRes] || [1280, 720];
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facingMode }, width: { ideal: res[0] }, height: { ideal: res[1] }, frameRate: { ideal: parseInt(S.camFps, 10) || 30 } },
      audio: false,
    });
    video.srcObject = stream;
    video.loop = false;
    video.playbackRate = 1.0;
    await video.play();
    if (video.videoWidth && video.videoHeight) stage.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
    $("intro").hidden = true;
    $("sourceBadge").textContent = facingMode === "user" ? "LIVE · FRONT CAM" : "LIVE · REAR CAM";
    $("sourceBadge").classList.remove("hidden");
    sourceKind = "camera";
    step = "AI models";
    keepAwake();
    resize();
    await ensureTrackers();
    startVideoLoop();
    for (const id of ["start", "startRear", "startVideo", "startDemo"]) $(id).disabled = false;
  } catch (err) {
    sourceKind = null;
    for (const id of ["start", "startRear", "startVideo", "startDemo"]) $(id).disabled = false;
    $("intro").hidden = false;
    setStatus("Could not start " + step + ": " + (err && err.message ? err.message : String(err)), "bad");
  }
}

$("start").onclick = () => startCamera("user");
$("startRear").onclick = () => { setCaptureMode("FULL", true); startCamera("environment"); };

// ======================================================================= Video File Live Capture
function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return m + ":" + (s < 10 ? "0" : "") + s;
}

function updateVideoTransportUI() {
  if (sourceKind !== "video") return;
  $("vPlayBtn").textContent = video.paused ? "Play" : "Pause";
  const dur = video.duration || 0;
  $("vTimeCur").textContent = fmtTime(video.currentTime);
  $("vTimeDur").textContent = fmtTime(dur);
  if (!isSeeking && dur > 0) {
    $("vSeek").max = dur.toFixed(2);
    $("vSeek").value = video.currentTime.toFixed(2);
  }
}

function toggleVideoPlay() {
  if (sourceKind !== "video") return;
  if (video.paused) video.play().catch(() => {});
  else video.pause();
  updateVideoTransportUI();
}

async function startVideoFile(file) {
  if (!file) return;
  stopCurrentSource();
  stage.style.setProperty("--flip", "1");   // never horizontally mirror uploaded videos

  // Default Mirror OFF for pre-recorded videos so character matches video actor directly
  if (S.mirror) {
    S.mirror = false;
    save();
    syncUI();
    localChangeAt = performance.now();
    sendToBlender({ type: "cmd", cmd: "set_mirror", on: false });
  }

  videoObjectURL = URL.createObjectURL(file);
  video.src = videoObjectURL;
  video.loop = $("vLoop").checked;
  video.playbackRate = parseFloat($("vSpeed").value) || 1.0;

  setStatus("Loading video: " + file.name + "…");
  await new Promise((resolve, reject) => {
    const onMeta = () => { cleanup(); resolve(); };
    const onErr = () => { cleanup(); reject(new Error("Unsupported or unreadable video format")); };
    const cleanup = () => {
      video.removeEventListener("loadedmetadata", onMeta);
      video.removeEventListener("error", onErr);
    };
    video.addEventListener("loadedmetadata", onMeta);
    video.addEventListener("error", onErr);
  }).catch(err => {
    setStatus(err.message, "bad");
    stopCurrentSource();
    $("intro").hidden = false;
    throw err;
  });

  if (video.videoWidth && video.videoHeight) {
    stage.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
  }
  $("intro").hidden = true;
  $("videoBar").hidden = false;
  $("sourceBadge").textContent = "VIDEO · " + file.name.slice(0, 26);
  $("sourceBadge").classList.remove("hidden");
  sourceKind = "video";
  resize();
  await ensureTrackers();
  startVideoLoop();
  await video.play().catch(() => {});
  updateVideoTransportUI();
  setStatus("Live capturing video: " + file.name, "ok");
}

$("startVideo").onclick = () => $("videoFileInput").click();
$("vChangeBtn").onclick = () => $("videoFileInput").click();
$("vToCamBtn").onclick = () => startCamera("user");
$("videoFileInput").onchange = e => {
  const f = e.target.files && e.target.files[0];
  e.target.value = "";
  if (f) startVideoFile(f).catch(() => {});
};

$("vPlayBtn").onclick = toggleVideoPlay;
$("vRestartBtn").onclick = () => {
  if (sourceKind !== "video") return;
  video.currentTime = 0;
  if (video.paused) video.play().catch(() => {});
  updateVideoTransportUI();
};
$("vSpeed").onchange = e => { video.playbackRate = parseFloat(e.target.value) || 1.0; };
$("vLoop").onchange = e => { video.loop = e.target.checked; };
$("vSeek").oninput = () => {
  isSeeking = true;
  video.currentTime = parseFloat($("vSeek").value) || 0;
  updateVideoTransportUI();
};
$("vSeek").onchange = () => {
  isSeeking = false;
  if (sourceKind === "video" && video.paused) {
    // Capture the newly scrubbed frame immediately into Blender!
    requestAnimationFrame(() => processFrame());
  }
};
$("vRecTakeBtn").onclick = async () => {
  if (sourceKind !== "video") return;
  video.pause();
  video.loop = false;
  $("vLoop").checked = false;
  video.currentTime = 0;
  sendToBlender({ type: "cmd", cmd: "new_take" });
  autoStopRecOnVideoEnd = true;
  sendToBlender({ type: "cmd", cmd: "record_set", on: true });
  setStatus("Recording video to new Blender take…", "ok");
  await video.play().catch(() => {});
  updateVideoTransportUI();
};

video.addEventListener("timeupdate", updateVideoTransportUI);
video.addEventListener("play", updateVideoTransportUI);
video.addEventListener("pause", updateVideoTransportUI);
video.addEventListener("ended", () => {
  updateVideoTransportUI();
  if (autoStopRecOnVideoEnd) {
    autoStopRecOnVideoEnd = false;
    sendToBlender({ type: "cmd", cmd: "record_set", on: false });
    setStatus("Video capture finished — take saved in Blender!", "ok");
  }
});

// Drag & Drop video support onto the stage
let dragDepth = 0;
stage.addEventListener("dragenter", e => { e.preventDefault(); dragDepth++; $("dropOverlay").hidden = false; });
stage.addEventListener("dragover", e => { e.preventDefault(); });
stage.addEventListener("dragleave", e => { e.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (dragDepth === 0) $("dropOverlay").hidden = true; });
stage.addEventListener("drop", e => {
  e.preventDefault();
  dragDepth = 0;
  $("dropOverlay").hidden = true;
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f && f.type.startsWith("video/")) startVideoFile(f).catch(() => {});
  else if (f) setStatus("Please drop a video file (MP4, WebM, MOV).", "bad");
});

// ======================================================================= Demo Actor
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
  stopCurrentSource();
  $("intro").hidden = true;
  $("sourceBadge").textContent = "DEMO ACTOR";
  $("sourceBadge").classList.remove("hidden");
  sourceKind = "demo";
  const token = ++loopToken;
  statAt = performance.now();
  setStatus("Demo actor streaming " + S.mode + " to Blender.", "ok");

  const tick = () => {
    if (token !== loopToken || sourceKind !== "demo") return;
    requestAnimationFrame(tick);
    const now = performance.now(), t = now / 1000;
    const pkt = { type: "frame", t: Math.round(now), mode: S.mode };
    const poseScr = new Array(33), w = new Array(99).fill(0), s = new Array(99).fill(0.5), v = new Array(33).fill(0.99);
    const setP = (i, x, y, z) => {
      w[i * 3] = x; w[i * 3 + 1] = y; w[i * 3 + 2] = z;
      const sx = 0.5 + x * 0.42, sy = 0.54 + y * 0.42;
      s[i * 3] = sx; s[i * 3 + 1] = sy;
      poseScr[i] = { x: sx, y: sy, z, visibility: 0.99 };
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
      const r00 = cy * cz + sy * sx * sz, r01 = -cy * sz + sy * sx * cz, r02 = sy * cx;
      const r10 = cx * sz, r11 = cx * cz, r12 = -sx;
      const r20 = -sy * cz + cy * sx * sz, r21 = sy * sz + cy * sx * cz, r22 = cy * cx;
      pkt.face = {
        m: [r00, r10, r20, 0, r01, r11, r21, 0, r02, r12, r22, 0, 0, 0, -46, 1],
        b: { jawOpen: 0.35 + 0.35 * Math.sin(t * 2.4), mouthSmileLeft: 0.4, mouthSmileRight: 0.4, eyeBlinkLeft: (t % 4) < 0.15 ? 1 : 0, eyeBlinkRight: (t % 4) < 0.15 ? 1 : 0, browInnerUp: 0.3 + 0.3 * Math.sin(t * 1.9) }
      };
    }
    const hudHands = [], hudSides = [];
    if (S.trackHands) {
      const hands = {}, hs = {};
      for (const [side, phase, wx, wy] of [["L", 0, 0.68 + 0.05 * Math.sin(t), 0.42], ["R", 1.2, 0.32 + 0.05 * Math.cos(t), 0.46]]) {
        const pts = demoHand(side, t, phase);
        hands[side] = pts.flat().map(r4);
        hs[side] = [wx, wy, 0.1];
        hudHands.push(pts.map(p => ({ x: wx + p[0] * 2.2 * H / W, y: wy + p[1] * 2.2 + 0.08, z: p[2] })));
        hudSides.push(side === "R");
      }
      pkt.hands = hands; pkt.hs = hs;
    }
    sendToBlender(pkt);
    last.poseScr = S.trackBody ? poseScr : null; last.poseT = now;
    last.hands = hudHands; last.sides = hudSides; last.handT = now;
    last.faceLms = null;
    procFrames++; camFrames++;
    renderFrame(now);
    updateStats(now);
  };
  tick();
}

$("startDemo").onclick = startDemo;
if (location.hash === "#demo") startDemo();

connectBlender();

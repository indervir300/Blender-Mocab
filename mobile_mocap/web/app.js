// X-Ray Mocap Studio — phone / browser tracker client (v3)
// Streams MediaPipe Pose + Hands + Face results to the Blender add-on over WebSocket.

const VERSION = "3.0.0";
const $ = id => document.getElementById(id);
const $$ = sel => Array.from(document.querySelectorAll(sel));
const statusEl = $("status"), video = $("video"), stage = $("stage");
function setStatus(text, cls) { statusEl.textContent = text; statusEl.className = "rounded-xl border border-white/5 bg-ink-900/70 px-4 py-2.5 text-sm text-slate-300 " + (cls || ""); }
$("ver").textContent = "v" + VERSION;

const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";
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
  mode: "UPPER", trackBody: true, trackHands: true, trackFace: true, mirror: true,
  overlay: "all", recCountdown: 0, tab: "capture",
  profile: "balanced", poseModel: "lite", camRes: IS_MOBILE ? "480" : "720", camFps: "60", dpr: "1",
  skull: false, brain: false, muscles: false, eyes: false, outline: false, hands: false, labels: false,
  style: "xray", bright: 1, real: 0.28, feather: 0.2, reveal: "whole", cut: 0.5,
  fs: 1, fw: 1, fh: 1, fd: 1, fx: 0, fy: 0, fz: 0,
};
let S = Object.assign({}, DEFAULTS);
try { Object.assign(S, JSON.parse(localStorage.getItem("xr_mocap_v3") || "{}")); } catch (e) { /* storage blocked */ }
function save() { try { localStorage.setItem("xr_mocap_v3", JSON.stringify(S)); } catch (e) { /* ignore */ } }
const LAYERS = ["skull", "brain", "muscles", "eyes", "outline", "hands"];
const SLIDERS = ["bright", "real", "feather", "cut", "fs", "fw", "fh", "fd", "fx", "fy", "fz"];
const anatomyWanted = () => LAYERS.some(k => S[k]);

// ======================================================================= Blender bridge
let ws = null, wsConnected = false, blender = { rec: false, frame: 1, rig: "", mode: "", solve_ms: 0 };
let pendingCalibrate = false, facingMode = "user", localChangeAt = 0;

function connectBlender() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  try {
    ws = new WebSocket(proto + "//" + location.host + "/ws");
    ws.onopen = () => {
      wsConnected = true;
      $("wsdot").className = "dot ok"; $("wstext").textContent = "Blender connected";
      sendToBlender({ type: "cmd", cmd: "set_mode", mode: S.mode });
      sendToBlender({ type: "cmd", cmd: "set_mirror", on: S.mirror });
    };
    ws.onmessage = ev => { try { const m = JSON.parse(ev.data); if (m.type === "status") onBlenderStatus(m); } catch (e) { /* ignore */ } };
    ws.onclose = () => {
      wsConnected = false;
      $("wsdot").className = "dot warn"; $("wstext").textContent = "Reconnecting…";
      setTimeout(connectBlender, 1500);
    };
    ws.onerror = () => {};
  } catch (e) { setTimeout(connectBlender, 2000); }
}

function sendToBlender(obj) {
  const body = JSON.stringify(obj);
  if (ws && wsConnected && ws.readyState === 1) {
    if (ws.bufferedAmount < 192 * 1024 || obj.type === "cmd") ws.send(body);   // drop frames, never commands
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
    const l = b.querySelector(".rec-label"); if (l) l.textContent = rec ? "Stop" : (b.closest(".fixed") ? "Rec" : "Record");
  }
  $("rigtext").textContent = m.rig ? m.rig : "No rig";
  $("wstext").textContent = m.rig ? "Blender live" : "Blender connected";
  if (performance.now() - localChangeAt > 1500) {
    if (m.mode && m.mode !== S.mode) setCaptureMode(m.mode, false);
    if (typeof m.mirror === "boolean" && m.mirror !== S.mirror) { S.mirror = m.mirror; save(); syncUI(); }
  }
  $("bsRig").textContent = m.rig || "–"; $("bsMode").textContent = m.mode || "–";
  $("bsTake").textContent = m.take || "(live only)"; $("bsFrame").textContent = m.frame;
  $("bsFps").textContent = (m.fps || 0) + " /s"; $("bsSolve").textContent = (m.solve_ms || 0) + " ms";
  $("bsParts").textContent = m.parts || "–"; $("statSolve").textContent = m.solve_ms != null ? m.solve_ms : "–";
}

// ======================================================================= UI wiring
function setCaptureMode(mode, notify = true) {
  S.mode = mode;
  if (mode === "FACE") { S.trackFace = true; S.trackHands = false; S.trackBody = false; }
  else if (mode === "HANDS") { S.trackFace = false; S.trackHands = true; S.trackBody = false; }
  else { S.trackFace = true; S.trackHands = true; S.trackBody = true; }
  save(); syncUI();
  if (notify) { localChangeAt = performance.now(); sendToBlender({ type: "cmd", cmd: "set_mode", mode }); }
  if (running) ensureTrackers();
}

const PROFILE_HELP = {
  quality: "Every enabled model runs on every camera frame. Best accuracy; needs a strong GPU.",
  balanced: "Models that lost their target only search every 3rd frame. Same quality while tracking, much faster when hands or face leave the view.",
  speed: "Face and hands take turns each frame and searches run every 4th frame. Roughly 1.6× faster on weak or integrated GPUs.",
};

function syncUI() {
  for (const b of $("modebar").children) b.classList.toggle("on", b.dataset.mode === S.mode);
  $("T_body").checked = S.trackBody; $("T_hands").checked = S.trackHands; $("T_face").checked = S.trackFace; $("T_mirror").checked = S.mirror;
  $("chipBody").classList.toggle("off", !S.trackBody); $("chipFace").classList.toggle("off", !S.trackFace);
  $("chipHandL").classList.toggle("off", !S.trackHands); $("chipHandR").classList.toggle("off", !S.trackHands);
  for (const k of LAYERS) $("L_" + k).checked = S[k];
  for (const b of $("style").children) b.classList.toggle("on", b.dataset.style === S.style);
  for (const b of $("profile").children) b.classList.toggle("on", b.dataset.v === S.profile);
  $("profileHelp").textContent = PROFILE_HELP[S.profile] || "";
  for (const k of SLIDERS) $(k).value = S[k];
  for (const k of ["fs", "fw", "fh", "fd"]) $(k + "v").textContent = Math.round(S[k] * 100) + "%";
  for (const k of ["fx", "fy", "fz"]) $(k + "v").textContent = (S[k] > 0 ? "+" : "") + Number(S[k]).toFixed(1) + " cm";
  $("featherv").textContent = Math.round(S.feather * 100) + "%";
  $("labels").checked = S.labels; $("reveal").value = S.reveal;
  $("cutrow").hidden = S.reveal === "whole";
  $("cutlabel").textContent = S.reveal === "lens" ? "Lens size" : "Cut position";
  $("poseModel").value = S.poseModel; $("camRes").value = S.camRes; $("camFps").value = S.camFps; $("dpr").value = S.dpr;
  $("overlay").value = S.overlay; $("recCountdown").value = String(S.recCountdown);
  for (const t of $("tabs").children) t.classList.toggle("on", t.dataset.tab === S.tab);
  for (const p of $$(".tabpane")) { const on = p.dataset.pane === S.tab; p.classList.toggle("hidden", !on); p.classList.toggle("flex", on); }
}

for (const b of $("modebar").children) b.onclick = () => setCaptureMode(b.dataset.mode, true);
for (const t of $("tabs").children) t.onclick = () => { S.tab = t.dataset.tab; save(); syncUI(); };
$("T_body").onchange = e => { S.trackBody = e.target.checked; save(); syncUI(); if (running) ensureTrackers(); };
$("T_hands").onchange = e => { S.trackHands = e.target.checked; save(); syncUI(); if (running) ensureTrackers(); };
$("T_face").onchange = e => { S.trackFace = e.target.checked; save(); syncUI(); if (running) ensureTrackers(); };
$("T_mirror").onchange = e => { S.mirror = e.target.checked; save(); localChangeAt = performance.now(); sendToBlender({ type: "cmd", cmd: "set_mirror", on: S.mirror }); };
for (const k of LAYERS) $("L_" + k).onchange = e => { S[k] = e.target.checked; save(); onAnatomyChanged(); };
for (const b of $("style").children) b.onclick = () => { S.style = b.dataset.style; save(); syncUI(); applyStyle(); };
for (const b of $("profile").children) b.onclick = () => { S.profile = b.dataset.v; save(); syncUI(); };
for (const k of SLIDERS) $(k).oninput = e => { S[k] = parseFloat(e.target.value); save(); syncUI(); };
$("labels").onchange = e => { S.labels = e.target.checked; save(); };
$("reveal").onchange = e => { S.reveal = e.target.value; S.cut = 0.5; save(); syncUI(); };
$("overlay").onchange = e => { S.overlay = e.target.value; save(); };
$("recCountdown").onchange = e => { S.recCountdown = parseInt(e.target.value, 10) || 0; save(); };
$("poseModel").onchange = e => { S.poseModel = e.target.value; save(); reloadPose(); };
$("camRes").onchange = e => { S.camRes = e.target.value; save(); if (running) startCamera(facingMode); };
$("camFps").onchange = e => { S.camFps = e.target.value; save(); if (running) startCamera(facingMode); };
$("dpr").onchange = e => { S.dpr = e.target.value; save(); resize(); };
$("fitreset").onclick = () => { S.fs = S.fw = S.fh = S.fd = 1; S.fx = S.fy = S.fz = 0; save(); syncUI(); };
for (const b of $$("[data-preset]")) b.onclick = () => {
  const p = b.dataset.preset;
  S.skull = p === "skull" || p === "all"; S.brain = p === "brain" || p === "all";
  S.muscles = p === "muscles" || p === "all"; S.eyes = p !== "none" && p !== "brain"; S.outline = p !== "none";
  if (p === "none") S.hands = false;
  save(); syncUI(); onAnatomyChanged();
};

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
  calib: () => countdown(3, () => { pendingCalibrate = true; sendToBlender({ type: "cmd", cmd: "calibrate" }); setStatus("Calibrated: this pose is now the neutral zero.", "ok"); }),
  rec: () => {
    if (blender.rec) sendToBlender({ type: "cmd", cmd: "record_set", on: false });
    else countdown(S.recCountdown, () => sendToBlender({ type: "cmd", cmd: "record_set", on: true }));
  },
  take: () => sendToBlender({ type: "cmd", cmd: "new_take" }),
  reset: () => sendToBlender({ type: "cmd", cmd: "reset_pose" }),
  flip: () => { if (running) startCamera(facingMode === "user" ? "environment" : "user"); },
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
  else if (k === "m") { $("T_mirror").click(); }
  else if (k === "h") { S.overlay = S.overlay === "none" ? "all" : "none"; save(); syncUI(); }
  else if ("1234".includes(k)) setCaptureMode(["FACE", "HANDS", "UPPER", "FULL"][+k - 1], true);
});
syncUI();

// ======================================================================= GPU diagnostics (why FPS is low)
function detectGPU() {
  let name = "", vendor = "", webgl2 = false;
  try {
    const c = document.createElement("canvas");
    let gl = c.getContext("webgl2"); webgl2 = !!gl;
    if (!gl) gl = c.getContext("webgl");
    if (!gl) return { name: "WebGL unavailable", vendor: "", kind: "none", webgl2 };
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    name = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
    vendor = String(ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR));
    const lose = gl.getExtension("WEBGL_lose_context"); if (lose) lose.loseContext();
  } catch (e) { /* ignore */ }
  const n = (name + " " + vendor).toLowerCase();
  let kind = "unknown";
  if (/swiftshader|llvmpipe|software|basic render|microsoft basic/.test(n)) kind = "software";
  else if (/nvidia|geforce|rtx|gtx|quadro/.test(n)) kind = "nvidia";
  else if (/intel|uhd|iris/.test(n)) kind = "integrated";
  else if (/radeon\(tm\) graphics|radeon graphics|vega \d|780m|680m|660m/.test(n)) kind = "integrated";
  else if (/radeon|amd/.test(n)) kind = "amd";
  else if (/apple|mali|adreno|powervr|xclipse/.test(n)) kind = "mobile";
  return { name: name || "unknown", vendor, kind, webgl2 };
}
const GPU = detectGPU();
function gpuAdvice() {
  if (GPU.kind === "software") return "<b>Hardware acceleration is OFF</b>: the browser renders on the CPU, so tracking will be very slow. Turn on <i>Settings → System → Use graphics acceleration when available</i>, then restart the browser.";
  if (GPU.kind === "integrated" && !IS_MOBILE) return "<b>The browser is using the integrated GPU</b>, not your NVIDIA/AMD card. This is the usual cause of low FPS on RTX laptops (for example, an RTX 5050).<br>Fix: <i>Windows Settings → System → Display → Graphics</i> → add your browser (chrome.exe / msedge.exe) → <i>Options → High performance</i> → restart the browser. Or: <i>NVIDIA Control Panel → Manage 3D settings → Program settings</i> → browser → <i>High-performance NVIDIA processor</i>.";
  if (!GPU.webgl2) return "WebGL2 is not available, so the AI models will run on the CPU. Update your browser or GPU driver.";
  return "";
}
function renderGpuCard() {
  $("gpuName").textContent = GPU.name;
  const adv = gpuAdvice();
  for (const id of ["gpuWarn", "gpuIntro"]) { const el = $(id); el.innerHTML = adv; el.classList.toggle("hidden", !adv); }
  const d = $("delegates"); d.innerHTML = "";
  const tag = (t, ok) => { const s = document.createElement("span"); s.className = "rounded-full border px-2 py-0.5 " + (ok ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-200" : "border-amber-400/30 bg-amber-400/10 text-amber-200"); s.textContent = t; d.appendChild(s); };
  tag(GPU.kind === "nvidia" ? "NVIDIA GPU" : GPU.kind === "integrated" ? "Integrated GPU" : GPU.kind === "software" ? "Software (CPU)" : GPU.kind, GPU.kind === "nvidia" || GPU.kind === "amd" || GPU.kind === "mobile");
  for (const k of ["pose", "face", "hand"]) if (delegates[k] !== "–") tag(k + ": " + delegates[k], delegates[k] === "GPU");
  if (Object.values(delegates).includes("CPU")) {
    const w = $("gpuWarn"); w.classList.remove("hidden");
    w.innerHTML = (w.innerHTML ? w.innerHTML + "<br><br>" : "") + "<b>At least one model fell back to the CPU</b> (GPU delegate failed to start). Expect much lower FPS. Check hardware acceleration and update your GPU driver.";
  }
}

// ======================================================================= Anatomy (lazy 3D X-ray)
let THREE = null, META = null, anatomy = null, anatomyDrawn = false;
let renderer, headScene, handScene, cam, ortho, headGroup, jawPivot, baseProj;
let W = 640, H = 480;
const meshes = {};
const handRigs = [];
const BONES = [[1, 2], [2, 3], [3, 4], [5, 6], [6, 7], [7, 8], [9, 10], [10, 11], [11, 12], [13, 14], [14, 15], [15, 16], [17, 18], [18, 19], [19, 20]];
const PALM = [[0, 1], [0, 5], [0, 17], [5, 9], [9, 13], [13, 17]];
const UPPER_LINKS = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [15, 19], [16, 20]];
const LOWER_LINKS = [[23, 25], [25, 27], [27, 31], [27, 29], [29, 31], [24, 26], [26, 28], [28, 32], [28, 30], [30, 32]];

const VERT = `
uniform mat4 uToHead; uniform float uOrtho;
varying vec3 vN; varying vec3 vV; varying vec3 vL;
void main() {
  vL = (uToHead * vec4(position, 1.0)).xyz;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vN = normalize(normalMatrix * normal);
  vV = uOrtho > 0.5 ? vec3(0.0, 0.0, 1.0) : normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}`;
const FRAG = `
uniform vec3 uColor; uniform vec3 uSolidColor;
uniform float uOpacity, uGain, uMode, uClipOn, uFade, uFeather, uCutSoft; uniform vec4 uClip;
varying vec3 vN; varying vec3 vV; varying vec3 vL;
void main() {
  float soft = 1.0;
  if (uClipOn > 0.5) {
    float dcut = dot(uClip.xyz, vL) - uClip.w;
    if (dcut < 0.0) discard;
    if (uCutSoft > 0.001) soft *= smoothstep(0.0, uCutSoft, dcut);
  }
  vec3 n = normalize(vN);
  float ndv = abs(dot(n, normalize(vV)));
  if (uFeather > 0.001) soft *= smoothstep(0.0, uFeather, ndv);
  float fade = uFade > 0.5 ? smoothstep(-12.4, -9.2, vL.y) : 1.0;
  if (uMode > 1.5) {
    gl_FragColor = vec4(uColor, uOpacity * fade * soft);
  } else if (uMode > 0.5) {
    vec3 fn = gl_FrontFacing ? n : -n;
    float d = max(dot(fn, normalize(vec3(0.35, 0.55, 0.76))), 0.0);
    float rim = pow(1.0 - ndv, 2.5);
    gl_FragColor = vec4(uSolidColor * (0.28 + 0.78 * d) * uGain + vec3(0.25) * rim, uOpacity * soft);
  } else {
    float rim = pow(1.0 - ndv, 2.1);
    float a = clamp((0.035 + 0.95 * rim) * uGain * uOpacity * fade, 0.0, 1.0);
    gl_FragColor = vec4(uColor, a * soft);
  }
}`;

function makeMat(xray, solid, mode) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(xray) }, uSolidColor: { value: new THREE.Color(solid) },
      uOpacity: { value: 1 }, uGain: { value: 1 }, uMode: { value: mode || 0 }, uOrtho: { value: 0 }, uFade: { value: 0 }, uFeather: { value: 0 }, uCutSoft: { value: 0 },
      uClipOn: { value: 0 }, uClip: { value: new THREE.Vector4(1, 0, 0, 0) }, uToHead: { value: new THREE.Matrix4() },
    },
    vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide, transparent: true,
    depthTest: false, depthWrite: false, blending: mode === 2 ? THREE.NormalBlending : THREE.AdditiveBlending,
  });
}

function decodeMeshes(u8) {
  const out = {};
  for (const m of META.meshes) {
    const q = new Uint16Array(u8.buffer, u8.byteOffset + m.offV, m.nv * 3), pos = new Float32Array(m.nv * 3);
    for (let i = 0; i < q.length; i++) pos[i] = m.min[i % 3] + q[i] / 65535 * m.size[i % 3];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setIndex(new THREE.BufferAttribute(new Uint16Array(u8.buffer, u8.byteOffset + m.offI, m.ni).slice(), 1));
    geo.computeVertexNormals();
    out[m.name] = geo;
  }
  return out;
}

function buildScene(u8) {
  renderer = new THREE.WebGLRenderer({ canvas: $("gl"), alpha: true, antialias: true, powerPreference: "high-performance" });
  renderer.setClearColor(0x000000, 0);
  renderer.autoClear = false;
  headScene = new THREE.Scene(); handScene = new THREE.Scene();
  cam = new THREE.PerspectiveCamera(63, W / H, 1, 10000);
  ortho = new THREE.OrthographicCamera(0, W, H, 0, -5000, 5000);
  const geos = decodeMeshes(u8);
  headGroup = new THREE.Group(); headGroup.matrixAutoUpdate = false; headGroup.visible = false;
  headScene.add(headGroup);
  jawPivot = new THREE.Group(); jawPivot.position.fromArray(META.jawPivot); headGroup.add(jawPivot);
  const add = (name, geo, layer, xray, solid, order, parent, mode) => {
    const mesh = new THREE.Mesh(geo, makeMat(xray, solid, mode));
    mesh.renderOrder = order; mesh.frustumCulled = false;
    (parent || headGroup).add(mesh);
    meshes[name] = { mesh, layer, fixedMode: mode };
    return mesh;
  };
  add("veil", geos.skin, "veil", 0x04070d, 0x04070d, -10, null, 2).material.uniforms.uFade.value = 1;
  add("outline", geos.skin, "outline", 0x6fb6ff, 0x6fb6ff, 1, null, 0).material.uniforms.uFade.value = 1;
  add("muscles", geos.muscles, "muscles", 0xff6b5e, 0xb5453c, 2);
  add("cranium", geos.cranium, "skull", 0xbfe3ff, 0xe9e2cf, 3);
  const jaw = add("jaw", geos.jaw, "skull", 0xbfe3ff, 0xe9e2cf, 3, jawPivot);
  jaw.position.fromArray(META.jawPivot).multiplyScalar(-1);
  add("eyes", geos.eyes, "eyes", 0xfff3a8, 0xf4f4ee, 4);
  add("cerebrum", geos.cerebrum, "brain", 0xff9fc0, 0xe2a39d, 5);
  add("hindbrain", geos.hindbrain, "brain", 0xffc37a, 0xd6ad84, 5);
  for (let h = 0; h < 2; h++) {
    const group = new THREE.Group(); group.visible = false; handScene.add(group);
    const mk = geo => {
      const m = new THREE.Mesh(geo, makeMat(0xd9f0ff, 0xe9e2cf)); m.material.uniforms.uOrtho.value = 1;
      m.matrixAutoUpdate = false; m.frustumCulled = false; group.add(m); return m;
    };
    handRigs.push({ group, palm: mk(geos.hand_palm), bones: BONES.map(([a, b]) => mk(geos["hand_b_" + a + "_" + b])), pts: null });
  }
  applyStyle(); resize();
}

function eachMat(fn) {
  for (const k in meshes) fn(meshes[k].mesh.material, meshes[k]);
  for (const r of handRigs) { fn(r.palm.material, { layer: "hands" }); for (const b of r.bones) fn(b.material, { layer: "hands" }); }
}
function applyStyle() {
  if (!renderer) return;
  const solid = S.style === "solid";
  eachMat((m, info) => {
    if (info.fixedMode !== undefined) return;
    m.uniforms.uMode.value = solid ? 1 : 0;
    m.blending = solid ? THREE.NormalBlending : THREE.AdditiveBlending;
    m.depthTest = solid; m.depthWrite = solid; m.needsUpdate = true;
  });
}

const head = { found: false, pos: null, quat: null, scl: null, fitS: 1, fitX: 0, fitY: 0, jaw: 0, lms: null };
let tmpM, tmpP, tmpQ, tmpS, tmpV, fitM, corr, jawM, FIT_IDS = [];
let vA, vB, vC, e1, e2, e3, hm, lp, ln, lc;
function initMath() {
  tmpM = new THREE.Matrix4(); tmpP = new THREE.Vector3(); tmpQ = new THREE.Quaternion(); tmpS = new THREE.Vector3();
  tmpV = new THREE.Vector3(); fitM = new THREE.Matrix4(); corr = new THREE.Matrix4(); jawM = new THREE.Matrix4();
  head.pos = new THREE.Vector3(); head.quat = new THREE.Quaternion(); head.scl = new THREE.Vector3(1, 1, 1);
  lp = new THREE.Vector3(); ln = new THREE.Vector3(); lc = new THREE.Vector3();
  vA = new THREE.Vector3(); vB = new THREE.Vector3(); vC = new THREE.Vector3();
  e1 = new THREE.Vector3(); e2 = new THREE.Vector3(); e3 = new THREE.Vector3(); hm = new THREE.Matrix4();
  FIT_IDS = Object.keys(META.fit).map(Number);
}

async function ensureAnatomy() {
  if (anatomy) return anatomy;
  $("xrayState").textContent = "loading…";
  anatomy = (async () => {
    THREE = await import(THREE_URL);
    const [meta, bin] = await Promise.all([
      fetch("anatomy.json").then(r => r.json()),
      fetch("anatomy.bin").then(r => r.arrayBuffer()),
    ]);
    META = meta;
    initMath();
    buildScene(new Uint8Array(bin));
    $("xrayState").textContent = "loaded";
    return true;
  })().catch(e => { anatomy = null; $("xrayState").textContent = "failed: " + e.message; throw e; });
  return anatomy;
}
let anatomyReady = false;
function onAnatomyChanged() {
  if (anatomyWanted() && !anatomyReady) ensureAnatomy().then(() => { anatomyReady = true; }).catch(() => {});
}

function updateHead(matrixData, lms, jawOpen) {
  tmpM.fromArray(matrixData);
  const e = tmpM.elements;
  if (Math.abs(e[12]) + Math.abs(e[13]) + Math.abs(e[14]) < 1e-6 && Math.abs(e[3]) + Math.abs(e[7]) + Math.abs(e[11]) > 1e-3) tmpM.transpose();
  tmpM.decompose(tmpP, tmpQ, tmpS);
  if (!head.found) { head.pos.copy(tmpP); head.quat.copy(tmpQ); head.scl.copy(tmpS); head.fitS = 1; head.fitX = head.fitY = 0; }
  else { head.pos.lerp(tmpP, 0.6); head.quat.slerp(tmpQ, 0.55); head.scl.lerp(tmpS, 0.5); }
  head.found = true; head.lms = lms;
  head.jaw += (jawOpen - head.jaw) * 0.6;
  tmpM.compose(head.pos, head.quat, head.scl);
  let pmx = 0, pmy = 0, qmx = 0, qmy = 0; const P = [], Q = [];
  for (const id of FIT_IDS) {
    tmpV.fromArray(META.fit[id]).applyMatrix4(tmpM).applyMatrix4(baseProj);
    const q = lms[id]; if (!q) continue;
    P.push([tmpV.x, tmpV.y]); Q.push([q.x * 2 - 1, 1 - q.y * 2]);
  }
  if (!P.length) return;
  for (let i = 0; i < P.length; i++) { pmx += P[i][0]; pmy += P[i][1]; qmx += Q[i][0]; qmy += Q[i][1]; }
  pmx /= P.length; pmy /= P.length; qmx /= Q.length; qmy /= Q.length;
  let num = 0, den = 0;
  for (let i = 0; i < P.length; i++) {
    const ax = P[i][0] - pmx, ay = P[i][1] - pmy;
    num += ax * (Q[i][0] - qmx) + ay * (Q[i][1] - qmy); den += ax * ax + ay * ay;
  }
  const s = Math.max(0.6, Math.min(1.6, den > 1e-9 ? num / den : 1));
  head.fitS += (s - head.fitS) * 0.5;
  head.fitX += (qmx - head.fitS * pmx - head.fitX) * 0.7;
  head.fitY += (qmy - head.fitS * pmy - head.fitY) * 0.7;
  corr.set(head.fitS, 0, 0, head.fitX, 0, head.fitS, 0, head.fitY, 0, 0, 1, 0, 0, 0, 0, 1);
  cam.projectionMatrix.copy(baseProj).premultiply(corr);
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  fitM.makeScale(S.fs * S.fw, S.fs * S.fh, S.fs * S.fd).setPosition(-S.fx, S.fy, S.fz);
  headGroup.matrix.copy(tmpM).multiply(fitM);
  headGroup.matrixWorldNeedsUpdate = true;
  headGroup.visible = true;
  jawPivot.rotation.x = Math.min(1, Math.max(0, head.jaw)) * 0.36;
}

const clipState = { on: 0, x: 1, y: 0, w: 0 };
const XRAY_GAIN = { outline: 0.55, muscles: 0.5, cerebrum: 0.36, hindbrain: 0.6, eyes: 0.9 };
function applyLayers() {
  const reveal = S.reveal;
  let clipOn = 0, cx = 1, cy = 0, cw = 0;
  if (reveal === "left") { clipOn = 1; cx = 1; cy = 0; cw = (S.cut - 0.5) * 16; }
  if (reveal === "right") { clipOn = 1; cx = -1; cy = 0; cw = (S.cut - 0.5) * 16; }
  if (reveal === "top") { clipOn = 1; cx = 0; cy = 1; cw = -9 + (1 - S.cut) * 22; }
  if (reveal === "bottom") { clipOn = 1; cx = 0; cy = -1; cw = -(-9 + S.cut * 22); }
  clipState.on = clipOn; clipState.x = cx; clipState.y = cy; clipState.w = cw;
  jawPivot.updateMatrix(); meshes.jaw.mesh.updateMatrix();
  jawM.copy(jawPivot.matrix).multiply(meshes.jaw.mesh.matrix);
  const heavy = (S.skull ? 1 : 0) + (S.brain ? 1 : 0) + (S.muscles ? 1 : 0);
  const share = 1 / (0.4 + 0.6 * Math.max(1, heavy));
  for (const k in meshes) {
    const { mesh, layer } = meshes[k], u = mesh.material.uniforms;
    mesh.visible = layer === "veil" ? true : !!S[layer];
    u.uGain.value = (S.style === "solid" && k !== "outline") ? Math.min(1.25, 0.6 + 0.4 * S.bright) : S.bright * (XRAY_GAIN[k] || 1) * (layer === "outline" ? 1 : share);
    u.uOpacity.value = layer === "veil" ? 1 - S.real : 1;
    u.uClipOn.value = clipOn; u.uClip.value.set(cx, cy, 0, cw);
    u.uFeather.value = S.feather * 0.75; u.uCutSoft.value = S.feather * 5;
    if (k === "jaw") u.uToHead.value.copy(jawPivot.matrix).multiply(mesh.matrix); else u.uToHead.value.identity();
  }
}

function updateHand(rig, lms, isRight) {
  if (!rig.pts) rig.pts = lms.map(() => new THREE.Vector3());
  const fresh = !rig.group.visible;
  lms.forEach((p, i) => { tmpV.set(p.x * W, (1 - p.y) * H, -p.z * W); if (fresh) rig.pts[i].copy(tmpV); else rig.pts[i].lerp(tmpV, 0.65); });
  const P = rig.pts, sign = isRight ? 1 : -1;
  e1.subVectors(P[5], P[0]); e2.subVectors(P[17], P[0]);
  e3.crossVectors(e1, e2).normalize().multiplyScalar(sign * Math.sqrt(e1.length() * e2.length()));
  rig.palm.matrix.makeBasis(e1, e2, e3).setPosition(P[0]);
  rig.palm.matrixWorldNeedsUpdate = true;
  vC.subVectors(P[17], P[5]).normalize();
  BONES.forEach(([a, b], i) => {
    vA.subVectors(P[b], P[a]);
    let len = vA.length(); if (len < 1e-6) len = 1e-6;
    vA.divideScalar(len);
    vB.copy(vC).addScaledVector(vA, -vC.dot(vA));
    if (vB.lengthSq() < 1e-6) vB.set(1, 0, 0); vB.normalize();
    e3.crossVectors(vA, vB).multiplyScalar(sign);
    const L = len * (b % 4 === 0 ? 0.8 : 1);
    hm.makeBasis(e1.copy(vA).multiplyScalar(L), e2.copy(vB).multiplyScalar(L), e3.multiplyScalar(L)).setPosition(P[a]);
    rig.bones[i].matrix.copy(hm);
    rig.bones[i].matrixWorldNeedsUpdate = true;
  });
  rig.group.visible = true;
}

// Dark "veil" over the real hand so the X-ray bones read clearly.  (v2 used a canvas blur filter here,
// which is one of the most expensive 2D operations — replaced by soft wide strokes.)
function drawHandVeil(g, lms, alpha) {
  const px = i => lms[i].x * W, py = i => lms[i].y * H;
  const d = Math.hypot(px(5) - px(17), py(5) - py(17)) || 1;
  g.save();
  g.strokeStyle = g.fillStyle = "#04070d"; g.lineJoin = g.lineCap = "round";
  const path = new Path2D();
  [0, 1, 2, 5, 9, 13, 17].forEach((i, k) => k ? path.lineTo(px(i), py(i)) : path.moveTo(px(i), py(i)));
  path.closePath();
  const fingers = new Path2D();
  for (const c of [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]])
    c.forEach((i, k) => k ? fingers.lineTo(px(i), py(i)) : fingers.moveTo(px(i), py(i)));
  const soft = 1 + S.feather * 0.5;
  g.globalAlpha = alpha * 0.45; g.lineWidth = d * 0.46 * soft; g.stroke(path); g.lineWidth = d * 0.48 * soft; g.stroke(fingers);
  g.globalAlpha = alpha; g.lineWidth = d * 0.34; g.fill(path); g.stroke(path); g.lineWidth = d * 0.36; g.stroke(fingers);
  g.restore();
}

// ----- anatomy labels -----
const LABEL_COLOR = { skull: "#d9f0ff", brain: "#ffc2d6", muscles: "#ffb3aa", eyes: "#fff3a8", hands: "#d9f0ff" };
const HEAD_C = [0, 3.2, -4.8];
const labelState = {};
let frameNo = 0, headSplit = 0;
function toScreen(v) { lc.copy(v).applyMatrix4(cam.projectionMatrix); return { x: W - (lc.x + 1) / 2 * W, y: (1 - lc.y) / 2 * H }; }
function collectHeadLabels(lens) {
  const out = [], solid = S.style === "solid", M = headGroup.matrix;
  for (const L of META.labels) {
    if (!S[L.layer]) continue;
    if (solid && S.muscles && (L.layer === "skull" || L.layer === "brain")) continue;
    if (solid && S.skull && L.layer === "brain") continue;
    let best = null;
    for (const p of L.pts) {
      lp.fromArray(p); if (L.jaw) lp.applyMatrix4(jawM);
      if (clipState.on && clipState.x * lp.x + clipState.y * lp.y < clipState.w) continue;
      ln.set(lp.x - HEAD_C[0], lp.y - HEAD_C[1], lp.z - HEAD_C[2]).transformDirection(M);
      lp.applyMatrix4(M);
      const facing = -(ln.x * lp.x + ln.y * lp.y + ln.z * lp.z) / (lp.length() || 1);
      if (solid && facing < 0.12) continue;
      const s = toScreen(lp);
      if (lens && Math.hypot(s.x - lens.x, s.y - lens.y) > lens.r) continue;
      if (!best || facing > best.facing) best = { text: L.t, color: LABEL_COLOR[L.layer], ax: s.x, ay: s.y, facing };
    }
    if (best) out.push(best);
  }
  return out;
}
function layoutLabels(g, items, cx, halfWidth, key, splitX) {
  const cols = { left: [], right: [] };
  for (const it of items) {
    const st = labelState[key + it.text] || (labelState[key + it.text] = { side: it.ax < splitX ? "left" : "right" });
    if (st.side === "left" && it.ax > splitX + halfWidth * 0.15) st.side = "right";
    else if (st.side === "right" && it.ax < splitX - halfWidth * 0.15) st.side = "left";
    it.st = st; cols[st.side].push(it);
  }
  g.font = "600 12px Inter,system-ui,sans-serif"; g.textBaseline = "middle"; g.lineJoin = "round";
  for (const side of ["left", "right"]) {
    const list = cols[side], gap = 18;
    for (const it of list) {
      const st = it.st;
      if (st.wy === undefined || frameNo - st.seen > 3) { st.wy = it.ay; st.rank = undefined; } else st.wy += (it.ay - st.wy) * 0.5;
      st.seen = frameNo;
    }
    list.sort((p, q) => p.st.wy - q.st.wy);
    let prev = -1e9;
    for (const it of list) { it.ty = Math.max(it.st.wy, prev + gap); prev = it.ty; }
    const over = prev - (H - 12); if (over > 0) for (const it of list) it.ty -= over;
    const tx = side === "left" ? Math.max(8, cx - halfWidth - 22) : Math.min(W - 8, cx + halfWidth + 22);
    for (const it of list) {
      const y = it.ty;
      g.strokeStyle = it.color; g.globalAlpha = 0.75; g.lineWidth = 1;
      g.beginPath(); g.moveTo(it.ax, it.ay); g.lineTo(tx + (side === "left" ? 5 : -5), y); g.stroke();
      g.globalAlpha = 1; g.fillStyle = it.color; g.beginPath(); g.arc(it.ax, it.ay, 2.6, 0, 6.3); g.fill();
      g.textAlign = side === "left" ? "right" : "left";
      g.strokeStyle = "rgba(4,7,13,.9)"; g.lineWidth = 3.5; g.strokeText(it.text, tx, y);
      g.fillText(it.text, tx, y);
    }
  }
}
function drawLabels(g, lens) {
  frameNo++;
  if (!(head.found && headGroup.visible)) return;
  lp.fromArray(HEAD_C).applyMatrix4(headGroup.matrix);
  const c = toScreen(lp); lp.x += 10.5 * S.fs * S.fw; const e = toScreen(lp);
  const hx = c.x, halfW = Math.abs(e.x - c.x);
  const items = collectHeadLabels(lens);
  const xs = items.map(it => it.ax).sort((a, b) => a - b), med = xs.length ? xs[xs.length >> 1] : hx;
  headSplit += ((hx + med) / 2 - headSplit) * 0.2;
  layoutLabels(g, items, hx, halfW, "h:", headSplit);
}

// ======================================================================= Canvas sizing
const hudCanvas = $("hud"), shadeCanvas = $("shade");
const hudCtx = hudCanvas.getContext("2d"), shadeCtx = shadeCanvas.getContext("2d");
function resize() {
  const r = stage.getBoundingClientRect();
  W = Math.max(2, Math.round(r.width)); H = Math.max(2, Math.round(r.height));
  if (renderer) {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, parseFloat(S.dpr) || 1));
    renderer.setSize(W, H, false);
    cam.aspect = W / H; cam.updateProjectionMatrix(); baseProj = cam.projectionMatrix.clone();
    ortho.right = W; ortho.top = H; ortho.updateProjectionMatrix();
  }
  hudCanvas.width = W; hudCanvas.height = H; shadeCanvas.width = W; shadeCanvas.height = H;
}
new ResizeObserver(resize).observe(stage);

// ======================================================================= HUD overlay
function drawBodyHUD(g, poseScr, flip) {
  const px = i => (flip ? 1 - poseScr[i].x : poseScr[i].x) * W, py = i => poseScr[i].y * H;
  const vis = i => (poseScr[i].visibility === undefined ? 1 : poseScr[i].visibility) >= 0.45;
  const links = S.mode === "FULL" ? UPPER_LINKS.concat(LOWER_LINKS) : UPPER_LINKS;
  g.lineCap = g.lineJoin = "round";
  g.strokeStyle = "rgba(34,211,238,0.28)"; g.lineWidth = 10;
  g.beginPath();
  for (const [a, b] of links) if (vis(a) && vis(b)) { g.moveTo(px(a), py(a)); g.lineTo(px(b), py(b)); }
  g.stroke();
  g.strokeStyle = "rgba(207,250,254,0.95)"; g.lineWidth = 3;
  g.stroke();
  if (vis(11) && vis(12) && vis(23) && vis(24)) {
    g.strokeStyle = "rgba(52,211,153,0.9)"; g.lineWidth = 3;
    g.beginPath(); g.moveTo((px(23) + px(24)) / 2, (py(23) + py(24)) / 2); g.lineTo((px(11) + px(12)) / 2, (py(11) + py(12)) / 2); g.stroke();
  }
  const joints = S.mode === "FULL" ? [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32] : [0, 11, 12, 13, 14, 15, 16, 23, 24];
  for (const i of joints) {
    if (!vis(i)) continue;
    g.fillStyle = "#07090f"; g.beginPath(); g.arc(px(i), py(i), 5, 0, 6.3); g.fill();
    g.fillStyle = i % 2 ? "#34d399" : "#22d3ee"; g.beginPath(); g.arc(px(i), py(i), 3.4, 0, 6.3); g.fill();
  }
}
function drawHandHUD(g, lms, isRight, flip) {
  const px = i => (flip ? 1 - lms[i].x : lms[i].x) * W, py = i => lms[i].y * H;
  g.lineCap = "round";
  g.strokeStyle = isRight ? "rgba(196,181,253,0.95)" : "rgba(252,211,77,0.95)"; g.lineWidth = 2.2;
  g.beginPath();
  for (const [a, b] of BONES.concat(PALM)) { g.moveTo(px(a), py(a)); g.lineTo(px(b), py(b)); }
  g.stroke();
  g.fillStyle = "#07090f";
  for (let i = 0; i < 21; i++) { g.beginPath(); g.arc(px(i), py(i), i % 4 === 0 ? 3.2 : 2.4, 0, 6.3); g.fill(); }
}
function drawFaceHUD(g, lms, flip) {
  g.fillStyle = "rgba(125,211,252,0.85)";
  for (let i = 0; i < lms.length; i += 4) {
    const p = lms[i]; g.fillRect((flip ? 1 - p.x : p.x) * W - 0.9, p.y * H - 0.9, 1.8, 1.8);
  }
}

// ======================================================================= Trackers (lazy, per channel)
let vision = null, visionFiles = null;
const trackers = { pose: null, face: null, hand: null };
const loading = { pose: null, face: null, hand: null };
const delegates = { pose: "–", face: "–", hand: "–" };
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
    face: d => ({ baseOptions: { modelAssetPath: FACE_MODEL, delegate: d }, runningMode: "VIDEO", numFaces: 1, outputFacialTransformationMatrixes: true, outputFaceBlendshapes: true }),
    hand: d => ({ baseOptions: { modelAssetPath: HAND_MODEL, delegate: d }, runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 }),
  }[kind];
  const cls = { pose: vision.PoseLandmarker, face: vision.FaceLandmarker, hand: vision.HandLandmarker }[kind];
  try {
    const t = await cls.createFromOptions(visionFiles, opts("GPU")); delegates[kind] = "GPU"; return t;
  } catch (e) {
    console.warn("[mocap]", kind, "GPU delegate failed, falling back to CPU:", e);
    const t = await cls.createFromOptions(visionFiles, opts("CPU")); delegates[kind] = "CPU"; return t;
  }
}
function needTracker(kind) {
  if (kind === "pose") return S.trackBody;
  if (kind === "face") return S.trackFace;
  return S.trackHands || (anatomyWanted() && S.reveal === "lens");
}
async function ensureTrackers() {
  const jobs = [];
  for (const kind of ["pose", "face", "hand"]) {
    if (!needTracker(kind) || trackers[kind] || loading[kind]) continue;
    setStatus("Loading " + { pose: "body", face: "face", hand: "hand" }[kind] + " model…");
    loading[kind] = createTracker(kind).then(t => { trackers[kind] = t; renderGpuCard(); })
      .catch(e => setStatus("Could not load " + kind + " model: " + e.message, "bad"))
      .finally(() => { loading[kind] = null; });
    jobs.push(loading[kind]);
  }
  await Promise.all(jobs);
}
function reloadPose() {
  if (trackers.pose) { try { trackers.pose.close(); } catch (e) { /* ignore */ } }
  trackers.pose = null; delegates.pose = "–";
  if (running) ensureTrackers();
}

// ======================================================================= Scheduler + main loop
const found = { pose: false, face: false, hand: false };
const ms = { pose: 0, face: 0, hand: 0, render: 0 };
const last = { faceLms: null, faceT: 0, hands: [], sides: [], handT: 0, poseScr: null, poseT: 0 };
const OFFS = { pose: 0, face: 1, hand: 2 };
let running = false, loopKind = null, procIdx = 0, lastTs = 0;
let camFrames = 0, procFrames = 0, statAt = 0, lastPresented = -1, camFps = 0, trackFps = 0;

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
  const now = performance.now();
  const ts = lastTs = Math.max(now, lastTs + 1);
  procIdx++; procFrames++;
  const pkt = { type: "frame", t: Math.round(now), mode: S.mode };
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
        let jaw = 0, b = null;
        const bs = fr.faceBlendshapes && fr.faceBlendshapes[0];
        if (bs && bs.categories) {
          b = {};
          for (const c of bs.categories) {
            if (c.categoryName === "_neutral") continue;
            b[c.categoryName] = Math.round(c.score * 1000) / 1000; blendCount++;
            if (c.categoryName === "jawOpen") jaw = c.score;
          }
        }
        pkt.face = { m: Array.from(mat.data), b };
        if (anatomyReady) updateHead(mat.data, lms, jaw);
      } else if (now - last.faceT > 250) { last.faceLms = null; head.found = false; }
    } else if (!S.trackFace) { last.faceLms = null; head.found = false; }

    if (shouldRun("hand")) {
      const t0 = performance.now();
      const hr = trackers.hand.detectForVideo(video, ts);
      ms.hand = ms.hand * 0.85 + (performance.now() - t0) * 0.15;
      const hands = hr.landmarks || [], wHands = hr.worldLandmarks || hands;
      const hd = hr.handedness || hr.handednesses || [];
      found.hand = hands.length > 0;
      last.hands = hands; last.handT = now;
      last.sides = hands.map((h, i) => !!(hd[i] && hd[i][0] && hd[i][0].categoryName === "Left"));
      if (found.hand && S.trackHands) {
        const map = {}, hs = {};
        for (let i = 0; i < hands.length; i++) {
          const key = last.sides[i] ? "R" : "L";        // MediaPipe labels assume a mirrored image
          const src = wHands[i] || hands[i], flat = new Array(63);
          for (let j = 0; j < 21; j++) { flat[j * 3] = r4(src[j].x); flat[j * 3 + 1] = r4(src[j].y); flat[j * 3 + 2] = r4(src[j].z); }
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
  if (found.pose && S.trackBody) parts.push(S.mode === "FULL" ? "full body" : "upper body");
  if (found.face && S.trackFace) parts.push("face (" + (blendCount || 52) + ")");
  if (found.hand && S.trackHands) parts.push("hands ×" + last.hands.length);
  sayStatus(parts.length ? "Streaming " + S.mode + " · " + parts.join(" + ") : "Move your " + ({ FULL: "whole body", UPPER: "upper body", HANDS: "hands", FACE: "face" }[S.mode]) + " into the camera view.", parts.length ? "ok" : "bad");

  const t0 = performance.now();
  renderFrame(now);
  ms.render = ms.render * 0.85 + (performance.now() - t0) * 0.15;
}
let said = "";
function sayStatus(t, c) { if (said !== t) { said = t; setStatus(t, c); } }

function renderFrame(now) {
  const flip = facingMode === "user";
  const fresh = (t, max) => now - t < max;
  const poseScr = fresh(last.poseT, 200) && S.trackBody ? last.poseScr : null;
  const faceLms = fresh(last.faceT, 200) && S.trackFace ? last.faceLms : null;
  const hands = fresh(last.handT, 200) ? last.hands : [];
  const sides = last.sides;
  updateChips(poseScr, faceLms, hands, sides);

  // ---- 3D X-ray (only when a layer is on) ----
  const wantXray = anatomyReady && anatomyWanted();
  let lens = null;
  if (wantXray) {
    shadeCtx.clearRect(0, 0, W, H);
    handRigs.forEach((rig, i) => {
      const lms = hands[i];
      if (lms && S.hands) {
        updateHand(rig, lms, sides[i]);
        drawHandVeil(shadeCtx, lms, (1 - S.real) * 0.92);
        for (const m of [rig.palm, ...rig.bones]) {
          m.material.uniforms.uGain.value = S.style === "solid" ? Math.min(1.25, 0.6 + 0.4 * S.bright) : S.bright * 1.15;
          m.material.uniforms.uFeather.value = S.feather * 0.75;
        }
      } else rig.group.visible = false;
    });
    if (!head.found) headGroup.visible = false;
    applyLayers();
    let mask = "none";
    if (S.reveal === "lens") {
      const rad = (0.07 + 0.38 * S.cut) * W;
      let cx, cy;
      if (hands[0]) { cx = hands[0][8].x * W; cy = hands[0][8].y * H; }
      else if (faceLms) { cx = faceLms[1].x * W; cy = faceLms[1].y * H; }
      else { cx = W / 2; cy = H / 2; }
      mask = "radial-gradient(circle " + rad.toFixed(1) + "px at " + cx.toFixed(1) + "px " + cy.toFixed(1) + "px, #000 " + (98 - 78 * S.feather).toFixed(0) + "%, transparent 100%)";
      lens = { x: flip ? W - cx : cx, y: cy, r: rad };
    }
    if (mask !== renderFrame.mask) {
      renderFrame.mask = mask;
      for (const c of [$("gl"), shadeCanvas]) { c.style.maskImage = mask; c.style.webkitMaskImage = mask; }
    }
    renderer.clear();
    renderer.render(headScene, cam);
    renderer.clearDepth();
    renderer.render(handScene, ortho);
    anatomyDrawn = true;
  } else if (anatomyDrawn) {
    renderer.clear(); shadeCtx.clearRect(0, 0, W, H); anatomyDrawn = false;
  }

  // ---- 2D HUD ----
  const g = hudCtx;
  g.clearRect(0, 0, W, H);
  if (S.overlay !== "none") {
    if (poseScr) drawBodyHUD(g, poseScr, flip);
    if (S.overlay === "all") {
      if (S.trackHands) hands.forEach((h, i) => drawHandHUD(g, h, sides[i], flip));
      if (faceLms && !wantXray) drawFaceHUD(g, faceLms, flip);
    }
  }
  if (lens) { g.strokeStyle = "rgba(127,209,255,.8)"; g.lineWidth = 2; g.beginPath(); g.arc(lens.x, lens.y, lens.r, 0, 6.3); g.stroke(); }
  if (wantXray && S.labels) drawLabels(g, lens);
}

function updateChips(poseScr, faceLms, hands, sides) {
  const hasL = hands.some((h, i) => !sides[i]), hasR = hands.some((h, i) => sides[i]);
  // chips name the performer's anatomical hands ("Left" label from MediaPipe == right hand)
  $("chipBody").classList.toggle("on", !!poseScr);
  $("chipFace").classList.toggle("on", !!faceLms);
  $("chipHandL").classList.toggle("on", hasL && S.trackHands);
  $("chipHandR").classList.toggle("on", hasR && S.trackHands);
}

function updateStats(now) {
  if (now - statAt < 1000) return;
  const dt = (now - statAt) / 1000;
  camFps = Math.round(camFrames / dt); trackFps = Math.round(procFrames / dt);
  camFrames = 0; procFrames = 0; statAt = now;
  $("fpsbadge").textContent = trackFps;
  $("statCam").textContent = camFps || "–"; $("statTrack").textContent = trackFps;
  const set = (bar, val, label, v) => {
    const pct = Math.min(100, v / 33.3 * 100);
    $(bar).style.width = pct + "%"; $(bar).classList.toggle("slow", v > 16.7);
    $(val).textContent = v ? v.toFixed(1) + " ms" : "–"; $(label).textContent = label.replace("ms", "").toLowerCase() + " " + (v ? v.toFixed(1) + "ms" : "–");
  };
  set("barPose", "valPose", "msPose", trackers.pose && S.trackBody ? ms.pose : 0);
  set("barFace", "valFace", "msFace", trackers.face && S.trackFace ? ms.face : 0);
  set("barHand", "valHand", "msHand", trackers.hand && S.trackHands ? ms.hand : 0);
  set("barRender", "valRender", "msRender", ms.render);
  const rows = [];
  const pad = k => (k + "                  ").slice(0, 16);
  rows.push(["mode", S.mode + (wsConnected ? "  (live)" : "  (offline)")]);
  rows.push(["camera", (video.videoWidth || 0) + "×" + (video.videoHeight || 0) + " @ " + camFps + " fps"]);
  rows.push(["tracking", trackFps + " fps · " + S.profile + " · body " + S.poseModel]);
  rows.push(["body (33)", !S.trackBody ? "off" : found.pose ? "tracked · " + ms.pose.toFixed(1) + " ms" : "searching"]);
  rows.push(["face + ARKit", !S.trackFace ? "off" : found.face ? "tracked · " + ms.face.toFixed(1) + " ms" : "searching"]);
  rows.push(["hands (2×21)", !S.trackHands ? "off" : found.hand ? last.hands.length + " · " + ms.hand.toFixed(1) + " ms" : "searching"]);
  rows.push(["delegates", "pose " + delegates.pose + " · face " + delegates.face + " · hand " + delegates.hand]);
  rows.push(["gpu", GPU.name.slice(0, 60)]);
  $("data").textContent = rows.map(r => pad(r[0]) + r[1]).join("\n");
}

function startLoop() {
  if (loopKind) return;
  statAt = performance.now();
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    // fires once per *new camera frame* — no wasted ticks, no duplicate detections
    loopKind = "rvfc";
    const onFrame = (now, meta) => {
      if (meta && typeof meta.presentedFrames === "number") {
        if (lastPresented >= 0) camFrames += Math.max(1, meta.presentedFrames - lastPresented);
        lastPresented = meta.presentedFrames;
      } else camFrames++;
      if (running && !demoRunning) processFrame();
      updateStats(performance.now());
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    loopKind = "raf";
    let lastVT = -1;
    const tick = () => {
      requestAnimationFrame(tick);
      if (!running || demoRunning || video.readyState < 2 || video.currentTime === lastVT) return;
      lastVT = video.currentTime; camFrames++;
      processFrame(); updateStats(performance.now());
    };
    tick();
  }
}

// ======================================================================= Camera
let wakeLock = null;
async function keepAwake() {
  try { if ("wakeLock" in navigator && document.visibilityState === "visible") wakeLock = await navigator.wakeLock.request("screen"); } catch (e) { /* ignore */ }
}
document.addEventListener("visibilitychange", () => { if (running && document.visibilityState === "visible") keepAwake(); });

async function startCamera(mode) {
  facingMode = mode || "user";
  stage.style.setProperty("--flip", facingMode === "user" ? "-1" : "1");
  for (const id of ["start", "startRear", "startDemo"]) $(id).disabled = true;
  let step = "camera";
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      throw new Error("Camera API requires HTTPS. Open the https:// link shown in Blender's Mocap panel.");
    setStatus("Requesting camera…");
    if (video.srcObject) for (const tr of video.srcObject.getTracks()) tr.stop();
    const res = { "480": [640, 480], "720": [1280, 720], "1080": [1920, 1080] }[S.camRes] || [1280, 720];
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facingMode }, width: { ideal: res[0] }, height: { ideal: res[1] }, frameRate: { ideal: parseInt(S.camFps, 10) || 30 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    if (video.videoWidth && video.videoHeight) stage.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
    $("intro").hidden = true;
    step = "AI models";
    running = true; demoRunning = false;
    keepAwake();
    resize();
    startLoop();
    await ensureTrackers();
    onAnatomyChanged();
    renderGpuCard();
    const settings = stream.getVideoTracks()[0].getSettings ? stream.getVideoTracks()[0].getSettings() : {};
    if (settings.frameRate && settings.frameRate < 25) setStatus("Camera delivers only " + Math.round(settings.frameRate) + " fps (low light or camera limit). Tracking can't run faster than the camera.", "bad");
  } catch (err) {
    running = false;
    for (const id of ["start", "startRear", "startDemo"]) $(id).disabled = false;
    $("intro").hidden = false;
    setStatus("Could not start " + step + ": " + (err && err.message ? err.message : String(err)), "bad");
  }
}

$("start").onclick = () => startCamera("user");
$("startRear").onclick = () => { setCaptureMode("FULL", true); startCamera("environment"); };

// ======================================================================= Demo actor (no camera)
let demoRunning = false;
function demoHand(side, t, phase) {
  // MediaPipe hand-world coords for a palm facing the camera, fingers up ("L" = performer's left hand)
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
function demoLoop() {
  $("intro").hidden = true; demoRunning = true; running = false;
  setStatus("Demo actor streaming " + S.mode + " to Blender.", "ok");
  const tick = () => {
    if (!demoRunning) return;
    requestAnimationFrame(tick);
    const now = performance.now(), t = now / 1000;
    const pkt = { type: "frame", t: Math.round(now), mode: S.mode };
    const poseScr = new Array(33), w = new Array(99).fill(0), s = new Array(99).fill(0.5), v = new Array(33).fill(0.99);
    const setP = (i, x, y, z) => { w[i * 3] = x; w[i * 3 + 1] = y; w[i * 3 + 2] = z; const sx = 0.5 + x * 0.42, sy = 0.54 + y * 0.42; s[i * 3] = sx; s[i * 3 + 1] = sy; poseScr[i] = { x: sx, y: sy, z, visibility: 0.99 }; };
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
      // R = Ry * Rx * Rz, written column-major like MediaPipe's facialTransformationMatrix
      const r00 = cy * cz + sy * sx * sz, r01 = -cy * sz + sy * sx * cz, r02 = sy * cx;
      const r10 = cx * sz, r11 = cx * cz, r12 = -sx;
      const r20 = -sy * cz + cy * sx * sz, r21 = sy * sz + cy * sx * cz, r22 = cy * cx;
      pkt.face = { m: [r00, r10, r20, 0, r01, r11, r21, 0, r02, r12, r22, 0, -3 + 2 * Math.sin(t * 0.5), 1.5, -46, 1],
        b: { jawOpen: 0.35 + 0.35 * Math.sin(t * 2.4), mouthSmileLeft: 0.4, mouthSmileRight: 0.4, eyeBlinkLeft: (t % 4) < 0.15 ? 1 : 0, eyeBlinkRight: (t % 4) < 0.15 ? 1 : 0, browInnerUp: 0.3 + 0.3 * Math.sin(t * 1.9) } };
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
  statAt = performance.now();
  tick();
}
$("startDemo").onclick = () => { demoLoop(); };
if (location.hash === "#demo") demoLoop();

// initial diagnostics
renderGpuCard();
connectBlender();

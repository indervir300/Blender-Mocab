"""X-Ray Rigify Mocap Studio — Blender Add-on / Extension (v4).

Turns any smartphone (or laptop webcam) into a wireless, suit-free full-body +
21-point dual-hand + 52-blendshape facial motion capture studio that streams live
into a Blender Rigify (or generic humanoid) character over Wi-Fi.
"""

bl_info = {
    "name": "X-Ray Rigify Mocap Studio (Mobile Live Tracker)",
    "author": "X-Ray Mocap Studio",
    "version": (4, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > Mocap",
    "description": "Suit-free full-body, 21-point hand and 52-blendshape face motion capture from your phone browser onto a Rigify rig.",
    "category": "Animation",
}

import importlib
import os
import time
import webbrowser

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty

if "retarget" in locals():
    from . import filters
    importlib.reload(filters)
    importlib.reload(certgen)
    importlib.reload(demo_stream)
    importlib.reload(retarget)
    importlib.reload(server)
else:
    from . import certgen, demo_stream, filters, retarget, server

VERSION_STR = "%d.%d.%d" % bl_info["version"]
MODES = ("FULL", "UPPER", "HANDS", "FACE")

# ----------------------------------------------------------------------------- Runtime Singletons

_BUS = server.FrameBus()
_SERVER = None
_SOLVER = retarget.RigifySolver()
_TIMER_RUNNING = False
_DEMO_RUNNING = False
_LAST_IPS = []
_REC = {"t0": None, "f0": 0, "last": None}
_STATS = {"solve_ms": 0.0, "parts": "", "applied": 0, "last_apply": 0.0}
_MERGED = {}          # latest value of every stream part (pose / face / hands / hs)


def _get_cert_dir():
    base = bpy.utils.user_resource("CONFIG", path="mobile_mocap", create=True)
    return base or os.path.join(os.path.dirname(os.path.abspath(__file__)), "_certs")


def _take_name(rig):
    ad = getattr(rig, "animation_data", None) if rig else None
    return ad.action.name if (ad and ad.action) else ""


def _update_status_payload(scene):
    cfg = scene.mocap_studio
    rig = cfg.target_rig
    _BUS.status = {
        "type": "status",
        "rec": bool(cfg.recording),
        "frame": int(scene.frame_current),
        "rig": rig.name if rig else "",
        "mode": cfg.tracking_mode,
        "mirror": bool(cfg.mirror),
        "fps": round(_BUS.live_rate(), 1),
        "solve_ms": round(_STATS["solve_ms"], 2),
        "parts": _STATS["parts"],
        "take": _take_name(rig),
        "version": VERSION_STR,
    }


def _on_mode_updated(self, context):
    m = self.tracking_mode
    if m == "FULL":
        self.track_body = True
        self.upper_body_only = False
        self.track_hands = True
        self.track_face = True
    elif m == "UPPER":
        self.track_body = True
        self.upper_body_only = True
        self.root_motion = False
        self.track_hands = True
        self.track_face = True
    elif m == "HANDS":
        self.track_body = False
        self.root_motion = False
        self.track_hands = True
        self.track_face = False
    elif m == "FACE":
        self.track_body = False
        self.root_motion = False
        self.track_hands = False
        self.track_face = True


def _on_smooth_preset(self, context):
    p = self.smooth_preset
    vals = {
        "ACCURATE": (0.15, 0.15, 0.20),
        "RAW": (0.0, 0.0, 0.0),
    }.get(p)
    if vals:
        self.smooth_body, self.smooth_hands, self.smooth_face = vals


def _on_recording(self, context):
    _REC["t0"] = None
    _REC["last"] = None
    if self.recording and self.target_rig:
        rig = self.target_rig
        ad = getattr(rig, "animation_data", None)
        if ad is None or ad.action is None or not ad.action.name.startswith("MocapTake_"):
            _new_take(context.scene, rig)


def _detach_foreign_action(rig):
    """Detach embedded FBX/imported actions (e.g. Mixamo T-pose Layer0) so they don't fight live mocap."""
    ad = getattr(rig, "animation_data", None)
    if ad and ad.action and not ad.action.name.startswith("MocapTake_"):
        ad.action.use_fake_user = True
        ad.action = None
        for pb in rig.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)


def _on_rig_changed(self, context):
    if self.target_rig:
        _detach_foreign_action(self.target_rig)
        _SOLVER.rest_cache.pop(self.target_rig.name, None)
    _SOLVER.reset_filters()
    _SOLVER.last_mode = None


# ----------------------------------------------------------------------------- Scene Settings

class MOCAP_PG_Settings(bpy.types.PropertyGroup):
    target_rig: PointerProperty(
        name="Target Rig", type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE", update=_on_rig_changed,
        description="Rigify generated rig, Human MetaRig or Mixamo-style humanoid to drive live",
    )
    port: IntProperty(name="Port", default=8765, min=1024, max=65535,
                      description="HTTPS / WebSocket port for the mobile tracker server")
    use_https: BoolProperty(name="HTTPS (Required for Mobile Camera)", default=True,
                            description="Serve over HTTPS with an auto-generated self-signed certificate so phones allow camera access over Wi-Fi")

    tracking_mode: EnumProperty(
        name="Capture Mode",
        items=[
            ("FULL", "Full Body + Hands + Face", "33-point body incl. legs, 2x21 hands and 52 face blendshapes"),
            ("UPPER", "Upper Body (Seated / Desk)", "Spine, shoulders, arms, hands and face; hips & legs locked"),
            ("HANDS", "Hands & Fingers Only", "Wrists + 30 finger bones; arms follow the hands around the screen"),
            ("FACE", "Face & Head Only", "Head / neck orientation + all 52 ARKit facial expressions"),
        ],
        default="FULL", update=_on_mode_updated,
    )
    limb_mode: EnumProperty(
        name="Limb Solver",
        items=[
            ("FK", "FK Controls (Recommended)", "Drive Rigify FK controls (upper_arm_fk, forearm_fk, thigh_fk, shin_fk)"),
            ("HYBRID", "Hybrid (FK Arms + IK Legs)", "FK arms + IK foot targets with floor clamping"),
            ("IK", "IK Targets", "Drive Rigify IK hand / foot targets + pole vectors"),
        ],
        default="FK",
    )
    track_body: BoolProperty(name="Body (Spine & Limbs)", default=True)
    upper_body_only: BoolProperty(name="Lock Hips & Legs", default=False,
                                  description="Keep pelvis and legs at rest (seated / half-body camera framing)")
    track_hands: BoolProperty(name="Hands & 30 Finger Bones", default=True)
    track_face: BoolProperty(name="Face Rig & 52 ARKit Shapes", default=True)
    drive_shapekeys: BoolProperty(name="Drive ARKit Shape Keys", default=True,
                                  description="Also drive ARKit-named shape keys on meshes bound to the rig")
    mirror: BoolProperty(name="Mirror Mode (Selfie)", default=True,
                         description="Act like a mirror: your right side moves the character's left side")
    root_motion: BoolProperty(name="Root Translation", default=False,
                              description="Move the character when you step / crouch (needs head-to-ankles in view)")
    floor_clamp: BoolProperty(name="Floor Clamp", default=True)
    root_scale: FloatProperty(name="Root Motion Scale", default=1.0, min=0.1, max=3.0)
    influence: FloatProperty(name="Pose Influence", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    # ---- tuning ----
    smooth_preset: EnumProperty(
        name="Filtering",
        items=[("ACCURATE", "Accurate", "Zero-lag: follows the tracking data exactly, only sub-degree sensor noise is damped"),
               ("RAW", "Raw", "No filtering at all: the rig shows every tracked sample as received"),
               ("CUSTOM", "Custom", "Use the sliders below")],
        default="ACCURATE", update=_on_smooth_preset,
    )
    smooth_body: FloatProperty(name="Body Smoothing", default=0.15, min=0.0, max=0.95, subtype="FACTOR",
                               description="0 = raw. Higher values add smoothing and latency")
    smooth_hands: FloatProperty(name="Hand Smoothing", default=0.15, min=0.0, max=0.95, subtype="FACTOR",
                                description="0 = raw. Higher values add smoothing and latency")
    smooth_face: FloatProperty(name="Face Smoothing", default=0.20, min=0.0, max=0.95, subtype="FACTOR",
                               description="0 = raw. Higher values add smoothing and latency")
    depth_trust: FloatProperty(name="Depth Trust", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                               description="1 = use tracked depth exactly. Lower flattens limbs toward the camera plane")
    auto_level: BoolProperty(name="Auto-Level Camera", default=True,
                             description="Remove camera pitch / roll automatically (estimated from the upright body axis), "
                                         "so a tilted phone or webcam never tilts the character")
    proportion_fix: BoolProperty(name="Match Rig Proportions", default=True,
                                 description="Rescale tracked hip / shoulder spacing to the rig's proportions so knees, feet "
                                             "and hands land where the actor's are (prevents crossed legs)")
    hand_body_align: BoolProperty(name="Align Hands to Body", default=True,
                                  description="Use the body tracker for where each hand points (the hand model's depth is "
                                              "unreliable for small hands); fingers and palm twist still come from the hand model")
    hip_strength: FloatProperty(name="Hip Rotation", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    spine_strength: FloatProperty(name="Spine Bend / Twist", default=1.0, min=0.0, max=1.5)
    shoulder_strength: FloatProperty(name="Shoulder Shrug", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    finger_strength: FloatProperty(name="Finger Curl Strength", default=1.0, min=0.3, max=1.6)
    forearm_twist: FloatProperty(name="Forearm Twist Share", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                 description="Portion of wrist twist moved into the forearm (prevents candy-wrapped wrists)")
    wrist_limit: FloatProperty(name="Wrist Bend Limit", default=85.0, min=20.0, max=120.0,
                               description="Maximum wrist bend in degrees (anatomical limit)")
    track_arms_with_hands: BoolProperty(name="Arms Follow Hands", default=True,
                                        description="Hands-only mode: arms reach to where your hands are on screen")
    neck_share: FloatProperty(name="Neck Share", default=0.35, min=0.0, max=0.8, subtype="FACTOR",
                              description="Portion of head rotation also applied to the neck")
    face_gain: FloatProperty(name="Expression Gain", default=1.0, min=0.3, max=2.0)
    eye_gain: FloatProperty(name="Eye Gaze Gain", default=1.0, min=0.0, max=2.0)
    blink_gain: FloatProperty(name="Blink Gain", default=1.15, min=0.5, max=2.0)
    lost_hold_time: FloatProperty(name="Hold When Lost (s)", default=0.6, min=0.0, max=5.0,
                                  description="Keep the last pose this long when a limb leaves the camera")
    lost_relax: BoolProperty(name="Relax to Rest When Lost", default=True)

    # ---- recording ----
    recording: BoolProperty(name="Record Keyframes Live", default=False, update=_on_recording)
    record_timing: EnumProperty(
        name="Timing",
        items=[("REALTIME", "Real-Time", "Map capture time to scene FPS (plays back at true speed)"),
               ("PACKET", "Every Packet", "Advance one frame per received packet"),
               ("STATIC", "Current Frame", "Keep overwriting the current frame (pose snapshots)")],
        default="REALTIME",
    )
    record_shapekeys: BoolProperty(name="Record Shape Keys", default=True)
    match_scene_fps: BoolProperty(name="Match Scene FPS to Source", default=True,
                                  description="When recording starts, set the scene frame rate to the source frame rate "
                                              "(video file FPS or live camera rate) so every captured frame gets its own keyframe")


# ----------------------------------------------------------------------------- Frame merge + timer

def _merge_frames(frames, cfg, rig):
    """Collapse a burst of packets into one: newest pose / face / hands, and process commands."""
    merged = None
    calibrate = False
    for msg in frames:
        mtype = msg.get("type")
        if mtype == "cmd":
            cmd = msg.get("cmd")
            if cmd == "calibrate":
                _SOLVER.calibrate_next()
            elif cmd == "record_toggle":
                cfg.recording = not cfg.recording
            elif cmd == "record_set":
                cfg.recording = bool(msg.get("on"))
            elif cmd == "reset_pose" and rig:
                _reset_rig_pose(rig)
            elif cmd == "new_take" and rig:
                _new_take(bpy.context.scene, rig)
            elif cmd == "set_mode" and msg.get("mode") in MODES:
                if cfg.tracking_mode != msg["mode"]:
                    cfg.tracking_mode = msg["mode"]
            elif cmd == "set_mirror":
                cfg.mirror = bool(msg.get("on"))
        elif mtype == "frame":
            t_msg = msg.get("t", 0)
            if "last_t" in _MERGED and t_msg < _MERGED["last_t"] - 500:
                src = _MERGED.get("src_fps")
                _MERGED.clear()
                if src:
                    _MERGED["src_fps"] = src
            _MERGED["last_t"] = t_msg
            if msg.get("calibrate"):
                calibrate = True
            if msg.get("src_fps"):
                _MERGED["src_fps"] = msg["src_fps"]
            for k in ("pose", "face"):
                if k in msg:
                    _MERGED[k] = msg[k]
                    _MERGED[k + "_t"] = t_msg
            if "hands" in msg:
                _MERGED["hands"] = msg["hands"]
                _MERGED["hs"] = msg.get("hs") or {}
                _MERGED["hands_t"] = t_msg
            merged = msg
    if merged is None:
        return None
    t = merged.get("t", 0)
    out = {"type": "frame", "t": t}
    # parts older than 0.35 s are stale (that tracker stopped seeing its target)
    for k in ("pose", "face"):
        if k in _MERGED and 0 <= t - _MERGED.get(k + "_t", 0) < 350:
            out[k] = _MERGED[k]
    if "hands" in _MERGED and 0 <= t - _MERGED.get("hands_t", 0) < 350:
        out["hands"] = _MERGED["hands"]
        out["hs"] = _MERGED.get("hs", {})
    if calibrate:
        out["calibrate"] = True
    return out


def _find_rig(scene, cfg):
    rig = cfg.target_rig
    if rig is not None and rig.name in scene.objects:
        return rig
    for obj in scene.objects:
        if obj.type == "ARMATURE" and "torso" in obj.pose.bones:
            cfg.target_rig = obj
            return obj
    for obj in scene.objects:
        if obj.type == "ARMATURE":
            cfg.target_rig = obj
            return obj
    return None


_STD_FPS = (24, 25, 30, 48, 50, 60)


def _source_fps():
    """Best estimate of the incoming frame rate: exact for video files, measured for live cameras."""
    src = _MERGED.get("src_fps")
    if src:
        return float(src)
    return _BUS.live_rate()


def _apply_scene_fps(scene, fps):
    """Set the scene rate to the source rate (exact integer, NTSC 23.976/29.97/59.94, else nearest standard)."""
    if fps < 5:
        return
    if abs(fps - round(fps)) < 0.03 and round(fps) <= 120:
        scene.render.fps, scene.render.fps_base = int(round(fps)), 1.0
    elif round(fps * 1.001) in (24, 30, 60) and abs(fps * 1.001 - round(fps * 1.001)) < 0.03:
        scene.render.fps, scene.render.fps_base = int(round(fps * 1.001)), 1.001
    else:
        scene.render.fps, scene.render.fps_base = min(_STD_FPS, key=lambda f: abs(f - fps)), 1.0


def _solve_and_key(scene, cfg, rig, frame):
    """Solve one merged frame onto the rig and keyframe it when recording."""
    if not cfg.recording:
        _detach_foreign_action(rig)
    else:
        ad = getattr(rig, "animation_data", None)
        if ad is None or ad.action is None or not ad.action.name.startswith("MocapTake_"):
            _new_take(scene, rig)
    rec_frame = None
    if cfg.recording:
        t = frame.get("t", 0) * 0.001
        if _REC["t0"] is None or t < _REC["t0"]:
            if cfg.match_scene_fps and _REC["t0"] is None:
                _apply_scene_fps(scene, _source_fps())
            _REC["t0"] = t
            _REC["f0"] = scene.frame_current
            _REC["last"] = None
        if cfg.record_timing == "REALTIME":
            fps = scene.render.fps / max(1e-6, scene.render.fps_base)
            f = _REC["f0"] + int(round((t - _REC["t0"]) * fps))
        elif cfg.record_timing == "PACKET":
            f = scene.frame_current + (1 if _REC["last"] is not None else 0)
        else:
            f = scene.frame_current
        if f != scene.frame_current:
            scene.frame_current = f
        rec_frame = f
    t0 = time.perf_counter()
    try:
        _SOLVER.apply_frame(rig, frame, cfg)
        if rec_frame is not None and (rec_frame != _REC["last"] or cfg.record_timing == "STATIC"):
            _SOLVER.insert_keyframes(rig, rec_frame, cfg.record_shapekeys)
            _REC["last"] = rec_frame
    except Exception as ex:      # never kill the timer on a bad frame
        _BUS.last_error = repr(ex)
        print("[Mocap] solver error:", repr(ex))
    dt = (time.perf_counter() - t0) * 1000.0
    _STATS["solve_ms"] = _STATS["solve_ms"] * 0.9 + dt * 0.1
    st = _SOLVER.stats
    _STATS["parts"] = " ".join(p for p, on in (("Body", st.get("body")), ("Face", st.get("face")),
                                                ("Hands:" + st.get("hands", ""), bool(st.get("hands")))) if on)
    _STATS["applied"] += 1
    _STATS["last_apply"] = time.time()


_MAX_RECORD_BACKLOG = 24      # frames solved one-by-one per tick while recording


def _timer_tick():
    global _TIMER_RUNNING
    scene = getattr(bpy.context, "scene", None)
    if scene is None or not hasattr(scene, "mocap_studio"):
        return 0.05
    cfg = scene.mocap_studio
    if _DEMO_RUNNING:
        _BUS.push(demo_stream.make_demo_frame(time.time()))

    frames = _BUS.drain()
    if frames:
        rig = _find_rig(scene, cfg)
        usable = rig is not None and rig.mode in ("OBJECT", "POSE")
        if cfg.recording and usable:
            # Recording: every packet gets solved and keyed at its own timestamp (no dropped frames).
            # Frame-exact video packets are never skipped; live packets only if Blender fell far behind.
            n_live = sum(1 for m in frames if m.get("type") == "frame" and not m.get("exact"))
            skip = max(0, n_live - _MAX_RECORD_BACKLOG)
            for msg in frames:
                if msg.get("type") == "frame" and not msg.get("exact") and skip > 0:
                    skip -= 1
                    _merge_frames([msg], cfg, rig)      # keep stream state current, do not solve
                    continue
                frame = _merge_frames([msg], cfg, rig)
                if frame and cfg.recording:
                    _solve_and_key(scene, cfg, rig, frame)
        else:
            # Live: collapse the burst to the newest state (lowest latency).
            frame = _merge_frames(frames, cfg, rig)
            if frame and usable:
                _solve_and_key(scene, cfg, rig, frame)

        _update_status_payload(scene)
        wm = bpy.context.window_manager
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type in ("VIEW_3D", "DOPESHEET_EDITOR", "GRAPH_EDITOR", "TIMELINE"):
                    area.tag_redraw()

    if (_SERVER and _SERVER.running) or _DEMO_RUNNING:
        return 0.004 if frames else 0.008
    _TIMER_RUNNING = False
    return None


def _ensure_timer():
    global _TIMER_RUNNING
    if not _TIMER_RUNNING or not bpy.app.timers.is_registered(_timer_tick):
        _TIMER_RUNNING = True
        if not bpy.app.timers.is_registered(_timer_tick):
            bpy.app.timers.register(_timer_tick, first_interval=0.016, persistent=True)


def _reset_rig_pose(rig):
    for pb in rig.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    _SOLVER.reset_filters()
    _SOLVER.last_mode = None
    _SOLVER.calibrate_next()


def _new_take(scene, rig):
    rig.animation_data_create()
    n = 1
    while bpy.data.actions.get("MocapTake_%03d" % n):
        n += 1
    act = bpy.data.actions.new("MocapTake_%03d" % n)
    act.use_fake_user = True
    rig.animation_data.action = act
    scene.frame_current = scene.frame_start
    _REC["t0"] = None
    _REC["last"] = None
    return act


# ----------------------------------------------------------------------------- Operators

class MOCAP_OT_StartServer(bpy.types.Operator):
    bl_idname = "mocap.start_server"
    bl_label = "Start Mobile Server"
    bl_description = "Start the local HTTPS + WebSocket server so your phone or browser can stream live tracking data"

    def execute(self, context):
        global _SERVER, _LAST_IPS
        cfg = context.scene.mocap_studio
        if _SERVER and _SERVER.running:
            _SERVER.stop()
            _SERVER = None
        _LAST_IPS = server.local_ips()
        cert = key = None
        if cfg.use_https:
            try:
                cert, key = certgen.ensure(_get_cert_dir(), _LAST_IPS)
            except Exception as ex:
                self.report({"ERROR"}, f"Could not create HTTPS certificate: {ex}")
                return {"CANCELLED"}
        try:
            _SERVER = server.MocapServer(_BUS, port=cfg.port, use_https=cfg.use_https, cert=cert, key=key)
            _SERVER.start()
        except OSError as ex:
            _SERVER = None
            self.report({"ERROR"}, f"Could not bind port {cfg.port}: {ex}")
            return {"CANCELLED"}
        _update_status_payload(context.scene)
        _ensure_timer()
        proto = "https" if cfg.use_https else "http"
        self.report({"INFO"}, f"Mocap server listening on {proto}://{_LAST_IPS[0]}:{cfg.port}/")
        return {"FINISHED"}


class MOCAP_OT_StopServer(bpy.types.Operator):
    bl_idname = "mocap.stop_server"
    bl_label = "Stop Server"
    bl_description = "Stop the local mobile mocap server"

    def execute(self, context):
        global _SERVER, _DEMO_RUNNING
        _DEMO_RUNNING = False
        if _SERVER:
            _SERVER.stop()
            _SERVER = None
        _BUS.clients.clear()
        context.scene.mocap_studio.recording = False
        self.report({"INFO"}, "Mocap server stopped")
        return {"FINISHED"}


class MOCAP_OT_SpawnRigify(bpy.types.Operator):
    bl_idname = "mocap.spawn_rigify"
    bl_label = "Build Ready Rigify Human"
    bl_description = "Enable Rigify, add a Human MetaRig, generate the Rigify control rig and assign it as the target"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        import addon_utils
        addon_utils.enable("rigify", default_set=True)
        if not hasattr(bpy.ops.object, "armature_human_metarig_add"):
            self.report({"ERROR"}, "Rigify add-on could not be enabled in this Blender build")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        before = set(bpy.data.objects)
        bpy.ops.object.armature_human_metarig_add()
        meta = context.active_object
        try:
            bpy.ops.pose.rigify_generate()
            after = [o for o in bpy.data.objects if o not in before and o.type == "ARMATURE" and o is not meta]
            rig = after[0] if after else context.active_object
            if meta and meta is not rig:
                meta.hide_set(True)
        except Exception as ex:
            self.report({"WARNING"}, f"Rigify generate failed, using MetaRig ({ex})")
            rig = meta
        cfg = context.scene.mocap_studio
        cfg.target_rig = rig
        _SOLVER.inspect_rig(rig)
        _SOLVER.configure_rig_switches(rig, cfg.limb_mode, cfg.tracking_mode, force=True)
        self.report({"INFO"}, f"Target rig ready: {rig.name}")
        return {"FINISHED"}


class MOCAP_OT_Calibrate(bpy.types.Operator):
    bl_idname = "mocap.calibrate"
    bl_label = "Calibrate Neutral Pose"
    bl_description = "Face the camera in a neutral pose and click: sets camera yaw/pitch, head angle and shoulder neutral"

    def execute(self, context):
        _SOLVER.calibrate_next()
        self.report({"INFO"}, "Neutral pose calibrated on next frame")
        return {"FINISHED"}


class MOCAP_OT_ResetPose(bpy.types.Operator):
    bl_idname = "mocap.reset_pose"
    bl_label = "Reset Rig to Rest Pose"
    bl_description = "Clear all pose bone transforms back to rest pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rig = context.scene.mocap_studio.target_rig
        if not rig:
            self.report({"WARNING"}, "No target rig selected")
            return {"CANCELLED"}
        _reset_rig_pose(rig)
        return {"FINISHED"}


class MOCAP_OT_ToggleDemo(bpy.types.Operator):
    bl_idname = "mocap.toggle_demo"
    bl_label = "Toggle Built-in Demo Actor"
    bl_description = "Stream synthetic motion into the rig to test the selected Capture Mode without a phone"

    def execute(self, context):
        global _DEMO_RUNNING
        _DEMO_RUNNING = not _DEMO_RUNNING
        if _DEMO_RUNNING:
            _SOLVER.calibrate_next()
            _ensure_timer()
            self.report({"INFO"}, "Built-in demo stream started")
        else:
            self.report({"INFO"}, "Built-in demo stream stopped")
        return {"FINISHED"}


class MOCAP_OT_OpenWebApp(bpy.types.Operator):
    bl_idname = "mocap.open_webapp"
    bl_label = "Open Studio in Local Browser"
    bl_description = "Open the tracker web app on this PC (starts the server if needed)"

    def execute(self, context):
        cfg = context.scene.mocap_studio
        if not (_SERVER and _SERVER.running):
            bpy.ops.mocap.start_server()
        proto = "https" if cfg.use_https else "http"
        webbrowser.open(f"{proto}://localhost:{cfg.port}/")
        return {"FINISHED"}


class MOCAP_OT_CopyURL(bpy.types.Operator):
    bl_idname = "mocap.copy_url"
    bl_label = "Copy Phone URL"
    bl_description = "Copy the Wi-Fi URL for your phone browser to the clipboard"

    def execute(self, context):
        cfg = context.scene.mocap_studio
        ips = _LAST_IPS or server.local_ips()
        proto = "https" if cfg.use_https else "http"
        url = f"{proto}://{ips[0]}:{cfg.port}/"
        context.window_manager.clipboard = url
        self.report({"INFO"}, f"Copied {url}")
        return {"FINISHED"}


class MOCAP_OT_NewTake(bpy.types.Operator):
    bl_idname = "mocap.new_take"
    bl_label = "New Take"
    bl_description = "Create a fresh action (MocapTake_###) on the rig and jump to the scene start frame"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rig = context.scene.mocap_studio.target_rig
        if not rig:
            self.report({"WARNING"}, "No target rig selected")
            return {"CANCELLED"}
        act = _new_take(context.scene, rig)
        self.report({"INFO"}, f"New take: {act.name}")
        return {"FINISHED"}


class MOCAP_OT_UnlinkTake(bpy.types.Operator):
    bl_idname = "mocap.unlink_take"
    bl_label = "Unlink Take (Live Mode)"
    bl_description = "Detach the current action from the rig so live streaming is not overridden by keyframes (the take is kept)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        cfg = context.scene.mocap_studio
        rig = cfg.target_rig
        cfg.recording = False
        if rig and rig.animation_data:
            rig.animation_data.action = None
        return {"FINISHED"}


# ----------------------------------------------------------------------------- UI

class _MocapPanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Mocap"


class MOCAP_PT_Main(_MocapPanel, bpy.types.Panel):
    bl_label = "X-Ray Mocap Studio v" + VERSION_STR
    bl_idname = "MOCAP_PT_main_panel"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        running = bool(_SERVER and _SERVER.running)
        fps = _BUS.live_rate()
        col = layout.column(align=True)
        row = col.row(align=True)
        if running and fps > 0:
            row.label(text=f"LIVE  {fps:.0f} FPS  |  solve {_STATS['solve_ms']:.1f} ms", icon="REC")
        elif running:
            row.label(text="Server running — waiting for phone", icon="TIME")
        elif _DEMO_RUNNING:
            row.label(text="Demo actor streaming", icon="PLAY")
        else:
            row.label(text="Offline — start the server below", icon="RADIOBUT_OFF")
        if _STATS["parts"] and time.time() - _STATS["last_apply"] < 1.0:
            col.label(text="Tracking: " + _STATS["parts"], icon="CHECKMARK")
        r = layout.row(align=True)
        r.scale_y = 1.3
        r.operator("mocap.calibrate", icon="RECOVER_LAST", text="Calibrate")
        r.prop(cfg, "recording", toggle=True, icon="REC" if cfg.recording else "RADIOBUT_OFF",
               text="Recording" if cfg.recording else "Record")


class MOCAP_PT_Server(_MocapPanel, bpy.types.Panel):
    bl_label = "1. Phone Server"
    bl_parent_id = "MOCAP_PT_main_panel"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        running = bool(_SERVER and _SERVER.running)
        ips = _LAST_IPS or server.local_ips()
        proto = "https" if cfg.use_https else "http"
        sub = layout.row(align=True)
        sub.enabled = not running
        sub.prop(cfg, "port")
        sub.prop(cfg, "use_https", text="HTTPS")
        row = layout.row(align=True)
        row.scale_y = 1.35
        if not running:
            row.operator("mocap.start_server", icon="PLAY", text="Start Mobile Server")
        else:
            row.operator("mocap.stop_server", icon="PAUSE", text="Stop")
            row.operator("mocap.open_webapp", icon="URL", text="Open on PC")
        if running:
            box = layout.box()
            for ip in ips[:3]:
                box.label(text=f"{proto}://{ip}:{cfg.port}/", icon="LINKED")
            box.operator("mocap.copy_url", icon="COPYDOWN", text="Copy Phone URL")
            clients = list(_BUS.clients.values())
            if clients:
                for c in clients[:3]:
                    layout.label(text=c, icon="CHECKMARK")
            else:
                layout.label(text=f"Waiting for phone… ({_BUS.received} packets)", icon="TIME")


class MOCAP_PT_Rig(_MocapPanel, bpy.types.Panel):
    bl_label = "2. Character Rig"
    bl_parent_id = "MOCAP_PT_main_panel"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        layout.prop(cfg, "target_rig", text="Rig")
        row = layout.row(align=True)
        row.operator("mocap.spawn_rigify", icon="OUTLINER_OB_ARMATURE", text="Generate Rigify Human")
        row.operator("mocap.reset_pose", icon="LOOP_BACK", text="Reset")
        layout.prop(cfg, "limb_mode")
        if cfg.target_rig:
            info = _SOLVER.rest_cache.get(cfg.target_rig.name)
            if info:
                kind = "Rigify" if info["is_rigify"] else "MetaRig / generic"
                layout.label(text=f"{kind}: {len(info['bones'])} body + {len(info['fingers'])} finger chains", icon="INFO")


class MOCAP_PT_Capture(_MocapPanel, bpy.types.Panel):
    bl_label = "3. Capture"
    bl_parent_id = "MOCAP_PT_main_panel"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        layout.prop(cfg, "tracking_mode", text="Mode")
        col = layout.column(align=True)
        if cfg.tracking_mode in ("FULL", "UPPER"):
            col.prop(cfg, "track_body")
            col.prop(cfg, "upper_body_only")
            if not cfg.upper_body_only:
                col.prop(cfg, "root_motion")
                if cfg.root_motion:
                    col.prop(cfg, "root_scale", slider=True)
                    col.prop(cfg, "floor_clamp")
        col.prop(cfg, "track_hands")
        if cfg.tracking_mode == "HANDS":
            col.prop(cfg, "track_arms_with_hands")
        col.prop(cfg, "track_face")
        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "mirror")
        col.prop(cfg, "smooth_preset", text="Smoothing")
        col.prop(cfg, "influence", slider=True)
        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("mocap.calibrate", icon="RECOVER_LAST", text="Calibrate Zero Pose")
        row.operator("mocap.toggle_demo", icon="PAUSE" if _DEMO_RUNNING else "PLAY",
                     text="Stop Demo" if _DEMO_RUNNING else "Demo Actor", depress=_DEMO_RUNNING)


class MOCAP_PT_Tuning(_MocapPanel, bpy.types.Panel):
    bl_label = "4. Fine Tuning"
    bl_parent_id = "MOCAP_PT_main_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        b = layout.box()
        b.label(text="Filtering (0 = raw tracking)", icon="MOD_SMOOTH")
        c = b.column(align=True)
        c.prop(cfg, "smooth_body", slider=True)
        c.prop(cfg, "smooth_hands", slider=True)
        c.prop(cfg, "smooth_face", slider=True)
        b = layout.box()
        b.label(text="Body", icon="ARMATURE_DATA")
        c = b.column(align=True)
        c.prop(cfg, "auto_level")
        c.prop(cfg, "proportion_fix")
        c.prop(cfg, "hand_body_align")
        c.prop(cfg, "depth_trust", slider=True)
        c.prop(cfg, "hip_strength", slider=True)
        c.prop(cfg, "spine_strength", slider=True)
        c.prop(cfg, "shoulder_strength", slider=True)
        b = layout.box()
        b.label(text="Hands", icon="VIEW_PAN")
        c = b.column(align=True)
        c.prop(cfg, "finger_strength", slider=True)
        c.prop(cfg, "forearm_twist", slider=True)
        c.prop(cfg, "wrist_limit", slider=True)
        c.prop(cfg, "track_arms_with_hands")
        b = layout.box()
        b.label(text="Face", icon="USER")
        c = b.column(align=True)
        c.prop(cfg, "neck_share", slider=True)
        c.prop(cfg, "face_gain", slider=True)
        c.prop(cfg, "eye_gain", slider=True)
        c.prop(cfg, "blink_gain", slider=True)
        c.prop(cfg, "drive_shapekeys")
        b = layout.box()
        b.label(text="Lost Tracking", icon="GHOST_ENABLED")
        c = b.column(align=True)
        c.prop(cfg, "lost_hold_time")
        c.prop(cfg, "lost_relax")


class MOCAP_PT_Record(_MocapPanel, bpy.types.Panel):
    bl_label = "5. Recording & Takes"
    bl_parent_id = "MOCAP_PT_main_panel"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        row = layout.row(align=True)
        row.scale_y = 1.35
        row.prop(cfg, "recording", toggle=True, icon="REC" if cfg.recording else "RADIOBUT_OFF",
                 text=f"Recording… frame {context.scene.frame_current}" if cfg.recording else "Record Live Keyframes")
        layout.prop(cfg, "record_timing")
        if cfg.record_timing == "REALTIME":
            layout.prop(cfg, "match_scene_fps")
        layout.prop(cfg, "record_shapekeys")
        row = layout.row(align=True)
        row.operator("mocap.new_take", icon="ADD", text="New Take")
        row.operator("mocap.unlink_take", icon="UNLINKED", text="Unlink")
        take = _take_name(cfg.target_rig)
        layout.label(text=f"Take: {take}" if take else "No take — live only", icon="ACTION")


class MOCAP_PT_Diagnostics(_MocapPanel, bpy.types.Panel):
    bl_label = "6. Diagnostics"
    bl_parent_id = "MOCAP_PT_main_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text=f"Packets received: {_BUS.received}")
        col.label(text=f"Network rate: {_BUS.live_rate():.1f} /s")
        col.label(text=f"Frames applied: {_STATS['applied']}")
        col.label(text=f"Solver time: {_STATS['solve_ms']:.2f} ms")
        if _SERVER and _SERVER.error:
            col.label(text="Server: " + _SERVER.error[:60], icon="ERROR")
        if getattr(_BUS, "last_error", ""):
            col.label(text="Solver: " + _BUS.last_error[:60], icon="ERROR")


CLASSES = (
    MOCAP_PG_Settings,
    MOCAP_OT_StartServer,
    MOCAP_OT_StopServer,
    MOCAP_OT_SpawnRigify,
    MOCAP_OT_Calibrate,
    MOCAP_OT_ResetPose,
    MOCAP_OT_ToggleDemo,
    MOCAP_OT_OpenWebApp,
    MOCAP_OT_CopyURL,
    MOCAP_OT_NewTake,
    MOCAP_OT_UnlinkTake,
    MOCAP_PT_Main,
    MOCAP_PT_Server,
    MOCAP_PT_Rig,
    MOCAP_PT_Capture,
    MOCAP_PT_Tuning,
    MOCAP_PT_Record,
    MOCAP_PT_Diagnostics,
)


def register():
    global _SOLVER, _BUS
    _BUS = server.FrameBus()
    _SOLVER = retarget.RigifySolver()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mocap_studio = PointerProperty(type=MOCAP_PG_Settings)


def unregister():
    global _SERVER, _DEMO_RUNNING, _TIMER_RUNNING
    _DEMO_RUNNING = False
    if _SERVER:
        _SERVER.stop()
        _SERVER = None
    if bpy.app.timers.is_registered(_timer_tick):
        bpy.app.timers.unregister(_timer_tick)
    _TIMER_RUNNING = False
    if hasattr(bpy.types.Scene, "mocap_studio"):
        del bpy.types.Scene.mocap_studio
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

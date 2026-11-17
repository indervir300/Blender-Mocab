"""X-Ray Rigify Mocap Studio — Blender Add-on / Extension (v2).

Turns any smartphone (or laptop webcam) into a wireless, suit-free full-body +
21-point dual-hand + 52-blendshape facial motion capture studio that streams live
into a Blender Rigify character over Wi-Fi.
"""

bl_info = {
    "name": "X-Ray Rigify Mocap Studio (Mobile Live Tracker)",
    "author": "X-Ray Mocap Studio",
    "version": (2, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Mocap",
    "description": "Suitless Full-Body, Upper-Body, 21-point Hand & 52-blendshape Facial motion capture from your mobile browser directly onto a Rigify rig.",
    "category": "Animation",
}

import os
import time
import webbrowser
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty

from . import certgen, demo_stream, retarget, server


# ----------------------------------------------------------------------------- Runtime Singletons

_BUS = server.FrameBus()
_SERVER = None
_SOLVER = retarget.RigifySolver()
_TIMER_RUNNING = False
_DEMO_RUNNING = False
_LAST_IPS = []


def _get_cert_dir():
    base = bpy.utils.user_resource("CONFIG", path="mobile_mocap", create=True)
    return base or os.path.join(os.path.dirname(os.path.abspath(__file__)), "_certs")


def _update_status_payload(scene):
    cfg = scene.mocap_studio
    _BUS.status = {
        "type": "status",
        "rec": bool(cfg.recording),
        "frame": int(scene.frame_current),
        "rig": cfg.target_rig.name if cfg.target_rig else "",
        "mode": cfg.tracking_mode,
        "fps": round(_BUS.live_rate(), 1),
    }


def _on_mode_updated(self, context):
    """Synchronize sub-channel checkboxes when the user picks a Capture Mode preset."""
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


# ----------------------------------------------------------------------------- Scene Settings

class MOCAP_PG_Settings(bpy.types.PropertyGroup):
    target_rig: PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
        description="Rigify generated rig or Human MetaRig to drive live",
    )
    port: IntProperty(
        name="Port",
        default=8765,
        min=1024,
        max=65535,
        description="HTTPS / WebSocket port for the mobile tracker server",
    )
    use_https: BoolProperty(
        name="HTTPS (Required for Mobile Camera)",
        default=True,
        description="Serve over HTTPS with an auto-generated self-signed TLS certificate so mobile browsers allow camera access over Wi-Fi",
    )
    tracking_mode: EnumProperty(
        name="Capture Mode",
        items=[
            ("FULL",  "Full Body + Hands + Face", "Track full 33-point body, legs, 2x21 hands, and 478-point face"),
            ("UPPER", "Upper Body (Seated / Desk)", "Track spine, shoulders, arms, hands, and face while locking hips and legs in place"),
            ("HANDS", "Hands & Fingers Only", "Lock body and face in rest pose; only animate wrists and all 30 finger phalanges"),
            ("FACE",  "Face & Head Only", "Lock body and hands in rest pose; only animate 3D head/neck and all 52 facial expressions"),
        ],
        default="UPPER",
        update=_on_mode_updated,
        description="Choose which part of the Rigify rig to animate (automatically locks unselected body parts so they never drift or drag)",
    )
    limb_mode: EnumProperty(
        name="Rig Mode",
        items=[
            ("FK", "FK Controls (Recommended)", "Drive Rigify FK limb controls (upper_arm_fk, forearm_fk, thigh_fk, shin_fk)"),
            ("HYBRID", "Hybrid (FK Arms + IK Legs)", "FK arms + IK foot targets with floor clamping"),
            ("IK", "IK Targets", "Drive Rigify IK hand and foot targets + pole vectors"),
        ],
        default="FK",
    )
    track_body: BoolProperty(name="Body (Spine & Limbs)", default=True, description="Track spine, shoulders, arms, and (in Full Body mode) legs")
    upper_body_only: BoolProperty(name="Lock Hips & Legs (Upper Body Only)", default=True, description="Keep pelvis and legs locked in place so seated/half-body camera views never drag the character")
    track_hands: BoolProperty(name="Hands & 30 Finger Bones", default=True, description="Track wrists and all 30 finger phalanges (thumb, index, middle, ring, pinky)")
    track_face: BoolProperty(name="Face Rig & 52 ARKit Shapes", default=True, description="Track 3D head pose, jaw, eyes, lids, brows, lips, cheeks, nose, and ARKit shape keys")
    drive_shapekeys: BoolProperty(name="Drive Mesh ARKit Shape Keys", default=True, description="Also apply 52 ARKit blendshapes to child meshes if present")
    mirror: BoolProperty(name="Mirror Mode (Selfie)", default=True, description="Act like a mirror (moving your right side moves the character on the right side of the screen)")
    root_motion: BoolProperty(name="Unlock 3D Root Translation", default=False, description="Translate the character's torso in X/Y/Z when your whole body (head to ankles) steps or crouches in camera view")
    floor_clamp: BoolProperty(name="Floor Contact Clamp", default=True, description="Prevent feet and hips from sinking through the floor plane (Z = 0)")
    smoothing: FloatProperty(name="Smoothing & Anti-Jitter", default=0.65, min=0.02, max=0.98, subtype="FACTOR", description="One-Euro adaptive filter + stationary deadzone strength")
    influence: FloatProperty(name="Pose Influence", default=1.0, min=0.0, max=1.0, subtype="FACTOR", description="Blend between rest pose and live tracked pose")
    root_scale: FloatProperty(name="Root Motion Scale", default=1.0, min=0.1, max=3.0, description="Multiplier for 3D hip translation")
    recording: BoolProperty(name="Record Keyframes Live", default=False, description="Insert keyframes on the active timeline frame as motion arrives")
    auto_advance_frame: BoolProperty(name="Advance Timeline While Recording", default=True, description="Step Blender's current frame forward while recording")


# ----------------------------------------------------------------------------- Modal / Timer Loop

def _timer_tick():
    global _TIMER_RUNNING, _DEMO_RUNNING
    scene = getattr(bpy.context, "scene", None)
    if scene is None or not hasattr(scene, "mocap_studio"):
        return 0.05

    cfg = scene.mocap_studio
    if _DEMO_RUNNING:
        _BUS.push(demo_stream.make_demo_frame(time.time()))

    frames = _BUS.drain()
    if frames:
        rig = cfg.target_rig
        if rig is None:
            for obj in scene.objects:
                if obj.type == "ARMATURE" and "torso" in obj.pose.bones:
                    cfg.target_rig = obj
                    rig = obj
                    break
            if rig is None:
                for obj in scene.objects:
                    if obj.type == "ARMATURE":
                        cfg.target_rig = obj
                        rig = obj
                        break

        latest_pose_frame = None
        for msg in frames:
            mtype = msg.get("type")
            if mtype == "cmd":
                cmd = msg.get("cmd")
                if cmd == "calibrate":
                    _SOLVER.calibrate_next()
                elif cmd == "record_toggle":
                    cfg.recording = not cfg.recording
                elif cmd == "reset_pose" and rig:
                    _reset_rig_pose(rig)
                elif cmd == "set_mode":
                    new_mode = msg.get("mode", "")
                    if new_mode in ("FULL", "UPPER", "HANDS", "FACE"):
                        cfg.tracking_mode = new_mode
            elif mtype == "frame":
                if msg.get("calibrate"):
                    _SOLVER.calibrate_next()
                if msg.get("mode") in ("FULL", "UPPER", "HANDS", "FACE") and msg.get("mode_Explicit"):
                    cfg.tracking_mode = msg["mode"]
                latest_pose_frame = msg

        if latest_pose_frame and rig:
            _SOLVER.apply_frame(rig, latest_pose_frame, cfg)
            if cfg.recording and cfg.auto_advance_frame:
                scene.frame_set(scene.frame_current + 1)

        _update_status_payload(scene)

        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type in ("VIEW_3D", "DOPESHEET_EDITOR", "GRAPH_EDITOR"):
                    area.tag_redraw()

    if (_SERVER and _SERVER.running) or _DEMO_RUNNING:
        return 0.016
    _TIMER_RUNNING = False
    return None


def _ensure_timer():
    global _TIMER_RUNNING
    if not _TIMER_RUNNING:
        _TIMER_RUNNING = True
        bpy.app.timers.register(_timer_tick, first_interval=0.016, persistent=True)


def _reset_rig_pose(rig):
    for pb in rig.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    _SOLVER.reset_filters()
    _SOLVER.calibrate_next()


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
            cert, key = certgen.ensure(_get_cert_dir(), _LAST_IPS)

        _SERVER = server.MocapServer(_BUS, port=cfg.port, use_https=cfg.use_https, cert=cert, key=key)
        try:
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
        self.report({"INFO"}, "Mocap server stopped")
        return {"FINISHED"}


class MOCAP_OT_SpawnRigify(bpy.types.Operator):
    bl_idname = "mocap.spawn_rigify"
    bl_label = "Build Ready Rigify Human"
    bl_description = "Enable Rigify, add a Human MetaRig, generate the full Rigify control rig, and assign it as the active target"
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
            self.report({"WARNING"}, f"Rigify generate fallback to MetaRig ({ex})")
            rig = meta

        cfg = context.scene.mocap_studio
        cfg.target_rig = rig
        _SOLVER.inspect_rig(rig)
        _SOLVER.configure_rig_switches(rig, cfg.limb_mode, cfg.tracking_mode)
        self.report({"INFO"}, f"Target rig ready: {rig.name}")
        return {"FINISHED"}


class MOCAP_OT_Calibrate(bpy.types.Operator):
    bl_idname = "mocap.calibrate"
    bl_label = "Calibrate Neutral Pose"
    bl_description = "Stand or sit facing the camera and click to set your current posture and head angle as neutral zero"

    def execute(self, context):
        _SOLVER.calibrate_next()
        self.report({"INFO"}, "Neutral pose calibrated on next frame")
        return {"FINISHED"}


class MOCAP_OT_ResetPose(bpy.types.Operator):
    bl_idname = "mocap.reset_pose"
    bl_label = "Reset Rig to Rest Pose"
    bl_description = "Clear all pose bone rotations and translations back to rest pose"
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
    bl_description = "Stream synthetic motion directly into Rigify to test the rig in the selected Capture Mode without a phone"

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
    bl_description = "Open the X-Ray Mocap Studio web app on this PC (starts the server automatically if needed)"

    def execute(self, context):
        cfg = context.scene.mocap_studio
        if not (_SERVER and _SERVER.running):
            bpy.ops.mocap.start_server()
        proto = "https" if cfg.use_https else "http"
        url = f"{proto}://localhost:{cfg.port}/"
        webbrowser.open(url)
        return {"FINISHED"}


class MOCAP_OT_CopyURL(bpy.types.Operator):
    bl_idname = "mocap.copy_url"
    bl_label = "Copy Phone URL"
    bl_description = "Copy the Wi-Fi URL for your mobile browser to the clipboard"

    def execute(self, context):
        cfg = context.scene.mocap_studio
        ips = _LAST_IPS or server.local_ips()
        proto = "https" if cfg.use_https else "http"
        url = f"{proto}://{ips[0]}:{cfg.port}/"
        context.window_manager.clipboard = url
        self.report({"INFO"}, f"Copied {url}")
        return {"FINISHED"}


# ----------------------------------------------------------------------------- 3D Viewport N-Panel UI

class MOCAP_PT_MainPanel(bpy.types.Panel):
    bl_label = "X-Ray Rigify Mocap Studio"
    bl_idname = "MOCAP_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Mocap"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.mocap_studio
        running = bool(_SERVER and _SERVER.running)
        ips = _LAST_IPS or server.local_ips()
        proto = "https" if cfg.use_https else "http"

        # 1. Wireless Server
        box = layout.box()
        row = box.row(align=True)
        row.label(text="1. Wireless Phone Server", icon="WORLD")
        sub = box.row(align=True)
        sub.enabled = not running
        sub.prop(cfg, "port")
        sub.prop(cfg, "use_https", text="HTTPS")

        row = box.row(align=True)
        row.scale_y = 1.35
        if not running:
            row.operator("mocap.start_server", icon="PLAY", text="Start Mobile Server")
        else:
            row.operator("mocap.stop_server", icon="PAUSE", text="Stop Server")
            row.operator("mocap.open_webapp", icon="URL", text="Open PC View")

        if running:
            ubox = box.box()
            for ip in ips[:3]:
                url = f"{proto}://{ip}:{cfg.port}/"
                r = ubox.row(align=True)
                r.label(text=url, icon="LINKED")
            r = ubox.row(align=True)
            r.operator("mocap.copy_url", icon="COPYDOWN", text="Copy Phone URL")

            fps = _BUS.live_rate()
            clients = list(_BUS.clients.values())
            srow = box.row()
            if clients:
                srow.label(text=f"Connected: {clients[0]} ({fps:.0f} FPS)", icon="CHECKMARK")
            else:
                srow.label(text=f"Waiting for phone... ({ _BUS.received } pkts)", icon="TIME")

        # 2. Rigify Target
        rbox = layout.box()
        rbox.label(text="2. Rigify Character Target", icon="ARMATURE_DATA")
        rbox.prop(cfg, "target_rig", text="Rig")
        row = rbox.row(align=True)
        row.operator("mocap.spawn_rigify", icon="OUTLINER_OB_ARMATURE", text="Generate Rigify Human")
        row.operator("mocap.reset_pose", icon="LOOP_BACK", text="Reset Pose")
        rbox.prop(cfg, "limb_mode", text="Limb Solver")

        # 3. Capture Mode & Channel Isolation
        tbox = layout.box()
        tbox.label(text="3. Capture Mode (Isolated)", icon="POSE_HLT")
        tbox.prop(cfg, "tracking_mode", text="Mode")

        col = tbox.column(align=True)
        if cfg.tracking_mode in ("FULL", "UPPER"):
            col.prop(cfg, "track_body")
            col.prop(cfg, "upper_body_only")
            if not cfg.upper_body_only:
                col.prop(cfg, "root_motion")
                if cfg.root_motion:
                    col.prop(cfg, "root_scale", slider=True)
                col.prop(cfg, "floor_clamp")
        col.prop(cfg, "track_hands")
        col.prop(cfg, "track_face")
        if cfg.track_face:
            col.prop(cfg, "drive_shapekeys")

        tbox.separator()
        col2 = tbox.column(align=True)
        col2.prop(cfg, "mirror")
        col2.prop(cfg, "smoothing", slider=True)
        col2.prop(cfg, "influence", slider=True)

        crow = tbox.row(align=True)
        crow.scale_y = 1.25
        crow.operator("mocap.calibrate", icon="RECOVER_LAST", text="Calibrate Zero Pose")
        crow.operator(
            "mocap.toggle_demo",
            icon="OUTLINER_OB_CAMERA" if not _DEMO_RUNNING else "SNAP_FACE",
            text="Stop Demo" if _DEMO_RUNNING else "Demo Actor",
            depress=_DEMO_RUNNING,
        )

        # 4. Recording
        kbox = layout.box()
        kbox.label(text="4. Live Recording / Take Capture", icon="REC")
        rrow = kbox.row(align=True)
        rrow.scale_y = 1.35
        rrow.prop(
            cfg,
            "recording",
            toggle=True,
            icon="REC" if cfg.recording else "RADIOBUT_OFF",
            text="Recording Keyframes..." if cfg.recording else "Record Live Keyframes",
        )
        kbox.prop(cfg, "auto_advance_frame")


# ----------------------------------------------------------------------------- Registration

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
    MOCAP_PT_MainPanel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mocap_studio = PointerProperty(type=MOCAP_PG_Settings)


def unregister():
    global _SERVER, _DEMO_RUNNING
    _DEMO_RUNNING = False
    if _SERVER:
        _SERVER.stop()
        _SERVER = None
    if hasattr(bpy.types.Scene, "mocap_studio"):
        del bpy.types.Scene.mocap_studio
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

"""Headless solver verification.  Run with:

    blender --factory-startup -b --python tools/test_solver.py

Does NOT install the add-on: it imports the package from this repository into a throw-away
factory-startup session, generates a Rigify human, streams synthetic frames and checks the
resulting DEF-bone directions against the target landmark directions.
"""

import math
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy  # noqa: E402
import addon_utils  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import mobile_mocap  # noqa: E402
from mobile_mocap import retarget, demo_stream  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))
    if not cond:
        FAILS.append(name)


def ang(a, b):
    return math.degrees(a.angle(b)) if a.length > 1e-9 and b.length > 1e-9 else 999.0


class S:
    """Settings stub mirroring MOCAP_PG_Settings defaults."""
    tracking_mode = "FULL"
    limb_mode = "FK"
    track_body = True
    upper_body_only = False
    track_hands = True
    track_face = True
    drive_shapekeys = True
    mirror = False
    root_motion = False
    floor_clamp = True
    root_scale = 1.0
    influence = 1.0
    smooth_body = 0.3
    smooth_hands = 0.3
    smooth_face = 0.3
    depth_trust = 1.0
    hip_strength = 1.0
    spine_strength = 1.0
    shoulder_strength = 0.0
    finger_strength = 1.0
    forearm_twist = 0.5
    wrist_limit = 85.0
    neck_share = 0.35
    face_gain = 1.0
    eye_gain = 1.0
    blink_gain = 1.0
    lost_hold_time = 0.5
    lost_relax = True
    track_arms_with_hands = True
    auto_level = False          # raw-geometry checks; auto-level has its own tests
    proportion_fix = True
    hand_body_align = True


def mp(v):
    """Blender-space vector -> MediaPipe world coords (x right, y down, z away), un-mirrored."""
    return [v.x, -v.z, v.y]


def build_pose(u_l, f_l, u_r, f_r, t_l, s_l, t_r, s_r):
    """33 MediaPipe world landmarks from Blender-space limb directions (character facing -Y)."""
    P = [Vector((0, 0, 0)) for _ in range(33)]
    P[23] = Vector((0.1, 0, 0)); P[24] = Vector((-0.1, 0, 0))
    P[11] = Vector((0.18, 0, 0.48)); P[12] = Vector((-0.18, 0, 0.48))
    P[13] = P[11] + u_l * 0.28; P[15] = P[13] + f_l * 0.25
    P[14] = P[12] + u_r * 0.28; P[16] = P[14] + f_r * 0.25
    P[19] = P[15] + f_l * 0.08; P[17] = P[15] + f_l * 0.07
    P[20] = P[16] + f_r * 0.08; P[18] = P[16] + f_r * 0.07
    P[25] = P[23] + t_l * 0.42; P[27] = P[25] + s_l * 0.42
    P[26] = P[24] + t_r * 0.42; P[28] = P[26] + s_r * 0.42
    for i, a in ((29, 27), (31, 27), (30, 28), (32, 28)):
        P[i] = P[a] + Vector((0, 0.05 if i in (29, 30) else -0.12, -0.05))
    P[0] = Vector((0, -0.1, 0.65)); P[7] = Vector((0.07, 0, 0.62)); P[8] = Vector((-0.07, 0, 0.62))
    w = []
    for p in P:
        w.extend(mp(p))
    return {"w": w, "s": [0.5] * 99, "v": [0.99] * 33, "has_face": True}


def build_hand_left(curl):
    """Left hand in Blender space: fingers along -X... returns (landmarks_mp_flat, seg dirs Blender)."""
    # palm facing camera (-Y), fingers up (+Z); left hand: thumb toward character centre (-X)
    P = [Vector((0, 0, 0)) for _ in range(21)]
    for j in range(1, 5):
        P[j] = Vector((-(0.022 + 0.017 * j), -0.01 * j, 0.012 * j))
    for fi, x in enumerate((-0.03, -0.01, 0.01, 0.03)):
        b = 5 + fi * 4
        P[b] = Vector((x, 0, 0.08))
        a = 0.0
        cur = P[b].copy()
        for k in range(1, 4):
            a += curl
            cur = cur + Vector((0, -math.sin(a), math.cos(a))) * 0.025   # flex toward camera (palm side)
            P[b + k] = cur.copy()
    flat = []
    for p in P:
        flat.extend(mp(p))
    return flat, P


def run():
    addon_utils.enable("rigify", default_set=True)
    bpy.ops.object.armature_human_metarig_add()
    meta = bpy.context.active_object
    bpy.ops.pose.rigify_generate()
    rig = [o for o in bpy.data.objects if o.type == "ARMATURE" and o is not meta][0]
    print("rig bones:", len(rig.pose.bones))
    solver = retarget.RigifySolver()
    pbs = rig.pose.bones

    def world_y(n):
        return (rig.matrix_world.to_3x3() @ pbs[n].matrix.to_3x3()).col[1].normalized()

    def stream(frame, n=40, settings=S):
        t0 = 1000.0
        for i in range(n):
            f = dict(frame)
            f["t"] = int((t0 + i / 30.0) * 1000)
            solver.apply_frame(rig, f, settings)
            bpy.context.view_layer.update()

    # ---------------- 1. body FK geometry ----------------
    u_l = Vector((0.3, -0.7, -0.6)).normalized()      # upper arm forward/down
    f_l = Vector((0.1, -0.3, 0.95)).normalized()      # forearm up (elbow bent)
    u_r = Vector((-0.95, 0.0, -0.3)).normalized()     # right arm out sideways
    f_r = Vector((-0.6, -0.75, 0.0)).normalized()     # forearm forward
    t_l = Vector((0.0, -0.6, -0.8)).normalized()      # left thigh forward (sitting/kick)
    s_l = Vector((0.0, 0.3, -0.95)).normalized()      # left shin bent back
    t_r = Vector((0, 0, -1)); s_r = Vector((0, 0, -1))
    pose = build_pose(u_l, f_l, u_r, f_r, t_l, s_l, t_r, s_r)
    S.tracking_mode = "FULL"
    solver.calibrate_next()
    stream({"type": "frame", "pose": pose})

    for n, tgt in (("DEF-upper_arm.L", u_l), ("DEF-forearm.L", f_l), ("DEF-upper_arm.R", u_r),
                   ("DEF-forearm.R", f_r), ("DEF-thigh.L", t_l), ("DEF-shin.L", s_l),
                   ("DEF-thigh.R", t_r), ("DEF-shin.R", s_r)):
        a = ang(world_y(n), tgt)
        check(f"body dir {n}", a < 6.0, f"{a:.1f} deg")

    # elbow hinge: forearm must bend around the upper arm's local X (no candy-wrap twist)
    # (ORG bone: Rigify's DEF twist segments intentionally distribute twist 0..100% along the arm)
    ux = (pbs["ORG-upper_arm.L"].matrix.to_3x3()).col[0].normalized()
    live_h = u_l.cross(f_l).normalized()
    a = ang(ux, live_h)
    check("elbow hinge aligned (upper arm X == bend axis)", a < 8.0, f"{a:.1f} deg")
    kx = (pbs["ORG-thigh.L"].matrix.to_3x3()).col[0].normalized()
    a = ang(kx, t_l.cross(s_l).normalized())
    check("knee hinge aligned (thigh X == bend axis)", a < 8.0, f"{a:.1f} deg")

    # shoulder must not double-rotate with the spine: twist chest and verify arm stays on target
    pose2 = build_pose(u_l, f_l, u_r, f_r, t_l, s_l, t_r, s_r)
    w = pose2["w"]
    for i in (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 7, 8):     # rotate upper body 25 deg around Z
        x, y, z = w[i * 3], w[i * 3 + 1], w[i * 3 + 2]
        c, s_ = math.cos(0.44), math.sin(0.44)
        w[i * 3], w[i * 3 + 2] = x * c - z * s_, x * s_ + z * c
    stream({"type": "frame", "pose": pose2}, 60)
    # expected left upper arm dir = rotated u_l (rotation around Blender Z by +25deg in MP xz plane)
    def rot_mp(v):
        m = mp(v); c, s_ = math.cos(0.44), math.sin(0.44)
        x, y, z = m[0] * c - m[2] * s_, m[1], m[0] * s_ + m[2] * c
        return Vector((x, z, -y))
    a = ang(world_y("DEF-upper_arm.L"), rot_mp(u_l))
    check("arm stays on target while chest twists", a < 7.0, f"{a:.1f} deg")
    a = ang(world_y("DEF-forearm.R"), rot_mp(f_r))
    check("right forearm on target while chest twists", a < 7.0, f"{a:.1f} deg")

    # ---------------- 2. hands + fingers ----------------
    # forearm pointing up so the palm-up hand needs no wrist clamping
    f_l2 = Vector((0.0, -0.15, 1.0)).normalized()
    pose3 = build_pose(u_l, f_l2, u_r, f_r, t_r, s_r, t_r, s_r)
    S.hand_body_align = False        # this block verifies the hand-model -> rig mapping itself
    hand_flat, HP = build_hand_left(0.45)
    stream({"type": "frame", "pose": pose3, "hands": {"L": hand_flat}}, 80)
    a = ang(world_y("DEF-hand.L"), (HP[9] - HP[0]).normalized())
    check("hand L points wrist->middle knuckle", a < 12.0, f"{a:.1f} deg")
    worst = 0.0
    for f, lms in retarget.FINGER_LMS.items():
        for k in range(3):
            n = f"DEF-{f}.0{k + 1}.L"
            if n not in pbs:
                continue
            tgt = (HP[lms[k + 1]] - HP[lms[k]]).normalized()
            a = ang(world_y(n), tgt)
            worst = max(worst, a)
            check(f"finger {n}", a < (25.0 if f == "thumb" else 12.0), f"{a:.1f} deg")
    print("worst finger error %.1f deg" % worst)

    # curl direction sanity: a fist must curl toward the palm (never backwards)
    hand_fist, HP2 = build_hand_left(1.2)
    stream({"type": "frame", "pose": pose3, "hands": {"L": hand_fist}}, 80)
    for f in ("f_index", "f_middle", "f_pinky"):
        lms = retarget.FINGER_LMS[f]
        for k in range(3):
            n = f"DEF-{f}.0{k + 1}.L"
            a = ang(world_y(n), (HP2[lms[k + 1]] - HP2[lms[k]]).normalized())
            check(f"fist {n} curls toward palm", a < 12.0, f"{a:.1f} deg")

    # mirror (selfie) mode: performer's LEFT hand drives the character's RIGHT hand, reflected in X
    S.mirror = True
    solver.calibrate_next()
    stream({"type": "frame", "pose": pose3, "hands": {"L": hand_flat}}, 80)
    for f in ("f_index", "f_ring", "thumb"):
        lms = retarget.FINGER_LMS[f]
        for k in range(3):
            n = f"DEF-{f}.0{k + 1}.R"
            d = HP[lms[k + 1]] - HP[lms[k]]
            tgt = Vector((-d.x, d.y, d.z)).normalized()
            a = ang(world_y(n), tgt)
            check(f"mirror finger {n}", a < (25.0 if f == "thumb" else 12.0), f"{a:.1f} deg")
    S.mirror = False

    # eye gaze: looking up must move the eye target up (world Z), not forward
    S.tracking_mode = "FACE"
    eye0 = (rig.matrix_world @ pbs["eye.L"].head).copy() if "eye.L" in pbs else None
    stream({"type": "frame", "face": {"m": None, "b": {"eyeLookUpLeft": 0.9, "eyeLookUpRight": 0.9}}}, 30)
    if eye0 is not None:
        d = (rig.matrix_world @ pbs["eye.L"].head) - eye0
        check("eye look-up moves target up", d.z > 0.02 and abs(d.y) < d.z, f"dz={d.z:.3f} dy={d.y:.3f}")

    # head rotation (matrix-based, gimbal-free, roll-independent): yaw +30 deg in MediaPipe turns head nose toward +X
    S.mirror = False
    solver.calibrate_next()
    id_m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -45, 1]
    stream({"type": "frame", "face": {"m": id_m, "b": {}}}, 10)
    yaw_rad = math.radians(30.0)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    # Column-major Ry(30 deg) in MediaPipe face space
    yaw_m = [cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, -45, 1]
    stream({"type": "frame", "face": {"m": yaw_m, "b": {}}}, 40)
    # DEF-spine.006 local +Z points forward (-Y at rest)
    head_fwd = (rig.matrix_world.to_3x3() @ pbs["DEF-spine.006"].matrix.to_3x3()).col[2].normalized()
    check("head yaw +30 deg turns nose toward +X", head_fwd.x > 0.45 and head_fwd.y < -0.8, f"head_fwd={tuple(round(v, 2) for v in head_fwd)}")
    S.mirror = True
    solver.calibrate_next()
    stream({"type": "frame", "face": {"m": id_m, "b": {}}}, 10)
    stream({"type": "frame", "face": {"m": yaw_m, "b": {}}}, 40)
    head_fwd_m = (rig.matrix_world.to_3x3() @ pbs["DEF-spine.006"].matrix.to_3x3()).col[2].normalized()
    check("mirror head yaw +30 deg turns nose toward -X", head_fwd_m.x < -0.45 and head_fwd_m.y < -0.8, f"head_fwd={tuple(round(v, 2) for v in head_fwd_m)}")
    S.mirror = False
    S.tracking_mode = "FULL"

    S.hand_body_align = True

    # externally rotated / overhead waving arm must NOT snap straight
    u_wave = Vector((0.85, 0.1, 0.5)).normalized()
    f_wave = Vector((0.1, 0.35, 0.93)).normalized()
    pose_wave = build_pose(u_wave, f_wave, u_r, f_r, t_r, s_r, t_r, s_r)
    solver.calibrate_next()
    stream({"type": "frame", "pose": pose_wave}, 50)
    a_wave = ang(world_y("DEF-forearm.L"), f_wave)
    check("overhead/externally rotated arm does not snap straight", a_wave < 10.0, f"{a_wave:.1f} deg")

    # backward timestamp jump (video loop) must not crash or produce NaN
    solver.apply_frame(rig, {"type": "frame", "t": 100, "pose": pose_wave}, S)
    solver.apply_frame(rig, {"type": "frame", "t": 100, "pose": pose_wave}, S)  # duplicate timestamp
    q_chk = pbs["upper_arm_fk.L"].rotation_quaternion
    check("video loop / duplicate timestamp stability", not any(math.isnan(v) for v in q_chk))

    # ---------------- 2b. real-camera corrections ----------------
    down = Vector((0.0, 0.0, -1.0))
    arm_dn_l = Vector((0.15, 0.0, -1.0)).normalized()
    arm_dn_r = Vector((-0.15, 0.0, -1.0)).normalized()
    stand = build_pose(arm_dn_l, arm_dn_l, arm_dn_r, arm_dn_r, down, down, down, down)

    def tilt(pose, deg):
        """Simulate a camera pitched by `deg`: rotate every world landmark about the camera X axis."""
        out = dict(pose)
        w = list(pose["w"])
        c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        for i in range(33):
            y, z = w[i * 3 + 1], w[i * 3 + 2]
            w[i * 3 + 1], w[i * 3 + 2] = y * c - z * s_, y * s_ + z * c
        out["w"] = w
        return out

    S.auto_level = True
    solver._reset_level()
    stream({"type": "frame", "pose": tilt(stand, 12.0)}, 90)
    a = ang(world_y("DEF-thigh.L"), down)
    check("auto-level removes 12 deg camera pitch (standing thigh vertical)", a < 2.5, f"{a:.1f} deg")
    S.auto_level = False
    solver._reset_level()
    stream({"type": "frame", "pose": tilt(stand, 12.0)}, 40)
    a_off = ang(world_y("DEF-thigh.L"), down)
    check("without auto-level the camera pitch shows", a_off > 8.0, f"{a_off:.1f} deg")

    # landmark hips (0.2 apart) wider than the rig's: feet must keep the actor's spacing, never cross
    stream({"type": "frame", "pose": stand}, 60)
    mw = rig.matrix_world
    ank = lambda n: mw @ pbs[n].tail
    rig_leg = (mw @ pbs["DEF-thigh.L"].head - ank("DEF-shin.L.001" if "DEF-shin.L.001" in pbs else "DEF-shin.L")).length
    gap_rig = (ank("DEF-shin.L.001" if "DEF-shin.L.001" in pbs else "DEF-shin.L")
               - ank("DEF-shin.R.001" if "DEF-shin.R.001" in pbs else "DEF-shin.R")).x / rig_leg
    gap_lm = 0.2 / 0.84
    check("feet keep the actor's spacing (proportional hips)", abs(gap_rig - gap_lm) < 0.04,
          f"rig {gap_rig:.3f} vs actor {gap_lm:.3f} of leg length")

    # hand model tilted 30 deg away from the body tracker's hand direction -> follows the body
    f_up = Vector((0.0, -0.15, 1.0)).normalized()
    pose_h = build_pose(u_l, f_up, u_r, f_r, t_r, s_r, t_r, s_r)
    _, HPt = build_hand_left(0.3)
    rot30 = Matrix.Rotation(math.radians(30.0), 3, "X")
    tilted = []
    for p in HPt:
        tilted.extend(mp(rot30 @ p))
    stream({"type": "frame", "pose": pose_h, "hands": {"L": tilted}}, 60)
    palm_dir = (mw @ pbs["DEF-f_middle.01.L"].head) - (mw @ pbs["DEF-hand.L"].head)
    a = ang(palm_dir, f_up)
    check("hand direction follows the body tracker (hand-model depth bias removed)", a < 4.0, f"{a:.1f} deg")

    # ---------------- 3. mode coverage + demo stream ----------------
    for mode in ("FULL", "UPPER", "HANDS", "FACE"):
        S.tracking_mode = mode
        S.mirror = True
        S.limb_mode = "FK"
        try:
            t0 = time.perf_counter()
            for i in range(60):
                fr = demo_stream.make_demo_frame(2000.0 + i / 30.0)
                solver.apply_frame(rig, fr, S)
                if i % 10 == 0:
                    bpy.context.view_layer.update()
            dt = (time.perf_counter() - t0) / 60 * 1000
            check(f"demo stream {mode}", True, f"{dt:.2f} ms/frame solve")
        except Exception:
            traceback.print_exc()
            check(f"demo stream {mode}", False)
    for lm in ("IK", "HYBRID"):
        S.tracking_mode = "FULL"; S.limb_mode = lm
        try:
            for i in range(30):
                solver.apply_frame(rig, demo_stream.make_demo_frame(3000.0 + i / 30.0), S)
            bpy.context.view_layer.update()
            check(f"limb mode {lm}", True)
        except Exception:
            traceback.print_exc()
            check(f"limb mode {lm}", False)
    S.limb_mode = "FK"

    # HANDS mode: arms must come up in front (wrist in front of the chest, elbow not hyper-extended)
    S.tracking_mode = "HANDS"; S.mirror = False
    stream({"type": "frame", "hands": {"L": hand_flat}, "hs": {"L": [0.65, 0.45, 0.08]}}, 60)
    wr = rig.matrix_world @ pbs["DEF-hand.L"].head
    sh = rig.matrix_world @ pbs["DEF-upper_arm.L"].head
    check("hands mode: wrist in front of body", wr.y < sh.y - 0.15, f"wrist y {wr.y:.2f} vs shoulder y {sh.y:.2f}")
    el_bend = ang(world_y("DEF-upper_arm.L"), world_y("DEF-forearm.L"))
    check("hands mode: elbow bent naturally", 20.0 < el_bend < 150.0, f"{el_bend:.0f} deg")

    # ---------------- 4. keyframes (Blender 4.4+/5.x layered actions) ----------------
    S.tracking_mode = "FULL"; S.mirror = True
    solver.apply_frame(rig, demo_stream.make_demo_frame(4000.0), S)
    n = solver.insert_keyframes(rig, 10)
    check("keyframes inserted", n > 20, f"{n} rotation channels")

    # ---------------- 5. full add-on registration + operators (in this temp session only) ----------------
    try:
        mobile_mocap.register()
        scn = bpy.context.scene
        scn.mocap_studio.target_rig = rig
        bpy.ops.mocap.new_take()
        check("operator new_take", rig.animation_data is not None and rig.animation_data.action is not None)
        bpy.ops.mocap.calibrate()
        bpy.ops.mocap.reset_pose()
        mobile_mocap._BUS.push(demo_stream.make_demo_frame(5000.0))
        scn.mocap_studio.recording = True
        for i in range(5):
            mobile_mocap._BUS.push(demo_stream.make_demo_frame(5000.0 + (i + 1) / 30.0))
            mobile_mocap._timer_tick()
        scn.mocap_studio.recording = False
        check("timer tick + realtime recording", scn.frame_current >= 1)
        mobile_mocap.unregister()
        check("register/unregister", True)
    except Exception:
        traceback.print_exc()
        check("register/unregister", False)

    # ---------------- 6. Mixamo FBX rig (+90 deg X object rotation, 0.01 scale, Y-up, T-pose) ----------------
    arm_data = bpy.data.armatures.new("MixamoArm")
    mix_rig = bpy.data.objects.new("MixamoRig", arm_data)
    bpy.context.collection.objects.link(mix_rig)
    bpy.context.view_layer.objects.active = mix_rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    def add_b(name, head, tail, parent=None):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent:
            b.parent = eb[parent]
        return b
    # Y-up centimeter Mixamo T-pose skeleton (+Y up, +Z forward, +X left)
    add_b("mixamorig:Hips", (0, 95, 0), (0, 108, 0))
    add_b("mixamorig:Spine", (0, 108, 0), (0, 120, 0), "mixamorig:Hips")
    add_b("mixamorig:Spine1", (0, 120, 0), (0, 132, 0), "mixamorig:Spine")
    add_b("mixamorig:Spine2", (0, 132, 0), (0, 145, 0), "mixamorig:Spine1")
    add_b("mixamorig:Neck", (0, 145, 0), (0, 155, 0), "mixamorig:Spine2")
    add_b("mixamorig:Head", (0, 155, 0), (0, 175, 0), "mixamorig:Neck")
    add_b("mixamorig:LeftShoulder", (5, 142, 0), (18, 142, 0), "mixamorig:Spine2")
    add_b("mixamorig:LeftArm", (18, 142, 0), (46, 142, 0), "mixamorig:LeftShoulder")
    add_b("mixamorig:LeftForeArm", (46, 142, 0), (72, 142, 0), "mixamorig:LeftArm")
    add_b("mixamorig:LeftHand", (72, 142, 0), (82, 142, 0), "mixamorig:LeftForeArm")
    add_b("mixamorig:RightShoulder", (-5, 142, 0), (-18, 142, 0), "mixamorig:Spine2")
    add_b("mixamorig:RightArm", (-18, 142, 0), (-46, 142, 0), "mixamorig:RightShoulder")
    add_b("mixamorig:RightForeArm", (-46, 142, 0), (-72, 142, 0), "mixamorig:RightArm")
    add_b("mixamorig:RightHand", (-72, 142, 0), (-82, 142, 0), "mixamorig:RightForeArm")
    add_b("mixamorig:LeftUpLeg", (10, 95, 0), (10, 50, 0), "mixamorig:Hips")
    add_b("mixamorig:LeftLeg", (10, 50, 0), (10, 5, 0), "mixamorig:LeftUpLeg")
    add_b("mixamorig:LeftFoot", (10, 5, 0), (10, 0, 14), "mixamorig:LeftLeg")
    add_b("mixamorig:RightUpLeg", (-10, 95, 0), (-10, 50, 0), "mixamorig:Hips")
    add_b("mixamorig:RightLeg", (-10, 50, 0), (-10, 5, 0), "mixamorig:RightUpLeg")
    add_b("mixamorig:RightFoot", (-10, 5, 0), (-10, 0, 14), "mixamorig:RightLeg")
    bpy.ops.object.mode_set(mode="OBJECT")
    # Standard Mixamo FBX import object transform: +90 deg X rotation, 0.01 scale
    mix_rig.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    mix_rig.scale = (0.01, 0.01, 0.01)
    bpy.context.view_layer.update()

    mix_solver = retarget.RigifySolver()
    down = Vector((0, 0, -1))
    stand_pose = build_pose(down, down, down, down, down, down, down, down)
    S.tracking_mode = "FULL"; S.mirror = False; S.limb_mode = "FK"
    mix_solver.calibrate_next()
    for i in range(40):
        mix_solver.apply_frame(mix_rig, {"type": "frame", "t": int((6000 + i / 30.0) * 1000), "pose": stand_pose}, S)
        bpy.context.view_layer.update()

    def mix_world_y(n):
        return (mix_rig.matrix_world.to_3x3().normalized() @ mix_rig.pose.bones[n].matrix.to_3x3().normalized()).col[1].normalized()

    for n, tgt in (("mixamorig:LeftArm", down), ("mixamorig:LeftForeArm", down),
                   ("mixamorig:RightArm", down), ("mixamorig:RightForeArm", down),
                   ("mixamorig:LeftUpLeg", down), ("mixamorig:LeftLeg", down),
                   ("mixamorig:RightUpLeg", down), ("mixamorig:RightLeg", down),
                   ("mixamorig:Hips", Vector((0, 0, 1)))):
        a = ang(mix_world_y(n), tgt)
        check(f"Mixamo FBX standing {n}", a < 5.0, f"{a:.1f} deg")

    # Verify foreign FBX action auto-detach + hot-reload safety
    import importlib
    mix_rig.animation_data_create()
    fbx_act = bpy.data.actions.new("Armature|mixamo.com|Layer0")
    mix_rig.animation_data.action = fbx_act
    mobile_mocap.register()
    bpy.context.scene.mocap_studio.target_rig = mix_rig
    check("foreign FBX action auto-detached on rig assign", mix_rig.animation_data.action is None)
    bpy.context.scene.mocap_studio.recording = True
    check("recording auto-creates MocapTake action",
          mix_rig.animation_data.action is not None and mix_rig.animation_data.action.name.startswith("MocapTake_"))
    bpy.context.scene.mocap_studio.recording = False
    mobile_mocap.unregister()
    importlib.reload(mobile_mocap)
    check("hot-reload submodules cleanly", True)


try:
    run()
except Exception:
    traceback.print_exc()
    FAILS.append("crash")
print("=" * 60)
print("RESULT:", "ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")

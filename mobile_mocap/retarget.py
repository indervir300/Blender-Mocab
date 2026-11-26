"""Full-body + Hands + Face retargeting solver for Blender Rigify, MetaRigs and generic humanoid rigs.

v3 solver — geometry-driven, roll-independent:

* Every limb rotation is computed as the delta between a frame built from the *rig's own rest
  geometry* and the same frame built from the *live landmarks*.  Nothing assumes a bone roll,
  axis sign or naming convention beyond the bone names themselves, so fingers no longer bend
  sideways and elbows no longer "candy-wrap".
* Elbows and knees are solved as true hinges (rest hinge = rig's own bend plane), with
  hyper-extension clamping and smooth fallback to pure swing when the limb is straight.
* Fingers are solved in hand-rest space with anatomical limits: MCP flex + spread, PIP/DIP
  hinge-only (removes most monocular noise), thumb with its own wider ranges.
* Parent compensation walks the real bone hierarchy: bones posed this frame are used exactly,
  constraint-free mechanism bones are composed analytically, and constraint-driven parents
  fall back to their evaluated matrix.  Works with Rigify's MCH maze and with plain rigs.
* One camera-correction rotation (yaw + pitch, captured at calibration) is applied to body AND
  hands so torso, arms, legs and hands always agree.
* Forearm twist distribution + wrist limits stop broken wrists, especially in Hands-only mode,
  where the arms now follow the hands around the screen with an analytic two-bone IK.
"""

import math
from mathutils import Matrix, Quaternion, Vector
from .filters import BoneQuatFilter, OneEuro


# ----------------------------------------------------------------------------- Bone Profile Map

RIGIFY_CTRL = {
    "torso": "torso",
    "hips": "hips",
    "chest": "chest",
    "spine1": "spine_fk.001",
    "spine2": "spine_fk.002",
    "spine3": "spine_fk.003",
    "neck": "neck",
    "head": "head",
    "jaw": "jaw_master",
    "eyes": "eyes",
    "eye_L": "eye.L",
    "eye_R": "eye.R",
    "shoulder_L": "shoulder.L",
    "shoulder_R": "shoulder.R",
    "upper_arm_fk_L": "upper_arm_fk.L",
    "upper_arm_fk_R": "upper_arm_fk.R",
    "forearm_fk_L": "forearm_fk.L",
    "forearm_fk_R": "forearm_fk.R",
    "hand_fk_L": "hand_fk.L",
    "hand_fk_R": "hand_fk.R",
    "hand_ik_L": "hand_ik.L",
    "hand_ik_R": "hand_ik.R",
    "arm_pole_L": "upper_arm_ik_target.L",
    "arm_pole_R": "upper_arm_ik_target.R",
    "thigh_fk_L": "thigh_fk.L",
    "thigh_fk_R": "thigh_fk.R",
    "shin_fk_L": "shin_fk.L",
    "shin_fk_R": "shin_fk.R",
    "foot_fk_L": "foot_fk.L",
    "foot_fk_R": "foot_fk.R",
    "toe_fk_L": "toe_fk.L",
    "toe_fk_R": "toe_fk.R",
    "foot_ik_L": "foot_ik.L",
    "foot_ik_R": "foot_ik.R",
    "leg_pole_L": "thigh_ik_target.L",
    "leg_pole_R": "thigh_ik_target.R",
}

METARIG_FALLBACK = {
    "torso": "spine",
    "spine1": "spine.001",
    "spine2": "spine.002",
    "spine3": "spine.003",
    "neck": "spine.004",
    "head": "spine.006",
    "jaw": "jaw",
    "eye_L": "eye.L",
    "eye_R": "eye.R",
    "shoulder_L": "shoulder.L",
    "shoulder_R": "shoulder.R",
    "upper_arm_fk_L": "upper_arm.L",
    "upper_arm_fk_R": "upper_arm.R",
    "forearm_fk_L": "forearm.L",
    "forearm_fk_R": "forearm.R",
    "hand_fk_L": "hand.L",
    "hand_fk_R": "hand.R",
    "thigh_fk_L": "thigh.L",
    "thigh_fk_R": "thigh.R",
    "shin_fk_L": "shin.L",
    "shin_fk_R": "shin.R",
    "foot_fk_L": "foot.L",
    "foot_fk_R": "foot.R",
    "toe_fk_L": "toe.L",
    "toe_fk_R": "toe.R",
}

# Common humanoid naming schemes (Mixamo / VRoid / generic) — tried after Rigify & MetaRig names.
GENERIC_ALIASES = {
    "torso": ("mixamorig:Hips", "Hips", "hips", "pelvis", "Pelvis"),
    "spine1": ("mixamorig:Spine", "Spine", "spine"),
    "spine2": ("mixamorig:Spine1", "Spine1", "chest", "Chest"),
    "spine3": ("mixamorig:Spine2", "Spine2", "upper_chest", "UpperChest"),
    "neck": ("mixamorig:Neck", "Neck", "neck"),
    "head": ("mixamorig:Head", "Head", "head"),
    "shoulder_L": ("mixamorig:LeftShoulder", "LeftShoulder", "shoulder_l", "Shoulder_L"),
    "shoulder_R": ("mixamorig:RightShoulder", "RightShoulder", "shoulder_r", "Shoulder_R"),
    "upper_arm_fk_L": ("mixamorig:LeftArm", "LeftArm", "upperarm_l", "UpperArm_L"),
    "upper_arm_fk_R": ("mixamorig:RightArm", "RightArm", "upperarm_r", "UpperArm_R"),
    "forearm_fk_L": ("mixamorig:LeftForeArm", "LeftForeArm", "lowerarm_l", "LowerArm_L"),
    "forearm_fk_R": ("mixamorig:RightForeArm", "RightForeArm", "lowerarm_r", "LowerArm_R"),
    "hand_fk_L": ("mixamorig:LeftHand", "LeftHand", "hand_l", "Hand_L"),
    "hand_fk_R": ("mixamorig:RightHand", "RightHand", "hand_r", "Hand_R"),
    "thigh_fk_L": ("mixamorig:LeftUpLeg", "LeftUpLeg", "thigh_l", "UpperLeg_L"),
    "thigh_fk_R": ("mixamorig:RightUpLeg", "RightUpLeg", "thigh_r", "UpperLeg_R"),
    "shin_fk_L": ("mixamorig:LeftLeg", "LeftLeg", "calf_l", "LowerLeg_L"),
    "shin_fk_R": ("mixamorig:RightLeg", "RightLeg", "calf_r", "LowerLeg_R"),
    "foot_fk_L": ("mixamorig:LeftFoot", "LeftFoot", "foot_l", "Foot_L"),
    "foot_fk_R": ("mixamorig:RightFoot", "RightFoot", "foot_r", "Foot_R"),
    "toe_fk_L": ("mixamorig:LeftToeBase", "LeftToeBase", "toe_l", "Toe_L"),
    "toe_fk_R": ("mixamorig:RightToeBase", "RightToeBase", "toe_r", "Toe_R"),
}

FINGERS = ("thumb", "f_index", "f_middle", "f_ring", "f_pinky")
# landmark chains (MediaPipe 21-pt hand): segment k runs landmark[k] -> landmark[k+1]
FINGER_LMS = {
    "thumb": (1, 2, 3, 4),
    "f_index": (5, 6, 7, 8),
    "f_middle": (9, 10, 11, 12),
    "f_ring": (13, 14, 15, 16),
    "f_pinky": (17, 18, 19, 20),
}
MIXAMO_FINGER = {"thumb": "Thumb", "f_index": "Index", "f_middle": "Middle", "f_ring": "Ring", "f_pinky": "Pinky"}

# Anatomical joint limits (radians): (flex_min, flex_max, spread_limit)
FINGER_LIMITS = {
    "thumb": ((-0.90, 1.40, 1.20), (-0.60, 1.40, 0.60), (-0.70, 1.60, 0.50)),
    "f_index": ((-0.70, 1.75, 0.85), (-0.35, 2.00, 0.40), (-0.50, 1.70, 0.40)),
    "f_middle": ((-0.70, 1.75, 0.75), (-0.35, 2.00, 0.40), (-0.50, 1.70, 0.40)),
    "f_ring": ((-0.70, 1.75, 0.75), (-0.35, 2.00, 0.40), (-0.50, 1.70, 0.40)),
    "f_pinky": ((-0.70, 1.75, 0.85), (-0.35, 2.00, 0.40), (-0.50, 1.70, 0.40)),
}

FACE_BONE_NAMES = (
    "jaw_master", "jaw", "chin", "eyes", "eye.L", "eye.R",
    "lips.L", "lips.R", "lip.T", "lip.B",
    "lip.T.L.001", "lip.T.R.001", "lip.B.L.001", "lip.B.R.001",
    "cheek.T.L.001", "cheek.T.R.001", "cheek.B.L.001", "cheek.B.R.001",
    "nose.L.001", "nose.R.001", "nose.002",
    "lid.T.L.001", "lid.T.L.002", "lid.T.L.003", "lid.B.L.001", "lid.B.L.002", "lid.B.L.003",
    "lid.T.R.001", "lid.T.R.002", "lid.T.R.003", "lid.B.R.001", "lid.B.R.002", "lid.B.R.003",
    "brow.T.L.001", "brow.T.L.002", "brow.T.L.003", "brow.B.L.001", "brow.B.L.002", "brow.B.L.003",
    "brow.T.R.001", "brow.T.R.002", "brow.T.R.003", "brow.B.R.001", "brow.B.R.002", "brow.B.R.003",
)

LOWER_BODY_ROLES = (
    "thigh_fk_L", "thigh_fk_R", "shin_fk_L", "shin_fk_R",
    "foot_fk_L", "foot_fk_R", "toe_fk_L", "toe_fk_R",
    "foot_ik_L", "foot_ik_R", "leg_pole_L", "leg_pole_R",
)

UPPER_BODY_ROLES = (
    "torso", "hips", "chest", "spine1", "spine2", "spine3",
    "shoulder_L", "shoulder_R",
    "upper_arm_fk_L", "upper_arm_fk_R", "forearm_fk_L", "forearm_fk_R",
    "hand_ik_L", "hand_ik_R", "arm_pole_L", "arm_pole_R",
)

# Constraint types that never change a bone's rotation -> safe to compose through analytically.
_ROT_TRANSPARENT = {"COPY_SCALE", "COPY_LOCATION", "LIMIT_LOCATION", "LIMIT_SCALE", "LIMIT_DISTANCE", "MAINTAIN_VOLUME"}

_SWAP_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
_ID_Q = Quaternion((1.0, 0.0, 0.0, 0.0))
_UP = Vector((0.0, 0.0, 1.0))
_FWD = Vector((0.0, -1.0, 0.0))     # Blender humanoids face -Y
_BACK = Vector((0.0, 1.0, 0.0))
# MediaPipe face space (X right, Y up, Z toward camera) -> Blender armature space (X right, Y away, Z up)
_MP_FACE_TO_BL = Matrix(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
_MIRROR_X = Matrix(((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))


# ----------------------------------------------------------------------------- Math Helpers

def mp_to_blender_vec(pt, mirror=True, depth=1.0):
    """MediaPipe metric coords (X right, Y down, Z away from camera) -> Blender (X right, Y away, Z up)."""
    x = float(pt[0])
    if mirror:
        x = -x
    return Vector((x, float(pt[2]) * depth, -float(pt[1])))


def frame_from(y_axis, x_hint):
    """Orthonormal 3x3 (columns X, Y, Z) with Y along `y_axis` and X as close as possible to `x_hint`."""
    if y_axis.length_squared < 1e-12:
        return None
    y = y_axis.normalized()
    x = x_hint - y * x_hint.dot(y)
    if x.length_squared < 1e-10:
        return None
    x.normalize()
    z = x.cross(y)
    return Matrix((x, y, z)).transposed()


def align_rot(a_from, b_from, a_to, b_to):
    """Rotation taking the (a_from, b_from) frame onto the (a_to, b_to) frame."""
    f0 = frame_from(a_from, b_from)
    f1 = frame_from(a_to, b_to)
    if f0 is None or f1 is None:
        return a_from.rotation_difference(a_to).to_matrix()
    return f1 @ f0.transposed()


def swing_rot(a_from, a_to):
    if a_from.length_squared < 1e-12 or a_to.length_squared < 1e-12:
        return Matrix.Identity(3)
    return a_from.rotation_difference(a_to).to_matrix()


def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / max(1e-9, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def clamp_direction_to_cone(vec, center_dir, max_angle_rad):
    """Keep a noisy direction inside an anatomical cone around `center_dir`."""
    if vec.length_squared < 1e-12:
        return center_dir.normalized()
    v = vec.normalized()
    c = center_dir.normalized()
    ang = math.acos(max(-1.0, min(1.0, v.dot(c))))
    if ang <= max_angle_rad:
        return v
    axis = c.cross(v)
    if axis.length_squared < 1e-12:
        return c
    return (Quaternion(axis.normalized(), max_angle_rad) @ c).normalized()


def swing_twist(q, axis):
    """Decompose quaternion q into (swing, twist) where twist is around `axis` (unit vector)."""
    p = Vector((q.x, q.y, q.z))
    proj = axis * p.dot(axis)
    twist = Quaternion((q.w, proj.x, proj.y, proj.z))
    if twist.magnitude < 1e-9:
        twist = _ID_Q.copy()
    else:
        twist.normalize()
    swing = q @ twist.inverted()
    return swing, twist


def quat_angle(q):
    return 2.0 * math.acos(max(-1.0, min(1.0, abs(q.w))))


def limit_quat_angle(q, max_angle):
    ang = quat_angle(q)
    if ang <= max_angle or ang < 1e-9:
        return q
    return _ID_Q.slerp(q, max_angle / ang)


def two_bone_ik(root, target, len_a, len_b, pole_dir):
    """Analytic 2-bone IK. Returns (dir_a, dir_b) unit vectors."""
    d_vec = target - root
    d = d_vec.length
    if d < 1e-6:
        d_vec = Vector((0.0, -1.0, 0.0))
        d = 1e-6
    n = d_vec / d
    d = max(abs(len_a - len_b) + 1e-4, min(len_a + len_b - 1e-4, d))
    cos_a = max(-1.0, min(1.0, (len_a * len_a + d * d - len_b * len_b) / (2.0 * len_a * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    m = pole_dir - n * pole_dir.dot(n)
    if m.length_squared < 1e-8:
        m = Vector((0.0, 0.0, -1.0)) - n * (-n.z)
        if m.length_squared < 1e-8:
            m = Vector((1.0, 0.0, 0.0))
    m.normalize()
    elbow = root + (n * cos_a + m * sin_a) * len_a
    end = root + n * d
    return (elbow - root).normalized(), (end - elbow).normalized()


# ----------------------------------------------------------------------------- Main Retargeting Engine

class RigifySolver:
    """Stateful retargeting engine (Rigify / MetaRig / generic humanoid)."""

    def __init__(self):
        self.quat_filter = BoneQuatFilter()
        self.rest_cache = {}
        self.posed_world = {}
        self._world_memo = {}
        self.last_mode = None
        self.last_seen = {}
        self.touched = set()
        self.touched_loc = set()
        self.cam_corr = Matrix.Identity(3)
        self._last_chest_rot = Matrix.Identity(3)
        self._last_hinge = {}
        self._forearm_twist = {"L": 0.0, "R": 0.0}
        self.stats = {"body": False, "hands": "", "face": False}
        self._shape_meshes = {}
        self._reset_level()
        self._prop = {"hip": 1.0, "sh": 1.0}
        self._body_W = None
        self._body_V = None
        self._body_t = None
        self._qf_params = {"body": (None, 0.0), "hands": (None, 0.0), "face": (None, 0.0)}
        self._dz_scale = {"body": 0.3, "hands": 0.3, "face": 0.3}
        self.reset_filters()
        self._calib_body = False
        self._calib_head = False
        self._calib_root = False
        self._calib_full = True
        self.calib_head_mat = None
        self.calib_head_frame = None
        self.calib_root_scr = None
        self.calib_clav = {}
        self.calib_hand = {}

    # ------------------------------------------------------------------ state
    def reset_filters(self, min_cutoff=1.1, beta=0.22):
        self.f_pose_w = OneEuro(min_cutoff, beta, deadzone=0.004)
        self.f_pose_s = OneEuro(min_cutoff * 0.9, beta * 0.8, deadzone=0.003)
        self.f_hand_l = OneEuro(min_cutoff * 1.2, beta * 1.1, deadzone=0.0015)
        self.f_hand_r = OneEuro(min_cutoff * 1.2, beta * 1.1, deadzone=0.0015)
        self.f_hand_sp = {"L": OneEuro(1.5, 0.3), "R": OneEuro(1.5, 0.3)}
        self.f_face_m = OneEuro(min_cutoff * 1.1, beta, deadzone=0.002)
        self.f_face_b = OneEuro(min_cutoff * 1.3, beta * 1.2, deadzone=0.008)
        self.quat_filter.reset()
        self.last_seen.clear()
        self._last_hinge.clear()
        self._forearm_twist = {"L": 0.0, "R": 0.0}

    def _reset_level(self):
        self._level_axis = _UP.copy()
        self._level_n = 0
        self._level_t = None
        self.level = Matrix.Identity(3)

    def _update_level(self, W, V, t):
        """Auto-level: MediaPipe world landmarks are camera-aligned, so a tilted camera tilts the whole
        character.  Gravity is estimated as the long-term upright body axis (feet -> shoulders) and the
        camera pitch / roll is removed.  Bending poses are ignored so they never bias the estimate."""
        axis, weight = None, 1.0
        if min(V[11], V[12], V[27], V[28]) > 0.6:
            axis = 0.5 * (W[11] + W[12]) - 0.5 * (W[27] + W[28])
        elif min(V[11], V[12], V[23], V[24]) > 0.6:
            axis, weight = 0.5 * (W[11] + W[12]) - 0.5 * (W[23] + W[24]), 0.35
        if axis is None or axis.length_squared < 1e-8:
            return
        a = axis.normalized()
        if a.angle(_UP) > 0.7:                          # camera tilted > 40 deg or subject lying down
            return
        if self._level_n > 15 and a.angle(self._level_axis) > 0.45:
            return                                       # bending over: not an upright sample
        dt = 1.0 / 30.0 if (self._level_t is None or t <= self._level_t) else min(0.5, t - self._level_t)
        self._level_t = t
        self._level_n += 1
        k = max(1.0 / self._level_n, weight * dt / 2.5)  # converges in ~1 s, then a ~2.5 s time constant
        self._level_axis = (self._level_axis * (1.0 - k) + a * k).normalized()
        self.level = self._level_axis.rotation_difference(_UP).to_matrix()

    def calibrate_next(self, full=True):
        self._calib_body = True
        self._calib_head = True
        self._calib_root = True
        self._calib_full = full
        self.calib_head_mat = None
        self.calib_head_frame = None
        self.calib_root_scr = None
        self.calib_clav = {}
        self.calib_hand = {}

    # ------------------------------------------------------------------ rig introspection
    def inspect_rig(self, arm_obj):
        pbs = arm_obj.pose.bones
        is_rigify = "torso" in pbs and ("upper_arm_fk.L" in pbs or "hand_ik.L" in pbs)
        cmap = RIGIFY_CTRL if is_rigify else METARIG_FALLBACK
        bones = {}
        for role, bname in cmap.items():
            if bname in pbs:
                bones[role] = bname
        if not is_rigify:
            # Build suffix lookup so numbered prefixes like mixamorig1:Hips also match
            stripped = {}
            for pb_name in pbs.keys():
                if ":" in pb_name:
                    stripped[pb_name.split(":", 1)[1]] = pb_name
            for role, names in GENERIC_ALIASES.items():
                if role in bones:
                    continue
                for n in names:
                    if n in pbs:
                        bones[role] = n
                        break
                    base = n.split(":", 1)[1] if ":" in n else n
                    if base in stripped:
                        bones[role] = stripped[base]
                        break

        fingers = {}
        stripped_all = {pb_name.split(":", 1)[1]: pb_name for pb_name in pbs.keys() if ":" in pb_name}
        for side in ("L", "R"):
            for f in FINGERS:
                chain = []
                for seg in (1, 2, 3):
                    found = f"{f}.0{seg}.{side}"
                    if found not in pbs:
                        found = None
                        mx = MIXAMO_FINGER[f]
                        lr = "Left" if side == "L" else "Right"
                        for c in (f"mixamorig:{lr}Hand{mx}{seg}", f"{lr}Hand{mx}{seg}"):
                            if c in pbs:
                                found = c
                                break
                        if found is None:
                            found = stripped_all.get(f"{lr}Hand{mx}{seg}")
                    chain.append(found)
                if all(chain):
                    fingers[(side, f)] = chain

        rest3 = {}
        for b in arm_obj.data.bones:
            rest3[b.name] = b.matrix_local.to_3x3().normalized()

        def head(name):
            b = arm_obj.data.bones.get(name or "")
            return b.head_local.copy() if b else None

        torso_head = head(bones.get("torso")) or Vector((0.0, 0.0, 1.0))

        # Rig rest "body frame" in armature-local space: X = character left, Y = character back, Z = up.
        # Accounts for object-level rotations (e.g. Mixamo FBX imports with +90 deg X rotation and 0.01 scale).
        obj_rot = arm_obj.matrix_world.to_3x3().normalized()
        obj_rot_inv = obj_rot.transposed()
        arm_up = (obj_rot_inv @ _UP).normalized()

        l_sh, r_sh = head(bones.get("upper_arm_fk_L")), head(bones.get("upper_arm_fk_R"))
        l_hp, r_hp = head(bones.get("thigh_fk_L")), head(bones.get("thigh_fk_R"))
        lateral = None
        if l_sh and r_sh and (l_sh - r_sh).length > 1e-4:
            lateral = l_sh - r_sh
        elif l_hp and r_hp and (l_hp - r_hp).length > 1e-4:
            lateral = l_hp - r_hp
        body_rest = obj_rot_inv.copy()
        if lateral is not None:
            fr = frame_from(arm_up, lateral)          # Y=arm_up, X=lateral
            if fr is not None:
                x = fr.col[0].xyz
                body_rest = Matrix((x, arm_up.cross(x).normalized(), arm_up.copy())).transposed()

        # Rest palm frames from rig geometry (wrist -> middle MCP, pinky MCP -> index MCP)
        palm_rest = {}
        for side in ("L", "R"):
            h = bones.get(f"hand_fk_{side}")
            wr = head(h)
            idx = head((fingers.get((side, "f_index")) or [None])[0])
            mid = head((fingers.get((side, "f_middle")) or [None])[0])
            pky = head((fingers.get((side, "f_pinky")) or [None])[0])
            fr = None
            if wr and idx and mid and pky:
                fr = frame_from(mid - wr, idx - pky)
            if fr is None and h:
                fr = rest3[h].copy()
            if fr is not None:
                palm_rest[side] = fr

        leg_len = 0.95
        th, sh = arm_obj.data.bones.get(bones.get("thigh_fk_L", "")), arm_obj.data.bones.get(bones.get("shin_fk_L", ""))
        if th and sh:
            leg_len = (th.head_local - sh.tail_local).length
        limb_leg = (th.length + sh.length) if (th and sh) else None
        ua = arm_obj.data.bones.get(bones.get("upper_arm_fk_L", ""))
        fa = arm_obj.data.bones.get(bones.get("forearm_fk_L", ""))
        limb_arm = (ua.length + fa.length) if (ua and fa) else None
        # rig joint spacing relative to limb length (unit-free), used to correct landmark joint spacing
        hip_ratio = (l_hp - r_hp).length / limb_leg if (l_hp and r_hp and limb_leg) else None
        sh_ratio = (l_sh - r_sh).length / limb_arm if (l_sh and r_sh and limb_arm) else None

        info = {
            "is_rigify": is_rigify,
            "bones": bones,
            "fingers": fingers,
            "rest3": rest3,
            "leg_len": max(0.3, leg_len),
            "hip_ratio": hip_ratio,
            "sh_ratio": sh_ratio,
            "torso_head": torso_head,
            "body_rest": body_rest,
            "obj_rot_sig": tuple(round(v, 3) for row in obj_rot for v in row),
            "palm_rest": palm_rest,
            "n_bones": len(arm_obj.data.bones),
            "switch_sig": None,
        }
        self.rest_cache[arm_obj.name] = info
        return info

    def _info(self, arm_obj):
        info = self.rest_cache.get(arm_obj.name)
        obj_rot = arm_obj.matrix_world.to_3x3().normalized()
        sig = tuple(round(v, 3) for row in obj_rot for v in row)
        if info is None or info["n_bones"] != len(arm_obj.data.bones) or info.get("obj_rot_sig") != sig:
            info = self.inspect_rig(arm_obj)
        return info

    def configure_rig_switches(self, arm_obj, limb_mode="FK", tracking_mode="FULL", force=False):
        """Set Rigify FK/IK + follow switches (only when something changed — writing ID props re-evaluates drivers)."""
        info = self._info(arm_obj)
        sig = (limb_mode, tracking_mode)
        if not force and info.get("switch_sig") == sig:
            return
        info["switch_sig"] = sig
        pbs = arm_obj.pose.bones
        arm_ik_val = 0.0 if (limb_mode == "IK" and tracking_mode in ("FULL", "UPPER")) else 1.0
        leg_ik_val = 0.0 if (limb_mode in ("IK", "HYBRID") and tracking_mode == "FULL") else 1.0

        def setp(pb, key, val):
            try:
                if key in pb.keys() and pb[key] != val:
                    pb[key] = val
            except (TypeError, KeyError):
                pass

        for pb in pbs:
            keys = pb.keys()
            if not keys:
                continue
            n = pb.name
            if "IK_FK" in keys:
                setp(pb, "IK_FK", leg_ik_val if ("thigh" in n or "leg" in n) else arm_ik_val)
            if "FK_limb_follow" in keys:
                setp(pb, "FK_limb_follow", 1.0)     # FK limbs follow root rotation -> world isolated
            if "neck_follow" in keys:
                setp(pb, "neck_follow", 0.0)
            if "head_follow" in keys:
                setp(pb, "head_follow", 0.0)
            if "eyes_follow" in keys:
                setp(pb, "eyes_follow", 1.0)
            if "finger_curve" in keys:
                setp(pb, "finger_curve", 0.0)

    # ------------------------------------------------------------------ mode isolation
    def _clear_bone_pose(self, pb):
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        self.quat_filter.q_state.pop(pb.name, None)
        self.last_seen.pop(pb.name, None)

    def _finger_bones(self, info, side):
        out = []
        for f in FINGERS:
            out.extend(info["fingers"].get((side, f), ()))
        return out

    def _enforce_mode_isolation(self, arm_obj, info, settings):
        mode = getattr(settings, "tracking_mode", "FULL")
        bones = info["bones"]
        pbs = arm_obj.pose.bones

        do_upper = (mode in ("FULL", "UPPER")) and settings.track_body
        do_lower = (mode == "FULL") and settings.track_body and (not getattr(settings, "upper_body_only", False))
        do_hands = (mode in ("FULL", "UPPER", "HANDS")) and settings.track_hands
        do_face = (mode in ("FULL", "UPPER", "FACE")) and settings.track_face
        do_root = do_lower and settings.root_motion

        tb = bones.get("torso")
        if not do_root and tb and tb in pbs and pbs[tb].location.length_squared > 0.0:
            pbs[tb].location = (0.0, 0.0, 0.0)

        sig = (mode, do_upper, do_lower, do_hands, do_face, do_root, arm_obj.name)
        if sig != self.last_mode:
            self.last_mode = sig
            self.quat_filter.reset()
            if not do_lower:
                for role in LOWER_BODY_ROLES:
                    b = bones.get(role)
                    if b and b in pbs:
                        self._clear_bone_pose(pbs[b])
            if not do_upper:
                for role in UPPER_BODY_ROLES:
                    b = bones.get(role)
                    if b and b in pbs:
                        self._clear_bone_pose(pbs[b])
            if not do_hands:
                for side in ("L", "R"):
                    b = bones.get(f"hand_fk_{side}")
                    if b and b in pbs and not do_upper:
                        self._clear_bone_pose(pbs[b])
                    for fb in self._finger_bones(info, side):
                        self._clear_bone_pose(pbs[fb])
                    for f in FINGERS:
                        m = pbs.get(f"{f}.01_master.{side}")
                        if m:
                            self._clear_bone_pose(m)
            if not do_face:
                for fname in FACE_BONE_NAMES:
                    if fname in pbs:
                        self._clear_bone_pose(pbs[fname])
                if not do_upper:
                    for role in ("neck", "head"):
                        b = bones.get(role)
                        if b and b in pbs:
                            self._clear_bone_pose(pbs[b])
            # Reset Rigify finger masters once so their scale-curl driver never fights the phalanges
            if do_hands:
                for side in ("L", "R"):
                    for f in FINGERS:
                        m = pbs.get(f"{f}.01_master.{side}")
                        if m:
                            self._clear_bone_pose(m)
        return do_upper, do_lower, do_hands, do_face, do_root

    # ------------------------------------------------------------------ hierarchy-aware transforms
    def _rest3(self, info, name):
        return info["rest3"][name]

    def _bone_world(self, arm_obj, info, pb, depth=0):
        """Best estimate of pose bone `pb`'s current armature-space 3x3 rotation."""
        name = pb.name
        w = self.posed_world.get(name)
        if w is not None:
            return w
        w = self._world_memo.get(name)
        if w is not None:
            return w
        opaque = False
        for c in pb.constraints:
            if not c.mute and c.influence > 1e-4 and c.type not in _ROT_TRANSPARENT:
                opaque = True
                break
        par = pb.parent
        if opaque or depth > 48 or (par is not None and not pb.bone.use_inherit_rotation):
            w = pb.matrix.to_3x3().normalized()
        elif par is None:
            w = info["rest3"][name] @ pb.matrix_basis.to_3x3().normalized()
        else:
            pw = self._bone_world(arm_obj, info, par, depth + 1)
            rr = info["rest3"]
            w = pw @ (rr[par.name].transposed() @ rr[name]) @ pb.matrix_basis.to_3x3().normalized()
        self._world_memo[name] = w
        return w

    def _parent_frame(self, arm_obj, info, pb):
        """Armature-space 3x3 the bone would have with an identity basis (its 'rest under current parent')."""
        rr = info["rest3"]
        par = pb.parent
        if par is None or not pb.bone.use_inherit_rotation:
            return rr[pb.name]
        pw = self._bone_world(arm_obj, info, par)
        return pw @ (rr[par.name].transposed() @ rr[pb.name])

    def _set_world(self, arm_obj, info, bname, target3, t, influence=1.0, part="body",
                   deadzone=0.012, limit=None, record=True):
        """Pose `bname` so its armature-space rotation becomes `target3`."""
        pbs = arm_obj.pose.bones
        if not bname or bname not in pbs:
            return None
        pb = pbs[bname]
        pf = self._parent_frame(arm_obj, info, pb)
        q = (pf.transposed() @ target3).to_quaternion().normalized()
        if limit is not None:
            q = limit(q)
        if influence < 0.999:
            q = _ID_Q.slerp(q, max(0.0, influence))
        mc, beta = self._qf_params[part]
        q = self.quat_filter.filter(bname, q, t, min_cutoff=mc, beta=beta,
                                    deadzone_rad=deadzone * self._dz_scale.get(part, 1.0))
        self._apply_quat(pb, q)
        self.posed_world[bname] = pf @ q.to_matrix()
        self._world_memo.clear()
        if record:
            self.last_seen[bname] = t
            self.touched.add(bname)
        return q

    def _set_local(self, arm_obj, bname, q, t, part="hands", deadzone=0.01):
        pbs = arm_obj.pose.bones
        if not bname or bname not in pbs:
            return
        mc, beta = self._qf_params[part]
        q = self.quat_filter.filter(bname, q, t, min_cutoff=mc, beta=beta,
                                    deadzone_rad=deadzone * self._dz_scale.get(part, 1.0))
        self._apply_quat(pbs[bname], q)
        self.last_seen[bname] = t
        self.touched.add(bname)
        self._world_memo.clear()

    def _hold_or_relax(self, arm_obj, bname, t, settings):
        """Lost tracking: hold the last pose for a moment, then ease back to rest (never snap/drag)."""
        if not bname or bname not in arm_obj.pose.bones:
            return
        prev = self.quat_filter.q_state.get(bname)
        if prev is None:
            return
        seen = self.last_seen.get(bname, t)
        if t - seen < settings.lost_hold_time or not settings.lost_relax:
            return
        q = prev.slerp(_ID_Q, 0.06)
        self.quat_filter.q_state[bname] = q
        self.quat_filter.t_state[bname] = t
        self._apply_quat(arm_obj.pose.bones[bname], q)
        self.touched.add(bname)
        self._world_memo.clear()

    def _set_location_world(self, arm_obj, info, bname, target_head, influence=1.0):
        """Move pose bone so its head lands on `target_head` (armature space)."""
        pbs = arm_obj.pose.bones
        if not bname or bname not in pbs:
            return
        pb = pbs[bname]
        b = pb.bone
        if pb.parent is not None:
            pm = pb.parent.matrix @ (pb.parent.bone.matrix_local.inverted_safe() @ b.matrix_local)
        else:
            pm = b.matrix_local
        rest_head = pm.to_translation()
        delta = (target_head - rest_head) * influence
        pb.location = pm.to_3x3().normalized().transposed() @ delta
        self.touched_loc.add(bname)

    @staticmethod
    def _apply_quat(pb, q):
        if pb.rotation_mode == "QUATERNION":
            if pb.rotation_quaternion.dot(q) < 0.0:
                q = Quaternion((-q.w, -q.x, -q.y, -q.z))
            pb.rotation_quaternion = q
        elif pb.rotation_mode == "AXIS_ANGLE":
            axis, angle = q.to_axis_angle()
            pb.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
        else:
            pb.rotation_euler = q.to_euler(pb.rotation_mode, pb.rotation_euler)

    # ------------------------------------------------------------------ entry point
    @staticmethod
    def _smooth_params(s):
        """Map a 0..1 smoothing amount to One-Euro (min_cutoff Hz, beta, deadzone scale).

        0 = raw (filter bypassed).  Small values only damp sub-degree sensor noise while
        the high beta keeps fast motion lag-free; large values trade latency for smoothness.
        """
        s = max(0.0, min(0.99, s))
        if s < 0.01:
            return None, 0.0, 0.0
        k = (1.0 - s) ** 2
        return 0.4 + 12.0 * k, 0.05 + 1.5 * k, min(1.0, s * 2.0)

    def apply_frame(self, arm_obj, frame, settings):
        info = self._info(arm_obj)
        bones = info["bones"]
        t = float(frame.get("t", 0.0)) * 0.001
        self.touched = set()
        self.touched_loc = set()
        self._last_shape_values = {}

        mb, bb, db = self._smooth_params(settings.smooth_body)
        mh, bh, dh = self._smooth_params(settings.smooth_hands)
        mf, bf, df = self._smooth_params(settings.smooth_face)
        for flt, base_dz in ((self.f_pose_w, 0.004), (self.f_pose_s, 0.003)):
            flt.min_cutoff, flt.beta, flt.deadzone = mb, bb, base_dz * db
        for flt in (self.f_hand_l, self.f_hand_r):
            flt.min_cutoff, flt.beta, flt.deadzone = mh, bh, 0.0015 * dh
        for flt, base_dz in ((self.f_face_m, 0.002), (self.f_face_b, 0.008)):
            flt.min_cutoff, flt.beta, flt.deadzone = mf, bf, base_dz * df
        # Landmarks are filtered once (above).  The per-bone quaternion stage only applies the
        # stationary deadzone, scaled by the smoothing amount, so it never adds lag on motion.
        self._qf_params = {"body": (None, 0.0), "hands": (None, 0.0), "face": (None, 0.0)}
        self._dz_scale = {"body": db, "hands": dh, "face": df}

        if frame.get("calibrate"):
            self.calibrate_next()

        mode = getattr(settings, "tracking_mode", "FULL")
        self.configure_rig_switches(arm_obj, settings.limb_mode, mode)
        do_upper, do_lower, do_hands, do_face, do_root = self._enforce_mode_isolation(arm_obj, info, settings)
        self.posed_world.clear()
        self._world_memo.clear()

        mirror = settings.mirror
        influence = settings.influence
        self.stats = {"body": False, "hands": "", "face": False}

        pose = frame.get("pose")
        hands = frame.get("hands") if do_hands else None
        hand_sides = set()
        if hands:
            for side_key in ("L", "R"):
                raw = hands.get(side_key)
                if raw and len(raw) >= 63:
                    hand_sides.add(("R" if side_key == "L" else "L") if mirror else side_key)

        if pose and (do_upper or do_lower):
            self._solve_body(arm_obj, info, bones, pose, t, mirror, influence, settings,
                             do_upper=do_upper, do_lower=do_lower, do_root=do_root, do_face=do_face,
                             hand_sides=hand_sides)
            self.stats["body"] = True
        else:
            self._last_chest_rot = Matrix.Identity(3)

        face = frame.get("face")
        if face and do_face:
            self._solve_face(arm_obj, info, bones, face, t, mirror, influence, settings)
            self.stats["face"] = True

        if hands:
            self._solve_hands(arm_obj, info, bones, hands, frame.get("hs") or {}, t, mirror, influence, settings,
                              arms_free=(mode == "HANDS" or not do_upper))
        elif do_hands:
            for side in ("L", "R"):
                for fb in self._finger_bones(info, side):
                    self._hold_or_relax(arm_obj, fb, t, settings)

    # ------------------------------------------------------------------ calibration helpers
    def _update_cam_corr(self, chest_x, spine_up, full):
        """Camera correction = yaw (+ pitch) that makes the calibrated torso face the rig square-on."""
        yaw = math.atan2(chest_x.y, chest_x.x)
        c_yaw = Matrix.Rotation(-yaw, 3, "Z")
        corr = c_yaw
        if full:
            up = c_yaw @ spine_up
            pitch = math.atan2(up.y, up.z)
            corr = Matrix.Rotation(pitch, 3, "X") @ c_yaw
        self.cam_corr = corr

    # ------------------------------------------------------------------ arm / leg hinge solver
    def _solve_hinge_chain(self, arm_obj, info, upper, lower, u_dir, l_dir, t, influence, bend_dir,
                           deadzone=0.014, is_leg=False):
        """Pose a 2-bone hinge chain (upper arm/forearm or thigh/shin) from two live directions."""
        rr = info["rest3"]
        if upper not in rr or lower not in rr:
            return None
        ru = rr[upper].col[1].xyz
        rl = rr[lower].col[1].xyz
        h0 = ru.cross(rl)
        fallback = ru.cross(bend_dir)
        if fallback.length_squared < 1e-6:
            fallback = rr[upper].col[0].xyz.copy()
        fallback.normalize()
        if h0.length > 0.05 and h0.normalized().dot(fallback) > -0.2:
            h0.normalize()
        else:
            h0 = fallback

        u = u_dir.normalized()
        l = l_dir.normalized()
        swing_m = swing_rot(ru, u)
        h_swing = swing_m @ h0
        live_h = u.cross(l)
        bend = math.acos(max(-1.0, min(1.0, u.dot(l))))
        w = smoothstep(0.16, 0.45, bend) if live_h.length > 1e-4 else 0.0

        if w > 0.0:
            live_h.normalize()
            # Knees have limited femoral twist and cannot bend forward; arms can externally rotate > 90 deg
            if is_leg and live_h.dot(h_swing) < -0.35:
                l = u.copy()
                w = 0.0
        if w > 0.0:
            # Clamp axial twist relative to pure swing (wider for shoulder ball-and-socket than hip)
            max_tw = 1.35 if is_leg else 2.25
            ang = math.atan2(u.dot(h_swing.cross(live_h)), max(-1.0, min(1.0, h_swing.dot(live_h))))
            ang = max(-max_tw, min(max_tw, ang))
            h_use = Quaternion(u, ang) @ h_swing
            full_m = align_rot(ru, h0, u, h_use)
            q = swing_m.to_quaternion().slerp(full_m.to_quaternion(), w)
            up_m = q.to_matrix()
        else:
            # When straight, smoothly carry the previous hinge axis if available to avoid twist pop
            prev_h = self._last_hinge.get(upper)
            if prev_h is not None:
                proj = prev_h - u * prev_h.dot(u)
                if proj.length_squared > 1e-4:
                    proj.normalize()
                    ang = math.atan2(u.dot(h_swing.cross(proj)), max(-1.0, min(1.0, h_swing.dot(proj))))
                    max_tw = 1.35 if is_leg else 2.25
                    ang = max(-max_tw, min(max_tw, ang))
                    h_carry = Quaternion(u, ang * 0.5) @ h_swing
                    up_m = align_rot(ru, h0, u, h_carry)
                else:
                    up_m = swing_m
            else:
                up_m = swing_m

        up_target = up_m @ rr[upper]
        self._set_world(arm_obj, info, upper, up_target, t, influence, "body", deadzone)
        posed_up = self.posed_world.get(upper, up_target)
        h_post = (posed_up @ rr[upper].transposed()) @ h0
        self._last_hinge[upper] = h_post.copy()

        # lower bone: shares the hinge axis -> no twist artifacts at the elbow/knee
        if (u.cross(l)).dot(h_post) < -0.05 and bend > 0.12:
            l = u.copy()
        lo_m = align_rot(rl, h0, l, h_post)
        self._set_world(arm_obj, info, lower, lo_m @ rr[lower], t, influence, "body", deadzone)
        return h0, h_post

    # ------------------------------------------------------------------ 1. Body
    def _solve_body(self, arm_obj, info, bones, pose, t, mirror, influence, settings,
                    do_upper=True, do_lower=True, do_root=False, do_face=True, hand_sides=None):
        hand_sides = hand_sides or set()
        raw_w = pose.get("w")
        raw_s = pose.get("s")
        vis = pose.get("v") or [1.0] * 33
        if not raw_w or len(raw_w) < 99:
            return
        fw = self.f_pose_w(raw_w, t)
        fs = self.f_pose_s(raw_s, t) if (raw_s and len(raw_s) >= 99) else None

        idx_map = list(range(33))
        if mirror:
            for a, b in _SWAP_PAIRS:
                idx_map[a], idx_map[b] = b, a

        depth = settings.depth_trust
        W = [None] * 33
        V = [0.0] * 33
        for i in range(33):
            src = idx_map[i]
            W[i] = mp_to_blender_vec(fw[src * 3: src * 3 + 3], mirror, depth)
            V[i] = float(vis[src]) if src < len(vis) else 1.0

        pbs = arm_obj.pose.bones
        rr = info["rest3"]
        body_rest = info["body_rest"]
        hips_vis = V[23] > 0.5 and V[24] > 0.5
        sh_vis = V[11] > 0.5 and V[12] > 0.5

        if getattr(settings, "auto_level", True):
            self._update_level(W, V, t)
            W = [self.level @ p for p in W]

        # ---- calibration (camera yaw/pitch) ----
        if sh_vis and self._calib_body:
            sh_vec = W[11] - W[12]
            if sh_vec.length_squared > 1e-6:
                hm = 0.5 * (W[23] + W[24])
                up_raw = (0.5 * (W[11] + W[12]) - hm) if (V[23] > 0.3 and V[24] > 0.3) else _UP.copy()
                up_raw = clamp_direction_to_cone(up_raw, _UP, 0.9)
                self._update_cam_corr(sh_vec.normalized(), up_raw.normalized(), self._calib_full)
                self.calib_clav = {}
                self._calib_body = False

        # Map calibrated Blender-world landmarks into the rig's armature-local space
        # (handles Mixamo FBX +90 deg X object rotation, Y-up rigs, and rotated armatures).
        C = self.cam_corr
        W = [body_rest @ (C @ p) for p in W]
        arm_left = body_rest.col[0].xyz
        arm_up = body_rest.col[2].xyz
        arm_down = -arm_up
        self._body_W, self._body_V, self._body_t = W, V, t

        # ---- proportional joint spacing ----
        # MediaPipe places its hip landmarks wider than a rig's hip joints.  Copying limb directions
        # from those points makes knees and feet converge and cross.  The landmark hip / shoulder
        # spacing is rescaled to the rig's own proportions (relative to limb length), so knees, feet
        # and hands land where the actor's are relative to the body.
        HJ = {23: W[23], 24: W[24], 11: W[11], 12: W[12]}
        if getattr(settings, "proportion_fix", True):
            for key, a, b, chain_a, chain_b, ratio in (
                    ("hip", 23, 24, (23, 25, 27), (24, 26, 28), info.get("hip_ratio")),
                    ("sh", 11, 12, (11, 13, 15), (12, 14, 16), info.get("sh_ratio"))):
                if not ratio:
                    continue
                if min(V[i] for i in chain_a + chain_b) > 0.6:
                    lm_len = 0.5 * sum((W[c[k + 1]] - W[c[k]]).length for c in (chain_a, chain_b) for k in (0, 1))
                    width = (W[a] - W[b]).length
                    if lm_len > 1e-4 and width > 1e-4:
                        target = max(0.55, min(1.2, ratio * lm_len / width))
                        self._prop[key] += (target - self._prop[key]) * 0.1
                sc = self._prop[key]
                mid, half = 0.5 * (W[a] + W[b]), 0.5 * (W[a] - W[b])
                HJ[a], HJ[b] = mid + half * sc, mid - half * sc

        sh_l, sh_r = W[11], W[12]
        hip_l, hip_r = W[23], W[24]
        sh_mid = 0.5 * (sh_l + sh_r)
        hip_mid = 0.5 * (hip_l + hip_r)

        torso_b = bones.get("torso")
        D_p = Matrix.Identity(3)
        D_c = Matrix.Identity(3)

        if sh_vis:
            sh_vec = sh_l - sh_r
            if hips_vis and do_lower:
                hip_vec = hip_l - hip_r
                spine_up = clamp_direction_to_cone(sh_mid - hip_mid, arm_up, 0.75)
            else:
                hip_vec = arm_left.copy()
                lean_src = (sh_mid - hip_mid) if (V[23] > 0.25 and V[24] > 0.25) else arm_up.copy()
                spine_up = clamp_direction_to_cone(lean_src, arm_up, 0.40)

            pf = frame_from(spine_up, hip_vec)
            cf = frame_from(spine_up, sh_vec)
            if pf is not None and cf is not None:
                # frame_from gives Y=up; convert to body frame (X lateral, Y back, Z up)
                def body_frame(f):
                    x = f.col[0].xyz
                    z = f.col[1].xyz
                    return Matrix((x, z.cross(x).normalized(), z)).transposed()
                D_p_full = body_frame(pf) @ body_rest.transposed()
                D_c = body_frame(cf) @ body_rest.transposed()

                if do_lower and hips_vis and torso_b in rr:
                    D_p = _ID_Q.slerp(D_p_full.to_quaternion(), settings.hip_strength).to_matrix()
                    self._set_world(arm_obj, info, torso_b, D_p @ rr[torso_b], t, influence, "body", 0.016)
                elif torso_b in rr:
                    self._set_world(arm_obj, info, torso_b, rr[torso_b], t, influence, "body", 0.0, record=False)

                # spine twist / lean distributed over FK spine (or chest when no FK spine exists)
                D_rel_q = (D_p.transposed() @ D_c).to_quaternion()
                D_rel_q = _ID_Q.slerp(D_rel_q, settings.spine_strength)
                spine = [(bones.get(k), w) for k, w in (("spine1", 0.30), ("spine2", 0.65), ("spine3", 1.0))]
                spine = [(n, w) for n, w in spine if n and n in rr]
                if spine:
                    for n, w in spine:
                        tgt = D_p @ _ID_Q.slerp(D_rel_q, w).to_matrix() @ rr[n]
                        self._set_world(arm_obj, info, n, tgt, t, influence, "body", 0.008)
                else:
                    ch = bones.get("chest")
                    if ch and ch in rr:
                        self._set_world(arm_obj, info, ch, D_p @ D_rel_q.to_matrix() @ rr[ch], t, influence, "body", 0.01)
                D_c = D_p @ D_rel_q.to_matrix()
        self._last_chest_rot = D_c

        # ---- root translation ----
        if do_root and fs and torso_b:
            ankles_vis = V[23] > 0.65 and V[24] > 0.65 and V[27] > 0.6 and V[28] > 0.6
            if ankles_vis:
                s_l, s_r = idx_map[23], idx_map[24]
                sx = 0.5 * (fs[s_l * 3] + fs[s_r * 3])
                sy = 0.5 * (fs[s_l * 3 + 1] + fs[s_r * 3 + 1])
                a_l, a_r = idx_map[27], idx_map[28]
                ay = 0.5 * (fs[a_l * 3 + 1] + fs[a_r * 3 + 1])
                size = max(0.05, abs(ay - sy))
                if self.calib_root_scr is None or self._calib_root:
                    self.calib_root_scr = (sx, sy, size)
                    self._calib_root = False
                cx0, cy0, size0 = self.calib_root_scr
                dx = sx - cx0
                dy = sy - cy0
                ds = size0 / size - 1.0
                dx = 0.0 if abs(dx) < 0.01 else dx
                dy = 0.0 if abs(dy) < 0.01 else dy
                ds = 0.0 if abs(ds) < 0.03 else ds
                scale = info["leg_len"] * 2.2 * settings.root_scale
                max_depth = info["leg_len"] * 1.6
                world_off = Vector((
                    dx * (-1.0 if mirror else 1.0) * scale,
                    max(-max_depth, min(max_depth, ds * info["leg_len"] * 1.8 * settings.root_scale)),
                    -dy * scale,
                ))
                if settings.floor_clamp:
                    world_off.z = max(-info["leg_len"] * 0.6, min(info["leg_len"] * 0.8, world_off.z))
                tgt = info["torso_head"] + body_rest @ world_off
                self._set_location_world(arm_obj, info, torso_b, tgt, influence)

        # ---- head fallback from pose (no face tracker / face lost) ----
        if do_upper and (not do_face or not pose.get("has_face")) and V[7] > 0.5 and V[8] > 0.5 and V[0] > 0.5:
            ear_mid = 0.5 * (W[7] + W[8])
            hf = frame_from(W[0] - ear_mid, W[7] - W[8])          # Y=forward, X=lateral
            if hf is not None:
                if self._calib_head:
                    self.calib_head_frame = hf.copy()
                    self._calib_head = False
                elif self.calib_head_frame is None:
                    # Anatomical neutral ear->nose frame (nose sits ~10 deg below ear line when looking level)
                    arm_fwd = body_rest @ _FWD
                    self.calib_head_frame = frame_from((arm_fwd - arm_up * 0.18).normalized(), arm_left) or hf.copy()
                D_h = hf @ self.calib_head_frame.transposed()
                D_h = _ID_Q.slerp(D_h.to_quaternion(), 0.9)
                D_h = limit_quat_angle(D_h, 1.2)
                neck, head = bones.get("neck"), bones.get("head")
                if neck in rr:
                    self._set_world(arm_obj, info, neck, D_c @ _ID_Q.slerp((D_c.transposed() @ D_h.to_matrix()).to_quaternion(), 0.35).to_matrix() @ rr[neck], t, influence, "body")
                if head in rr:
                    self._set_world(arm_obj, info, head, D_h.to_matrix() @ rr[head], t, influence, "body")

        # ---- clavicles (relative shrug vs calibration) ----
        if do_upper and sh_vis and settings.shoulder_strength > 0.0:
            for side, si in (("L", 11), ("R", 12)):
                b = bones.get(f"shoulder_{side}")
                if not b or b not in rr or V[si] < 0.6:
                    continue
                local = D_c.transposed() @ (W[si] - sh_mid)
                if local.length_squared < 1e-8:
                    continue
                local.normalize()
                if side not in self.calib_clav:
                    self.calib_clav[side] = local.copy()
                dq = self.calib_clav[side].rotation_difference(local)
                dq = limit_quat_angle(_ID_Q.slerp(dq, settings.shoulder_strength), 0.45)
                self._set_world(arm_obj, info, b, D_c @ dq.to_matrix() @ rr[b], t, influence, "body", 0.02)

        # ---- arms ----
        if do_upper:
            for side, i_sh, i_el, i_wr, i_in, i_pk in (("L", 11, 13, 15, 19, 17), ("R", 12, 14, 16, 20, 18)):
                u_name = bones.get(f"upper_arm_fk_{side}")
                f_name = bones.get(f"forearm_fk_{side}")
                h_name = bones.get(f"hand_fk_{side}")
                if V[i_sh] < 0.5 or V[i_el] < 0.5:
                    for n in (u_name, f_name, h_name):
                        self._hold_or_relax(arm_obj, n, t, settings)
                    continue
                u_dir = W[i_el] - HJ[i_sh]
                f_dir = (W[i_wr] - W[i_el]) if V[i_wr] >= 0.45 else u_dir.copy()
                if settings.limb_mode != "IK" and u_name and f_name:
                    self._solve_hinge_chain(arm_obj, info, u_name, f_name, u_dir, f_dir, t, influence,
                                            body_rest @ _FWD, deadzone=0.014)

                # wrist from pose (only if the 21-pt hand tracker isn't driving this side)
                pose_hand_tgt = None
                if side not in hand_sides and h_name in rr and V[i_wr] > 0.55 and V[i_in] > 0.55 and V[i_pk] > 0.55:
                    pr = info["palm_rest"].get(side)
                    live = frame_from(0.5 * (W[i_in] + W[i_pk]) - W[i_wr], W[i_in] - W[i_pk])
                    if pr is not None and live is not None:
                        pose_hand_tgt = live @ pr.transposed() @ rr[h_name]
                        self._set_hand_world(arm_obj, info, side, h_name, f_name, pose_hand_tgt, t, influence, settings)

                if settings.limb_mode == "IK" and V[i_wr] >= 0.5 and u_name in rr and f_name in rr:
                    ik_h = bones.get(f"hand_ik_{side}")
                    pole = bones.get(f"arm_pole_{side}")
                    if ik_h:
                        sh_pos = pbs[u_name].head.copy()
                        ul = arm_obj.data.bones[u_name].length
                        fl = arm_obj.data.bones[f_name].length
                        el = sh_pos + u_dir.normalized() * ul
                        wr = el + f_dir.normalized() * fl
                        self._set_location_world(arm_obj, info, ik_h, wr, influence)
                        if pose_hand_tgt is not None and ik_h in rr:
                            self._set_world(arm_obj, info, ik_h, pose_hand_tgt, t, influence, "hands", 0.015)
                        if pole:
                            pd = el - 0.5 * (sh_pos + wr)
                            if pd.length_squared < 1e-5:
                                pd = body_rest @ _BACK
                            self._set_location_world(arm_obj, info, pole, el + pd.normalized() * 0.35, influence)

        # ---- legs ----
        if do_lower:
            for side, i_hip, i_kn, i_an, i_hl, i_to in (("L", 23, 25, 27, 29, 31), ("R", 24, 26, 28, 30, 32)):
                th = bones.get(f"thigh_fk_{side}")
                sh = bones.get(f"shin_fk_{side}")
                ft = bones.get(f"foot_fk_{side}")
                if V[i_hip] < 0.55 or V[i_kn] < 0.55:
                    for n in (th, sh, ft):
                        self._hold_or_relax(arm_obj, n, t, settings)
                    continue
                # Accuracy-first: landmark directions are used as tracked.  Only a very wide sanity cone
                # remains (rejects impossible flips from a mis-detected frame, never limits real motion).
                t_dir = clamp_direction_to_cone(W[i_kn] - HJ[i_hip], arm_down, 2.5)
                if V[i_an] >= 0.5:
                    s_dir = clamp_direction_to_cone(W[i_an] - W[i_kn], arm_down, 2.7)
                else:
                    s_dir = t_dir

                hinges = None
                if settings.limb_mode == "FK" and th and sh:
                    hinges = self._solve_hinge_chain(arm_obj, info, th, sh, t_dir, s_dir, t, influence,
                                                     body_rest @ _BACK, deadzone=0.016, is_leg=True)
                if ft in rr and settings.limb_mode == "FK":
                    if V[i_an] >= 0.55 and V[i_to] >= 0.55:
                        # Use ankle -> toe (matches the rest Foot bone which runs ankle -> ball-of-foot,
                        # avoiding the +35 deg upward toe-cocking caused by horizontal heel -> toe).
                        foot_dir = W[i_to] - W[i_an]
                        if hinges is not None:
                            h0, h_post = hinges          # ankle hinge ~ parallel to the knee hinge
                        else:
                            h0 = h_post = arm_left
                        fm = align_rot(rr[ft].col[1].xyz, h0, foot_dir, h_post)
                        self._set_world(arm_obj, info, ft, fm @ rr[ft], t, influence, "body", 0.0,
                                        limit=lambda q: limit_quat_angle(q, 1.2))
                    else:
                        self._hold_or_relax(arm_obj, ft, t, settings)

                if settings.limb_mode in ("IK", "HYBRID") and th in rr and sh in rr and V[i_an] >= 0.55:
                    ik_f = bones.get(f"foot_ik_{side}")
                    pole = bones.get(f"leg_pole_{side}")
                    if ik_f:
                        hp = pbs[th].head.copy()
                        tl = arm_obj.data.bones[th].length
                        sl = arm_obj.data.bones[sh].length
                        kn = hp + t_dir * tl
                        an = kn + s_dir * sl
                        if settings.floor_clamp:
                            rest_z = arm_obj.data.bones[ik_f].head_local
                            dz = (an - rest_z).dot(arm_up)
                            if dz < 0.0:
                                an = an - arm_up * dz
                        self._set_location_world(arm_obj, info, ik_f, an, influence)
                        if pole:
                            self._set_location_world(arm_obj, info, pole, kn + (body_rest @ _FWD) * 0.55, influence)

    # ------------------------------------------------------------------ wrist with twist distribution + limits
    def _set_hand_world(self, arm_obj, info, side, h_name, f_name, target3, t, influence, settings):
        rr = info["rest3"]
        pbs = arm_obj.pose.bones
        if not h_name or h_name not in pbs:
            return
        pb = pbs[h_name]
        pf = self._parent_frame(arm_obj, info, pb)
        q_local = (pf.transposed() @ target3).to_quaternion().normalized()
        y = Vector((0.0, 1.0, 0.0))
        swing, twist = swing_twist(q_local, y)
        tw_ang = 2.0 * math.atan2(Vector((twist.x, twist.y, twist.z)).dot(y), twist.w)
        if tw_ang > math.pi:
            tw_ang -= 2.0 * math.pi
        elif tw_ang < -math.pi:
            tw_ang += 2.0 * math.pi

        share = settings.forearm_twist
        f_twisted = False
        if share > 0.0 and f_name and f_name in self.posed_world:
            # Clamp & smoothly filter forearm pronation/supination so it never snaps or oscillates
            tw_clamped = max(-1.55, min(1.55, tw_ang))
            prev_tw = self._forearm_twist.get(side, 0.0)
            tw_smooth = prev_tw + (1.0 - 0.65 * self._dz_scale.get("hands", 1.0)) * (tw_clamped - prev_tw)
            self._forearm_twist[side] = tw_smooth
            if abs(tw_smooth) > 0.015:
                fw = self.posed_world[f_name]
                axis = fw.col[1].xyz.normalized()
                fq = Quaternion(axis, tw_smooth * share)
                new_fw = fq.to_matrix() @ fw
                fpb = pbs[f_name]
                fpf = self._parent_frame(arm_obj, info, fpb)
                q_f = (fpf.transposed() @ new_fw).to_quaternion().normalized()
                self._apply_quat(fpb, q_f)
                self.posed_world[f_name] = fpf @ q_f.to_matrix()
                self._world_memo.clear()
                f_twisted = True
        if f_twisted:
            pf = self._parent_frame(arm_obj, info, pb)
            q_local = (pf.transposed() @ target3).to_quaternion().normalized()
            swing, twist = swing_twist(q_local, y)

        max_sw = math.radians(settings.wrist_limit)
        swing = limit_quat_angle(swing, max_sw)
        twist = limit_quat_angle(twist, 1.75)
        q = swing @ twist
        if influence < 0.999:
            q = _ID_Q.slerp(q, influence)
        mc, beta = self._qf_params["hands"]
        q = self.quat_filter.filter(h_name, q, t, min_cutoff=mc, beta=beta,
                                    deadzone_rad=0.01 * self._dz_scale.get("hands", 1.0))
        self._apply_quat(pb, q)
        self.posed_world[h_name] = pf @ q.to_matrix()
        self._world_memo.clear()
        self.last_seen[h_name] = t
        self.touched.add(h_name)
        if f_twisted:
            self.touched.add(f_name)

    # ------------------------------------------------------------------ 2. Face & Head
    def _solve_face(self, arm_obj, info, bones, face, t, mirror, influence, settings):
        mat = face.get("m")
        bs = face.get("b") or {}
        pbs = arm_obj.pose.bones
        rr = info["rest3"]

        if mat and len(mat) == 16:
            if self._calib_head:
                self.f_face_m.reset()
            fm = self.f_face_m(mat, t)
            m4 = Matrix((
                (fm[0], fm[4], fm[8], fm[12]),
                (fm[1], fm[5], fm[9], fm[13]),
                (fm[2], fm[6], fm[10], fm[14]),
                (fm[3], fm[7], fm[11], fm[15]),
            ))
            if abs(fm[12]) + abs(fm[13]) + abs(fm[14]) < 1e-6 and abs(fm[3]) + abs(fm[7]) + abs(fm[11]) > 1e-3:
                m4.transpose()
            r3 = m4.to_3x3().normalized()
            # Convert MediaPipe face rotation (X right, Y up, Z toward camera) into Blender armature space
            # (X right, Y away, Z up) — completely gimbal-free and bone-roll independent.
            R_b = _MP_FACE_TO_BL @ r3 @ _MP_FACE_TO_BL.transposed()
            if mirror:
                R_b = _MIRROR_X @ R_b @ _MIRROR_X
            if getattr(settings, "auto_level", True):
                R_b = self.level @ R_b

            if self._calib_head:
                self.calib_head_mat = R_b.copy()
                self._calib_head = False
            elif self.calib_head_mat is None:
                self.calib_head_mat = Matrix.Identity(3)
            D_h_q = (R_b @ self.calib_head_mat.transposed()).to_quaternion().normalized()
            D_h_q = limit_quat_angle(D_h_q, 1.25)
            body_rest = info["body_rest"]
            D_h = body_rest @ D_h_q.to_matrix() @ body_rest.transposed()

            head_name = bones.get("head")
            neck_name = bones.get("neck")
            ns = settings.neck_share
            D_c = self._last_chest_rot
            if neck_name and neck_name in rr:
                rel_nh = (D_c.transposed() @ D_h).to_quaternion().normalized()
                D_n = D_c @ _ID_Q.slerp(rel_nh, ns).to_matrix()
                self._set_world(arm_obj, info, neck_name, D_n @ rr[neck_name], t, influence, "face", 0.01)
            if head_name and head_name in rr:
                self._set_world(arm_obj, info, head_name, D_h @ rr[head_name], t, influence, "face", 0.008)

        if not bs:
            return

        keys = sorted(bs.keys())
        vals = self.f_face_b([float(bs[k]) for k in keys], t)
        B = dict(zip(keys, vals))
        gain = settings.face_gain

        def get_b(name_l, name_r=None):
            if not name_r:
                return min(1.0, B.get(name_l, 0.0) * gain) * influence
            return min(1.0, B.get(name_r if mirror else name_l, 0.0) * gain) * influence

        def setloc(pb, v):
            pb.location = v
            self.touched_loc.add(pb.name)

        jaw_name = bones.get("jaw")
        if jaw_name and jaw_name in pbs:
            jaw_open = max(0.0, get_b("jawOpen") - get_b("mouthClose") * 0.35)
            jaw_lr = get_b("jawLeft", "jawRight") - get_b("jawRight", "jawLeft")
            jaw_fwd = get_b("jawForward")
            jq = Quaternion(Vector((1, 0, 0)), jaw_open * 0.50) @ Quaternion(Vector((0, 0, 1)), jaw_lr * 0.22)
            self._apply_quat(pbs[jaw_name], jq)
            self.touched.add(jaw_name)
            setloc(pbs[jaw_name], Vector((jaw_lr * 0.012, -jaw_fwd * 0.014, 0.0)))

        for side, look_in, look_out, look_up, look_dn in (
            ("L", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft"),
            ("R", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight"),
        ):
            eb = pbs.get(f"eye.{side}")
            if eb:
                if mirror:
                    o = "Right" if side == "L" else "Left"
                    up = B.get("eyeLookUp" + o, 0.0) - B.get("eyeLookDown" + o, 0.0)
                    in_v = B.get("eyeLookIn" + o, 0.0)
                    out_v = B.get("eyeLookOut" + o, 0.0)
                else:
                    up = B.get(look_up, 0.0) - B.get(look_dn, 0.0)
                    in_v = B.get(look_in, 0.0)
                    out_v = B.get(look_out, 0.0)
                horiz = (out_v - in_v) * (1.0 if side == "L" else -1.0) * influence * settings.eye_gain
                up *= influence * settings.eye_gain
                # eye.L/R controls are look targets in front of the face: move in the face's X/Z plane
                r = rr.get(eb.name)
                world_off = Vector((horiz * 0.065, 0.0, up * 0.055))
                setloc(eb, (r.transposed() @ world_off) if r is not None else world_off)

        for side, blink_k, wide_k, squint_k in (
            ("L", "eyeBlinkLeft", "eyeWideLeft", "eyeSquintLeft"),
            ("R", "eyeBlinkRight", "eyeWideRight", "eyeSquintRight"),
        ):
            src_b = ("eyeBlinkRight" if side == "L" else "eyeBlinkLeft") if mirror else blink_k
            src_w = ("eyeWideRight" if side == "L" else "eyeWideLeft") if mirror else wide_k
            src_s = ("eyeSquintRight" if side == "L" else "eyeSquintLeft") if mirror else squint_k
            blink = min(1.0, B.get(src_b, 0.0) * settings.blink_gain) * influence
            wide = B.get(src_w, 0.0) * influence
            squint = B.get(src_s, 0.0) * influence
            for idx, arch in (("001", 0.75), ("002", 1.0), ("003", 0.75)):
                lt = pbs.get(f"lid.T.{side}.{idx}")
                lb = pbs.get(f"lid.B.{side}.{idx}")
                if lt:
                    setloc(lt, Vector((0.0, (-0.015 * blink + 0.006 * wide) * arch, 0.0)))
                if lb:
                    setloc(lb, Vector((0.0, (0.006 * blink + 0.006 * squint - 0.003 * wide) * arch, 0.0)))

        brow_dn_l = get_b("browDownLeft", "browDownRight")
        brow_dn_r = get_b("browDownRight", "browDownLeft")
        brow_in = get_b("browInnerUp")
        brow_out_l = get_b("browOuterUpLeft", "browOuterUpRight")
        brow_out_r = get_b("browOuterUpRight", "browOuterUpLeft")
        for side, dn, out_u, sign in (("L", brow_dn_l, brow_out_l, 1.0), ("R", brow_dn_r, brow_out_r, -1.0)):
            for idx, w_in, w_out in (("001", 0.15, 1.0), ("002", 0.55, 0.65), ("003", 1.0, 0.15)):
                dy = (brow_in * w_in + out_u * w_out - dn * 0.90) * 0.015
                dx = -sign * dn * w_in * 0.004
                bt = pbs.get(f"brow.T.{side}.{idx}")
                bb = pbs.get(f"brow.B.{side}.{idx}")
                if bt:
                    setloc(bt, Vector((dx, dy, 0.0)))
                if bb:
                    setloc(bb, Vector((dx * 0.6, dy * 0.65, 0.0)))

        smile_l = get_b("mouthSmileLeft", "mouthSmileRight")
        smile_r = get_b("mouthSmileRight", "mouthSmileLeft")
        frown_l = get_b("mouthFrownLeft", "mouthFrownRight")
        frown_r = get_b("mouthFrownRight", "mouthFrownLeft")
        stretch_l = get_b("mouthStretchLeft", "mouthStretchRight")
        stretch_r = get_b("mouthStretchRight", "mouthStretchLeft")
        up_l = get_b("mouthUpperUpLeft", "mouthUpperUpRight")
        up_r = get_b("mouthUpperUpRight", "mouthUpperUpLeft")
        dn_l = get_b("mouthLowerDownLeft", "mouthLowerDownRight")
        dn_r = get_b("mouthLowerDownRight", "mouthLowerDownLeft")
        pucker = get_b("mouthPucker")
        funnel = get_b("mouthFunnel")
        shrug_u = get_b("mouthShrugUpper")
        shrug_l = get_b("mouthShrugLower")
        roll_u = get_b("mouthRollUpper")
        roll_l = get_b("mouthRollLower")
        mouth_lr = get_b("mouthLeft", "mouthRight") - get_b("mouthRight", "mouthLeft")

        for side, sm, fr, st, sign in (("L", smile_l, frown_l, stretch_l, 1.0), ("R", smile_r, frown_r, stretch_r, -1.0)):
            lp = pbs.get(f"lips.{side}")
            if lp:
                setloc(lp, Vector((
                    sign * (sm * 0.011 + st * 0.008 - (pucker + funnel * 0.6) * 0.011) + mouth_lr * 0.008,
                    (sm * 0.011 - fr * 0.010),
                    -sm * 0.004 + pucker * 0.005,
                )))
        lip_t = pbs.get("lip.T")
        if lip_t:
            setloc(lip_t, Vector((mouth_lr * 0.006, (0.5 * (up_l + up_r) + shrug_u + funnel * 0.5 - roll_u * 0.6) * 0.010, (pucker + funnel) * 0.007)))
        lip_b = pbs.get("lip.B")
        if lip_b:
            setloc(lip_b, Vector((mouth_lr * 0.006, (-0.5 * (dn_l + dn_r) + shrug_l - funnel * 0.5 + roll_l * 0.6) * 0.011, (pucker + funnel) * 0.007)))
        for side, u_v, d_v, sign in (("L", up_l, dn_l, 1.0), ("R", up_r, dn_r, -1.0)):
            lt_s = pbs.get(f"lip.T.{side}.001")
            lb_s = pbs.get(f"lip.B.{side}.001")
            if lt_s:
                setloc(lt_s, Vector((-sign * pucker * 0.006, (u_v + shrug_u * 0.6) * 0.011, pucker * 0.005)))
            if lb_s:
                setloc(lb_s, Vector((-sign * pucker * 0.006, (-d_v + shrug_l * 0.5) * 0.011, pucker * 0.005)))

        puff = get_b("cheekPuff")
        c_sq_l = get_b("cheekSquintLeft", "cheekSquintRight")
        c_sq_r = get_b("cheekSquintRight", "cheekSquintLeft")
        sneer_l = get_b("noseSneerLeft", "noseSneerRight")
        sneer_r = get_b("noseSneerRight", "noseSneerLeft")
        for side, sq, sm, sn, sign in (("L", c_sq_l, smile_l, sneer_l, 1.0), ("R", c_sq_r, smile_r, sneer_r, -1.0)):
            ct = pbs.get(f"cheek.T.{side}.001")
            cb = pbs.get(f"cheek.B.{side}.001")
            ns = pbs.get(f"nose.{side}.001")
            if ct:
                setloc(ct, Vector((0.0, (sq * 0.7 + sm * 0.5) * 0.009, puff * 0.006)))
            if cb:
                setloc(cb, Vector((sign * puff * 0.010, sm * 0.006, puff * 0.010)))
            if ns:
                setloc(ns, Vector((sign * sn * 0.003, sn * 0.009, 0.0)))
        chin = pbs.get("chin")
        if chin:
            setloc(chin, Vector((0.0, (shrug_l - 0.5 * (dn_l + dn_r)) * 0.009, pucker * 0.004)))

        if settings.drive_shapekeys:
            self._last_shape_values = {}
            for obj in self._shape_targets(arm_obj):
                sk = obj.data.shape_keys
                if not sk:
                    continue
                kb = sk.key_blocks
                for k, val in B.items():
                    if mirror:   # same left/right convention as the face bones
                        if k.endswith("Left"):
                            k = k[:-4] + "Right"
                        elif k.endswith("Right"):
                            k = k[:-5] + "Left"
                    v = max(0.0, min(1.0, val * gain * influence))
                    for nm in (k, k[0].upper() + k[1:], k.lower()):
                        blk = kb.get(nm)
                        if blk is not None:
                            blk.value = v
                            self._last_shape_values[(obj.name, nm)] = v
                            break

    def _shape_targets(self, arm_obj):
        import time as _t
        ent = self._shape_meshes.get(arm_obj.name)
        now = _t.time()
        if ent is None or now - ent[0] > 3.0:
            import bpy
            objs = []
            for obj in bpy.data.objects:
                if obj.type != "MESH" or not obj.data.shape_keys:
                    continue
                if obj.parent is arm_obj or any(m.type == "ARMATURE" and m.object is arm_obj for m in obj.modifiers):
                    objs.append(obj.name)
            ent = (now, objs)
            self._shape_meshes[arm_obj.name] = ent
        import bpy
        return [bpy.data.objects[n] for n in ent[1] if n in bpy.data.objects]

    # ------------------------------------------------------------------ 3. Hands & Fingers
    def _solve_hands(self, arm_obj, info, bones, hands_data, hand_scr, t, mirror, influence, settings, arms_free=False):
        pbs = arm_obj.pose.bones
        rr = info["rest3"]
        C = self.cam_corr
        sides_seen = []

        for side_key in ("L", "R"):
            raw = hands_data.get(side_key)
            if not raw or len(raw) < 63:
                continue
            side = ("R" if side_key == "L" else "L") if mirror else side_key
            sides_seen.append(side)
            flt = self.f_hand_l if side == "L" else self.f_hand_r
            fh = flt(raw, t)
            body_rest = info["body_rest"]
            Lv = self.level if getattr(settings, "auto_level", True) else Matrix.Identity(3)
            P = [body_rest @ (C @ (Lv @ mp_to_blender_vec(fh[i * 3: i * 3 + 3], mirror))) for i in range(21)]
            # The hand model's own depth is unreliable relative to the body (it tilts small / distant
            # hands by 20-30 deg).  When the body tracker sees this hand, its wrist -> knuckles direction
            # sets where the hand points; the hand model still provides palm twist and every finger.
            BW, BV = self._body_W, self._body_V
            if getattr(settings, "hand_body_align", True) and BW is not None and self._body_t == t:
                i_wr, i_ix, i_pk = (15, 19, 17) if side == "L" else (16, 20, 18)
                if min(BV[i_wr], BV[i_ix], BV[i_pk]) > 0.5:
                    body_dir = 0.5 * (BW[i_ix] + BW[i_pk]) - BW[i_wr]
                    hand_dir = P[9] - P[0]
                    if body_dir.length_squared > 1e-10 and hand_dir.length_squared > 1e-10:
                        R_fix = hand_dir.rotation_difference(body_dir).to_matrix()
                        P = [R_fix @ q for q in P]

            live = frame_from(P[9] - P[0], P[5] - P[17])
            rest = info["palm_rest"].get(side)
            if live is None or rest is None:
                continue

            h_name = bones.get(f"hand_fk_{side}")
            f_name = bones.get(f"forearm_fk_{side}")
            u_name = bones.get(f"upper_arm_fk_{side}")

            # Hands-only: arms follow the hand (screen position) with analytic 2-bone IK
            if arms_free and settings.track_arms_with_hands and u_name in rr and f_name in rr:
                self._pose_free_arm(arm_obj, info, side, side_key, u_name, f_name, hand_scr.get(side_key), t, influence, mirror, settings)

            if h_name in rr:
                tgt = live @ rest.transposed() @ rr[h_name]
                self._set_hand_world(arm_obj, info, side, h_name, f_name, tgt, t, influence, settings)
                ik_h = bones.get(f"hand_ik_{side}")
                if settings.limb_mode == "IK" and ik_h in rr and not arms_free:
                    self._set_world(arm_obj, info, ik_h, tgt, t, influence, "hands", 0.01)

            # ---- fingers in hand-rest space ----
            M = rest @ live.transposed()                  # live vectors -> rig hand-rest space
            palm_n = rest.col[2].xyz * (-1.0 if side == "L" else 1.0)   # volar (palm-side) normal
            across = rest.col[0].xyz
            strength = settings.finger_strength
            for f in FINGERS:
                chain = info["fingers"].get((side, f))
                if not chain:
                    continue
                lms = FINGER_LMS[f]
                limits = FINGER_LIMITS[f]
                R_prev = Matrix.Identity(3)
                # Flexion hinge axis at the knuckle (thumb flexes across the palm toward the pinky).
                # It is carried down the chain with the parent rotation, so a deep curl past 90 deg
                # keeps bending the same way instead of flipping backwards.
                flex_dir = (palm_n - across * 0.5) if f == "thumb" else palm_n
                r0 = rr[chain[0]].col[1].xyz.normalized()
                axis0 = r0.cross(flex_dir)
                if axis0.length_squared < 1e-8:
                    axis0 = across.copy()
                axis0.normalize()
                for k in range(3):
                    bname = chain[k]
                    seg = M @ (P[lms[k + 1]] - P[lms[k]])
                    if seg.length_squared < 1e-12:
                        break
                    seg.normalize()
                    r_k = rr[bname].col[1].xyz
                    cur = (R_prev @ r_k).normalized()
                    fmin, fmax, spread = limits[k]
                    # decompose target into flexion (toward palm) + lateral spread relative to `cur`
                    p_hat = (R_prev @ axis0).cross(cur)
                    if p_hat.length_squared < 1e-8:
                        tgt = seg
                    else:
                        p_hat.normalize()
                        l_hat = cur.cross(p_hat)
                        a_c, a_p, a_l = seg.dot(cur), seg.dot(p_hat), seg.dot(l_hat)
                        flex = math.atan2(a_p, a_c)
                        lat = math.asin(max(-1.0, min(1.0, a_l)))
                        flex = max(fmin, min(fmax, flex * strength))
                        lat = max(-spread, min(spread, lat))
                        cl = math.cos(lat)
                        tgt = (cur * (math.cos(flex) * cl) + p_hat * (math.sin(flex) * cl) + l_hat * math.sin(lat)).normalized()
                    S = swing_rot(cur, tgt)
                    R_k = S @ R_prev
                    local = rr[bname].transposed() @ (R_prev.transposed() @ R_k) @ rr[bname]
                    q = local.to_quaternion().normalized()
                    if influence < 0.999:
                        q = _ID_Q.slerp(q, influence)
                    self._set_local(arm_obj, bname, q, t, "hands", 0.012)
                    R_prev = R_k

        self.stats["hands"] = "+".join(sides_seen)
        for side in ("L", "R"):
            if side not in sides_seen:
                for fb in self._finger_bones(info, side):
                    self._hold_or_relax(arm_obj, fb, t, settings)
                self._hold_or_relax(arm_obj, bones.get(f"hand_fk_{side}"), t, settings)
                if arms_free:
                    self._hold_or_relax(arm_obj, bones.get(f"upper_arm_fk_{side}"), t, settings)
                    self._hold_or_relax(arm_obj, bones.get(f"forearm_fk_{side}"), t, settings)

    def _pose_free_arm(self, arm_obj, info, side, side_key, u_name, f_name, scr, t, influence, mirror, settings):
        """Hands-only mode: place the wrist in front of the chest following the hand's screen position."""
        pbs = arm_obj.pose.bones
        bl = arm_obj.data.bones
        body_rest = info["body_rest"]
        lat_axis = body_rest.col[0].xyz
        arm_up = body_rest.col[2].xyz
        fwd = body_rest @ _FWD
        sgn = 1.0 if side == "L" else -1.0
        S = pbs[u_name].head.copy()
        la, lb = bl[u_name].length, bl[f_name].length
        reach = la + lb
        other = info["bones"].get(f"upper_arm_fk_{'R' if side == 'L' else 'L'}")
        center = 0.5 * (S + pbs[other].head) if other in pbs else S - lat_axis * sgn * 0.18
        if scr and len(scr) >= 2:
            sp = self.f_hand_sp[side_key]([float(scr[0]), float(scr[1])], t)
            lat = (0.5 - sp[0]) if mirror else (sp[0] - 0.5)
            vert = 0.5 - sp[1]
            tgt = center + lat_axis * (lat * 2.4 * reach) + fwd * (0.55 * reach) + arm_up * (vert * 1.8 * reach)
        else:
            tgt = center + lat_axis * (sgn * 0.12 * reach) + fwd * (0.55 * reach) - arm_up * (0.05 * reach)
        d = tgt - S
        if d.length > reach * 0.97:
            tgt = S + d.normalized() * reach * 0.97
        pole = lat_axis * (sgn * 0.5) - arm_up * 1.0 + (body_rest @ _BACK) * 0.4
        u_dir, f_dir = two_bone_ik(S, tgt, la, lb, pole)
        self._solve_hinge_chain(arm_obj, info, u_name, f_name, u_dir, f_dir, t, influence, fwd, deadzone=0.01)

    # ------------------------------------------------------------------ 4. Keyframes
    def insert_keyframes(self, arm_obj, frame_no, shapekeys=True):
        pbs = arm_obj.pose.bones
        n = 0
        for bname in self.touched:
            pb = pbs.get(bname)
            if not pb:
                continue
            if pb.rotation_mode == "QUATERNION":
                path = "rotation_quaternion"
            elif pb.rotation_mode == "AXIS_ANGLE":
                path = "rotation_axis_angle"
            else:
                path = "rotation_euler"
            try:
                pb.keyframe_insert(data_path=path, frame=frame_no, group=bname)
                n += 1
            except (RuntimeError, TypeError):
                pass
        for bname in self.touched_loc:
            pb = pbs.get(bname)
            if pb:
                try:
                    pb.keyframe_insert(data_path="location", frame=frame_no, group=bname)
                except (RuntimeError, TypeError):
                    pass
        if shapekeys and getattr(self, "_last_shape_values", None):
            import bpy
            for (oname, kname) in self._last_shape_values:
                obj = bpy.data.objects.get(oname)
                if obj and obj.data.shape_keys:
                    blk = obj.data.shape_keys.key_blocks.get(kname)
                    if blk is not None:
                        try:
                            blk.keyframe_insert("value", frame=frame_no)
                        except (RuntimeError, TypeError):
                            pass
        return n

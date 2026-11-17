"""Full-body + Hands + Face retargeting solver for Blender Rigify & MetaRigs.

Upgraded v2 Solver:
* 4 Exclusive Tracking Modes:
    - FULL  (Full Body + Hands + Face)
    - UPPER (Upper Body + Hands + Face — locks hips/legs in place for seated/desk capture!)
    - HANDS (Hands & Fingers Only — locks body & face, tracks wrists + 30 finger phalanges)
    - FACE  (Face & Head Only — locks body & hands, tracks 3D head/neck + 52 ARKit facial controls)
* Rigify True-Constraint Kinematics:
    - Respects `FK_limb_follow=1.0`, `neck_follow=1.0`, `head_follow=1.0` so arms, legs, and head
      do NOT double-rotate when the torso/spine moves!
    - Zeroes disabled channels automatically when switching modes so bones never stay "dragged".
    - Stationary Deadzone + Per-Bone Quaternion SLERP + Confidence Hold (prevents unmoved limbs
      or off-screen joints from drifting, snapping, or dragging the character).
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
    "arm_parent_L": "upper_arm_parent.L",
    "arm_parent_R": "upper_arm_parent.R",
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
    "leg_parent_L": "thigh_parent.L",
    "leg_parent_R": "thigh_parent.R",
}

METARIG_FALLBACK = {
    "torso": "spine",
    "hips": "pelvis.L",
    "chest": "spine.003",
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

# Finger bone names in Rigify / MetaRig: (bone_prefix, landmark_indices)
FINGER_MAP = [
    ("thumb",    [(1, 2), (2, 3), (3, 4)]),
    ("f_index",  [(5, 6), (6, 7), (7, 8)]),
    ("f_middle", [(9, 10), (10, 11), (11, 12)]),
    ("f_ring",   [(13, 14), (14, 15), (15, 16)]),
    ("f_pinky",  [(17, 18), (18, 19), (19, 20)]),
]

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


# ----------------------------------------------------------------------------- Coordinate Helpers

def mp_to_blender_vec(pt, mirror=True):
    """Convert MediaPipe metric coords (X right, Y down, Z away) to Blender (X right, Y back, Z up).

    * MediaPipe Z (depth from single camera) is noisy and foreshortened by ~35%; we attenuate raw Z
      jitter slightly and map `(x, z, -y)` which is a right-handed rotation (+90 deg around X).
    """
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    if mirror:
        x = -x
    return Vector((x, z, -y))


def swing_twist_matrix(rest_mat, target_y, twist_hint=None, rest_twist_axis="Z", max_twist_rad=1.05):
    """Rotate `rest_mat` (3x3) so its Y axis aligns with `target_y` (shortest swing),
    with a clamped, singularity-free twist around `target_y`.
    """
    ry = rest_mat.col[1].xyz.normalized()
    ty = target_y.normalized()
    if ty.length_squared < 1e-8:
        return rest_mat.copy()
    swing = ry.rotation_difference(ty).to_matrix()
    posed = swing @ rest_mat

    if twist_hint is not None and twist_hint.length_squared > 1e-4:
        proj = twist_hint - ty * twist_hint.dot(ty)
        # Only apply twist when the bend plane / normal is well-defined (not collinear with bone!)
        if proj.length > 0.18:
            proj.normalize()
            cur_axis = posed.col[0].xyz if rest_twist_axis == "X" else posed.col[2].xyz
            cur_proj = cur_axis - ty * cur_axis.dot(ty)
            if cur_proj.length_squared > 1e-6:
                cur_proj.normalize()
                angle = math.atan2(ty.dot(cur_proj.cross(proj)), max(-1.0, min(1.0, cur_proj.dot(proj))))
                angle = max(-max_twist_rad, min(max_twist_rad, angle))
                twist = Quaternion(ty, angle).to_matrix()
                posed = twist @ posed
    return posed


def clamp_direction_to_cone(vec, center_dir, max_angle_rad):
    """Prevent noisy camera landmarks from bending a bone into an impossible anatomical angle."""
    v = vec.normalized()
    c = center_dir.normalized()
    if v.length_squared < 1e-8 or c.length_squared < 1e-8:
        return c
    dot = max(-1.0, min(1.0, v.dot(c)))
    ang = math.acos(dot)
    if ang <= max_angle_rad:
        return v
    q = c.rotation_difference(v)
    axis, full_ang = q.to_axis_angle()
    return (Quaternion(axis, max_angle_rad) @ c).normalized()


# ----------------------------------------------------------------------------- Main Retargeting Engine

class RigifySolver:
    """Stateful retargeting engine with Mode Isolation, Deadzone Filtering, and Rigify Constraint Accuracy."""

    def __init__(self):
        self.quat_filter = BoneQuatFilter()
        self.reset_filters()
        self.calib_torso_rot = None
        self.calib_chest_rot = None
        self.calib_head_rot = None
        self.calib_root_scr = None
        self.rest_cache = {}          # rig_name -> dict of rest data
        self.posed_world = {}         # bone_name -> 3x3 armature-space rotation during current frame
        self.last_mode = None

    def reset_filters(self, min_cutoff=1.1, beta=0.22):
        # Deadzones suppress stationary camera jitter so unmoved limbs stay completely still
        self.f_pose_w = OneEuro(min_cutoff, beta, deadzone=0.005)
        self.f_pose_s = OneEuro(min_cutoff * 0.9, beta * 0.8, deadzone=0.004)
        self.f_hand_l = OneEuro(min_cutoff * 1.2, beta * 1.1, deadzone=0.003)
        self.f_hand_r = OneEuro(min_cutoff * 1.2, beta * 1.1, deadzone=0.003)
        self.f_face_m = OneEuro(min_cutoff * 1.1, beta, deadzone=0.002)
        self.f_face_b = OneEuro(min_cutoff * 1.3, beta * 1.2, deadzone=0.008)
        self.quat_filter.reset()

    def calibrate_next(self):
        self.calib_torso_rot = None
        self.calib_chest_rot = None
        self.calib_head_rot = None
        self.calib_root_scr = None

    # ------------------------------------------------------------------ Rig introspection & FK/IK switch
    def inspect_rig(self, arm_obj):
        """Detect whether `arm_obj` is a generated Rigify rig or a MetaRig, and cache bone rest data."""
        pbs = arm_obj.pose.bones
        is_rigify = "torso" in pbs and ("upper_arm_fk.L" in pbs or "hand_ik.L" in pbs)
        cmap = RIGIFY_CTRL if is_rigify else METARIG_FALLBACK
        bones = {}
        for role, bname in cmap.items():
            if bname in pbs:
                bones[role] = bname

        torso_b = arm_obj.data.bones.get(bones.get("torso", ""))
        thigh_b = arm_obj.data.bones.get(bones.get("thigh_fk_L", ""))
        shin_b = arm_obj.data.bones.get(bones.get("shin_fk_L", ""))
        leg_len = 0.95
        if thigh_b and shin_b:
            leg_len = (thigh_b.head_local - shin_b.tail_local).length
        torso_head = torso_b.head_local.copy() if torso_b else Vector((0.0, 0.0, 1.0))

        # Identify which bones have world-space rotation isolation in Rigify:
        # In Rigify, `MCH-upper_arm_parent.L/R`, `MCH-thigh_parent.L/R`, `MCH-ROT-neck`, `MCH-ROT-head`
        # isolate `upper_arm_fk.L/R`, `thigh_fk.L/R`, `neck`, `head` from parent rotation!
        world_isolated = set()
        if is_rigify:
            for role in ("upper_arm_fk_L", "upper_arm_fk_R", "thigh_fk_L", "thigh_fk_R", "neck", "head"):
                if role in bones:
                    world_isolated.add(bones[role])

        info = {
            "is_rigify": is_rigify,
            "bones": bones,
            "leg_len": max(0.3, leg_len),
            "torso_head": torso_head,
            "world_isolated": world_isolated,
        }
        self.rest_cache[arm_obj.name] = info
        return info

    def configure_rig_switches(self, arm_obj, limb_mode="FK", tracking_mode="FULL"):
        """Set Rigify custom properties so FK/IK and world-space limb isolation work accurately."""
        pbs = arm_obj.pose.bones
        arm_ik_val = 0.0 if (limb_mode == "IK" and tracking_mode in ("FULL", "UPPER")) else 1.0
        leg_ik_val = 0.0 if (limb_mode in ("IK", "HYBRID") and tracking_mode == "FULL") else 1.0

        for side in ("L", "R"):
            ap = pbs.get(f"upper_arm_parent.{side}")
            if ap:
                if "IK_FK" in ap:
                    ap["IK_FK"] = arm_ik_val
                # FK_limb_follow = 1.0 -> MCH-upper_arm_parent copies root world rotation (100% isolated from torso!)
                if "FK_limb_follow" in ap:
                    ap["FK_limb_follow"] = 1.0
            lp = pbs.get(f"thigh_parent.{side}")
            if lp:
                if "IK_FK" in lp:
                    lp["IK_FK"] = leg_ik_val
                if "FK_limb_follow" in lp:
                    lp["FK_limb_follow"] = 1.0

        torso = pbs.get("torso")
        if torso:
            # neck_follow = 0.0 and head_follow = 0.0 -> MCH-ROT-neck and MCH-ROT-head copy torso world rotation (isolated!)
            if "neck_follow" in torso:
                torso["neck_follow"] = 0.0
            if "head_follow" in torso:
                torso["head_follow"] = 0.0

        eyes = pbs.get("eyes")
        if eyes and "eyes_follow" in eyes:
            eyes["eyes_follow"] = 1.0

    # ------------------------------------------------------------------ Clean Channel Reset on Mode Switch
    def _clear_bone_pose(self, pb):
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        self.quat_filter.q_state.pop(pb.name, None)

    def _enforce_mode_isolation(self, arm_obj, info, settings):
        """Ensure bones outside the active tracking mode are cleanly reset to rest pose and never dragged."""
        mode = getattr(settings, "tracking_mode", "FULL")
        bones = info["bones"]
        pbs = arm_obj.pose.bones

        # Determine active sub-systems from preset mode + individual toggles
        do_upper_body = (mode in ("FULL", "UPPER")) and settings.track_body
        do_lower_body = (mode == "FULL") and settings.track_body and (not getattr(settings, "upper_body_only", False))
        do_hands = (mode in ("FULL", "UPPER", "HANDS")) and settings.track_hands
        do_face = (mode in ("FULL", "UPPER", "FACE")) and settings.track_face
        do_root_loc = do_lower_body and settings.root_motion

        # Always keep torso location at rest unless full-body root translation is explicitly enabled!
        torso_bname = bones.get("torso")
        if not do_root_loc and torso_bname and torso_bname in pbs:
            pbs[torso_bname].location = (0.0, 0.0, 0.0)

        # If mode or toggles changed, immediately reset deactivated bone groups so they don't stay stuck
        state_sig = (mode, do_upper_body, do_lower_body, do_hands, do_face, do_root_loc)
        if state_sig != self.last_mode:
            self.last_mode = state_sig
            if not do_lower_body:
                for role in LOWER_BODY_ROLES:
                    bname = bones.get(role)
                    if bname and bname in pbs:
                        self._clear_bone_pose(pbs[bname])
            if not do_upper_body:
                for role in UPPER_BODY_ROLES:
                    bname = bones.get(role)
                    if bname and bname in pbs:
                        self._clear_bone_pose(pbs[bname])
            if not do_hands:
                for side in ("L", "R"):
                    for role in (f"hand_fk_{side}",):
                        bname = bones.get(role)
                        if bname and bname in pbs and not do_upper_body:
                            self._clear_bone_pose(pbs[bname])
                    for prefix, _ in FINGER_MAP:
                        m_pb = pbs.get(f"{prefix}.01_master.{side}")
                        if m_pb:
                            self._clear_bone_pose(m_pb)
                        for seg in (1, 2, 3):
                            f_pb = pbs.get(f"{prefix}.0{seg}.{side}")
                            if f_pb:
                                self._clear_bone_pose(f_pb)
            if not do_face:
                for fname in FACE_BONE_NAMES:
                    if fname in pbs:
                        self._clear_bone_pose(pbs[fname])
                if not do_upper_body:
                    for role in ("neck", "head"):
                        bname = bones.get(role)
                        if bname and bname in pbs:
                            self._clear_bone_pose(pbs[bname])

        return do_upper_body, do_lower_body, do_hands, do_face, do_root_loc

    # ------------------------------------------------------------------ Hierarchy-aware bone transform setter
    def _reset_frame_transforms(self, arm_obj):
        self.posed_world.clear()
        for b in arm_obj.data.bones:
            self.posed_world[b.name] = b.matrix_local.to_3x3()

    def _set_bone_rotation_world(self, arm_obj, info, bname, target_rot_3x3, t, influence=1.0, deadzone_rad=0.014):
        """Set `pb.rotation_quaternion` / `rotation_euler` so the bone's 3x3 orientation in armature space
        becomes `target_rot_3x3`, properly accounting for Rigify's world-isolated MCH parents!
        """
        if not bname or bname not in arm_obj.pose.bones:
            return
        pb = arm_obj.pose.bones[bname]
        b = pb.bone
        rest_3 = b.matrix_local.to_3x3()

        # Critical Rigify fix:
        # In Rigify, `upper_arm_fk.L/R`, `thigh_fk.L/R`, `neck`, and `head` are parented to `MCH-*` bones
        # that have a `COPY_ROTATION (WORLD)` constraint targeting `root` or `torso` (rest orientation).
        # That means their parent stays in REST rotation in armature space even when the spine/shoulders rotate!
        if bname in info["world_isolated"] or not b.parent or not b.use_inherit_rotation:
            cur_parent_world_3 = rest_3
        else:
            # Find the nearest controlling parent whose posed rotation we track
            parent_b = b.parent
            # For `hand_fk.L` -> parent is `MCH-hand_fk.L` -> parent is `forearm_fk.L`
            # For `foot_fk.L` -> parent is `MCH-foot_fk.L` -> parent is `shin_fk.L`
            # For `f_index.02.L` -> parent is `MCH-f_index.02_drv.L` -> parent is `f_index.01.L`
            eff_parent = parent_b
            while eff_parent and eff_parent.name.startswith(("MCH-", "ORG-", "DEF-")) and eff_parent.parent:
                if eff_parent.name in self.posed_world and eff_parent.name not in info["world_isolated"]:
                    # Check if we explicitly posed this intermediate bone
                    pass
                eff_parent = eff_parent.parent
            p_name = eff_parent.name if eff_parent else parent_b.name
            parent_posed_3 = self.posed_world.get(p_name, arm_obj.data.bones[p_name].matrix_local.to_3x3())
            parent_rest_3 = arm_obj.data.bones[p_name].matrix_local.to_3x3()
            local_rest_3 = parent_rest_3.inverted_safe() @ rest_3
            cur_parent_world_3 = parent_posed_3 @ local_rest_3

        r_basis = cur_parent_world_3.inverted_safe() @ target_rot_3x3
        q_raw = r_basis.to_quaternion()
        if influence < 0.999:
            q_raw = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(q_raw, influence)

        # Per-bone quaternion SLERP + angular deadzone filter eliminates stationary jitter & dragging
        q_smooth = self.quat_filter.filter(
            bname,
            q_raw,
            t,
            min_cutoff=self.f_pose_w.min_cutoff,
            beta=self.f_pose_w.beta,
            deadzone_rad=deadzone_rad,
        )
        self._apply_quat(pb, q_smooth)

        # Record the actual posed world 3x3 for downstream children (e.g. upper_arm_fk -> forearm_fk -> hand_fk)
        self.posed_world[bname] = cur_parent_world_3 @ q_smooth.to_matrix()

    def _blend_bone_to_rest(self, arm_obj, bname, t, decay=0.12):
        """When a limb's camera visibility drops low, gently relax it toward rest instead of snapping or dragging."""
        if not bname or bname not in arm_obj.pose.bones:
            return
        pb = arm_obj.pose.bones[bname]
        prev = self.quat_filter.q_state.get(bname)
        if prev is None:
            return
        q_relax = prev.slerp(Quaternion((1.0, 0.0, 0.0, 0.0)), decay)
        self.quat_filter.q_state[bname] = q_relax
        self._apply_quat(pb, q_relax)

    def _set_bone_location_world(self, arm_obj, bname, target_head_world, influence=1.0):
        """Move `pb.location` so the bone's head in armature space reaches `target_head_world`."""
        if not bname or bname not in arm_obj.pose.bones:
            return
        pb = arm_obj.pose.bones[bname]
        b = pb.bone
        rest_head = b.head_local
        delta_world = (target_head_world - rest_head) * influence
        rest_3 = b.matrix_local.to_3x3()
        pb.location = rest_3.inverted_safe() @ delta_world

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
            pb.rotation_euler = q.to_euler(pb.rotation_mode)

    # ------------------------------------------------------------------ Frame application entry point
    def apply_frame(self, arm_obj, frame, settings):
        """Apply a decoded frame dict from the phone to `arm_obj`."""
        info = self.rest_cache.get(arm_obj.name) or self.inspect_rig(arm_obj)
        bones = info["bones"]
        t = float(frame.get("t", 0.0)) * 0.001

        # Update filter parameters dynamically from user settings
        smooth = max(0.01, min(0.99, settings.smoothing))
        min_cut = 0.35 + (1.0 - smooth) * 3.0
        beta = 0.04 + (1.0 - smooth) * 0.50
        for flt in (self.f_pose_w, self.f_pose_s, self.f_hand_l, self.f_hand_r, self.f_face_m, self.f_face_b):
            flt.min_cutoff = min_cut
            flt.beta = beta

        if frame.get("calibrate"):
            self.calibrate_next()

        mode = getattr(settings, "tracking_mode", "FULL")
        self.configure_rig_switches(arm_obj, settings.limb_mode, mode)
        do_upper, do_lower, do_hands, do_face, do_root_loc = self._enforce_mode_isolation(arm_obj, info, settings)
        self._reset_frame_transforms(arm_obj)

        mirror = settings.mirror
        influence = settings.influence

        # 1. Body Pose (33 landmarks) — supports Full Body or Upper-Body-Only
        pose = frame.get("pose")
        if pose and (do_upper or do_lower):
            self._solve_body(
                arm_obj, info, bones, pose, t, mirror, influence, settings,
                do_upper=do_upper, do_lower=do_lower, do_root_loc=do_root_loc, do_face=do_face,
                has_hand_packet=bool(frame.get("hands") and do_hands),
            )

        # 2. Face & Head (4x4 matrix + 52 ARKit blendshapes)
        face = frame.get("face")
        if face and do_face:
            self._solve_face(arm_obj, info, bones, face, t, mirror, influence, settings)

        # 3. Left & Right Hands (21 landmarks each)
        hands = frame.get("hands")
        if hands and do_hands:
            self._solve_hands(
                arm_obj, info, bones, hands, pose, t, mirror, influence,
                hands_only_mode=(mode == "HANDS" or not do_upper),
            )

        # 4. Live Recording / Keyframe Insertion
        if settings.recording:
            self._insert_keyframes(arm_obj, info, settings, do_upper, do_lower, do_hands, do_face)

    # ------------------------------------------------------------------ 1. Body Solver
    def _solve_body(self, arm_obj, info, bones, pose, t, mirror, influence, settings,
                    do_upper=True, do_lower=True, do_root_loc=False, do_face=True, has_hand_packet=False):
        raw_w = pose.get("w")
        raw_s = pose.get("s")
        vis = pose.get("v") or [1.0] * 33
        if not raw_w or len(raw_w) < 33 * 3:
            return

        fw = self.f_pose_w(raw_w, t)
        fs = self.f_pose_s(raw_s, t) if (raw_s and len(raw_s) >= 33 * 3) else None

        SWAP_PAIRS = [
            (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
            (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
        ]
        idx_map = list(range(33))
        if mirror:
            for a, b in SWAP_PAIRS:
                idx_map[a], idx_map[b] = b, a

        W = [None] * 33
        V = [0.0] * 33
        for i in range(33):
            src = idx_map[i]
            pt = fw[src * 3 : src * 3 + 3]
            # Dampen monocular Z depth noise (35% depth trust prevents torso/limbs from lunging forward/back)
            W[i] = mp_to_blender_vec((pt[0], pt[1], pt[2] * 0.65), mirror=mirror)
            V[i] = float(vis[src]) if src < len(vis) else 1.0

        # ---- Torso & Spine Orientation ----
        sh_l, sh_r = W[11], W[12]
        hip_l, hip_r = W[23], W[24]
        sh_mid = 0.5 * (sh_l + sh_r)
        hip_mid = 0.5 * (hip_l + hip_r)

        hips_visible = (V[23] > 0.5 and V[24] > 0.5)
        shoulders_visible = (V[11] > 0.5 and V[12] > 0.5)

        torso_bname = bones.get("torso")
        rel_pelvis = Matrix.Identity(3)
        rel_chest = Matrix.Identity(3)

        if shoulders_visible:
            sh_vec = (sh_l - sh_r).normalized()
            if hips_visible and do_lower:
                hip_vec = (hip_l - hip_r).normalized()
                spine_up = clamp_direction_to_cone((sh_mid - hip_mid), Vector((0.0, 0.0, 1.0)), 0.65)
            else:
                # Upper-body-only or hips occluded at desk: keep pelvis upright and derive lean from shoulders
                hip_vec = Vector((1.0, 0.0, 0.0))
                spine_up = clamp_direction_to_cone((sh_mid - hip_mid) if (V[23] > 0.25 and V[24] > 0.25) else Vector((0.0, 0.0, 1.0)),
                                                   Vector((0.0, 0.0, 1.0)), 0.35)

            pelvis_x = (hip_vec - spine_up * hip_vec.dot(spine_up)).normalized()
            pelvis_y = spine_up.cross(pelvis_x).normalized()
            pelvis_rot = Matrix(((pelvis_x.x, pelvis_y.x, spine_up.x),
                                 (pelvis_x.y, pelvis_y.y, spine_up.y),
                                 (pelvis_x.z, pelvis_y.z, spine_up.z)))

            chest_x = (sh_vec - spine_up * sh_vec.dot(spine_up)).normalized()
            chest_y = spine_up.cross(chest_x).normalized()
            chest_rot = Matrix(((chest_x.x, chest_y.x, spine_up.x),
                                (chest_x.y, chest_y.y, spine_up.y),
                                (chest_x.z, chest_y.z, spine_up.z)))

            if self.calib_torso_rot is None:
                self.calib_torso_rot = pelvis_rot.copy()
                self.calib_chest_rot = chest_rot.copy()

            rel_pelvis = pelvis_rot @ self.calib_torso_rot.inverted_safe()
            rel_chest = chest_rot @ self.calib_chest_rot.inverted_safe()

            # Only rotate the master `torso` bone when lower body is tracked and hips are clearly visible;
            # otherwise keep `torso` locked at rest so the character never looks "dragged" or tilted!
            if torso_bname and torso_bname in arm_obj.data.bones:
                rest_torso_3 = arm_obj.data.bones[torso_bname].matrix_local.to_3x3()
                if do_lower and hips_visible:
                    # Dampen pelvis tilt to 65% so single-camera hip jitter doesn't rock the whole body
                    q_pelvis = Quaternion().slerp(rel_pelvis.to_quaternion(), 0.65)
                    self._set_bone_rotation_world(arm_obj, info, torso_bname, q_pelvis.to_matrix() @ rest_torso_3, t, influence, deadzone_rad=0.018)
                else:
                    self._set_bone_rotation_world(arm_obj, info, torso_bname, rest_torso_3, t, influence)
                    rel_pelvis = Matrix.Identity(3)

            # Distribute upper-body twist/lean smoothly across spine_fk.001 / .002 / .003
            diff_q = (rel_pelvis.inverted_safe() @ rel_chest).to_quaternion()
            cum_q = Quaternion((1.0, 0.0, 0.0, 0.0))
            for sp_key, weight in (("spine1", 0.30), ("spine2", 0.35), ("spine3", 0.35)):
                sp_name = bones.get(sp_key)
                if sp_name and sp_name in arm_obj.data.bones:
                    sp_rest = arm_obj.data.bones[sp_name].matrix_local.to_3x3()
                    cum_q = cum_q @ Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(diff_q, weight)
                    self._set_bone_rotation_world(arm_obj, info, sp_name, rel_pelvis @ cum_q.to_matrix() @ sp_rest, t, influence, deadzone_rad=0.008)

            # Also drive the Rigify `chest` master control if present
            chest_bname = bones.get("chest")
            if chest_bname and chest_bname in arm_obj.data.bones:
                ch_rest = arm_obj.data.bones[chest_bname].matrix_local.to_3x3()
                ch_q = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(diff_q, 0.65)
                self._set_bone_rotation_world(arm_obj, info, chest_bname, rel_pelvis @ ch_q.to_matrix() @ ch_rest, t, influence, deadzone_rad=0.01)

        # ---- Root 3D Translation (ONLY when Full Body + Root Motion is enabled AND both ankles & hips are visible!) ----
        if do_root_loc and fs and torso_bname:
            ankles_visible = (V[23] > 0.65 and V[24] > 0.65 and V[27] > 0.60 and V[28] > 0.60)
            if ankles_visible:
                s_l, s_r = idx_map[23], idx_map[24]
                sx = 0.5 * (fs[s_l * 3] + fs[s_r * 3])
                sy = 0.5 * (fs[s_l * 3 + 1] + fs[s_r * 3 + 1])
                sh_l_s, sh_r_s = idx_map[11], idx_map[12]
                apparent_size = math.hypot(
                    0.5 * (fs[sh_l_s * 3] + fs[sh_r_s * 3]) - sx,
                    0.5 * (fs[sh_l_s * 3 + 1] + fs[sh_r_s * 3 + 1]) - sy,
                )
                if self.calib_root_scr is None:
                    self.calib_root_scr = (sx, sy, max(0.10, apparent_size))
                cx0, cy0, csize0 = self.calib_root_scr

                # Apply a 1.5 cm screen deadband so standing in place produces ZERO root translation drift
                raw_dx = sx - cx0
                raw_dy = sy - cy0
                raw_ds = (csize0 / max(0.08, apparent_size)) - 1.0
                if abs(raw_dx) < 0.012:
                    raw_dx = 0.0
                if abs(raw_dy) < 0.012:
                    raw_dy = 0.0
                if abs(raw_ds) < 0.035:
                    raw_ds = 0.0

                dx = raw_dx * (-1.0 if mirror else 1.0) * 1.3 * settings.root_scale
                dz = -raw_dy * 1.1 * settings.root_scale
                dy = max(-0.8, min(0.8, raw_ds * 0.9 * settings.root_scale))
                target_torso = info["torso_head"] + Vector((dx, dy, dz))
                if settings.floor_clamp and target_torso.z < info["torso_head"].z - 0.45:
                    target_torso.z = info["torso_head"].z - 0.45
                self._set_bone_location_world(arm_obj, torso_bname, target_torso, influence)

        # ---- Head & Neck fallback from pose if Face Landmarker is not active ----
        if do_upper and (not do_face or not pose.get("has_face")) and V[7] > 0.5 and V[8] > 0.5 and V[0] > 0.5:
            ear_l, ear_r, nose = W[7], W[8], W[0]
            ear_mid = 0.5 * (ear_l + ear_r)
            head_x = (ear_l - ear_r).normalized()
            head_fwd = (nose - ear_mid)
            head_fwd = (head_fwd - head_x * head_fwd.dot(head_x)).normalized()
            head_up = head_x.cross(head_fwd).normalized()
            h_rot = Matrix(((head_x.x, head_up.x, head_fwd.x),
                            (head_x.y, head_up.y, head_fwd.y),
                            (head_x.z, head_up.z, head_fwd.z)))
            neck_name = bones.get("neck")
            head_name = bones.get("head")
            if neck_name and neck_name in arm_obj.data.bones:
                n_rest = arm_obj.data.bones[neck_name].matrix_local.to_3x3()
                blend = Quaternion().slerp(h_rot.to_quaternion(), 0.35).to_matrix()
                self._set_bone_rotation_world(arm_obj, info, neck_name, blend @ n_rest, t, influence)
            if head_name and head_name in arm_obj.data.bones:
                self._set_bone_rotation_world(arm_obj, info, head_name, h_rot, t, influence)

        # ---- Clavicles / Shoulders (gentle shrug only when confidence is high) ----
        if do_upper and shoulders_visible:
            for side, s_idx in (("L", 11), ("R", 12)):
                sh_bname = bones.get(f"shoulder_{side}")
                if sh_bname and sh_bname in arm_obj.data.bones and V[s_idx] > 0.65:
                    sh_rest = arm_obj.data.bones[sh_bname].matrix_local.to_3x3()
                    clav_dir = (W[s_idx] - sh_mid).normalized()
                    base_sh = rel_chest @ sh_rest
                    target_sh = swing_twist_matrix(base_sh, clav_dir, max_twist_rad=0.2)
                    # 20% shrug weight keeps shoulders anatomically grounded
                    q_sh = base_sh.to_quaternion().slerp(target_sh.to_quaternion(), 0.20)
                    self._set_bone_rotation_world(arm_obj, info, sh_bname, q_sh.to_matrix(), t, influence, deadzone_rad=0.02)

        # ---- Left & Right Arms (FK + IK) ----
        if do_upper:
            for side, i_sh, i_el, i_wr, i_in, i_pk in (
                ("L", 11, 13, 15, 19, 17),
                ("R", 12, 14, 16, 20, 18),
            ):
                u_name = bones.get(f"upper_arm_fk_{side}")
                f_name = bones.get(f"forearm_fk_{side}")
                h_name = bones.get(f"hand_fk_{side}")

                # Confidence gate: if the elbow is off-screen or occluded, smoothly hold/relax instead of dragging!
                if V[i_sh] < 0.50 or V[i_el] < 0.50:
                    self._blend_bone_to_rest(arm_obj, u_name, t, decay=0.08)
                    self._blend_bone_to_rest(arm_obj, f_name, t, decay=0.08)
                    continue

                u_dir = (W[i_el] - W[i_sh]).normalized()
                f_dir = (W[i_wr] - W[i_el]).normalized() if V[i_wr] >= 0.45 else u_dir

                # Only compute elbow bend plane normal when the elbow is bent by at least ~15 degrees
                cross_uf = u_dir.cross(f_dir)
                bend_normal = cross_uf.normalized() if cross_uf.length > 0.25 else None

                if u_name and u_name in arm_obj.data.bones:
                    u_rest = arm_obj.data.bones[u_name].matrix_local.to_3x3()
                    u_mat = swing_twist_matrix(u_rest, u_dir, bend_normal, "Z", max_twist_rad=0.75)
                    self._set_bone_rotation_world(arm_obj, info, u_name, u_mat, t, influence, deadzone_rad=0.016)

                if f_name and f_name in arm_obj.data.bones:
                    if V[i_wr] >= 0.45:
                        f_rest = arm_obj.data.bones[f_name].matrix_local.to_3x3()
                        f_mat = swing_twist_matrix(f_rest, f_dir, bend_normal, "Z", max_twist_rad=0.75)
                        self._set_bone_rotation_world(arm_obj, info, f_name, f_mat, t, influence, deadzone_rad=0.016)
                    else:
                        self._blend_bone_to_rest(arm_obj, f_name, t, decay=0.08)

                # Wrist fallback from pose landmarks ONLY when 21-point hand tracker is not already driving it
                if not has_hand_packet and h_name and h_name in arm_obj.data.bones and V[i_wr] > 0.55 and V[i_in] > 0.55 and V[i_pk] > 0.55:
                    hand_y = (0.5 * (W[i_in] + W[i_pk]) - W[i_wr]).normalized()
                    knuckle_x = (W[i_in] - W[i_pk]).normalized()
                    palm_z = (hand_y.cross(knuckle_x) if side == "L" else knuckle_x.cross(hand_y)).normalized()
                    h_rest = arm_obj.data.bones[h_name].matrix_local.to_3x3()
                    h_mat = swing_twist_matrix(h_rest, hand_y, palm_z, "Z", max_twist_rad=0.8)
                    self._set_bone_rotation_world(arm_obj, info, h_name, h_mat, t, influence, deadzone_rad=0.018)

                # IK targets (if user selected IK mode)
                if settings.limb_mode == "IK" and V[i_wr] >= 0.5:
                    ik_h = bones.get(f"hand_ik_{side}")
                    pole_a = bones.get(f"arm_pole_{side}")
                    if ik_h and u_name and f_name and u_name in arm_obj.data.bones and f_name in arm_obj.data.bones:
                        sh_pos = arm_obj.data.bones[u_name].head_local
                        u_len = arm_obj.data.bones[u_name].length
                        f_len = arm_obj.data.bones[f_name].length
                        el_pos = sh_pos + u_dir * u_len
                        wr_pos = el_pos + f_dir * f_len
                        self._set_bone_location_world(arm_obj, ik_h, wr_pos, influence)
                        if pole_a:
                            mid = 0.5 * (sh_pos + wr_pos)
                            pole_dir = el_pos - mid
                            if pole_dir.length_squared < 1e-4:
                                pole_dir = Vector((0.0, 1.0, 0.0))
                            self._set_bone_location_world(arm_obj, pole_a, el_pos + pole_dir.normalized() * 0.35, influence)

        # ---- Left & Right Legs (FK + IK) — ONLY when Full Body mode is active and legs are in camera view! ----
        if do_lower:
            for side, i_hip, i_kn, i_an, i_hl, i_to in (
                ("L", 23, 25, 27, 29, 31),
                ("R", 24, 26, 28, 30, 32),
            ):
                th_name = bones.get(f"thigh_fk_{side}")
                sh_name = bones.get(f"shin_fk_{side}")
                ft_name = bones.get(f"foot_fk_{side}")

                # High visibility threshold (0.55) for legs so a webcam/phone showing only upper/mid body
                # NEVER drags or kicks the character's legs!
                if V[i_hip] < 0.55 or V[i_kn] < 0.55:
                    self._blend_bone_to_rest(arm_obj, th_name, t, decay=0.12)
                    self._blend_bone_to_rest(arm_obj, sh_name, t, decay=0.12)
                    self._blend_bone_to_rest(arm_obj, ft_name, t, decay=0.12)
                    continue

                t_dir = clamp_direction_to_cone((W[i_kn] - W[i_hip]), Vector((0.0, 0.0, -1.0)), 1.35)
                s_dir = clamp_direction_to_cone((W[i_an] - W[i_kn]) if V[i_an] >= 0.50 else t_dir, Vector((0.0, 0.0, -1.0)), 1.45)

                # Knee axis stays locked near character's +X to prevent bow-legged twist jitter
                knee_x = Vector((1.0, 0.0, 0.0))

                if th_name and th_name in arm_obj.data.bones:
                    th_rest = arm_obj.data.bones[th_name].matrix_local.to_3x3()
                    th_mat = swing_twist_matrix(th_rest, t_dir, knee_x, "X", max_twist_rad=0.45)
                    self._set_bone_rotation_world(arm_obj, info, th_name, th_mat, t, influence, deadzone_rad=0.018)

                if sh_name and sh_name in arm_obj.data.bones:
                    if V[i_an] >= 0.50:
                        sh_rest = arm_obj.data.bones[sh_name].matrix_local.to_3x3()
                        sh_mat = swing_twist_matrix(sh_rest, s_dir, knee_x, "X", max_twist_rad=0.35)
                        self._set_bone_rotation_world(arm_obj, info, sh_name, sh_mat, t, influence, deadzone_rad=0.018)
                    else:
                        self._blend_bone_to_rest(arm_obj, sh_name, t, decay=0.12)

                if ft_name and ft_name in arm_obj.data.bones:
                    if V[i_an] >= 0.55 and V[i_to] >= 0.55:
                        foot_dir = (W[i_to] - W[i_hl] if V[i_hl] > 0.5 else W[i_to] - W[i_an]).normalized()
                        ft_rest = arm_obj.data.bones[ft_name].matrix_local.to_3x3()
                        ft_mat = swing_twist_matrix(ft_rest, foot_dir, knee_x, "X", max_twist_rad=0.35)
                        self._set_bone_rotation_world(arm_obj, info, ft_name, ft_mat, t, influence, deadzone_rad=0.02)
                    else:
                        self._blend_bone_to_rest(arm_obj, ft_name, t, decay=0.12)

                if settings.limb_mode in ("IK", "HYBRID") and th_name and sh_name and V[i_an] >= 0.55:
                    ik_f = bones.get(f"foot_ik_{side}")
                    pole_l = bones.get(f"leg_pole_{side}")
                    if ik_f and th_name in arm_obj.data.bones and sh_name in arm_obj.data.bones:
                        hp_pos = arm_obj.data.bones[th_name].head_local
                        t_len = arm_obj.data.bones[th_name].length
                        s_len = arm_obj.data.bones[sh_name].length
                        kn_pos = hp_pos + t_dir * t_len
                        an_pos = kn_pos + s_dir * s_len
                        if settings.floor_clamp and an_pos.z < 0.085:
                            an_pos.z = 0.085
                        self._set_bone_location_world(arm_obj, ik_f, an_pos, influence)
                        if pole_l:
                            self._set_bone_location_world(arm_obj, pole_l, kn_pos + Vector((0.0, -0.55, 0.0)), influence)

    # ------------------------------------------------------------------ 2. Face & Head Solver (Full Rigify Face Rig + 52 ARKit)
    def _solve_face(self, arm_obj, info, bones, face, t, mirror, influence, settings):
        mat = face.get("m")
        bs = face.get("b") or {}
        pbs = arm_obj.pose.bones

        # A. Head & Neck 3D orientation from MediaPipe's 4x4 facialTransformationMatrix
        if mat and len(mat) == 16:
            fm = self.f_face_m(mat, t)
            m4 = Matrix((
                (fm[0], fm[4], fm[8],  fm[12]),
                (fm[1], fm[5], fm[9],  fm[13]),
                (fm[2], fm[6], fm[10], fm[14]),
                (fm[3], fm[7], fm[11], fm[15]),
            ))
            if abs(fm[12]) + abs(fm[13]) + abs(fm[14]) < 1e-6 and abs(fm[3]) + abs(fm[7]) + abs(fm[11]) > 1e-3:
                m4.transpose()
            r3 = m4.to_3x3().normalized()
            eul = r3.to_euler("YXZ")
            pitch = -eul.x
            yaw = -eul.y if mirror else eul.y
            roll = eul.z if mirror else -eul.z

            if self.calib_head_rot is None:
                self.calib_head_rot = (pitch, yaw, roll)
            p0, y0, r0 = self.calib_head_rot
            dp = max(-0.85, min(0.85, pitch - p0))
            dy = max(-1.15, min(1.15, yaw - y0))
            dr = max(-0.70, min(0.70, roll - r0))

            head_name = bones.get("head")
            neck_name = bones.get("neck")
            # Because we set `neck_follow=0` and `head_follow=0` on `torso`, `neck` and `head` are world-isolated!
            if neck_name and neck_name in pbs:
                nq = (Quaternion(Vector((1, 0, 0)), dp * 0.35)
                      @ Quaternion(Vector((0, 1, 0)), dy * 0.35)
                      @ Quaternion(Vector((0, 0, 1)), dr * 0.35))
                nq = self.quat_filter.filter(neck_name, Quaternion().slerp(nq, influence), t, deadzone_rad=0.01)
                self._apply_quat(pbs[neck_name], nq)
            if head_name and head_name in pbs:
                # Since `head` is parented to `MCH-ROT-head` (which copies `torso` world rotation, NOT `neck`!),
                # `head` receives the full head angle directly without compounding `neck`!
                hq = (Quaternion(Vector((1, 0, 0)), dp * 0.90)
                      @ Quaternion(Vector((0, 1, 0)), dy * 0.90)
                      @ Quaternion(Vector((0, 0, 1)), dr * 0.90))
                hq = self.quat_filter.filter(head_name, Quaternion().slerp(hq, influence), t, deadzone_rad=0.008)
                self._apply_quat(pbs[head_name], hq)

        if not bs:
            return

        # B. 52 ARKit Blendshapes -> Complete Rigify Face Rig Controls + Child Mesh Shape Keys
        keys = sorted(bs.keys())
        vals = self.f_face_b([float(bs[k]) for k in keys], t)
        B = dict(zip(keys, vals))

        def get_b(name_l, name_r=None):
            if not name_r:
                return B.get(name_l, 0.0) * influence
            return (B.get(name_r if mirror else name_l, 0.0)) * influence

        # 1. Jaw Master (open, sideways shift, forward jut, mouthClose counter-compression)
        jaw_name = bones.get("jaw")
        if jaw_name and jaw_name in pbs:
            jaw_open = max(0.0, get_b("jawOpen") - get_b("mouthClose") * 0.35)
            jaw_lr = get_b("jawLeft", "jawRight") - get_b("jawRight", "jawLeft")
            jaw_fwd = get_b("jawForward")
            jq = Quaternion(Vector((1, 0, 0)), jaw_open * 0.50) @ Quaternion(Vector((0, 0, 1)), jaw_lr * 0.22)
            self._apply_quat(pbs[jaw_name], jq)
            pbs[jaw_name].location = Vector((jaw_lr * 0.012, -jaw_fwd * 0.014, 0.0))

        # 2. Eyes Look Target (`MCH-eye.L/R` uses `DAMPED_TRACK` to `eye.L/R` location!)
        for side, look_in, look_out, look_up, look_dn in (
            ("L", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft"),
            ("R", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight"),
        ):
            eb = pbs.get(f"eye.{side}")
            if eb:
                up = (B.get(look_up, 0.0) - B.get(look_dn, 0.0)) * influence
                if mirror:
                    in_v = B.get("eyeLookInRight" if side == "L" else "eyeLookInLeft", 0.0)
                    out_v = B.get("eyeLookOutRight" if side == "L" else "eyeLookOutLeft", 0.0)
                else:
                    in_v = B.get(look_in, 0.0)
                    out_v = B.get(look_out, 0.0)
                horiz = (out_v - in_v) * (1.0 if side == "L" else -1.0) * influence
                # In eye.L local space: X = horizontal (+left), Y = vertical (+up)
                eb.location = Vector((horiz * 0.065, up * 0.055, 0.0))

        # 3. Eyelids (Blink, Wide, Squint)
        for side, blink_k, wide_k, squint_k in (
            ("L", "eyeBlinkLeft", "eyeWideLeft", "eyeSquintLeft"),
            ("R", "eyeBlinkRight", "eyeWideRight", "eyeSquintRight"),
        ):
            src_b = ("eyeBlinkRight" if side == "L" else "eyeBlinkLeft") if mirror else blink_k
            src_w = ("eyeWideRight" if side == "L" else "eyeWideLeft") if mirror else wide_k
            src_s = ("eyeSquintRight" if side == "L" else "eyeSquintLeft") if mirror else squint_k
            blink = B.get(src_b, 0.0) * influence
            wide = B.get(src_w, 0.0) * influence
            squint = B.get(src_s, 0.0) * influence
            for idx, arch in (("001", 0.75), ("002", 1.0), ("003", 0.75)):
                lt = pbs.get(f"lid.T.{side}.{idx}")
                lb = pbs.get(f"lid.B.{side}.{idx}")
                if lt:
                    lt.location = Vector((0.0, (-0.015 * blink + 0.006 * wide) * arch, 0.0))
                if lb:
                    lb.location = Vector((0.0, (0.006 * blink + 0.006 * squint - 0.003 * wide) * arch, 0.0))

        # 4. Eyebrows (Upper & Lower Brow Arch: InnerUp, OuterUp, BrowDown)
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
                    bt.location = Vector((dx, dy, 0.0))
                if bb:
                    bb.location = Vector((dx * 0.6, dy * 0.65, 0.0))

        # 5. Mouth, Lips, Cheeks & Nose (Smile, Frown, Pucker, Funnel, Shrug, UpperUp, LowerDown, Stretch, Dimple, Sneer, Puff)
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

        # Corner lips.L / lips.R
        for side, sm, fr, st, sign in (("L", smile_l, frown_l, stretch_l, 1.0), ("R", smile_r, frown_r, stretch_r, -1.0)):
            lp = pbs.get(f"lips.{side}")
            if lp:
                lp.location = Vector((
                    sign * (sm * 0.011 + st * 0.008 - (pucker + funnel * 0.6) * 0.011) + mouth_lr * 0.008,
                    (sm * 0.011 - fr * 0.010),
                    -sm * 0.004 + pucker * 0.005,
                ))

        # Center & side upper/lower lips
        lip_t = pbs.get("lip.T")
        if lip_t:
            lip_t.location = Vector((
                mouth_lr * 0.006,
                (0.5 * (up_l + up_r) + shrug_u + funnel * 0.5 - roll_u * 0.6) * 0.010,
                (pucker + funnel) * 0.007,
            ))
        lip_b = pbs.get("lip.B")
        if lip_b:
            lip_b.location = Vector((
                mouth_lr * 0.006,
                (-0.5 * (dn_l + dn_r) + shrug_l - funnel * 0.5 + roll_l * 0.6) * 0.011,
                (pucker + funnel) * 0.007,
            ))
        for side, u_v, d_v, sign in (("L", up_l, dn_l, 1.0), ("R", up_r, dn_r, -1.0)):
            lt_s = pbs.get(f"lip.T.{side}.001")
            lb_s = pbs.get(f"lip.B.{side}.001")
            if lt_s:
                lt_s.location = Vector((-sign * pucker * 0.006, (u_v + shrug_u * 0.6) * 0.011, pucker * 0.005))
            if lb_s:
                lb_s.location = Vector((-sign * pucker * 0.006, (-d_v + shrug_l * 0.5) * 0.011, pucker * 0.005))

        # Cheeks (Squint & Puff) & Nose Sneer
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
                ct.location = Vector((0.0, (sq * 0.7 + sm * 0.5) * 0.009, puff * 0.006))
            if cb:
                cb.location = Vector((sign * puff * 0.010, sm * 0.006, puff * 0.010))
            if ns:
                ns.location = Vector((sign * sn * 0.003, sn * 0.009, 0.0))

        # Chin raise / lower
        chin = pbs.get("chin")
        if chin:
            chin.location = Vector((0.0, (shrug_l - 0.5 * (dn_l + dn_r)) * 0.009, pucker * 0.004))

        # 6. Direct ARKit Shape Keys on any child Mesh (Faceit / ReadyPlayerMe / VRM / MetaHuman)
        if settings.drive_shapekeys:
            for obj in arm_obj.children:
                if obj.type == "MESH" and obj.data.shape_keys and obj.data.shape_keys.key_blocks:
                    kb = obj.data.shape_keys.key_blocks
                    for k, val in B.items():
                        if k in kb:
                            kb[k].value = max(0.0, min(1.0, val * influence))
                        pk = k[0].upper() + k[1:]
                        if pk in kb:
                            kb[pk].value = max(0.0, min(1.0, val * influence))

    # ------------------------------------------------------------------ 3. 21-Point Hand & Finger Solver
    def _solve_hands(self, arm_obj, info, bones, hands_data, pose_data, t, mirror, influence, hands_only_mode=False):
        pbs = arm_obj.pose.bones

        # In Hands-Only mode, if the user holds their hands up in front of the camera, gently raise the forearms
        # into a comfortable presenting pose so both hands are clearly visible in front of the character!
        if hands_only_mode:
            for side in ("L", "R"):
                has_side = bool(hands_data.get("R" if (mirror and side == "L") else ("L" if mirror else side)))
                f_name = bones.get(f"forearm_fk_{side}")
                u_name = bones.get(f"upper_arm_fk_{side}")
                if has_side and f_name and f_name in pbs and u_name and u_name in pbs:
                    # Subtle natural elbow lift when presenting hands in Hands-Only mode
                    u_q = self.quat_filter.filter(u_name, Quaternion(Vector((1, 0, 0)), 0.35), t)
                    f_q = self.quat_filter.filter(f_name, Quaternion(Vector((1, 0, 0)), 1.05), t)
                    self._apply_quat(pbs[u_name], u_q)
                    self._apply_quat(pbs[f_name], f_q)
                    f_b = arm_obj.data.bones[f_name]
                    self.posed_world[f_name] = f_b.matrix_local.to_3x3() @ f_q.to_matrix()

        for side_key in ("L", "R"):
            raw = hands_data.get(side_key)
            if not raw or len(raw) < 21 * 3:
                continue
            target_side = ("R" if side_key == "L" else "L") if mirror else side_key
            flt = self.f_hand_l if target_side == "L" else self.f_hand_r
            fh = flt(raw, t)

            P = [mp_to_blender_vec(fh[i * 3 : i * 3 + 3], mirror=mirror) for i in range(21)]
            sign = 1.0 if target_side == "L" else -1.0

            # 1. Palm coordinate frame (from wrist 0, index MCP 5, middle MCP 9, pinky MCP 17)
            v_index = P[5] - P[0]
            v_pinky = P[17] - P[0]
            palm_y = (P[9] - P[0]).normalized()                    # wrist -> middle knuckle
            palm_z = (v_index.cross(v_pinky) * sign).normalized()  # dorsal back-of-hand normal (+Z in Rigify hand rest!)
            palm_x = palm_y.cross(palm_z).normalized()             # across knuckles
            palm_basis = Matrix(((palm_x.x, palm_y.x, palm_z.x),
                                 (palm_x.y, palm_y.y, palm_z.y),
                                 (palm_x.z, palm_y.z, palm_z.z)))

            # Orient wrist (`hand_fk.L/R`)
            h_name = bones.get(f"hand_fk_{target_side}")
            h_rest = Matrix.Identity(3)
            if h_name and h_name in arm_obj.data.bones:
                h_rest = arm_obj.data.bones[h_name].matrix_local.to_3x3()
                h_mat = swing_twist_matrix(h_rest, palm_y, palm_z, "Z", max_twist_rad=1.2)
                self._set_bone_rotation_world(arm_obj, info, h_name, h_mat, t, influence, deadzone_rad=0.012)

            # 2. Anatomical Curl + Spread for all 5 Fingers (30 phalanges)
            # Ensure Rigify's `*.01_master` scale is (1,1,1) so its driver doesn't fight individual phalanges
            for prefix, _ in FINGER_MAP:
                master_pb = pbs.get(f"{prefix}.01_master.{target_side}")
                if master_pb:
                    master_pb.scale = (1.0, 1.0, 1.0)
                    master_pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                    master_pb.location = (0.0, 0.0, 0.0)

            for prefix, pairs in FINGER_MAP:
                # Measure each phalanx's bend angle directly in the palm plane for rock-solid finger curl
                mcp_pt = P[pairs[0][0]]
                pip_pt = P[pairs[0][1]]
                dip_pt = P[pairs[1][1]]
                tip_pt = P[pairs[2][1]]

                v0 = (mcp_pt - P[0]).normalized()      # metacarpal ray
                v1 = (pip_pt - mcp_pt).normalized()    # proximal phalanx
                v2 = (dip_pt - pip_pt).normalized()    # middle phalanx
                v3 = (tip_pt - dip_pt).normalized()    # distal phalanx

                if prefix == "thumb":
                    # Thumb curls across the palm and abducts relative to index metacarpal
                    curl1 = max(-0.25, min(1.10, math.acos(max(-1.0, min(1.0, v0.dot(v1)))) - 0.15))
                    curl2 = max(-0.15, min(1.35, math.acos(max(-1.0, min(1.0, v1.dot(v2))))))
                    curl3 = max(-0.15, min(1.35, math.acos(max(-1.0, min(1.0, v2.dot(v3))))))
                    splay = max(-0.45, min(0.45, (v1.dot(palm_z)) * 0.8))
                else:
                    # 4 Fingers: flexion angle is positive when curling toward the palm (-palm_z)
                    def bend_angle(va, vb, ref_z):
                        dot = max(-1.0, min(1.0, va.dot(vb)))
                        ang = math.acos(dot)
                        # Check if bending toward palm (-palm_z) or hyperextending (+palm_z)
                        if (vb - va).dot(ref_z) > 0.15:
                            ang = -ang * 0.3
                        return ang

                    curl1 = max(-0.20, min(1.55, bend_angle(palm_y, v1, palm_z)))
                    curl2 = max(-0.10, min(1.65, bend_angle(v1, v2, palm_z)))
                    curl3 = max(-0.10, min(1.45, bend_angle(v2, v3, palm_z)))
                    # Lateral finger splay (spread) on MCP joint only
                    rest_splay = {"f_index": 0.08, "f_middle": 0.0, "f_ring": -0.06, "f_pinky": -0.14}[prefix] * sign
                    splay = max(-0.35, min(0.35, v1.dot(palm_x) - rest_splay))

                for seg_idx, curl in ((1, curl1), (2, curl2), (3, curl3)):
                    bname = f"{prefix}.0{seg_idx}.{target_side}"
                    if bname not in pbs:
                        continue
                    pb = pbs[bname]
                    # In Rigify finger local space: +X is flexion curl, +Z is lateral splay
                    if seg_idx == 1:
                        q_finger = Quaternion(Vector((1, 0, 0)), curl * influence) @ Quaternion(Vector((0, 0, 1)), -splay * sign * 0.65 * influence)
                    else:
                        q_finger = Quaternion(Vector((1, 0, 0)), curl * influence)
                    q_smooth = self.quat_filter.filter(bname, q_finger, t, deadzone_rad=0.015)
                    self._apply_quat(pb, q_smooth)

    # ------------------------------------------------------------------ 4. Keyframe Baking
    def _insert_keyframes(self, arm_obj, info, settings, do_upper, do_lower, do_hands, do_face):
        import bpy
        frame_no = bpy.context.scene.frame_current
        pbs = arm_obj.pose.bones
        rot_prop = lambda pb: "rotation_quaternion" if pb.rotation_mode == "QUATERNION" else "rotation_euler"

        tracked = set()
        bones = info["bones"]
        if do_upper:
            for r in UPPER_BODY_ROLES + ("neck", "head"):
                if r in bones:
                    tracked.add(bones[r])
        if do_lower:
            for r in LOWER_BODY_ROLES:
                if r in bones:
                    tracked.add(bones[r])
        if do_hands:
            for side in ("L", "R"):
                if f"hand_fk_{side}" in bones:
                    tracked.add(bones[f"hand_fk_{side}"])
                for prefix, _ in FINGER_MAP:
                    for seg in (1, 2, 3):
                        tracked.add(f"{prefix}.0{seg}.{side}")
        if do_face:
            for r in ("neck", "head"):
                if r in bones:
                    tracked.add(bones[r])
            tracked.update(FACE_BONE_NAMES)

        for bname in tracked:
            pb = pbs.get(bname)
            if not pb:
                continue
            pb.keyframe_insert(data_path=rot_prop(pb), frame=frame_no)
            if bname in ("torso", "jaw_master", "hand_ik.L", "hand_ik.R", "foot_ik.L", "foot_ik.R") or bname in FACE_BONE_NAMES:
                pb.keyframe_insert(data_path="location", frame=frame_no)

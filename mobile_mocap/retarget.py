"""Full-body + Hands + Face retargeting solver for Blender Rigify & MetaRigs.

Supports:
* Standard Rigify generated rigs (FK mode, IK mode, or Hybrid)
* Rigify Human MetaRigs & Generic Armatures (DEF-/ORG-/standard bone names)
* 33-point MediaPipe Pose (world 3D + screen 2D for root depth & translation)
* 21-point Left & Right Hands (full 3-joint finger curl + splay + wrist orientation)
* 478-point Face Landmarker + 52 ARKit Blendshapes + 4x4 Facial Transform Matrix
* Zero-lag parent-matrix propagation (evaluates full hierarchy in a single frame without waiting for depsgraph)
* Automatic T-pose / Neutral-pose calibration & Floor Contact Clamping
"""

import math
from mathutils import Matrix, Quaternion, Vector
from .filters import OneEuro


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


# ----------------------------------------------------------------------------- Coordinate Helpers

def mp_to_blender_vec(pt, mirror=True):
    """Convert MediaPipe world/metric coords (X right, Y down, Z away) to Blender (X right, Y back, Z up).

    When `mirror=True` (Selfie / Mirror mode): user's right side on screen maps to character's left (+X),
    or when `mirror=False` (Anatomical mode): user's anatomical left maps to character's left (+X).
    Note: MediaPipe Pose landmark indices 11, 13, 15 are ALWAYS anatomical left!
    Wait: in MediaPipe Pose, landmark 11 is anatomical Left Shoulder. In front-facing camera without CSS flip,
    anatomical left shoulder has X > 0 (to the right of image).
    In Blender Rigify, character's Left arm (.L) is at +X, facing -Y!
    So anatomical Left (+X in raw MP image) = +X in Blender when mirror=False, or if mirror=True we swap L/R or flip X.
    Actually, let's check: in a raw unflipped image of a person facing the camera:
    - Their anatomical LEFT shoulder (landmark 11) is on the right side of the image (+X in MP).
    - Their head (landmark 0) is at the top (-Y in MP) -> +Z in Blender (`z = -mp.y`).
    - Closer to the camera is -Z in MP -> -Y in Blender (`y = mp.z`).
    Let's verify right-handedness of `(mp.x, mp.z, -mp.y)`:
    det([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) = 1 * (0 - (-1)) = +1!
    It is a pure +90 degree rotation around the X axis!
    And anatomical Left (landmark 11) is ALREADY at +X, which matches Blender's `.L` bones at +X!
    If the user enables `mirror=True` (so moving their physical Right arm moves the character's Left `.L` arm,
    like looking in a mirror), we negate X and swap Left/Right landmarks.
    """
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    if mirror:
        x = -x
    return Vector((x, z, -y))


def make_orthonormal_basis(y_axis, z_hint):
    """Build a 3x3 rotation Matrix whose columns are (x, y, z) with y = y_axis.normalized()."""
    y = y_axis.normalized()
    if y.length_squared < 1e-8:
        return Matrix.Identity(3)
    x = y.cross(z_hint)
    if x.length_squared < 1e-8:
        # fallback perpendicular
        fallback = Vector((1.0, 0.0, 0.0)) if abs(y.x) < 0.9 else Vector((0.0, 0.0, 1.0))
        x = y.cross(fallback)
    x.normalize()
    z = x.cross(y).normalized()
    return Matrix(((x.x, y.x, z.x),
                   (x.y, y.y, z.y),
                   (x.z, y.z, z.z)))


def swing_twist_matrix(rest_mat, target_y, twist_hint=None, rest_twist_axis="Z"):
    """Rotate `rest_mat` (3x3) so its Y axis aligns with `target_y`, optionally locking twist axis."""
    ry = rest_mat.col[1].xyz.normalized()
    ty = target_y.normalized()
    if ty.length_squared < 1e-8:
        return rest_mat.copy()
    swing = ry.rotation_difference(ty).to_matrix()
    posed = swing @ rest_mat
    if twist_hint is not None and twist_hint.length_squared > 1e-6:
        # Project twist_hint onto plane perpendicular to ty
        proj = twist_hint - ty * twist_hint.dot(ty)
        if proj.length_squared > 1e-6:
            proj.normalize()
            cur_axis = posed.col[0].xyz if rest_twist_axis == "X" else posed.col[2].xyz
            cur_proj = (cur_axis - ty * cur_axis.dot(ty))
            if cur_proj.length_squared > 1e-6:
                cur_proj.normalize()
                angle = math.atan2(ty.dot(cur_proj.cross(proj)), cur_proj.dot(proj))
                twist = Quaternion(ty, angle).to_matrix()
                posed = twist @ posed
    return posed


# ----------------------------------------------------------------------------- Main Retargeting Engine

class RigifySolver:
    """Stateful retargeting engine with One-Euro filtering, calibration, and FK/IK Rigify output."""

    def __init__(self):
        self.reset_filters()
        self.calib_torso_rot = None
        self.calib_head_rot = None
        self.calib_root_scr = None
        self.calib_hip_width = None
        self.rest_cache = {}          # rig_name -> dict of rest data
        self.posed_world = {}         # bone_name -> 4x4 armature-space posed matrix during current frame

    def reset_filters(self, min_cutoff=1.4, beta=0.3):
        self.f_pose_w = OneEuro(min_cutoff, beta)
        self.f_pose_s = OneEuro(min_cutoff, beta)
        self.f_hand_l = OneEuro(min_cutoff * 1.2, beta * 1.2)
        self.f_hand_r = OneEuro(min_cutoff * 1.2, beta * 1.2)
        self.f_face_m = OneEuro(min_cutoff * 1.1, beta)
        self.f_face_b = OneEuro(min_cutoff * 1.3, beta * 1.2)

    def calibrate_next(self):
        self.calib_torso_rot = None
        self.calib_head_rot = None
        self.calib_root_scr = None
        self.calib_hip_width = None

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

        # Measure character rest heights for scaling
        torso_b = arm_obj.data.bones.get(bones.get("torso", ""))
        thigh_b = arm_obj.data.bones.get(bones.get("thigh_fk_L", ""))
        shin_b = arm_obj.data.bones.get(bones.get("shin_fk_L", ""))
        leg_len = 0.95
        if thigh_b and shin_b:
            leg_len = (thigh_b.head_local - shin_b.tail_local).length
        torso_head = torso_b.head_local.copy() if torso_b else Vector((0.0, 0.0, 1.0))

        info = {
            "is_rigify": is_rigify,
            "bones": bones,
            "leg_len": max(0.3, leg_len),
            "torso_head": torso_head,
        }
        self.rest_cache[arm_obj.name] = info
        return info

    def configure_rig_switches(self, arm_obj, limb_mode="FK", lock_neck_follow=True):
        """Set Rigify custom properties so FK or IK controls actually drive the character."""
        pbs = arm_obj.pose.bones
        ik_val = 0.0 if limb_mode == "IK" else (0.0 if limb_mode == "HYBRID_ARMS_FK_LEGS_IK" else 1.0)
        arm_ik_val = 0.0 if limb_mode == "IK" else 1.0
        leg_ik_val = 0.0 if limb_mode in ("IK", "HYBRID") else 1.0

        for side in ("L", "R"):
            ap = pbs.get(f"upper_arm_parent.{side}")
            if ap and "IK_FK" in ap:
                ap["IK_FK"] = arm_ik_val
                if "FK_limb_follow" in ap:
                    ap["FK_limb_follow"] = 0.0
            lp = pbs.get(f"thigh_parent.{side}")
            if lp and "IK_FK" in lp:
                lp["IK_FK"] = leg_ik_val
                if "FK_limb_follow" in lp:
                    lp["FK_limb_follow"] = 0.0

        torso = pbs.get("torso")
        if torso and lock_neck_follow:
            if "neck_follow" in torso:
                torso["neck_follow"] = 1.0
            if "head_follow" in torso:
                torso["head_follow"] = 1.0

    # ------------------------------------------------------------------ Hierarchy-aware bone transform setter
    def _reset_frame_transforms(self, arm_obj):
        self.posed_world.clear()
        for b in arm_obj.data.bones:
            self.posed_world[b.name] = b.matrix_local.copy()

    def _get_parent_posed_matrix(self, bone):
        """Compute current-frame posed armature matrix for `bone.parent` without needing depsgraph update."""
        if not bone.parent:
            return Matrix.Identity(4)
        pname = bone.parent.name
        if pname in self.posed_world:
            return self.posed_world[pname]
        return bone.parent.matrix_local.copy()

    def _set_bone_rotation_world(self, arm_obj, bname, target_rot_3x3, influence=1.0):
        """Set `pb.rotation_quaternion` / `rotation_euler` so the bone's 3x3 orientation in armature space
        becomes `target_rot_3x3`, propagating immediately to children in `self.posed_world`."""
        if not bname or bname not in arm_obj.pose.bones:
            return
        pb = arm_obj.pose.bones[bname]
        b = pb.bone
        parent_posed_3 = self._get_parent_posed_matrix(b).to_3x3() if b.use_inherit_rotation else Matrix.Identity(3)
        parent_rest_3 = b.parent.matrix_local.to_3x3() if (b.parent and b.use_inherit_rotation) else Matrix.Identity(3)

        # In Blender: M_posed = M_parent_posed @ (M_parent_rest^-1 @ M_bone_rest) @ R_basis
        # Therefore:  R_basis = M_bone_rest^-1 @ M_parent_rest @ M_parent_posed^-1 @ target_rot_3x3
        rest_3 = b.matrix_local.to_3x3()
        local_rest_3 = parent_rest_3.inverted_safe() @ rest_3
        cur_parent_world_3 = parent_posed_3 @ local_rest_3
        r_basis = cur_parent_world_3.inverted_safe() @ target_rot_3x3
        q = r_basis.to_quaternion()
        if influence < 0.999:
            q = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(q, influence)

        self._apply_quat(pb, q)

        # Propagate to posed_world for downstream children
        final_3 = cur_parent_world_3 @ q.to_matrix()
        loc = self.posed_world.get(bname, b.matrix_local).to_translation()
        m4 = final_3.to_4x4()
        m4.translation = loc
        self.posed_world[bname] = m4

        # Also update Rigify intermediate parents (e.g. spine_fk.003 -> ORG-spine.003 -> shoulder.L -> upper_arm_fk.L)
        for child in b.children_recursive:
            if child.name not in self.posed_world or child.name.startswith(("MCH-", "ORG-", "DEF-", "tweak_")):
                c_parent_3 = self._get_parent_posed_matrix(child).to_3x3() if child.use_inherit_rotation else Matrix.Identity(3)
                c_prest_3 = child.parent.matrix_local.to_3x3() if (child.parent and child.use_inherit_rotation) else Matrix.Identity(3)
                c_local_3 = c_prest_3.inverted_safe() @ child.matrix_local.to_3x3()
                cm4 = (c_parent_3 @ c_local_3).to_4x4()
                cm4.translation = child.head_local
                self.posed_world[child.name] = cm4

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
        if bname in self.posed_world:
            self.posed_world[bname].translation = rest_head + delta_world

    @staticmethod
    def _apply_quat(pb, q):
        if pb.rotation_mode == "QUATERNION":
            # Prevent quaternion sign flips for clean F-curves when baking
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
        min_cut = 0.4 + (1.0 - smooth) * 3.5
        beta = 0.05 + (1.0 - smooth) * 0.6
        for flt in (self.f_pose_w, self.f_pose_s, self.f_hand_l, self.f_hand_r, self.f_face_m, self.f_face_b):
            flt.min_cutoff = min_cut
            flt.beta = beta

        if frame.get("calibrate"):
            self.calibrate_next()

        self.configure_rig_switches(arm_obj, settings.limb_mode)
        self._reset_frame_transforms(arm_obj)

        mirror = settings.mirror
        influence = settings.influence

        # 1. Full-Body Pose (33 landmarks)
        pose = frame.get("pose")
        if pose and settings.track_body:
            self._solve_body(arm_obj, info, bones, pose, t, mirror, influence, settings)

        # 2. Face & Head (4x4 matrix + 52 ARKit blendshapes)
        face = frame.get("face")
        if face and settings.track_face:
            self._solve_face(arm_obj, info, bones, face, t, mirror, influence, settings)

        # 3. Left & Right Hands (21 landmarks each)
        hands = frame.get("hands")
        if hands and settings.track_hands:
            self._solve_hands(arm_obj, info, bones, hands, t, mirror, influence)

        # 4. Live Recording / Keyframe Insertion
        if settings.recording:
            self._insert_keyframes(arm_obj, info, settings)

    # ------------------------------------------------------------------ 1. Body Solver
    def _solve_body(self, arm_obj, info, bones, pose, t, mirror, influence, settings):
        raw_w = pose.get("w")
        raw_s = pose.get("s")
        vis = pose.get("v") or [1.0] * 33
        if not raw_w or len(raw_w) < 33 * 3:
            return

        fw = self.f_pose_w(raw_w, t)
        fs = self.f_pose_s(raw_s, t) if (raw_s and len(raw_s) >= 33 * 3) else None

        # Unpack 33 world points into Blender coordinates
        # When mirror=True, swap anatomical Left/Right landmark pairs so the user's mirror image matches .L/.R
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
            W[i] = mp_to_blender_vec(fw[src * 3 : src * 3 + 3], mirror=mirror)
            V[i] = float(vis[src]) if src < len(vis) else 1.0

        # ---- Torso & Spine Orientation ----
        hip_l, hip_r = W[23], W[24]
        sh_l, sh_r = W[11], W[12]
        hip_mid = 0.5 * (hip_l + hip_r)
        sh_mid = 0.5 * (sh_l + sh_r)

        hip_vec = (hip_l - hip_r).normalized()
        sh_vec = (sh_l - sh_r).normalized()
        spine_up = (sh_mid - hip_mid).normalized()

        # In Rigify rest pose: torso X=(1,0,0) [left], Y=(0,1,0) [back], Z=(0,0,1) [up]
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
        rel_pelvis = pelvis_rot @ self.calib_torso_rot.inverted_safe()
        rel_chest = chest_rot @ self.calib_torso_rot.inverted_safe()

        torso_bname = bones.get("torso")
        if torso_bname and torso_bname in arm_obj.data.bones:
            rest_torso_3 = arm_obj.data.bones[torso_bname].matrix_local.to_3x3()
            self._set_bone_rotation_world(arm_obj, torso_bname, rel_pelvis @ rest_torso_3, influence)

        # Distribute chest twist/bend across spine_fk.001 / .002 / .003 or chest control
        diff_q = (rel_pelvis.inverted_safe() @ rel_chest).to_quaternion()
        for sp_key, weight in (("spine1", 0.35), ("spine2", 0.35), ("spine3", 0.30)):
            sp_name = bones.get(sp_key)
            if sp_name and sp_name in arm_obj.data.bones:
                sp_rest = arm_obj.data.bones[sp_name].matrix_local.to_3x3()
                step_q = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(diff_q, weight)
                self._set_bone_rotation_world(arm_obj, sp_name, rel_pelvis @ step_q.to_matrix() @ sp_rest, influence)

        # ---- Root 3D Translation (from screen-space hip midpoint + shoulder/hip scale + floor clamp) ----
        if fs and settings.root_motion and torso_bname:
            s_l = idx_map[23]
            s_r = idx_map[24]
            sx = 0.5 * (fs[s_l * 3] + fs[s_r * 3])
            sy = 0.5 * (fs[s_l * 3 + 1] + fs[s_r * 3 + 1])
            sh_l_s, sh_r_s = idx_map[11], idx_map[12]
            apparent_size = math.hypot(
                0.5 * (fs[sh_l_s * 3] + fs[sh_r_s * 3]) - sx,
                0.5 * (fs[sh_l_s * 3 + 1] + fs[sh_r_s * 3 + 1]) - sy,
            )
            if self.calib_root_scr is None:
                self.calib_root_scr = (sx, sy, max(0.08, apparent_size))
            cx0, cy0, csize0 = self.calib_root_scr
            dx = (sx - cx0) * (-1.0 if mirror else 1.0) * 1.8 * settings.root_scale
            dz = -(sy - cy0) * 1.6 * settings.root_scale
            dy = ((csize0 / max(0.05, apparent_size)) - 1.0) * 1.4 * settings.root_scale
            dy = max(-1.5, min(1.5, dy))

            target_torso = info["torso_head"] + Vector((dx, dy, dz))
            if settings.floor_clamp:
                lowest_foot_z = min(W[27].z, W[28].z, W[31].z, W[32].z)
                # Ensure hips don't sink below leg height above floor
                min_z = max(0.15, info["torso_head"].z + lowest_foot_z + 0.72)
                if target_torso.z < info["torso_head"].z - 0.55:
                    target_torso.z = info["torso_head"].z - 0.55
            self._set_bone_location_world(arm_obj, torso_bname, target_torso, influence)

        # ---- Head & Neck fallback from pose if face landmarker isn't active ----
        if not settings.track_face or not pose.get("has_face"):
            ear_l, ear_r, nose = W[7], W[8], W[0]
            ear_mid = 0.5 * (ear_l + ear_r)
            head_x = (ear_l - ear_r).normalized()
            head_fwd = (nose - ear_mid)
            head_fwd = (head_fwd - head_x * head_fwd.dot(head_x)).normalized()
            head_up = head_x.cross(head_fwd).normalized()
            # Rigify head rest: X=(1,0,0) [left], Y=(0,0,1) [up], Z=(0,-1,0) [forward]
            h_rot = Matrix(((head_x.x, head_up.x, head_fwd.x),
                            (head_x.y, head_up.y, head_fwd.y),
                            (head_x.z, head_up.z, head_fwd.z)))
            neck_name = bones.get("neck")
            head_name = bones.get("head")
            if neck_name and neck_name in arm_obj.data.bones:
                n_rest = arm_obj.data.bones[neck_name].matrix_local.to_3x3()
                blend = rel_chest.to_quaternion().slerp(h_rot.to_quaternion(), 0.4).to_matrix()
                self._set_bone_rotation_world(arm_obj, neck_name, blend @ n_rest, influence * 0.6)
            if head_name and head_name in arm_obj.data.bones:
                self._set_bone_rotation_world(arm_obj, head_name, h_rot, influence)

        # ---- Clavicles / Shoulders ----
        for side, s_idx, other_idx in (("L", 11, 12), ("R", 12, 11)):
            sh_bname = bones.get(f"shoulder_{side}")
            if sh_bname and sh_bname in arm_obj.data.bones and V[s_idx] > 0.35:
                sh_rest = arm_obj.data.bones[sh_bname].matrix_local.to_3x3()
                clav_dir = (W[s_idx] - sh_mid).normalized()
                # Subtle elevation/protraction (35% weight so shoulders look natural, not dislocated)
                target_sh = swing_twist_matrix(rel_chest @ sh_rest, clav_dir)
                q_sh = (rel_chest @ sh_rest).to_quaternion().slerp(target_sh.to_quaternion(), 0.35)
                self._set_bone_rotation_world(arm_obj, sh_bname, q_sh.to_matrix(), influence)

        # ---- Left & Right Arms (FK + IK) ----
        for side, i_sh, i_el, i_wr, i_in, i_pk in (
            ("L", 11, 13, 15, 19, 17),
            ("R", 12, 14, 16, 20, 18),
        ):
            if V[i_sh] < 0.3 or V[i_el] < 0.3:
                continue
            u_dir = (W[i_el] - W[i_sh]).normalized()
            f_dir = (W[i_wr] - W[i_el]).normalized()
            bend_normal = u_dir.cross(f_dir)
            if bend_normal.length_squared < 1e-4:
                bend_normal = Vector((0.0, 0.0, 1.0))
            else:
                bend_normal.normalize()

            u_name = bones.get(f"upper_arm_fk_{side}")
            f_name = bones.get(f"forearm_fk_{side}")
            h_name = bones.get(f"hand_fk_{side}")

            if u_name and u_name in arm_obj.data.bones:
                u_rest = arm_obj.data.bones[u_name].matrix_local.to_3x3()
                u_mat = swing_twist_matrix(u_rest, u_dir, bend_normal, "Z")
                self._set_bone_rotation_world(arm_obj, u_name, u_mat, influence)

            if f_name and f_name in arm_obj.data.bones and V[i_wr] > 0.25:
                f_rest = arm_obj.data.bones[f_name].matrix_local.to_3x3()
                f_mat = swing_twist_matrix(f_rest, f_dir, bend_normal, "Z")
                self._set_bone_rotation_world(arm_obj, f_name, f_mat, influence)

            # Wrist fallback from pose landmarks (if 21-point hand tracker is not currently seeing this hand)
            if h_name and h_name in arm_obj.data.bones and V[i_in] > 0.3 and V[i_pk] > 0.3:
                hand_y = (0.5 * (W[i_in] + W[i_pk]) - W[i_wr]).normalized()
                knuckle_x = (W[i_in] - W[i_pk]).normalized()
                palm_z = (hand_y.cross(knuckle_x) if side == "L" else knuckle_x.cross(hand_y)).normalized()
                h_rest = arm_obj.data.bones[h_name].matrix_local.to_3x3()
                h_mat = swing_twist_matrix(h_rest, hand_y, palm_z, "Z")
                self._set_bone_rotation_world(arm_obj, h_name, h_mat, influence)

            # IK targets (if user selected IK mode)
            if settings.limb_mode == "IK":
                ik_h = bones.get(f"hand_ik_{side}")
                pole_a = bones.get(f"arm_pole_{side}")
                if ik_h and u_name and f_name and u_name in arm_obj.data.bones and f_name in arm_obj.data.bones:
                    sh_pos = self.posed_world.get(u_name, arm_obj.data.bones[u_name].matrix_local).translation
                    u_len = arm_obj.data.bones[u_name].length
                    f_len = arm_obj.data.bones[f_name].length
                    el_pos = sh_pos + u_dir * u_len
                    wr_pos = el_pos + f_dir * f_len
                    self._set_bone_location_world(arm_obj, ik_h, wr_pos, influence)
                    if pole_a:
                        mid = 0.5 * (sh_pos + wr_pos)
                        pole_dir = (el_pos - mid)
                        if pole_dir.length_squared < 1e-4:
                            pole_dir = Vector((0.0, 1.0, 0.0))
                        pole_pos = el_pos + pole_dir.normalized() * 0.35
                        self._set_bone_location_world(arm_obj, pole_a, pole_pos, influence)

        # ---- Left & Right Legs (FK + IK) ----
        for side, i_hip, i_kn, i_an, i_hl, i_to in (
            ("L", 23, 25, 27, 29, 31),
            ("R", 24, 26, 28, 30, 32),
        ):
            if V[i_hip] < 0.25 or V[i_kn] < 0.25:
                continue
            t_dir = (W[i_kn] - W[i_hip]).normalized()
            s_dir = (W[i_an] - W[i_kn]).normalized()
            # Knee plane normal (X axis of Rigify thigh/shin points to character's left +X)
            knee_x = t_dir.cross(s_dir)
            if knee_x.length_squared < 1e-3:
                knee_x = pelvis_x
            else:
                if knee_x.dot(pelvis_x) < 0:
                    knee_x = -knee_x
                knee_x.normalize()

            th_name = bones.get(f"thigh_fk_{side}")
            sh_name = bones.get(f"shin_fk_{side}")
            ft_name = bones.get(f"foot_fk_{side}")

            if th_name and th_name in arm_obj.data.bones:
                th_rest = arm_obj.data.bones[th_name].matrix_local.to_3x3()
                th_mat = swing_twist_matrix(th_rest, t_dir, knee_x, "X")
                self._set_bone_rotation_world(arm_obj, th_name, th_mat, influence)

            if sh_name and sh_name in arm_obj.data.bones and V[i_an] > 0.2:
                sh_rest = arm_obj.data.bones[sh_name].matrix_local.to_3x3()
                sh_mat = swing_twist_matrix(sh_rest, s_dir, knee_x, "X")
                self._set_bone_rotation_world(arm_obj, sh_name, sh_mat, influence)

            if ft_name and ft_name in arm_obj.data.bones and V[i_to] > 0.2:
                foot_dir = (W[i_to] - W[i_hl] if V[i_hl] > 0.2 else W[i_to] - W[i_an]).normalized()
                ft_rest = arm_obj.data.bones[ft_name].matrix_local.to_3x3()
                ft_mat = swing_twist_matrix(ft_rest, foot_dir, knee_x, "X")
                self._set_bone_rotation_world(arm_obj, ft_name, ft_mat, influence)

            if settings.limb_mode in ("IK", "HYBRID") and th_name and sh_name:
                ik_f = bones.get(f"foot_ik_{side}")
                pole_l = bones.get(f"leg_pole_{side}")
                if ik_f and th_name in arm_obj.data.bones and sh_name in arm_obj.data.bones:
                    hp_pos = self.posed_world.get(th_name, arm_obj.data.bones[th_name].matrix_local).translation
                    t_len = arm_obj.data.bones[th_name].length
                    s_len = arm_obj.data.bones[sh_name].length
                    kn_pos = hp_pos + t_dir * t_len
                    an_pos = kn_pos + s_dir * s_len
                    if settings.floor_clamp and an_pos.z < 0.085:
                        an_pos.z = 0.085
                    self._set_bone_location_world(arm_obj, ik_f, an_pos, influence)
                    if pole_l:
                        pole_pos = kn_pos + Vector((0.0, -0.55, 0.0))
                        self._set_bone_location_world(arm_obj, pole_l, pole_pos, influence)

    # ------------------------------------------------------------------ 2. Face & Head Solver (X-Ray Mirror port)
    def _solve_face(self, arm_obj, info, bones, face, t, mirror, influence, settings):
        mat = face.get("m")
        bs = face.get("b") or {}

        # A. Head 3D orientation directly from MediaPipe's 4x4 facialTransformationMatrix (same as X-Ray Mirror.html!)
        if mat and len(mat) == 16:
            fm = self.f_face_m(mat, t)
            # MediaPipe column-major 4x4 matrix in camera space (X right, Y up, Z toward user)
            # Check layout just like X-Ray Mirror.html line 656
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
            # Convert camera space Euler (X=pitch, Y=yaw, Z=roll) to Rigify Head rest axes (X=left, Y=up, Z=forward)
            pitch = -eul.x
            yaw = -eul.y if mirror else eul.y
            roll = eul.z if mirror else -eul.z

            if self.calib_head_rot is None:
                self.calib_head_rot = (pitch, yaw, roll)
            p0, y0, r0 = self.calib_head_rot
            dp, dy, dr = pitch - p0, yaw - y0, roll - r0

            head_name = bones.get("head")
            neck_name = bones.get("neck")
            if neck_name and neck_name in arm_obj.pose.bones:
                nq = Quaternion(Vector((1, 0, 0)), dp * 0.35) @ Quaternion(Vector((0, 1, 0)), dy * 0.35) @ Quaternion(Vector((0, 0, 1)), dr * 0.35)
                self._apply_quat(arm_obj.pose.bones[neck_name], Quaternion().slerp(nq, influence))
            if head_name and head_name in arm_obj.pose.bones:
                hq = Quaternion(Vector((1, 0, 0)), dp * 0.75) @ Quaternion(Vector((0, 1, 0)), dy * 0.75) @ Quaternion(Vector((0, 0, 1)), dr * 0.75)
                self._apply_quat(arm_obj.pose.bones[head_name], Quaternion().slerp(hq, influence))

        if not bs:
            return

        # B. 52 ARKit Blendshapes -> Rigify Face Rig Bones + Mesh Shape Keys
        # Smooth blendshape values
        keys = sorted(bs.keys())
        vals = self.f_face_b([float(bs[k]) for k in keys], t)
        B = dict(zip(keys, vals))

        def get_b(name_l, name_r=None):
            if not name_r:
                return B.get(name_l, 0.0) * influence
            return (B.get(name_r if mirror else name_l, 0.0)) * influence

        pbs = arm_obj.pose.bones

        # 1. Jaw Master (X-Ray Mirror jawPivot.rotation.x + jawLeft/Right/Forward)
        jaw_name = bones.get("jaw")
        if jaw_name and jaw_name in pbs:
            jaw_open = get_b("jawOpen")
            jaw_lr = get_b("jawLeft", "jawRight") - get_b("jawRight", "jawLeft")
            jaw_fwd = get_b("jawForward")
            jq = Quaternion(Vector((1, 0, 0)), jaw_open * 0.45) @ Quaternion(Vector((0, 0, 1)), jaw_lr * 0.2)
            self._apply_quat(pbs[jaw_name], jq)
            pbs[jaw_name].location = Vector((jaw_lr * 0.01, -jaw_fwd * 0.012, 0.0))

        # 2. Eyes Look Direction
        for side, look_in, look_out, look_up, look_dn in (
            ("L", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft"),
            ("R", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight"),
        ):
            eb = pbs.get(f"eye.{side}")
            if eb:
                up = B.get(look_up, 0.0) - B.get(look_dn, 0.0)
                horiz = (B.get(look_out, 0.0) - B.get(look_in, 0.0)) * (1.0 if side == "L" else -1.0)
                if mirror:
                    horiz = -horiz
                eq = Quaternion(Vector((1, 0, 0)), -up * 0.35) @ Quaternion(Vector((0, 1, 0)), horiz * 0.35)
                self._apply_quat(eb, eq)

        # 3. Eyelids (Blink & Wide)
        for side, blink_k, wide_k in (
            ("L", "eyeBlinkLeft", "eyeWideLeft"),
            ("R", "eyeBlinkRight", "eyeWideRight"),
        ):
            src_k = ("eyeBlinkRight" if side == "L" else "eyeBlinkLeft") if mirror else blink_k
            src_w = ("eyeWideRight" if side == "L" else "eyeWideLeft") if mirror else wide_k
            blink = B.get(src_k, 0.0) * influence
            wide = B.get(src_w, 0.0) * influence
            for idx in ("001", "002", "003"):
                lt = pbs.get(f"lid.T.{side}.{idx}")
                lb = pbs.get(f"lid.B.{side}.{idx}")
                if lt:
                    lt.location = Vector((0.0, (-0.013 * blink + 0.005 * wide), 0.0))
                if lb:
                    lb.location = Vector((0.0, (0.005 * blink - 0.002 * wide), 0.0))

        # 4. Eyebrows
        brow_dn_l = get_b("browDownLeft", "browDownRight")
        brow_dn_r = get_b("browDownRight", "browDownLeft")
        brow_in = get_b("browInnerUp")
        brow_out_l = get_b("browOuterUpLeft", "browOuterUpRight")
        brow_out_r = get_b("browOuterUpRight", "browOuterUpLeft")
        for side, dn, out_u in (("L", brow_dn_l, brow_out_l), ("R", brow_dn_r, brow_out_r)):
            for idx, w_in, w_out in (("001", 0.2, 1.0), ("002", 0.6, 0.6), ("003", 1.0, 0.2)):
                bt = pbs.get(f"brow.T.{side}.{idx}")
                if bt:
                    dz = (brow_in * w_in + out_u * w_out - dn * 0.8) * 0.012
                    bt.location = Vector((0.0, dz, 0.0))

        # 5. Mouth / Lips (Smile, Frown, Pucker, Funnel)
        smile_l = get_b("mouthSmileLeft", "mouthSmileRight")
        smile_r = get_b("mouthSmileRight", "mouthSmileLeft")
        frown_l = get_b("mouthFrownLeft", "mouthFrownRight")
        frown_r = get_b("mouthFrownRight", "mouthFrownLeft")
        pucker = get_b("mouthPucker")
        for side, sm, fr, sign in (("L", smile_l, frown_l, 1.0), ("R", smile_r, frown_r, -1.0)):
            lp = pbs.get(f"lips.{side}")
            if lp:
                lp.location = Vector((
                    sign * (sm * 0.009 - pucker * 0.008),
                    (sm - fr) * 0.009,
                    0.0,
                ))

        # 6. Direct ARKit Shape Keys on any child Mesh (Faceit / ReadyPlayerMe / VRM / MetaHuman compatibility)
        if settings.drive_shapekeys:
            for obj in arm_obj.children:
                if obj.type == "MESH" and obj.data.shape_keys and obj.data.shape_keys.key_blocks:
                    kb = obj.data.shape_keys.key_blocks
                    for k, val in B.items():
                        if k in kb:
                            kb[k].value = max(0.0, min(1.0, val * influence))
                        # Also support PascalCase ARKit naming (e.g. JawOpen)
                        pk = k[0].upper() + k[1:]
                        if pk in kb:
                            kb[pk].value = max(0.0, min(1.0, val * influence))

    # ------------------------------------------------------------------ 3. 21-Point Hand Solver (X-Ray Mirror port)
    def _solve_hands(self, arm_obj, info, bones, hands_data, t, mirror, influence):
        pbs = arm_obj.pose.bones
        for side_key in ("L", "R"):
            raw = hands_data.get(side_key)
            if not raw or len(raw) < 21 * 3:
                continue
            # If mirror mode is on, phone's "L"/ "R" was already assigned or we map to character side
            target_side = ("R" if side_key == "L" else "L") if mirror else side_key
            flt = self.f_hand_l if target_side == "L" else self.f_hand_r
            fh = flt(raw, t)

            P = [mp_to_blender_vec(fh[i * 3 : i * 3 + 3], mirror=mirror) for i in range(21)]
            sign = 1.0 if target_side == "L" else -1.0

            # Palm basis (same maths as X-Ray Mirror.html lines 735-747!)
            v_index = P[5] - P[0]
            v_pinky = P[17] - P[0]
            v_mid = (P[9] - P[0]).normalized()
            knuckle_line = (P[5] - P[17]).normalized()     # points from pinky toward index
            palm_normal = (v_index.cross(v_pinky) * sign).normalized()

            # Orient wrist (`hand_fk.L/R`) when full hand landmarks are available
            h_name = bones.get(f"hand_fk_{target_side}")
            if h_name and h_name in arm_obj.data.bones:
                h_rest = arm_obj.data.bones[h_name].matrix_local.to_3x3()
                h_mat = swing_twist_matrix(h_rest, v_mid, palm_normal, "Z")
                self._set_bone_rotation_world(arm_obj, h_name, h_mat, influence)

            # Orient all 15 finger phalanges: thumb.01..03, f_index.01..03, f_middle.01..03, f_ring.01..03, f_pinky.01..03
            for prefix, pairs in FINGER_MAP:
                for seg_idx, (a, b) in enumerate(pairs, start=1):
                    bname = f"{prefix}.0{seg_idx}.{target_side}"
                    if bname not in arm_obj.data.bones:
                        continue
                    seg_dir = (P[b] - P[a]).normalized()
                    if seg_dir.length_squared < 1e-6:
                        continue
                    f_rest = arm_obj.data.bones[bname].matrix_local.to_3x3()
                    # For fingers, Rigify X axis is the curl axis (along knuckle line), Z is dorsal normal
                    twist_hint = palm_normal if prefix != "thumb" else knuckle_line
                    f_mat = swing_twist_matrix(f_rest, seg_dir, twist_hint, "Z")
                    self._set_bone_rotation_world(arm_obj, bname, f_mat, influence)

    # ------------------------------------------------------------------ 4. Keyframe Baking
    def _insert_keyframes(self, arm_obj, info, settings):
        import bpy
        frame_no = bpy.context.scene.frame_current
        pbs = arm_obj.pose.bones
        rot_prop = lambda pb: "rotation_quaternion" if pb.rotation_mode == "QUATERNION" else "rotation_euler"

        tracked = set(info["bones"].values())
        if settings.track_hands:
            for prefix, _ in FINGER_MAP:
                for seg in (1, 2, 3):
                    tracked.add(f"{prefix}.0{seg}.L")
                    tracked.add(f"{prefix}.0{seg}.R")
        if settings.track_face:
            for side in ("L", "R"):
                tracked.add(f"eye.{side}")
                tracked.add(f"lips.{side}")
                for idx in ("001", "002", "003"):
                    tracked.add(f"lid.T.{side}.{idx}")
                    tracked.add(f"lid.B.{side}.{idx}")
                    tracked.add(f"brow.T.{side}.{idx}")

        for bname in tracked:
            pb = pbs.get(bname)
            if not pb:
                continue
            pb.keyframe_insert(data_path=rot_prop(pb), frame=frame_no)
            if bname in ("torso", "jaw_master", "hand_ik.L", "hand_ik.R", "foot_ik.L", "foot_ik.R") or bname.startswith(("lid.", "brow.", "lips.")):
                pb.keyframe_insert(data_path="location", frame=frame_no)

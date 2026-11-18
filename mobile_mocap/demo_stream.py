"""Synthetic full-body + hands + face motion generator for testing without a camera."""

import math
import time


def make_demo_frame(t=None):
    """Return a realistic packet in the exact wire format sent by the mobile web app."""
    if t is None:
        t = time.time()

    # MediaPipe world coords: X right, Y down, Z away from camera (meters, origin at hip center)
    w = [0.0, 0.0, 0.0] * 33
    s = [0.5, 0.5, 0.0] * 33
    v = [0.99] * 33

    def set_pt(idx, x, y, z):
        w[idx * 3 : idx * 3 + 3] = [x, y, z]
        s[idx * 3 : idx * 3 + 3] = [0.5 + x * 0.45, 0.55 + y * 0.45, z * 0.2]

    sway = 0.08 * math.sin(t * 1.4)
    turn = 0.28 * math.sin(t * 0.9)
    ct, st = math.cos(turn), math.sin(turn)

    def rot_y(x, y, z):
        return (x * ct + z * st, y, -x * st + z * ct)

    # Hips (23=L, 24=R)
    set_pt(23, *rot_y(0.11, 0.0, 0.0))
    set_pt(24, *rot_y(-0.11, 0.0, 0.0))

    # Shoulders (11=L, 12=R) — twist slightly more than hips + side lean so spine_fk.001..003 visibly bend & twist
    sh_turn = turn * 1.45 + 0.18 * math.cos(t * 1.3)
    sct, sst = math.cos(sh_turn), math.sin(sh_turn)
    set_pt(11, 0.19 * sct + sway * 0.25, -0.46 + 0.04 * sway, -0.19 * sst)
    set_pt(12, -0.19 * sct + sway * 0.25, -0.46 - 0.04 * sway, 0.19 * sst)

    # Head / Ears / Nose
    nod = 0.14 * math.sin(t * 1.8)
    set_pt(7, *rot_y(0.07, -0.64, 0.02))
    set_pt(8, *rot_y(-0.07, -0.64, 0.02))
    set_pt(0, *rot_y(0.0, -0.65 + nod * 0.08, -0.11))

    # Left arm: waving / gesturing
    la_lift = 0.55 + 0.45 * math.sin(t * 2.2)
    el_l = rot_y(0.42, -0.40 - 0.12 * la_lift, -0.06)
    wr_l = rot_y(0.54, -0.58 - 0.18 * math.sin(t * 3.4), -0.18)
    set_pt(13, *el_l)
    set_pt(15, *wr_l)
    set_pt(19, wr_l[0] + 0.06, wr_l[1] - 0.06, wr_l[2] - 0.03)
    set_pt(17, wr_l[0] + 0.08, wr_l[1] - 0.03, wr_l[2] + 0.02)

    # Right arm: counter-swing
    ra_lift = 0.35 * math.cos(t * 1.7)
    el_r = rot_y(-0.38, -0.26 + 0.08 * ra_lift, -0.05)
    wr_r = rot_y(-0.46, -0.16 - 0.18 * abs(ra_lift), -0.22)
    set_pt(14, *el_r)
    set_pt(16, *wr_r)
    set_pt(20, wr_r[0] - 0.05, wr_r[1] - 0.05, wr_r[2] - 0.04)
    set_pt(18, wr_r[0] - 0.07, wr_r[1] - 0.02, wr_r[2] + 0.01)

    # Legs: weight shift + alternating knee bend
    step = math.sin(t * 1.4)
    kn_l_z = -0.12 * max(0.0, step)
    kn_r_z = -0.12 * max(0.0, -step)
    set_pt(25, 0.11, 0.42, kn_l_z)
    set_pt(27, 0.11, 0.82 - 0.06 * max(0.0, step), 0.04)
    set_pt(29, 0.11, 0.86 - 0.06 * max(0.0, step), 0.07)
    set_pt(31, 0.11, 0.86 - 0.06 * max(0.0, step), -0.09)

    set_pt(26, -0.11, 0.42, kn_r_z)
    set_pt(28, -0.11, 0.82 - 0.06 * max(0.0, -step), 0.04)
    set_pt(30, -0.11, 0.86 - 0.06 * max(0.0, -step), 0.07)
    set_pt(32, -0.11, 0.86 - 0.06 * max(0.0, -step), -0.09)

    # 21-point hands in MediaPipe hand-world coords (palm facing the camera, fingers up).
    # "L" = the performer's LEFT hand: seen un-mirrored its thumb sits toward image -X.
    def make_hand(side, phase):
        s = 1.0 if side == "L" else -1.0
        pts = [[0.0, 0.0, 0.0] for _ in range(21)]
        curl = 0.25 + 0.55 * (0.5 + 0.5 * math.sin(t * 2.6 + phase))
        # Thumb (1..4): out toward the thumb side, curling across the palm (toward camera = -Z)
        tc = 0.4 * curl
        for j in range(1, 5):
            pts[j] = [-s * (0.022 + 0.017 * j) + s * 0.012 * j * tc, -0.012 * j, -0.010 * j * (0.5 + tc)]
        # 4 fingers (5..20): index nearest the thumb
        for f_idx, x_off in enumerate((-0.03, -0.01, 0.01, 0.03)):
            base = 5 + f_idx * 4
            pts[base] = [s * x_off, -0.08, 0.0]
            y, z = -0.08, 0.0
            ang = 0.0
            for seg in range(1, 4):
                ang += curl * (0.45 + 0.1 * seg)
                y += -0.024 * math.cos(ang)
                z += -0.024 * math.sin(ang)          # palm faces camera -> flexion moves toward -Z
                pts[base + seg] = [s * x_off, y, z]
        flat = []
        for p in pts:
            flat.extend(p)
        return flat

    # 4x4 face matrix (rotation + translation)
    hy = 0.25 * math.sin(t * 1.1)
    hx = 0.12 * math.sin(t * 1.7)
    cy, sy = math.cos(hy), math.sin(hy)
    cx, sx = math.cos(hx), math.sin(hx)
    face_m = [
        cy,      sx * sy,  cx * sy, 0.0,
        0.0,     cx,      -sx,      0.0,
        -sy,     sx * cy,  cx * cy, 0.0,
        0.0,     0.0,     -45.0,    1.0,
    ]

    blink = 1.0 if (int(t * 2.5) % 9 == 0) else 0.0
    face_b = {
        "jawOpen": 0.25 + 0.25 * math.sin(t * 3.1),
        "mouthSmileLeft": 0.4 + 0.3 * math.sin(t * 1.3),
        "mouthSmileRight": 0.4 + 0.3 * math.sin(t * 1.3),
        "browInnerUp": 0.3 + 0.3 * math.sin(t * 1.9),
        "browOuterUpLeft": 0.25 + 0.25 * math.sin(t * 1.9),
        "browOuterUpRight": 0.25 + 0.25 * math.sin(t * 1.9),
        "eyeBlinkLeft": blink,
        "eyeBlinkRight": blink,
    }

    return {
        "type": "frame",
        "t": int(t * 1000),
        "pose": {"w": w, "s": s, "v": v, "has_face": True},
        "hands": {"L": make_hand("L", 0.0), "R": make_hand("R", 1.2)},
        "hs": {
            "L": [0.68 + 0.08 * math.sin(t * 0.9), 0.45 + 0.10 * math.sin(t * 1.3), 0.08],
            "R": [0.32 + 0.08 * math.cos(t * 0.8), 0.50 + 0.08 * math.cos(t * 1.1), 0.08],
        },
        "face": {"m": face_m, "b": face_b},
    }

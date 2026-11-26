"""Signal filters and deadband gates used to eliminate camera-tracking jitter and idle drift."""

import math
from mathutils import Quaternion


class OneEuro:
    """One Euro filter (Casiez et al. 2012) with velocity deadzone for a fixed-size list of floats.

    * min_cutoff: lower = smoother when standing still (Hz)
    * beta:       higher = less lag when moving fast
    * deadzone:   ignore sub-millimeter / sub-degree micro-jitter when stationary
    * min_cutoff=None bypasses filtering entirely (raw tracking, zero added latency)
    """

    def __init__(self, min_cutoff=1.1, beta=0.25, d_cutoff=1.0, deadzone=0.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.deadzone = deadzone
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, values, t):
        if self.x is None or len(values) != len(self.x) or t is None or self.t is None:
            self.x = list(values)
            self.dx = [0.0] * len(values)
            self.t = t
            return list(values)
        if t == self.t:
            return list(self.x)
        if self.min_cutoff is None:
            self.x = list(values)
            self.t = t
            return list(values)
        if t < self.t:
            # Timestamp jumped backwards (e.g. video looped or client reconnected):
            # keep smoothing continuity instead of snapping to raw unfiltered input.
            dt = 1.0 / 30.0
        else:
            dt = max(1e-3, min(0.5, t - self.t))
        self.t = t
        a_d = self._alpha(self.d_cutoff, dt)
        dz = self.deadzone
        out = []
        for i, v in enumerate(values):
            diff = v - self.x[i]
            if dz > 0.0 and abs(diff) < dz:
                # Softly attenuate micro-noise inside deadzone so stationary joints stay locked
                diff *= (abs(diff) / dz) ** 2
                v = self.x[i] + diff
            dx = (v - self.x[i]) / dt
            edx = self.dx[i] + a_d * (dx - self.dx[i])
            self.dx[i] = edx
            a = self._alpha(self.min_cutoff + self.beta * abs(edx), dt)
            xi = self.x[i] + a * (v - self.x[i])
            self.x[i] = xi
            out.append(xi)
        return out


class BoneQuatFilter:
    """Per-bone quaternion SLERP + angular deadzone filter.

    Prevents a bone from drifting or twitching when the limb is stationary, and
    smoothly returns low-confidence / off-screen bones back toward rest pose.
    """

    def __init__(self):
        self.q_state = {}      # bone_name -> Quaternion
        self.t_state = {}      # bone_name -> float

    def reset(self):
        self.q_state.clear()
        self.t_state.clear()

    def filter(self, bname, target_q, t, min_cutoff=1.4, beta=0.35, deadzone_rad=0.012):
        prev = self.q_state.get(bname)
        t_prev = self.t_state.get(bname)
        if prev is None or t_prev is None or t is None:
            q = target_q.normalized()
            self.q_state[bname] = q
            self.t_state[bname] = t
            return q
        if t == t_prev:
            return prev
        if min_cutoff is None and deadzone_rad <= 0.0:
            q = target_q.normalized()
            self.q_state[bname] = q
            self.t_state[bname] = t
            return q
        if t < t_prev:
            dt = 1.0 / 30.0
        else:
            dt = max(1e-3, min(0.25, t - t_prev))
        self.t_state[bname] = t

        # Ensure shortest hemisphere
        tq = target_q.normalized()
        if prev.dot(tq) < 0.0:
            tq = Quaternion((-tq.w, -tq.x, -tq.y, -tq.z))

        # Angular difference in radians
        dot = max(-1.0, min(1.0, abs(prev.dot(tq))))
        ang = 2.0 * math.acos(dot)

        # Deadzone gate: if rotation changed by less than deadzone_rad (~0.7 deg), suppress jitter
        if ang < deadzone_rad:
            ratio = (ang / max(1e-6, deadzone_rad)) ** 2
            tq = prev.slerp(tq, ratio)
            ang *= ratio

        if min_cutoff is None:
            out = tq.normalized()
            self.q_state[bname] = out
            return out
        vel = ang / dt
        cutoff = min_cutoff + beta * vel
        tau = 1.0 / (2.0 * math.pi * max(0.05, cutoff))
        alpha = max(0.02, min(1.0, 1.0 / (1.0 + tau / dt)))

        out = prev.slerp(tq, alpha).normalized()
        self.q_state[bname] = out
        return out

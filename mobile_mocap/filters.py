"""Signal filters used to remove camera-tracking jitter."""

import math


class OneEuro:
    """One Euro filter (Casiez et al. 2012) for a fixed-size list of floats.

    min_cutoff: lower = smoother when still (Hz)
    beta:       higher = less lag when moving fast
    """

    def __init__(self, min_cutoff=1.2, beta=0.25, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, values, t):
        if self.x is None or len(values) != len(self.x) or t is None or self.t is None or t <= self.t:
            self.x = list(values)
            self.dx = [0.0] * len(values)
            self.t = t
            return list(values)
        dt = max(1e-3, min(0.5, t - self.t))
        self.t = t
        a_d = self._alpha(self.d_cutoff, dt)
        out = []
        for i, v in enumerate(values):
            dx = (v - self.x[i]) / dt
            edx = self.dx[i] + a_d * (dx - self.dx[i])
            self.dx[i] = edx
            a = self._alpha(self.min_cutoff + self.beta * abs(edx), dt)
            xi = self.x[i] + a * (v - self.x[i])
            self.x[i] = xi
            out.append(xi)
        return out

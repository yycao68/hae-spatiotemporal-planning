"""
Common building blocks for the spatiotemporal trajectory-optimization benchmark.

This module provides:
  * A discrete triple-integrator (Piecewise-Jerk) model with *offline* precomputed
    batch-propagation matrices  (state X = [p, v, a]^T,  control u = jerk).
  * Closed-loop world / collision utilities shared by every planner.
  * Ride-comfort metrics (peak jerk, ISO-2631 frequency-weighted RMS acceleration).

The same model object is shared by all three planners so that the *only* thing that
differs between them is the optimization architecture, not the vehicle dynamics.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


# --------------------------------------------------------------------------- #
#  Triple-integrator (Piecewise-Jerk) model with precomputed batch matrices
# --------------------------------------------------------------------------- #
class TripleIntegrator:
    """
    Single-axis third-order integrator discretised at a fixed step ``dt``.

        X_{k+1} = A_d X_k + B_d u_k ,   X = [p, v, a]^T ,  u = jerk.

    Because the model is time-invariant, the batch matrices that map an initial
    state and a whole jerk sequence to the predicted position / velocity /
    acceleration trajectories are *constant* and are precomputed once here -- this
    mirrors the paper's "offline-frozen state-transition matrix" claim.
    """

    def __init__(self, N: int = 40, dt: float = 0.2):
        self.N = N
        self.dt = dt

        self.A = np.array([[1.0, dt, 0.5 * dt ** 2],
                           [0.0, 1.0, dt],
                           [0.0, 0.0, 1.0]])
        self.B = np.array([[dt ** 3 / 6.0],
                           [dt ** 2 / 2.0],
                           [dt]])

        # Free response  F[k] = A^(k+1)   (state at step k+1 from X0, no control)
        # Forced response Phi[k, i] = (A^(k-i) B)   for i <= k.
        self.F = np.zeros((N, 3, 3))
        self.Phi = np.zeros((N, N, 3))          # Phi[k, i, :] -> contribution of u_i
        Apow = [np.linalg.matrix_power(self.A, p) for p in range(N + 1)]
        for k in range(N):
            self.F[k] = Apow[k + 1]
            for i in range(k + 1):
                self.Phi[k, i] = (Apow[k - i] @ self.B).flatten()

        # Convenience: per-channel constant maps  state_channel = M_free @ X0 + M_u @ U
        self.Mp_free = self.F[:, 0, :]          # (N,3) position free response
        self.Mv_free = self.F[:, 1, :]
        self.Ma_free = self.F[:, 2, :]
        self.Mp_u = self.Phi[:, :, 0]           # (N,N) position vs jerk
        self.Mv_u = self.Phi[:, :, 1]
        self.Ma_u = self.Phi[:, :, 2]

    def propagate(self, X0: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Return trajectory of shape (N, 3) given X0 (3,) and jerk seq U (N,)."""
        X0 = np.asarray(X0, float).reshape(3)
        U = np.asarray(U, float).reshape(self.N)
        p = self.Mp_free @ X0 + self.Mp_u @ U
        v = self.Mv_free @ X0 + self.Mv_u @ U
        a = self.Ma_free @ X0 + self.Ma_u @ U
        return np.stack([p, v, a], axis=1)


# --------------------------------------------------------------------------- #
#  Vehicle / world geometry
# --------------------------------------------------------------------------- #
LANE_WIDTH = 3.5
CAR_LEN = 4.5
CAR_WID = 2.0

# Longitudinal / lateral half-extents used for collision and corridor margins.
LON_HALF = CAR_LEN              # full car length as a conservative bumper-to-bumper gap
LAT_HALF = CAR_WID              # full car width

# Planning corridor keeps an extra comfort buffer beyond the hard collision box,
# so that tracking the corridor boundary is not itself a collision.
LON_MARGIN = LON_HALF + 2.0


def collision(s_e, l_e, s_o, l_o,
              lon=LON_HALF, lat=LAT_HALF) -> bool:
    """Axis-aligned box overlap test between ego and one obstacle."""
    return (abs(s_e - s_o) < lon) and (abs(l_e - l_o) < lat)


# --------------------------------------------------------------------------- #
#  Ride-comfort metrics
# --------------------------------------------------------------------------- #
def peak_jerk(accel: np.ndarray, dt: float) -> float:
    """Max |d a / dt| of an acceleration time series (m/s^3)."""
    if len(accel) < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(accel)) / dt))


def iso2631_weighted_rms(accel: np.ndarray, dt: float) -> float:
    """
    ISO-2631 style frequency-weighted RMS acceleration.

    A band-pass filter (~0.5-2 Hz, the band most associated with motion sickness
    and subjective panic) approximates the comfort weighting curve W_k.
    """
    accel = np.asarray(accel, float)
    if len(accel) < 8:
        return float(np.sqrt(np.mean(accel ** 2))) if len(accel) else 0.0
    fs = 1.0 / dt
    ny = fs / 2.0
    lo, hi = 0.5 / ny, min(2.0 / ny, 0.99)
    if lo >= hi:
        aw = accel
    else:
        b, a = signal.butter(2, [lo, hi], btype="band")
        aw = signal.filtfilt(b, a, accel)
    return float(np.sqrt(np.mean(aw ** 2)))

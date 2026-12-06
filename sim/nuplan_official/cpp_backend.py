"""HAE-Async of the nuPlan wrapper with its primary loop in C++ (the hae_cpp module, sim/latency/cpp).

The tuned planner's comfort QP, nominal braking bound, lateral-shift offsets, turn-limit acceleration cap and heading margin
are passed to the C++ loop; the off-loop escape ladder stays the Python oracle (HAE-Sync with the same comfort limits), as
in `async_comfort_class`. Build the module first:

    cmake -S sim/latency/cpp -B sim/latency/cpp/build -DHAE_PYTHON=ON -DHAE_CLARABEL=OFF -DPython_EXECUTABLE=$(which python3)
    cmake --build sim/latency/cpp/build -j

`HAE_CPP_BUILD` overrides the build directory.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (SIM, os.path.join(SIM, "latency")):
    if path not in sys.path:
        sys.path.insert(0, path)

from cpp_planner import CppAsyncHAE, _constants  # noqa: E402


def obstacle_row(ob):
    """The (kind, s0, v0, a0, l0, ldot, t_now, sh, half_w, hold_length, follows, s) row of one obstacle."""
    kind = type(ob).__name__
    if kind in ("HeldStop", "VirtualStop"):
        if kind == "VirtualStop" and np.isfinite(ob.t_end):
            raise TypeError("the C++ loop supports a stop line that is never released")
        return (1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., float(ob.s))
    if kind != "Predicted":
        raise TypeError(f"the C++ loop supports constant-velocity predictions and stop lines, not {kind}")
    return (0., ob.s0, ob.v0, ob.a0, ob.l0, ob.ldot, ob.t_now, ob.sh, ob.half_w, ob.hold_length,
            float(bool(getattr(ob, "follows", True))), 0.)


class CppAsyncComfort(CppAsyncHAE):
    name = "HAE-async (tuned), primary loop in C++"

    def __init__(self, model, qp_limits=None, *, sharp_aeb=False):
        import hae_cpp
        from async_coupled_planner import CoupledAsyncHAE
        from coupled_planner import make_qp
        from nuplan_official.hae_nuplan_planner import PlannerVariant, _planner_class
        limits = dict(qp_limits or {})
        self._a_min = limits.pop("a_min", None)
        super().__init__(model, sharp_aeb=sharp_aeb)
        if limits:
            # the oracle of the tuned HAE-Async is HAE-Sync with the same comfort limits (async_comfort_class)
            self._oracle = _planner_class(PlannerVariant.HAE_SYNC.value, dict(qp_limits))(
                model, self._oracle.v_des, sharp_aeb=self._oracle.sharp_aeb)
            kw = make_qp(model, prepare_backstop=False, **limits)._bk_kw
            self._comfort = dict(N=model.N, dt=model.dt, k_hard=kw["k_hard"], v_max=kw["v_max"], a_max=kw["a_max"],
                                 j_max=kw["j_max"], jl_max=kw["jl_max"], w_v=kw["w_v"], w_l=kw["w_l"], w_j=kw["w_j"],
                                 w_slack=kw["w_slack"], max_iter=CoupledAsyncHAE.PRIMARY_ITERS,
                                 ref_rise=kw.get("ref_rise"))
        else:
            self._comfort = {}
        self._module = hae_cpp

    def _build(self, scn):
        import nuplan_replay as R
        corridor, qp, loop = _constants(self.m)
        ref = getattr(scn, "ref", None)
        if ref is not None:
            ref_s, kappa = np.asarray(ref.s, float), scn.sgn * R.ref_curvature(ref)
        else:
            ref_s, kappa = np.zeros(0), np.zeros(0)
        nominal = float(self._a_min) if self._a_min is not None else float(CppAsyncHAE_NOMINAL_AMIN())
        self._loop = self._module.AsyncPrimaryLoop(self._qp_config, qp, corridor, self._hae, loop, float(self.v_des),
                                                   ref_s.tolist(), np.asarray(kappa, float).tolist(), self._comfort, nominal)

    def plan(self, scn, X0_lon, X0_lat, t0):
        import scenarios
        if self._loop is None:
            self._build(scn)
        o = self._oracle
        obstacles = [obstacle_row(ob) for ob in scn.obstacles]
        allow = bool(getattr(scn, "allow_lane_change", False))
        desired = float(getattr(scn, "desired_speed", self.v_des))
        lon0 = [float(x) for x in np.asarray(X0_lon)[:3]]
        lat0 = [float(x) for x in np.asarray(X0_lat)[:3]]
        shift_of, cap_of = getattr(scn, "target_offsets", None), getattr(scn, "accel_cap", None)
        offsets = [] if shift_of is None else [float(x) for x in np.asarray(shift_of(X0_lon, self.m), float)]
        capped = None if cap_of is None else cap_of(X0_lon, self.m)
        cap = math.nan if capped is None else float(capped)

        def oracle_level():
            o.stagnation, o.last_s, o.l1_active = 0, None, False
            _, _, info = o.plan(scn, X0_lon, X0_lat, t0)
            return int(info.get("escape_level", 4))

        lon, lat, status, level, hold, launched, cycle_ns, oracle_ns, osqp_iters = self._loop.plan(
            obstacles, allow, desired, lon0, lat0, float(t0), oracle_level, float(scenarios.EGO_EXTRA), offsets, cap)
        if launched:
            self.oracle_ms.append(oracle_ns / 1e6)
        info = dict(status=status, escape_level=int(level), escaped=int(level) > 0, hold_brake=bool(hold),
                    aeb=False, latency_ms=cycle_ns / 1e6, osqp_iters=int(osqp_iters))
        return lon, lat, info


def CppAsyncHAE_NOMINAL_AMIN():
    from async_coupled_planner import CoupledAsyncHAE
    return CoupledAsyncHAE.NOMINAL_AMIN

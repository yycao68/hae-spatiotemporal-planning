"""HAE-async with its primary loop in C++ (sim/latency/cpp, the hae_cpp module), as a
planner for the nuPlan replay (nuplan_replay.py --planners cpp_async_hae).

Each cycle runs the C++ loop (AsyncPrimaryLoop). When the loop launches an escape it
calls back into the Python ladder (CoupledSingleStageHAE, the same off-loop oracle as
async_coupled_planner.CoupledAsyncHAE) for the level. The reported latency_ms is the
C++ loop's own time, without that callback, as CoupledAsyncHAE reports its primary
loop without the escape.

Build the module first:
    cmake -S sim/latency/cpp -B sim/latency/cpp/build -DHAE_PYTHON=ON -DPython_EXECUTABLE=$(which python3)
    cmake --build sim/latency/cpp/build -j
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.environ.get("HAE_CPP_BUILD", os.path.join(HERE, "cpp", "build"))
if BUILD not in sys.path:
    sys.path.insert(0, BUILD)


def _constants(model):
    import scenarios
    import coupled_planner as C
    import planners as PL
    import nuplan_replay as R
    from async_coupled_planner import CoupledAsyncHAE as A
    from common import LANE_WIDTH, A_BUDGET
    H = C.CoupledSingleStageHAE
    corridor = dict(ego_half_w=scenarios.EGO_HALF_W, obs_half_w=scenarios.OBS_HALF_W, lat_buffer=scenarios.LAT_BUFFER,
                    lon_margin=scenarios.LON_MARGIN, lon_half=scenarios.LON_HALF, lane_width=LANE_WIDTH,
                    pred_lat_t=R.PRED_LAT_T, v_cap=R.Predicted.V_CAP)
    qp = dict(solve_margin=C.SOLVE_MARGIN, rollout_tol=C.ROLLOUT_TOL, heading_tan=C.HEADING_TAN,
              lat_road_lo=C.LAT_ROAD_LO, lat_road_hi=C.LAT_ROAD_HI, entry_lat_scale=C.ENTRY_LAT_SCALE,
              wheelbase=C.WHEELBASE, steer_max=C.STEER_MAX, steer_rate_max=C.STEER_RATE_MAX,
              steer_v_floor=C.STEER_V_FLOOR, a_budget=A_BUDGET, aeb_release_request=PL.AEB_RELEASE_REQUEST,
              aeb_first_jerk_min=PL.AEB_FIRST_JERK_MIN)
    escape_ms = A.ESCAPE_MS
    if escape_ms is None:
        raise ValueError("cpp_async_hae needs the deterministic escape delay (escape_ms > 0)")
    loop = dict(stall_v=H.STALL_V, clear_range=H.CLEAR_RANGE, clear_lat=H.CLEAR_LAT, l2_ratio=H.L2_RATIO,
                clear_cycles=A.CLEAR_CYCLES, clear_cycles_l3=A.CLEAR_CYCLES_L3, l4_relaunch=A.L4_RELAUNCH,
                cooldown=A.COOLDOWN, escape_ms=float(escape_ms), centripetal_max=C.CENTRIPETAL_MAX,
                cycle_iters=int(A.CYCLE_ITERS or 0))
    return corridor, qp, loop


def _obstacle(ob):
    # by attributes, not isinstance: in the replay's worker processes the script's
    # classes live in __mp_main__, not in nuplan_replay
    kind = type(ob).__name__
    if kind == "HeldStop":
        return (1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., float(ob.s))
    if kind != "Predicted":
        raise TypeError(f"cpp_async_hae supports CV/CA predictions and stop lines, not {kind}")
    return (0., ob.s0, ob.v0, ob.a0, ob.l0, ob.ldot, ob.t_now, ob.sh, ob.half_w, ob.hold_length,
            float(bool(getattr(ob, "follows", True))), 0.)


class CppAsyncHAE:
    name = "HAE-async, primary loop in C++"
    FIRST_SOLVE_COMPILES = False
    CPP_LADDER = False          # True: the escape ladder in C++ too (CppFullAsyncHAE)
    LADDER_CLARABEL = False     # experiment: the C++ ladder's QP on Clarabel instead of OSQP

    def __init__(self, model, v_des=16.7, *, sharp_aeb=False):
        import hae_cpp
        from async_coupled_planner import CoupledAsyncHAE
        from coupled_planner import CoupledSingleStageHAE
        self.m, self.v_des = model, v_des
        self._oracle = CoupledSingleStageHAE(model, v_des, sharp_aeb=sharp_aeb)
        kw = self._oracle.qp._bk_kw
        self._qp_config = dict(N=model.N, dt=model.dt, k_hard=kw["k_hard"], v_max=kw["v_max"], a_max=kw["a_max"],
                               j_max=kw["j_max"], jl_max=kw["jl_max"], w_v=kw["w_v"], w_l=kw["w_l"], w_j=kw["w_j"],
                               w_slack=kw["w_slack"], max_iter=CoupledAsyncHAE.PRIMARY_ITERS,
                               ref_rise=kw.get("ref_rise"))
        o = self._oracle
        self._hae = dict(l1_lambda=o.L1_LAMBDA, l1_vref=o.L1_VREF, sharp_aeb=bool(o.sharp_aeb))
        self._module = hae_cpp
        self._loop = None
        self._ladder = None
        self.oracle_ms = []

    def reset(self):
        """Episode start (as CoupledAsyncHAE.reset): the next plan() builds a fresh C++
        loop (and ladder) from that scenario's reference."""
        self._loop = None
        self._ladder = None
        self.oracle_ms = []

    def _build(self, scn):
        import nuplan_replay as R
        corridor, qp, loop = _constants(self.m)
        ref = getattr(scn, "ref", None)
        if ref is not None:
            ref_s, kappa = np.asarray(ref.s, float), scn.sgn * R.ref_curvature(ref)
        else:
            ref_s, kappa = np.zeros(0), np.zeros(0)
        self._loop = self._module.AsyncPrimaryLoop(self._qp_config, qp, corridor, self._hae, loop, float(self.v_des),
                                                   ref_s.tolist(), np.asarray(kappa, float).tolist())
        if self.CPP_LADDER:
            if not getattr(self._module, "has_clarabel", False):
                raise RuntimeError("cpp_full_async_hae needs hae_cpp built with the Clarabel backstop "
                                   "(-DHAE_CLARABEL=ON, Rust/cargo installed); without it the ladder has no backstop")
            import coupled_planner as C
            o = self._oracle
            ladder_cfg = dict(self._qp_config, max_iter=int(o.qp.max_iter), clarabel_only=bool(self.LADDER_CLARABEL))
            ladder = dict(stall_ds=o.STALL_DS, stall_v=o.STALL_V, clear_range=o.CLEAR_RANGE, clear_lat=o.CLEAR_LAT,
                          stall_count=o.STALL_COUNT, l2_ratio=o.L2_RATIO, l2_gain=o.L2_GAIN,
                          max_escape_level=o.max_escape_level, centripetal_max=C.CENTRIPETAL_MAX)
            self._ladder = self._module.EscapeLadder(ladder_cfg, qp, corridor, self._hae, ladder, float(self.v_des),
                                                     ref_s.tolist(), np.asarray(kappa, float).tolist())

    def plan(self, scn, X0_lon, X0_lat, t0):
        if self._loop is None:
            self._build(scn)
        o = self._oracle

        obstacles = [_obstacle(ob) for ob in scn.obstacles]
        allow = bool(getattr(scn, "allow_lane_change", False))
        desired = float(getattr(scn, "desired_speed", self.v_des))
        lon0 = [float(x) for x in np.asarray(X0_lon)[:3]]
        lat0 = [float(x) for x in np.asarray(X0_lat)[:3]]

        def oracle_level():
            if self._ladder is not None:
                return int(self._ladder.plan(obstacles, allow, desired, lon0, lat0, float(t0))[0])
            o.stagnation, o.last_s, o.l1_active = 0, None, False
            _, _, info = o.plan(scn, X0_lon, X0_lat, t0)
            return int(info.get("escape_level", 4))

        lon, lat, status, level, hold, launched, cycle_ns, oracle_ns, osqp_iters = self._loop.plan(
            obstacles, allow, desired, lon0, lat0, float(t0), oracle_level)
        if launched:
            self.oracle_ms.append(oracle_ns / 1e6)
        info = dict(status=status, escape_level=int(level), escaped=int(level) > 0, hold_brake=bool(hold),
                    aeb=False, latency_ms=cycle_ns / 1e6, osqp_iters=int(osqp_iters))
        return lon, lat, info


class CppFullAsyncHAE(CppAsyncHAE):
    """HAE-async entirely in C++: the primary loop and the escape ladder (with the
    exact backstop on Clarabel). The Python oracle is still constructed (its
    parameters configure the C++ ladder) but never called."""
    name = "HAE-async, primary loop and ladder in C++"
    CPP_LADDER = True


class CppFullAsyncHAEClarabel(CppFullAsyncHAE):
    """Experiment: HAE-async in C++ with the escape ladder's QP on Clarabel instead of
    OSQP (a tighter ladder time; the primary loop is unchanged)."""
    name = "HAE-async in C++, ladder on Clarabel"
    LADDER_CLARABEL = True

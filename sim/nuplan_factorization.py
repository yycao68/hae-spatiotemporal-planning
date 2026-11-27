"""
Factorization-reuse ablation on QP instances recorded from nuPlan closed loop.

The coupled QP has a fixed Hessian and constraint matrix; each cycle changes only
q, l, u (DirectCoupledOSQP). This script records every fast-path QP the
synchronous HAE planner solves on a sample of nuPlan windows (past-only CV
prediction, non-reactive agents), then re-solves the identical instance sequence
three ways with the same OSQP settings:

  reuse    osqp.update(q, l, u) + solve            (the method: KKT factor kept)
  numeric  osqp.update(Px=P, q, l, u) + solve      (same sparsity -> symbolic
                                                    analysis reused, numeric
                                                    re-factorization every solve:
                                                    the cost a state-dependent
                                                    Hessian would pay)
  fresh_*  new OSQP().setup(P, q, A, l, u) + solve   (symbolic + numeric each
           solve), cold / warm-started with the previous primal x / with x and y

Reported per solve: wall time, OSQP setup / update / solve times, iterations,
and agreement of the solutions across modes.
Run:  python3 nuplan_factorization.py [--windows 120] [--out ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import warnings

import numpy as np
import osqp

import nuplan_replay as R
from common import TripleIntegrator

HERE = os.path.dirname(os.path.abspath(__file__))

class _RecordingOSQP(osqp.OSQP):
    def setup(self, P, q, A, l, u, **kw):
        self._cap = (P.copy(), A.copy(), kw)
        return super().setup(P, q, A, l, u, **kw)


def record(n_windows, seed=0):
    from coupled_planner import CoupledSingleStageHAE
    R._init(dict(d0=R.DEFAULT_D0))
    model = TripleIntegrator(N=40, dt=0.2)
    dbs = sorted(glob.glob(os.path.join(R.DB_DIR, "*.db")))
    rng = np.random.default_rng(seed)
    cands = []
    for db in dbs:                    # timestamp range only (a full load_log per db before 2026-11-26)
        for t0 in np.arange(1.0, R.log_duration(db), R.WINDOW_STRIDE):
            cands.append((db, float(t0)))
    pick = sorted(rng.choice(len(cands), size=min(n_windows, len(cands)), replace=False))
    seqs, cache = [], {}
    for i in pick:
        db, t0 = cands[i]
        if db not in cache:
            cache.clear()
            log = R.load_log(db)
            cache[db] = (log, R.LaneMap(log["map"]))      # map and KD-tree once per log
        log, lane_map = cache[db]
        w, _ = R.build_window(log, t0, lane_map, "log", "cv")
        if w is None:
            continue
        scn, meta = w
        p = CoupledSingleStageHAE(model, v_des=meta["v_des"])
        seq = []
        orig = p.qp.solve

        def rec(x0_6, s_lb, s_ub, l_target, ref_v, amin=-5.0, c_hae=None, backstop=True,
                s_lb_hard=None, _seq=seq, _orig=orig):
            _seq.append((np.array(x0_6, float), np.array(s_lb, float), np.array(s_ub, float),
                         float(l_target), float(ref_v), float(amin),
                         None if c_hae is None else np.array(c_hae, float),
                         None if s_lb_hard is None else np.array(s_lb_hard, float)))
            return _orig(x0_6, s_lb, s_ub, l_target, ref_v, amin, c_hae, backstop, s_lb_hard)
        p.qp.solve = rec
        R.replay(p, scn, meta)
        seqs.append(seq)
    return seqs


class _Proxy:
    """Stands in for DirectCoupledOSQP.prob and applies one of the three modes."""

    def __init__(self, prob, mode):
        self.prob, self.mode = prob, mode
        self.P, self.A, settings = prob._cap
        self.kw = dict(settings)
        self.qlu = None
        self.prev = None
        self.t_wall = 0.0
        self.info = None

    def update(self, q=None, l=None, u=None):
        self.qlu = (q.copy(), l.copy(), u.copy())

    def update_settings(self, **kw):
        self.prob.update_settings(**kw)
        self.kw.update(kw)

    def warm_start(self, x=None, y=None):
        # DirectCoupledOSQP restores the last converged (x, y) after a failed
        # solve; the fresh modes carry it into the next setup instead
        if self.mode in ("reuse", "numeric"):
            self.prob.warm_start(x=x, y=y)
        self.prev = (x, y)

    def solve(self):
        q, l, u = self.qlu
        t0 = time.perf_counter()
        if self.mode == "reuse":
            self.prob.update(q=q, l=l, u=u)
            res = self.prob.solve()
        elif self.mode == "numeric":
            self.prob.update(Px=self.P.data, q=q, l=l, u=u)
            res = self.prob.solve()
        else:
            pr = osqp.OSQP()
            kw = dict(self.kw)
            if self.mode == "fresh_cold":
                kw["warm_start"] = False
            pr.setup(self.P, q, self.A, l, u, **kw)
            if self.prev is not None and self.mode == "fresh_warm_xy":
                pr.warm_start(x=self.prev[0], y=self.prev[1])
            elif self.prev is not None and self.mode == "fresh_warm_x":
                pr.warm_start(x=self.prev[0])
            res = pr.solve()
        self.t_wall = time.perf_counter() - t0
        # converged to eps only, as DirectCoupledOSQP (status 1 with finite y);
        # before 2026-11-26 a solved_inaccurate (2) iterate was kept here, so the
        # fresh_warm modes followed a different warm-start sequence than "reuse"
        if (res.info.status_val == 1 and res.y is not None and np.all(np.isfinite(res.y))):
            self.prev = (res.x.copy(), res.y.copy())
        self.info = res.info
        return res


def replay_mode(seqs, mode):
    from coupled_planner import DirectCoupledOSQP
    model = TripleIntegrator(N=40, dt=0.2)
    rows = []
    for seq in seqs:
        qp = DirectCoupledOSQP(model, solver=_RecordingOSQP())
        px = _Proxy(qp.prob, mode)
        qp.prob = px
        for args in seq:
            X, st, _ = qp.solve(*args[:7], backstop=False,
                                s_lb_hard=args[7] if len(args) > 7 else None)
            inf = px.info
            if inf is None:          # inverted corridor: rejected before OSQP
                continue
            rows.append(dict(wall_ms=px.t_wall * 1e3, setup_ms=inf.setup_time * 1e3,
                             update_ms=inf.update_time * 1e3, solve_ms=inf.solve_time * 1e3,
                             iters=int(inf.iter), ok=X is not None,
                             X=None if X is None else X[[0, 1, 3], :].ravel()))
            px.info = None
    return rows


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=120)
    ap.add_argument("--out", default=os.path.join(HERE, "nuplan_results", "factorization.json"))
    args = ap.parse_args()
    t0 = time.time()
    directory = os.path.dirname(os.path.abspath(args.out))
    seqs = record(args.windows)
    if not any(seqs):
        raise SystemExit("No QP solves recorded; check replay inputs")
    print(f"recorded {sum(map(len, seqs))} QP solves from {len(seqs)} windows "
          f"in {time.time() - t0:.0f} s", flush=True)
    modes = ("reuse", "numeric", "fresh_cold", "fresh_warm_x", "fresh_warm_xy")
    res = {m: replay_mode(seqs, m) for m in modes}
    out = {"n_windows": len(seqs)}
    for m, rows in res.items():
        if not rows:
            raise SystemExit(f"No solver measurements for {m}; output unchanged")
        d = {}
        for k in ("wall_ms", "setup_ms", "update_ms", "solve_ms", "iters"):
            a = np.array([r[k] for r in rows], float)
            d[k] = {q: float(np.percentile(a, q)) for q in (50, 95, 99)} | {"max": float(a.max())}
        d["n"] = len(rows)
        d["ok_frac"] = float(np.mean([r["ok"] for r in rows]))
        out[m] = d
    # agreement with the reuse solution (same accepted/rejected, trajectory diff)
    base = res["reuse"]
    for m in modes[1:]:
        same_ok = np.mean([a["ok"] == b["ok"] for a, b in zip(base, res[m])])
        diffs = [float(np.max(np.abs(a["X"] - b["X"]))) for a, b in zip(base, res[m])
                 if a["X"] is not None and b["X"] is not None]
        out[m]["same_acceptance_frac"] = float(same_ok)
        out[m]["max_traj_diff_p99"] = float(np.percentile(diffs, 99)) if diffs else None
    os.makedirs(directory, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

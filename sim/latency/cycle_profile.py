"""Where a planning cycle spends its time, and a recorder of cycle inputs and outputs.

Step 1 of the C++ latency work. Runs the nuPlan replay (main setting by default: CV
prediction, logged agents, d0 = 1.662 m) single-process for a few logs and

* profiles every planning cycle of HAE-sync and HAE-async with exclusive timers on the
  planner's internal functions (corridor construction, QP vector setup, OSQP, rollout and
  residual checks, steering check, footprint re-solves, backstop, hold checks; for
  HAE-async everything inside the off-loop escape goes to one bucket), and
* optionally records each cycle's planner inputs (ego state, the obstacle predictions as
  parameters, lane-change permission, desired speed, reference curvature) and outputs
  (both 40 x 3 trajectories, status, level), so that a C++ implementation can be checked
  against the Python planner cycle by cycle without the nuPlan data.

Usage (from the repository root):
    python3 sim/latency/cycle_profile.py --logs 16                  # profile -> sim/latency/cycle_profile.json
    python3 sim/latency/cycle_profile.py --logs 16 --record <dir>   # also write the cycle corpus
    python3 sim/latency/cycle_profile.py --check <dir>              # replay a corpus, compare outputs
    python3 sim/latency/cycle_profile.py --logs 1 --verify          # timers do not change any output

The timers add a little overhead per wrapped call; --overhead reports it by timing the
same windows without them.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import gzip
import json
import os
import time
from collections import defaultdict

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, SIM)          # the planners and the replay live in sim/

import nuplan_replay as R  # noqa: E402

# (module, attribute, bucket): functions looked up at call time in these namespaces
FUNCTIONS = [
    ("coupled_planner", "set_centripetal", "centripetal offsets"),
    ("async_coupled_planner", "set_centripetal", "centripetal offsets"),
    ("scenarios", "build_homotopy", "corridor"),
    ("coupled_planner", "build_homotopy", "corridor"),
    ("async_coupled_planner", "build_homotopy", "corridor"),
    ("coupled_planner", "homotopy_builders", "corridor"),
    ("async_coupled_planner", "homotopy_builders", "corridor"),
    ("coupled_planner", "solve_footprint_consistent", "footprint loop"),
    ("async_coupled_planner", "solve_footprint_consistent", "footprint loop"),
    ("coupled_planner", "merge_topology", "L2 merge topology"),
    ("async_coupled_planner", "merge_topology", "L2 merge topology"),
    ("coupled_planner", "steering_caps", "bounds (steering, dynamic, lateral entry)"),
    ("coupled_planner", "dynamic_bounds", "bounds (steering, dynamic, lateral entry)"),
    ("coupled_planner", "lateral_entry_rows", "bounds (steering, dynamic, lateral entry)"),
    ("coupled_planner", "corridor_unreachable", "reachability pre-check"),
    ("coupled_planner", "first_step_steering_ok", "steering check"),
    ("async_coupled_planner", "first_step_steering_ok", "steering check"),
    ("async_coupled_planner", "shifted_plan_if_safe", "hold: previous-plan check"),
    ("coupled_planner", "coupled_brake", "L4 / brake law"),
    ("async_coupled_planner", "coupled_brake", "L4 / brake law"),
]
# (module, class, method, bucket)
METHODS = [
    ("coupled_planner", "DirectCoupledOSQP", "solve", "QP setup (vectors, retries)"),
    ("coupled_planner", "DirectCoupledOSQP", "_rollout", "rollout and residual check"),
    ("coupled_planner", "DirectCoupledOSQP", "_residual_ok", "rollout and residual check"),
    ("coupled_planner", "DirectCoupledOSQP", "_backstop", "exact backstop (Clarabel)"),
    ("osqp", "OSQP", "solve", "OSQP solve (C)"),
]
ESCAPE = "off-loop escape (HAE-async)"
# ~10^4 calls per cycle: timing each adds several ms, so only with --split-prediction
PREDICTION = ("scenarios", "ob_state", "obstacle prediction (memoized)")


class Profiler:
    """Exclusive time per bucket within one planning cycle."""

    def __init__(self):
        self.stack = []                       # [bucket, child seconds]
        self.cycle = defaultdict(float)
        self.calls = defaultdict(int)

    def wrap(self, fn, bucket):
        def timed(*args, **kwargs):
            start = time.perf_counter()
            self.stack.append([bucket, 0.0])
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                _, child = self.stack.pop()
                # everything inside the off-loop escape belongs to the escape: the
                # escape frame takes its whole time, the frames nested in it nothing
                if not any(frame[0] == ESCAPE for frame in self.stack):
                    self.cycle[bucket] += elapsed if bucket == ESCAPE else elapsed - child
                    self.calls[bucket] += 1
                if self.stack:
                    self.stack[-1][1] += elapsed
        # keep what code reads through __wrapped__ (coupled_planner._backstop calls
        # type(bk).solve.__wrapped__, the solve without the steering-check retries)
        timed.__wrapped__ = getattr(fn, "__wrapped__", fn)
        return timed

    def reset(self):
        self.cycle, self.calls = defaultdict(float), defaultdict(int)


@contextlib.contextmanager
def instrumented(prof, escape_class=None, split_prediction=False):
    """Patch the timers in; restore the originals afterwards."""
    import importlib
    saved = []
    for mod, attr, bucket in FUNCTIONS + ([PREDICTION] if split_prediction else []):
        m = importlib.import_module(mod)
        saved.append((m, attr, getattr(m, attr)))
        setattr(m, attr, prof.wrap(getattr(m, attr), bucket))
    for mod, cls, meth, bucket in METHODS:
        c = getattr(importlib.import_module(mod), cls)
        saved.append((c, meth, c.__dict__[meth]))
        setattr(c, meth, prof.wrap(c.__dict__[meth], bucket))
    if escape_class is not None:
        # HAE-async's off-loop escape is its oracle's plan(), inherited from
        # CoupledSingleStage; the primary loop has its own plan(), so wrapping the
        # inherited one times only the escape
        owner = next(k for k in escape_class.__mro__ if "plan" in k.__dict__)
        saved.append((owner, "plan", owner.__dict__["plan"]))
        owner.plan = prof.wrap(owner.__dict__["plan"], ESCAPE)
    try:
        yield
    finally:
        for owner, attr, orig in reversed(saved):
            setattr(owner, attr, orig)


# ------------------------------------------------------------------ recording

def obstacle_record(ob):
    if isinstance(ob, R.Predicted):
        return dict(kind="predicted", s0=ob.s0, v0=ob.v0, a0=ob.a0, l0=ob.l0, ldot=ob.ldot, L=ob.L, W=ob.W,
                    dpsi=ob.dpsi, t_now=ob.t_now, sh=ob.sh, half_w=ob.half_w, hold_length=ob.hold_length,
                    follows=bool(getattr(ob, "follows", True)))   # scenarios.build_homotopy's default
    if isinstance(ob, R.HeldStop):
        return dict(kind="stop", s=ob.s)
    raise TypeError(f"cannot record obstacle type {type(ob).__name__} (use CV or CA prediction)")


def arr(x):
    return None if x is None else np.asarray(x, float).tolist()


class RecordedScenario:
    """What a planner reads of the replay scenario, rebuilt from a corpus record."""

    def __init__(self, window, inputs):
        ref_s, kappa = np.asarray(window["ref_s"]), np.asarray(window["kappa"])
        self.curvature = lambda s: np.interp(np.asarray(s, float), ref_s, kappa)
        self.allow_lane_change = inputs["allow_lane_change"]
        self.desired_speed = inputs["desired_speed"]
        self.obstacles = [rebuild_obstacle(o) for o in inputs["obstacles"]]


def rebuild_obstacle(o):
    if o["kind"] == "stop":
        return R.HeldStop(o["s"])
    p = object.__new__(R.Predicted)
    for k in ("s0", "v0", "a0", "l0", "ldot", "L", "W", "dpsi", "t_now", "sh", "half_w", "hold_length", "follows"):
        setattr(p, k, o[k])
    return p


def check_corpus(path, model):
    """Replay a corpus file with fresh planners and compare every cycle's outputs."""
    classes = {}            # built for the planners the corpus recorded
    n = exact = same_decision = 0
    worst = 0.0
    planner = window = None
    with gzip.open(path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            if rec["type"] == "window":
                window = rec
                if rec["planner"] not in classes:
                    classes.update(R.make_planners([rec["planner"]]))
                planner = classes[rec["planner"]](model, v_des=rec["v_des"])
                continue
            inp, out = rec["inputs"], rec["outputs"]
            lon, lat, info = planner.plan(RecordedScenario(window, inp), np.array(inp["X_lon"]),
                                          np.array(inp["X_lat"]), inp["t"])
            ref = np.array(out["lon"]), np.array(out["lat"])
            diff = max(float(np.max(np.abs(np.asarray(lon) - ref[0]))), float(np.max(np.abs(np.asarray(lat) - ref[1]))))
            worst = max(worst, diff)
            n += 1
            exact += diff == 0.0
            same_decision += (str(info.get("status", "")) == out["status"]
                              and int(info.get("escape_level", 0)) == out["escape_level"])
    return dict(file=os.path.basename(path), cycles=n, bit_identical=exact, same_status_and_level=same_decision,
                max_abs_diff=worst)


# ------------------------------------------------------------------ runs

def run_planner(name, cls, windows, model, prof, record=None, use_timers=True, split_prediction=False):
    """Replay every window with planner `name`; per-cycle timing rows (and corpus records)."""
    from coupled_planner import CoupledSingleStageHAE
    from async_coupled_planner import CoupledAsyncHAE
    rows, outputs = [], []
    escape_class = CoupledSingleStageHAE if cls is CoupledAsyncHAE else None
    ctx = instrumented(prof, escape_class, split_prediction) if use_timers else contextlib.nullcontext()
    with ctx:
        for (log_name, t0, scn, meta, kappa) in windows:
            planner = cls(model, v_des=meta["v_des"])
            orig_plan = planner.plan
            if record is not None:
                record.write(json.dumps(dict(type="window", planner=name, log=log_name, t0=t0,
                                             v_des=meta["v_des"], ref_s=arr(scn.ref.s), kappa=arr(kappa))) + "\n")

            def plan(view, X_lon, X_lat, t, _orig=orig_plan, _log=log_name, _t0=t0):
                inputs = None
                if record is not None:
                    inputs = dict(t=t, X_lon=arr(X_lon), X_lat=arr(X_lat),
                                  allow_lane_change=bool(view.allow_lane_change),
                                  desired_speed=float(getattr(view, "desired_speed", meta["v_des"])),
                                  obstacles=[obstacle_record(ob) for ob in view.obstacles])
                prof.reset()
                start = time.perf_counter()
                lon, lat, info = _orig(view, X_lon, X_lat, t)
                total = time.perf_counter() - start
                rows.append(dict(log=_log, t0=_t0, t=t, total=total, reported=info.get("latency_ms", np.nan) / 1e3,
                                 status=str(info.get("status", "")), level=int(info.get("escape_level", 0)),
                                 buckets=dict(prof.cycle), calls=dict(prof.calls)))
                outputs.append((np.asarray(lon, float).copy(), np.asarray(lat, float).copy()))
                if record is not None:
                    record.write(json.dumps(dict(type="cycle", planner=name, log=_log, t0=_t0, inputs=inputs,
                                                 outputs=dict(lon=arr(lon), lat=arr(lat), status=str(info.get("status", "")),
                                                              escape_level=int(info.get("escape_level", 0)),
                                                              hold_brake=bool(info.get("hold_brake", False)),
                                                              aeb=bool(info.get("aeb", False))))) + "\n")
                return lon, lat, info

            planner.plan = plan
            R.replay(planner, scn, meta)
    return rows, outputs


def summarize(rows, name):
    total = np.array([r["total"] for r in rows]) * 1e3
    escape = np.array([r["buckets"].get(ESCAPE, 0.0) for r in rows]) * 1e3
    reported = np.array([r["reported"] for r in rows]) * 1e3
    buckets = sorted({b for r in rows for b in r["buckets"]})
    per = {b: np.array([r["buckets"].get(b, 0.0) for r in rows]) * 1e3 for b in buckets}
    per["Python glue in plan()"] = np.maximum(total - sum(per.values()), 0.0)
    calls = {b: float(np.mean([r["calls"].get(b, 0) for r in rows])) for b in sorted({b for r in rows for b in r["calls"]})}
    pct = lambda x, q: float(np.percentile(x, q))
    out = dict(planner=name, cycles=len(rows), windows=len({(r["log"], r["t0"]) for r in rows}),
               cycle_ms=dict(p50=pct(total, 50), p95=pct(total, 95), p99=pct(total, 99), max=float(total.max()), mean=float(total.mean())),
               # the control loop's own time: for HAE-async without the off-loop escape
               primary_ms=dict(p50=pct(total - escape, 50), p95=pct(total - escape, 95),
                               p99=pct(total - escape, 99), max=float((total - escape).max())),
               reported_latency_ms=dict(p50=pct(reported, 50), p99=pct(reported, 99), max=float(np.nanmax(reported))),
               buckets={b: dict(mean_ms=float(v.mean()), share=float(v.sum() / total.sum()), p50_ms=pct(v, 50),
                                p99_ms=pct(v, 99), calls_per_cycle=calls.get(b))
                        for b, v in sorted(per.items(), key=lambda kv: -kv[1].sum())})
    return out


def load_windows(n_logs, pred, agents):
    model = R.TripleIntegrator(N=40, dt=0.2) if hasattr(R, "TripleIntegrator") else None
    dbs = sorted(glob.glob(os.path.join(R.DB_DIR, "*.db")))[:n_logs]
    windows = []
    for db in dbs:
        log = R.load_log(db)
        lmap = R.LaneMap(log["map"])
        for t0 in np.arange(1.0, log["t"][-1], R.WINDOW_STRIDE):
            w, _ = R.build_window(log, t0, lmap, agents, pred)
            if w is None:
                continue
            scn, meta = w
            kappa = scn.sgn * R.ref_curvature(scn.ref)
            windows.append((log["name"], float(t0), scn, meta, kappa))
    return model, windows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=int, default=8)
    ap.add_argument("--pred", choices=["cv", "ca"], default="cv")
    ap.add_argument("--agents", choices=["log", "idm"], default="log")
    ap.add_argument("--planners", default="hae,async_hae")
    ap.add_argument("--out", default=os.path.join(HERE, "cycle_profile.json"))
    ap.add_argument("--record", default=None, help="directory for the cycle corpus (<planner>.jsonl.gz)")
    ap.add_argument("--verify", action="store_true", help="check that the timers change no output")
    ap.add_argument("--overhead", action="store_true", help="also time the windows without timers")
    ap.add_argument("--check", default=None,
                    help="replay a recorded corpus directory without the nuPlan data and compare outputs")
    ap.add_argument("--split-prediction", action="store_true",
                    help="time obstacle prediction separately from the corridor (adds several ms per cycle)")
    args = ap.parse_args()
    R._init(dict(pred=args.pred, agents=args.agents, d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
                 planners=args.planners.split(","), escape_ms=R.ESCAPE_MS_DEFAULT))
    from common import TripleIntegrator
    model = TripleIntegrator(N=40, dt=0.2)
    if args.check:
        for path in sorted(glob.glob(os.path.join(args.check, "*.jsonl.gz"))):
            print(json.dumps(check_corpus(path, model)))
        return
    _, windows = load_windows(args.logs, args.pred, args.agents)
    classes = R.make_planners(args.planners.split(","))
    prof = Profiler()
    report = dict(config=dict(logs=args.logs, pred=args.pred, agents=args.agents, d0=R.DEFAULT_D0,
                              split_prediction=args.split_prediction,
                              escape_ms=R.ESCAPE_MS_DEFAULT, windows=len(windows)), planners={})
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    for name, cls in classes.items():
        record = gzip.open(os.path.join(args.record, f"{name}.jsonl.gz"), "wt") if args.record else None
        try:
            rows, outputs = run_planner(name, cls, windows, model, prof, record,
                                        split_prediction=args.split_prediction)
        finally:
            if record is not None:
                record.close()
        report["planners"][name] = summarize(rows, name)
        if args.verify or args.overhead:
            plain_rows, plain_outputs = run_planner(name, cls, windows, model, prof, use_timers=False)
            if args.verify:
                same = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                           for a, b in zip(outputs, plain_outputs)) and len(outputs) == len(plain_outputs)
                report["planners"][name]["verify_identical_outputs"] = bool(same)
            if args.overhead:
                t_on = np.median([r["total"] for r in rows]) * 1e3
                t_off = np.median([r["total"] for r in plain_rows]) * 1e3
                report["planners"][name]["timer_overhead_ms_p50"] = float(t_on - t_off)
        s = report["planners"][name]
        print(f"== {name}: {s['cycles']} cycles, {s['windows']} windows; cycle p50/p99/max "
              f"{s['cycle_ms']['p50']:.1f}/{s['cycle_ms']['p99']:.1f}/{s['cycle_ms']['max']:.1f} ms; "
              f"primary loop {s['primary_ms']['p50']:.1f}/{s['primary_ms']['p99']:.1f}/{s['primary_ms']['max']:.1f} ms")
        for b, v in s["buckets"].items():
            calls = "" if v["calls_per_cycle"] is None else f"  calls/cycle {v['calls_per_cycle']:.1f}"
            print(f"   {b:42s} {100 * v['share']:5.1f} %  mean {v['mean_ms']:6.2f} ms  p99 {v['p99_ms']:7.2f} ms{calls}")
        for k in ("verify_identical_outputs", "timer_overhead_ms_p50"):
            if k in s:
                print(f"   {k}: {s[k]}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Write RESULTS.md (repository root) from the archived result files.

Run from sim/:  python3 make_results_md.py
Every table is read from the JSON files named in its heading. The few numbers that have no
JSON archive (stdout of adversarial.py and reachability.py, the interPlan runs and the opt-in
experiments run on another host) are constants below, with their source.
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(*parts):
    with open(os.path.join(HERE, *parts)) as f:
        return json.load(f)


def load_optional(*parts):
    """load(), or None when the file does not exist (sections that skip missing rows)."""
    path = os.path.join(HERE, *parts)
    return load(*parts) if os.path.exists(path) else None


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def ci_pct(r, digits=0):
    return f"{r['rate']:.{digits}f} [{r['ci'][0]:.{digits}f}, {r['ci'][1]:.{digits}f}]"


NAMES = {"hae": "HAE-sync", "async_hae": "HAE-async", "no_hae": "Coupled, no HAE", "ssc": "SSC", "pdm_closed": "PDM-Closed",
         "idm": "IDMPlanner", "decoupled": "Decoupled"}


def pair_name(key):
    """'async_hae-no_hae' or 'hae_planner-pdm_closed_planner/nr' -> readable difference."""
    pair, _, mode = key.partition("/")
    a, b = (NAMES[x.replace("_planner", "").removesuffix("_tuned")] + (", tuned" if x.endswith("_tuned") else "")
            for x in pair.split("-"))
    return f"{a} - {b}" + (f" ({mode.upper()})" if mode else "")


def table(header, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


SYN_PLANNERS = ["Decoupled DP+PJ (classical)", "Coupled soft-constrained QP", "Coupled single fallback",
                "Coupled, no HAE", "SSC (reimplemented)", "Coupled + HAE", "Coupled + async HAE"]
SHORT = {"Decoupled DP+PJ (classical)": "Decoupled DP+PJ", "Coupled soft-constrained QP": "Soft-constrained QP",
         "Coupled single fallback": "Single fallback", "Coupled, no HAE": "Coupled, no HAE",
         "SSC (reimplemented)": "SSC (reimpl.)", "Coupled + HAE": "HAE-sync", "Coupled + async HAE": "HAE-async"}
REPLAY_SETTINGS = [("cv_log_d01.66", "CV, logged agents, d0 = 1.66 m (main)"), ("cv_log_d01.00", "CV, logged, d0 = 1.0 m"),
                   ("cv_log_d00.50", "CV, logged, d0 = 0.5 m"), ("ca_log_d01.66", "CA prediction, logged"),
                   ("cv_idm_d01.66", "CV, IDM-reactive agents"), ("oracle_log_d01.66", "Oracle prediction, logged")]
REPLAY_PLANNERS = [("simple_planner", "SimplePlanner (devkit, adapted)"), ("idm_planner", "IDMPlanner (devkit, adapted)"),
                   ("decoupled", "Decoupled DP+PJ"), ("no_hae", "Coupled, no HAE"), ("hae", "HAE-sync"),
                   ("async_hae", "HAE-async"), ("ssc", "SSC (reimpl.)")]
OFFICIAL = [("pdm_closed_planner", "PDM-Closed"), ("idm_planner", "IDMPlanner (devkit)"), ("ssc_planner", "SSC (reimpl.)"),
            ("no_hae_planner", "Coupled, no HAE, untuned"), ("hae_planner", "HAE-sync, untuned"),
            ("async_hae_planner", "HAE-async, untuned"), ("no_hae_planner_tuned", "Coupled, no HAE, tuned"),
            ("hae_planner_tuned", "HAE-sync, tuned"), ("async_hae_planner_tuned", "HAE-async, tuned"),
            ("hae_planner_c2.4_4.13_m4.05", "HAE-sync, nuPlan comfort limits"),
            ("no_hae_planner_c2.4_4.13_m4.05", "Coupled, no HAE, nuPlan comfort limits")]
METRICS = [("no_ego_at_fault_collisions", "no-at-fault score"), ("drivable_area_compliance", "drivable area"),
           ("driving_direction_compliance", "driving direction"), ("ego_is_making_progress", "making progress"),
           ("time_to_collision_within_bound", "TTC"), ("ego_progress_along_expert_route", "route progress"),
           ("speed_limit_compliance", "speed limit"), ("ego_is_comfortable", "comfort")]

# --- numbers without a JSON archive -------------------------------------------------------
ADVERSARIAL = [  # adversarial.py stdout, same run as the archived tables (timings are host dependent)
    ("F: lead brakes at 9 m/s^2, adjacent lane open", "32.0 m, outside", "18.3", "4.27", "L2 at 2.0 s", "no (min gap 4.41 m)", "no (15.66 m)"),
    ("G1: blocker revealed at 0.4 s, inside the safe set", "24.2 m, inside", "40.1", "0.64", "L3, stop", "no (6.69 m)", "no (6.54 m)"),
    ("G2: blocker revealed at 0.4 s, outside the safe set", "20.2 m, outside", "0.9", "0.80", "L4", "no (5.53 m)", "no (5.53 m)"),
]
REACH = dict(v0=16.7, nominal=25.45, worst=28.27, gstar=34.77)   # reachability.py



def synthetic(out):
    ct, sc, at = load("coupled_tables.json"), load("ssc_compare.json"), load("async_tables.json")
    out.append("## 1. Designed stress scenarios (50 episodes per cell, +-20 % perturbation)\n")
    out.append("Success rate (%) with the Wilson 95 % interval; median per-episode peak longitudinal jerk (m/s^3) in parentheses. "
               "Sources: `sim/coupled_tables.json`, `sim/ssc_compare.json` (SSC), `sim/async_tables.json` (HAE-async). "
               "A = parallel blocking, B = moderate cut-in, C = stale intent, D = slow-leader topology, E = minimum-risk stop.\n")
    t1 = ct["table1"]
    rows = []
    for p in SYN_PLANNERS[:-1]:
        row = [SHORT[p]]
        for sc_name in t1:
            key = sc_name[0]
            r = sc["table1"][key] if p.startswith("SSC") else t1[sc_name][p]
            jerk = r.get("median_jerk")
            j = "-" if (jerk is None or r["rate"] == 0 and key == "C") else f"{jerk:.0f}"
            row.append(f"{ci_pct(r)} ({j})")
        rows.append(row)
    rows.append([SHORT["Coupled + async HAE"]] + [f"{ci_pct(at['table1'][k])} ({at['table1'][k]['jerk']:.0f})" for k in "ABCDE"])
    out.append(table(["Planner"] + [s.split(":")[0] for s in t1], rows) + "\n")
    out.append("SSC replays its own emergency stop on " + ", ".join(
        f"{sc['table1'][k]['fallback_previous_stop_pct']:.1f} % ({k})" for k in "ABE") + " of its cycles and is in a full stop on "
        + ", ".join(f"{sc['table1'][k]['fallback_stop_pct']:.1f} % ({k})" for k in "ABE") + ".\n")
    out.append("### Escape-level ablation (lowest enabled level, 50 episodes)\n")
    t2 = ct["table2"]
    out.append(table(["Scenario", "Nominal", "Through L1", "Through L2", "Through L3", "Through L4"],
                     [[k] + [f"{v:.0f} %" for v in t2[k].values()] for k in t2]) + "\n")
    t3 = ct["table3"]
    out.append("### Mixed-event benchmark (50 episodes, ten per family)\n")
    rows = [[SHORT[p], ci_pct(t3["per_planner"][p])] for p in t3["per_planner"]]
    rows.insert(4, [SHORT["SSC (reimplemented)"], ci_pct(sc["mixed"])])
    rows.append([SHORT["Coupled + async HAE"], f"{at['mixed']['rate']:.0f}"])
    out.append(table(["Planner", "Success (%)"], rows) + "\n")
    o = t3["oracle"]
    out.append(f"Runtime escalation against the post-hoc minimum successful level (rows: required level L0-L4, columns: "
               f"used level): exact match {o['exact']:.0f} %, under-escalation {o['under']:.0f} %, over-escalation {o['over']:.0f} %.\n")
    out.append(table(["Required \\ used", "L0", "L1", "L2", "L3", "L4"],
                     [[f"L{i}"] + row for i, row in enumerate(o["confusion"])]) + "\n")


def larger_sample(out):
    c = load("comfort_study.json")
    out.append("## 2. 100 episodes per scenario at +-20 % and +-30 %\n")
    out.append("Source: `sim/comfort_study.py` -> `sim/comfort_study.json`. Seeds 0-49 at +-20 % are the episodes of section 1. "
               "Max-brake is the maximum-braking reference from t = 0 (B and E only).\n")
    for nz in ("0.20", "0.30"):
        t = c["table"][nz]
        rows = [[SHORT[p]] + [ci_pct(t[s][p]) for s in "ABCDE"] for p in SYN_PLANNERS]
        ref = "Max-brake bound (reference)"
        rows.append(["Max-brake (reference)"] + [ci_pct(t[s][ref]) if ref in t[s] else "-" for s in "ABCDE"])
        out.append(f"**Perturbation +-{int(float(nz) * 100)} %**\n")
        out.append(table(["Planner", "A", "B", "C", "D", "E"], rows) + "\n")
    out.append("Mixed benchmark, 100 episodes: " + ", ".join(f"{SHORT[p]} {v['rate']:.0f} %" for p, v in c["mixed"].items())
               + f"; oracle match {c['oracle']['exact']:.0f} %.\n")
    out.append("### Extended comfort metrics, lane-changing scenarios A and D (+-20 %, medians over episodes)\n")
    keys = [("median_rms_jerk_lon", "RMS lon. jerk"), ("median_peak_jerk_lat", "peak lat. jerk"),
            ("median_rms_jerk_lat", "RMS lat. jerk"), ("median_peak_acc_lat", "peak lat. accel."),
            ("median_peak_steer_rate_deg", "peak steer rate (deg/s)")]
    rows = []
    for s in "AD":
        for p in SYN_PLANNERS:
            r = c["table"]["0.20"][s][p]
            if r["median_peak_jerk_lat"] < 0.1:
                continue
            rows.append([SHORT[p], s] + [f"{r[k]:.2f}" for k, _ in keys])
    out.append(table(["Planner", "Scenario"] + [n for _, n in keys], rows) + "\n")
    out.append("Planners that do not change lane in A or D are omitted (their lateral values are zero).\n")


def asynchronous(out):
    lat, at = load("async_latency.json"), load("async_tables.json")
    out.append("## 3. Asynchronous schedule\n")
    out.append("Primary-loop latency of the asynchronous schedule (single-process Python emulation, escape solve off the loop, "
               "fixed 100 ms escape delay). Source: `sim/async_latency.json`; timings depend on the host.\n")
    out.append(table(["Scenario", "Success (%)", "Median peak jerk", "p99 (ms)", "max (ms)"],
                     [[k, f"{at['table1'][k]['rate']:.0f}", f"{at['table1'][k]['jerk']:.0f}", f"{v['p99']:.1f}", f"{v['max']:.1f}"]
                      for k, v in lat.items()]) + "\n")
    out.append("### Adversarial events under constant-velocity prediction (`sim/adversarial.py`)\n")
    out.append(table(["Event", "Gap at threat, safe set", "Off-loop solve (ms)", "Max primary in hold (ms)", "HAE-async level",
                      "HAE-async collision", "SSC collision"], ADVERSARIAL, ["---"] * 7) + "\n")
    out.append("24 randomized ghost reveals: inside the L4 safe set 0 of 11 collide, outside 11 of 13 (identical for SSC). "
               "With the former L2 trigger ratio 0.65, event F collided (min gap 0.27 m); the ratio 0.80 was chosen after seeing F.\n")
    out.append(f"L4 stopping certificate (`sim/reachability.py`): at {REACH['v0']} m/s the nominal stop is {REACH['nominal']} m, "
               f"the worst case under the stated disturbance set {REACH['worst']} m, so the critical gap is g* = {REACH['gstar']} m.\n")


def robustness(out):
    r, ts, b = load("robustness_map.json"), load("threshold_sensitivity.json"), load("bicycle_closed_loop.json")
    s = r["summary"]
    out.append("## 4. Cut-in robustness map, threshold sensitivity and vehicle-model replay\n")
    g = r["grid"]
    out.append(f"Grid (`sim/robustness_map.json`): gaps {g['gaps'][0]:.0f}-{g['gaps'][-1]:.0f} m, relative speed "
               f"{g['dvs'][0]:.0f}-{g['dvs'][-1]:.0f} m/s, cut-in time {g['tcuts']}, ego speed {g['vegos']} m/s: "
               f"{s['n_cells']} cells, {s['n_max_brake_safe']} avoidable by maximum braking.\n")
    rows = [[n, s[k]["success_max_brake_safe"], f"{s[k]['rate_max_brake_safe']:.1f} %", s[k]["success_when_max_brake_fails"]]
            for k, n in (("decoupled", "Decoupled DP+PJ"), ("coupled", "Coupled, no HAE"), ("ssc", "SSC (0.4 s boxes)"), ("hae", "HAE-sync"))]
    out.append(table(["Planner", "Avoidable cells solved", "Rate", "Unavoidable-by-braking cells solved"], rows) + "\n")
    lv = s["hae_levels_max_brake_safe"]
    out.append("HAE-sync level per avoidable cell: " + ", ".join(f"{k} {v}" for k, v in lv.items())
               + f"; HAE-sync comes to a full stop in {s['hae_stops_when_ok']} cells.\n")
    out.append(table(["SSC box duration (s)", "Full stops", "SSC stops, HAE-sync does not", "HAE-sync stops, SSC does not"],
                     [[d, v["stops"], v["ssc_stops_hae_not"], v["hae_stops_ssc_not"]] for d, v in r["ssc_box_check"].items()]) + "\n")
    default = ts[0]

    def sig(x):
        return (json.dumps(x["table2"], sort_keys=True), x["mixed"]["rate"], x["mixed"]["exact"])
    changed = [x for x in ts[1:] if sig(x) != sig(default)]
    out.append(f"Threshold sensitivity (`sim/threshold_sensitivity.json`): {len(ts) - 1} single-constant variations "
               f"(each of nine constants at 0.5, 0.7, 1.3, 1.5 times, the stall count at 2, 4, 5 cycles). "
               f"{len(ts) - 1 - len(changed)} reproduce the default exactly (A-E "
               + "/".join(f"{v['rate']:.0f}" for v in default["table2"].values())
               + f" %, mixed {default['mixed']['rate']:.0f} %, oracle match {default['mixed']['exact']:.0f} %). Changed: "
               + "; ".join(f"{x['label']}: " + "/".join(f"{v['rate']:.0f}" for v in x["table2"].values())
                           + f" %, mixed {x['mixed']['rate']:.0f} %" for x in changed) + ".\n")
    rows = [[k, f"{v['success_rate']:.0f}", f"{v['max_peak_friction']:.2f}", f"{v['max_steer_deg']:.1f}", f"{v['max_abs_lat_err']:.3f}"]
            for k, v in b["scenarios"].items()]
    out.append("Closed loop on a friction-limited kinematic bicycle (`sim/bicycle_closed_loop.json`, deterministic A-E):\n")
    out.append(table(["Scenario", "Success (%)", "Max tire utilization", "Max steering (deg)", "Max lateral error (m)"], rows) + "\n")


def replay(out):
    a, s6, fz = load("nuplan_results", "analysis.json"), load("nuplan_results", "section6.json"), load("nuplan_results", "factorization_verified.json")

    def rec(setting, p):
        for f in (setting + ".json", "official_baselines_" + setting + ".json"):
            if f in a and p in a[f]["planners"]:
                return a[f]["planners"][p]
    main = a["cv_log_d01.66.json"]
    out.append("## 5. nuPlan closed-loop replay (custom protocol)\n")
    out.append(f"{main['windows']} eight-second windows from {main['logs']} nuPlan mini logs; skipped: "
               + ", ".join(f"{k} {v}" for k, v in main["skipped"].items())
               + f"; lane change allowed in {main['lane_change_allowed']} windows. Planners see past observations only "
               "(CV or CA fit; oracle = logged future as a reference); agents replay the log or follow it with an IDM speed "
               "profile. The devkit SimplePlanner and IDMPlanner are adapted to this replay (expert path as route) and are not "
               "official challenge scores. Sources: `sim/nuplan_results/analysis.json`, `section6.json`.\n")
    out.append("### At-fault windows, all six settings\n")
    out.append("Filtered at-fault window rate (%) with the log-bootstrap 95 % interval; windows with any unfiltered at-fault "
               "contact in parentheses.\n")
    rows = []
    for p, name in REPLAY_PLANNERS:
        row = [name]
        for st, _ in REPLAY_SETTINGS:
            r = rec(st, p)
            if r is None:
                row.append("-")
                continue
            g = r["genuine_at_fault"]
            row.append(f"{pct(g[0], 2)} [{pct(g[1], 2)}, {pct(g[2], 2)}] ({s6[st]['contact_windows'][p]})")
        rows.append(row)
    out.append(table(["Planner"] + [n for _, n in REPLAY_SETTINGS], rows) + "\n")
    for st, title in REPLAY_SETTINGS:
        jp, ev = s6[st]["jerk_progress"], s6[st]["at_fault_events"]
        rows = []
        for p, name in REPLAY_PLANNERS:
            r = rec(st, p)
            if r is None:
                continue
            esc = f"{pct(r['escape_windows'][0])}" if isinstance(r.get("escape_windows"), list) else "-"
            lat = r["latency"]
            rows.append([name, f"{ev[p]['genuine']} / {ev[p]['all']}", pct(r["margin_violation"][0]),
                         f"{jp[p]['progress_p50']:.2f} / {jp[p]['progress_p10']:.2f}", f"{jp[p]['jerk_p50']:.1f} / {jp[p]['jerk_p99']:.1f}",
                         r["lane_changes"], esc, f"{lat['50']:.1f} / {lat['99']:.0f}"])
        out.append(f"### {title}\n")
        out.append(table(["Planner", "At-fault events (filtered / all)", "Margin violation (%)", "Progress p50 / p10",
                          "Peak jerk p50 / p99", "Lane changes", "Escape or fallback windows (%)", "Latency p50 / p99 (ms)"], rows) + "\n")
        pr = s6[st]["paired"]
        out.append(table(["Paired difference (pp)", "At-fault", "Margin violation"],
                         [[pair_name(k), *(f"{100 * v[m][0]:+.2f} [{100 * v[m][1]:+.2f}, {100 * v[m][2]:+.2f}]"
                                                                       for m in ("at_fault", "margin"))] for k, v in pr.items()]) + "\n")
    m = s6["cv_log_d01.66"]["margin_violations"]
    own = s6["cv_log_d01.66"]["own_lane_changes"]
    out.append("### Where the margin violations are (main setting)\n")
    cols = ["no_hae", "hae", "async_hae", "ssc"]
    out.append(table(["Windows", "Coupled, no HAE", "HAE-sync", "HAE-async", "SSC"], [
        [f"lane change not allowed ({m['lane_change_not_allowed']['windows']})"] + [m["lane_change_not_allowed"][c] for c in cols],
        [f"lane change allowed ({m['lane_change_allowed']['windows']})"] + [m["lane_change_allowed"][c] for c in cols],
        ["own lane-change windows with a violation"] + ["-"] + [f"{own[c]['with_violation']} / {own[c]['n']}" for c in cols[1:]]]) + "\n")
    tr = main["triggers_hae"]
    pe = main["progress_escapes_hae"]
    out.append("Safety escapes of HAE-sync (L3, L4 or brake hold) classified against the coupled planner without HAE: "
               + ", ".join(f"{k} {v['n']}" for k, v in tr.items() if isinstance(v, dict))
               + f". Progress escapes (L1/L2): {pe['n']} windows ({', '.join(f'{k} {v}' for k, v in pe['by_level'].items())}), "
               f"{pe['hae_collision']} of them with an at-fault contact.\n")
    out.append("### Solver experiment: warm start versus factorization reuse\n")
    rows = [[k, f"{v['setup_ms']['50']:.2f}", f"{v['update_ms']['50']:.2f}", f"{v['solve_ms']['50']:.2f}", f"{v['iters']['50']:.0f}",
             f"{v['ok_frac'] * 100:.1f}"] for k, v in fz.items() if isinstance(v, dict)]
    out.append(f"{fz['n_windows']} windows, the same {fz['reuse']['n']} verified OSQP inputs per mode "
               f"({fz['nonzero_offset_attempts']} with a nonzero curvature offset); medians (ms). "
               "Source: `sim/nuplan_results/factorization_verified.json`.\n")
    out.append(table(["Mode", "Setup", "Update", "Solve", "Iterations", "Accepted (%)"], rows) + "\n")


def official(out):
    o = load("nuplan_official", "official_results.json")
    runs = o["runs"]
    out.append("## 6. Official nuPlan closed-loop simulation (mini logs, Val14 scenario types)\n")
    out.append("435 scenarios of Val14's 14 scenario types from the nuPlan mini logs. This is not Val14 itself: only 12 of "
               "Val14's 1,118 scenarios lie in the mini logs. Devkit `run_simulation` with the LQR tracker for every planner. "
               "Source: `sim/nuplan_official/official_results.json` (`summarize.py`). Untuned rows are the `*_baseline` settings; "
               "tuned rows are the current defaults of the three configs (source `436a88a`, added with `summarize.py --add-tuned`). "
               "PDM-Closed, IDMPlanner and SSC do not depend on the profile. In the paired table, names without \"tuned\" are untuned.\n")
    rows = []
    for k, name in OFFICIAL:
        nr, r = runs.get(k + "/nr"), runs.get(k + "/r")
        if nr is None:
            continue
        rows.append([name, f"{nr['score']:.3f}", f"{r['score']:.3f}"] + [f"{nr['metrics'][m]:.3f}" for m, _ in METRICS])
    out.append(table(["Planner", "CLS-NR", "CLS-R"] + [n for _, n in METRICS], rows) + "\n")
    out.append("Metric columns are non-reactive means over scenarios. The no-at-fault score is partial credit "
               "(one at-fault collision with a static object scores 0.5), not a collision-free fraction.\n")
    out.append("### Paired differences (scenario bootstrap, 5000 resamples)\n")
    out.append(table(["Difference", "CLS (95 % interval)"],
                     [[pair_name(k), f"{v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"]
                      for k, v in o["paired"].items()]) + "\n")
    rows = []
    for k, name in OFFICIAL:
        for mode in ("nr", "r"):
            run = runs.get(f"{k}/{mode}")
            if run is None or not (run.get("planner") or {}).get("latency_ms"):
                continue
            p = run["planner"]
            lv = p.get("scenarios_using_level", {})
            rows.append([name, mode.upper(), pct(p.get("scenarios_with_escape", 0)),
                         " / ".join(pct(lv.get(str(i), 0)) for i in range(1, 5)),
                         f"{p['latency_ms']['p50']:.1f} / {p['latency_ms']['p99']:.0f}",
                         f"{p['callback_replan_ms']['p50']:.1f} / {p['callback_replan_ms']['p99']:.0f}" if "callback_replan_ms" in p else "-"])
    out.append("### Our planners: escape use and timing\n")
    out.append(table(["Planner", "Mode", "Scenarios with an escape (%)", "Using L1 / L2 / L3 / L4 (%)",
                      "Inner primary p50 / p99 (ms)", "Replanning callback p50 / p99 (ms)"], rows) + "\n")
    hae, pdm = runs["hae_planner/nr"]["per_type"], runs["pdm_closed_planner/nr"]["per_type"]
    tuned = runs["hae_planner_tuned/nr"]["per_type"]
    out.append("### CLS-NR per scenario type\n")
    out.append(table(["Scenario type", "n", "HAE-sync, untuned", "HAE-sync, tuned", "PDM-Closed"],
                     [[t.replace("_", " "), v["n"], f"{v['score']:.3f}", f"{tuned[t]['score']:.3f}", f"{pdm[t]['score']:.3f}"]
                      for t, v in sorted(hae.items(), key=lambda kv: -kv[1]["n"])]) + "\n")


def interplan(out):
    d = load("nuplan_official", "interplan_tuned.json")
    big, small = d["cohorts"]["benchmark_scenarios"], d["cohorts"]["interplan10"]
    out.append("## 7. interPlan benchmark (80 and 335 scenarios)\n")
    out.append("Source: `interplan_tuned.json`, built by `sim/nuplan_official/interplan_tuned.py` from verified runs "
               f"(`run_interplan.sh`, source revision `{big['revision'][:7]}`, nuPlan test databases). {d['design']} "
               "Counts are scenarios that fail drivable-area compliance, have an at-fault collision or fail "
               "`ego_is_making_progress`.\n")

    def arms_table(block, header):
        rows = [[a["label"], f"{a['cls']:.1f}", a["road_failures"], a["at_fault_cases"], a["no_progress"], f"{a['progress']:.3f}"]
                for a in block["arms"].values()]
        out.append(header)
        out.append(table(["Planner", "Score", "Road failures", "At-fault cases", "No progress", "Mean route progress"], rows,
                         ["---"] + ["---:"] * 5) + "\n")

    arms_table(big, "### Full benchmark (335 scenarios)\n")
    rows = [[" minus ".join(big["arms"][x]["label"] for x in k.split(" minus ")),
             f"{v['delta_cls']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]", v["changed"]] for k, v in big["pairs"].items()]
    out.append(table(["Paired difference", "Score change (95 % interval)", "Scenarios changed"], rows,
                     ["---", "---:", "---:"]) + "\n")
    out.append("### Development and hold-out bases (335 scenarios)\n")
    out.append("The 14 base scenarios are split as pre-registered in `docs/nuplan.md`: 10 development bases (244 scenarios, "
               "`interplan_dev_bases.txt`) and 4 hold-out bases (91 scenarios, `interplan_holdout_bases.txt`). Changes made to "
               "improve interPlan are developed on the first and confirmed once on the second.\n")
    for key, title in (("development", "Development bases"), ("holdout", "Hold-out bases")):
        arms_table(big[key], f"**{title}**\n")
    arms_table(small, "### interplan10 (80 scenarios)\n")
    out.append("The published scores of the interPlan paper (PDM-Closed 42, IDM 31, IDM + MOBIL 31, DTPP 25, PDM-Open 25, "
               "GameFormer 11, GC-PGP 10, Urban Driver 4) come from the authors' runs; PDM-Closed and IDM above are same-protocol "
               "reruns.\n")
    hae, pdm = big["arms"]["hae"], big["arms"]["pdm_closed"]
    out.append(f"HAE-sync has fewer at-fault scenarios than PDM-Closed ({hae['at_fault_cases']} against {pdm['at_fault_cases']}) "
               f"but more drivable-area failures ({hae['road_failures']} against {pdm['road_failures']}); the largest remaining "
               "loss is the 40 static-obstacle scenarios (construction zone, crashed cars, parked vehicles), which score "
               "0 because the ego never passes the obstacle (`ego_sorts_stopped_vehicle`). `static_bypass` changes the "
               "335-scenario score by +0.1 points and stays off by default.\n")


def experiments(out):
    out.append("## 8. Opt-in experiments (off by default)\n")
    out.append("These ran on the official mini cohort (interPlan for the bypass) and are not part of the default planners. "
               "The acceleration and corner-reset trials fixed their decision rule and a held-out log split before the runs. "
               "None was adopted. The options evaluated afterwards, some of which form the tuned profile, are in sections 10 and 11.\n")
    out.append(table(["Experiment", "Switch", "Outcome"], [
        ["Nominal acceleration cap 2.4 m/s^2 and/or rising speed reference", "`comfort_a_max`, `comfort_ref_rise`",
         "Cap only: +0.9 / +0.4 CLS points on 17 held-out logs, intervals include zero, held-out at-fault scenarios 7 -> 9 (NR) "
         "and 4 -> 5 (R); ramp arms lose 1.3-4.4 points. Control kept."],
        ["nuPlan comfort limits in the nominal QP (+2.4 / -4.05 m/s^2, 4.13 m/s^3)", "`comfort_a_max/j_max/a_min`",
         "Section 6: HAE-sync 0.847 / 0.851, comfort 0.64 -> 0.77; ablation only."],
        ["Reset the next replan after a front-corner warning", "`corner_trial_planner`",
         "Identical road compliance and CLS in every scenario; no departure avoided."],
        ["Release positive drive at braking onset (tracker)", "`AEB_TRACKER=1`",
         "Positive-drive callbacks 30 -> 0 (NR) and 8 -> 0 (R); no scenario changed outcome."],
        ["Very hard first-step braking in a confirmed AEB QP", "`sharp_aeb`",
         "Shorter distance travelled in matched onsets, but one new at-fault collision and road departure in both modes "
         "and lower CLS on the selected cohort."],
        ["Static-obstacle bypass", "`static_bypass`", "Section 7: +0.1 points on the 335 interPlan scenarios (HAE-sync) and no new failures; most static obstacles stay unsolved."],
    ], ["---"] * 3) + "\n")


# parity tests and per-call timings of the C++ implementation: outputs of
# sim/latency/run_benchmark.sh in sim/latency/results/apple-m1max-20261202/ (one laptop core)
CPP_PARITY = [
    ("Corridor construction", "16,440 calls", "every value bit-identical", "5.6 us", "1.37 ms"),
    ("QP fast path (OSQP 1.0.0)", "8,362 attempts", "accept / reject, OSQP status and iterations all equal; plans within 9e-14",
     "0.86 ms", "1.25 ms"),
    ("Exact backstop (Clarabel 0.11.1)", "93 solves", "status and plan / no plan all equal; plans within 7e-4", "", ""),
    ("Fast solve (all modes)", "13,258 calls", "plan / no plan and flags all equal; plans within 9e-14", "1.27 ms", "7.05 ms"),
    ("Primary loop, complete cycles", "12,000 cycles", "status, level, hold, launches all equal; trajectories within 2e-11",
     "1.26 ms", "7.37 ms"),
    ("Escape ladder", "659 calls", "level and status all equal; plans within 1e-6 in 655 (1 cm in 4)", "7.5 ms",
     "16.9 ms"),
]
CPP_TIMING = dict(loop_p99=16.8, loop_max=44.0, py_p99=36.9, py_max=82.2, iter_us=14.6, intercept_ms=0.19, fixed_ms=2.6,
                  ladder_p99=187.7, ladder_max=467.2, ladder_over_100=11, ladder_calls=659,
                  clarabel=(3.8, 8.2, 11.6), osqp=(0.88, 12.8, 89.0),
                  ladder_clarabel=(14.9, 42.7, 131.0), ladder_clarabel_over_100=1)


def cpp(out):
    out.append("## 9. C++ implementation of HAE-async\n")
    out.append("HAE-async reimplemented in C++ (`sim/latency/`, details in its README): the corridor, the QP fast path on "
               "the OSQP C library, the exact backstop on Clarabel, the primary loop and the escape ladder. Parity: recorded "
               "inputs of the nuPlan replay (main setting, first 16 logs) replayed in C++ and compared with the Python "
               "planner; times per call on one laptop core (Apple M1 Max), median.\n")
    out.append(table(["Layer", "Cases", "Agreement with Python", "C++ p50", "Python p50"],
                     [list(r) for r in CPP_PARITY]) + "\n")
    prof = load_optional("latency", "cycle_profile.json")
    if prof:
        h = prof["planners"]["hae"]
        b = h["buckets"]
        out.append(f"Python cycle profile (HAE-sync, {h['cycles']:,} cycles): corridor construction "
                   f"{pct(b['corridor']['share'])} %, OSQP {pct(b['OSQP solve (C)']['share'])} %, everything else below "
                   f"{pct(max(v['share'] for k, v in b.items() if k not in ('corridor', 'OSQP solve (C)')))} %. Source: "
                   "`sim/latency/cycle_profile.json`.\n")
    t = CPP_TIMING
    out.append(f"Primary-loop cycle (12,000 recorded cycles): C++ p99 {t['loop_p99']} ms, max {t['loop_max']} ms (Python "
               f"{t['py_p99']} / {t['py_max']} ms); cycle time about {t['intercept_ms']} ms + {t['iter_us']} us per OSQP "
               f"iteration, at most {t['fixed_ms']} ms beyond the iteration term. Escape ladder (C++): p99 {t['ladder_p99']} "
               f"ms, max {t['ladder_max']} ms; {t['ladder_over_100']} of {t['ladder_calls']} launches exceed the 100 ms "
               "escape-delay model (Python likewise).\n")
    rows = []
    for fname, b_key, label in (("closed_loop_cv_log_d01.66.json", "cpp_async_hae", "C++ primary loop, Python ladder"),
                                ("closed_loop_full_cpp_cv_log_d01.66.json", "cpp_full_async_hae", "All C++")):
        d = load_optional("latency", "results", fname)
        if not d:
            continue
        W = d["windows"]
        same = sum(w["async_hae"]["statuses"] == w[b_key]["statuses"] and w["async_hae"]["levels"] == w[b_key]["levels"]
                   and w["async_hae"]["collided"] == w[b_key]["collided"] for w in W)
        lat = np.concatenate([np.asarray(w[b_key]["lat_ms"], float) for w in W])
        rows.append([label, f"{len(W):,}", f"{sum(bool(w['async_hae']['collided']) for w in W)} / "
                     f"{sum(bool(w['async_hae']['genuine']) for w in W)}",
                     f"{sum(bool(w[b_key]['collided']) for w in W)} / {sum(bool(w[b_key]['genuine']) for w in W)}",
                     f"{same:,}", f"{np.percentile(lat, 50):.2f} / {np.percentile(lat, 99):.1f} / {lat.max():.1f}"])
    if rows:
        out.append("Closed loop in the nuPlan replay (main setting, all 64 logs) against the Python HAE-async; the one window "
                   "that differs drifts apart through last-bit differences (open loop on Python's states the C++ loop "
                   "reproduces it). The first run is single-process; the all-C++ run used nine parallel workers, so its "
                   "latencies are contended.\n")
        out.append(table(["C++ planner", "Windows", "Python collisions / at fault", "C++ collisions / at fault",
                          "Windows with the same decisions", "C++ loop latency p50 / p99 / max (ms)"], rows) + "\n")
    base = load_optional("nuplan_results", "cv_log_d01.66.json")
    rows = []
    for budget in ("off", 2000, 1000, 500):
        d = base if budget == "off" else load_optional("latency", "results", f"budget_{budget}_cv_log_d01.66.json")
        if not d:
            continue
        W = [w["async_hae"] for w in d["windows"]]
        rows.append([str(budget), f"{sum(bool(w['collided']) for w in W)} / {sum(bool(w['genuine']) for w in W)}",
                     str(sum(4 in w["levels"] for w in W)), f"{np.mean([w['avg_v'] for w in W]):.3f}"])
    if rows:
        out.append("Opt-in per-cycle OSQP iteration budget of the primary loop (Python HAE-async, closed loop, all 64 logs; "
                   "off is the archived main run):\n")
        out.append(table(["Budget per cycle", "Collisions / at fault", "Windows with L4", "Mean speed (m/s)"], rows) + "\n")
        out.append("At 500 iterations truncated primary solves change one window into an at-fault merge; 1,000 and more "
                   "leave the collisions and faults unchanged. Details: `sim/latency/README.md`.\n")
    c, o = t["clarabel"], t["osqp"]
    out.append(f"Clarabel in place of OSQP (experiment, recorded QP attempts): {c[0]} / {c[1]} / {c[2]} ms p50 / p99 / max "
               f"against OSQP's {o[0]} / {o[1]} / {o[2]} ms; 99.4 % the same accept / reject; not used by the planner. "
               f"On the escape ladder's QP only (experiment): ladder call {t['ladder_clarabel'][0]} / "
               f"{t['ladder_clarabel'][1]} / {t['ladder_clarabel'][2]} ms p50 / p99 / max, "
               f"{t['ladder_clarabel_over_100']} of {t['ladder_calls']} launches above 100 ms, the same level as Python "
               "at every launch, and closed-loop results identical to the OSQP ladder.\n")


def ci(delta, interval, digits=2):
    return f"{delta:+.{digits}f} [{interval[0]:+.{digits}f}, {interval[1]:+.{digits}f}]"


def both(nr, r):
    return f"{nr} / {r}"


def arrow(before, after):
    return f"{before} -> {after}"


# paired PDM-Closed minus baseline HAE-Sync intervals of the 2026-12-01 Val14 review (its run directory is not part of
# this repository; val14_best_profile.json holds per-scenario scores but no log IDs to resample)
VAL14_BASELINE_PAIRS = [("PDM-Closed - HAE-Sync (untuned)", "+18.90 [+16.59, +21.34]", "+18.15 [+16.00, +20.35]"),
                        ("HAE-Async - HAE-Sync (untuned)", "-0.15 [-0.89, +0.61]", "-0.10 [-0.95, +0.72]")]
VAL14_NAMES = {"PDM-Closed (earlier)": "PDM-Closed", "HAE-Sync default (earlier)": "HAE-Sync, untuned",
               "HAE-Async default": "HAE-Async, untuned", "HAE-Sync best": "HAE-Sync, tuned profile",
               "HAE-Async best": "HAE-Async, tuned profile", "No HAE best": "No HAE, tuned profile"}
VAL14_METRICS = [("road", "drivable area"), ("making", "making progress"), ("ttc", "TTC"), ("comfort", "comfort"),
                 ("speed", "speed limit"), ("direction", "direction"), ("nofault", "no-at-fault"), ("progress", "route progress")]


def val14(out):
    comfort = load("nuplan_official", "comfort_val14.json")
    shift = load("nuplan_official", "lateral_shift_val14.json")
    turn = load("nuplan_official", "turn_limit_val14.json")
    best = load("nuplan_official", "val14_best_profile.json")
    modes = ("nr", "r")
    out.append("## 10. Full Val14 (1,118 scenarios)\n")
    out.append("tuPlan Garage's `val14_split`: 1,118 fixed scenario IDs from the nuPlan validation logs, 14 scenario types, "
               "official devkit simulation with the LQR tracker (`sim/nuplan_official/run_official.sh`, `SPLIT=val14`), CLS "
               "out of 100, non-reactive (NR) and reactive (R) agents. Every run covers the same IDs. Intervals resample "
               "whole logs (5000 draws). Sources: `comfort_val14.json`, `lateral_shift_val14.json`, `turn_limit_val14.json` "
               "and `val14_best_profile.json` in `sim/nuplan_official/`.\n")
    out.append("**Caveat.** Val14 was examined eleven times while the settings below were developed (the lateral-shift run is "
               "the second look, `turn_limit` the seventh, `heading_extent` + `turn_limit` the eighth, the all-planner rerun the "
               "ninth, the cut-in check the tenth, the rerun of the tuned defaults on the final code the eleventh), so none of the rows is an independent holdout. The settings were fixed on the mini logs and on "
               "Singapore training drives first (section 11); the heading-margin row was run although its mini result against "
               "`turn_limit` was neutral.\n")
    out.append("### HAE-Sync with cumulative opt-in settings\n")
    base = {m: best["modes"][m]["planners"]["HAE-Sync default (earlier)"] for m in modes}
    pdm = {m: best["modes"][m]["planners"]["PDM-Closed (earlier)"] for m in modes}
    rows = [["Untuned", both(*(f"{base[m]['cls']:.2f}" for m in modes)), "-",
             both(*(base[m]["road_failures"] for m in modes)), both(*(base[m]["at_fault_cases"] for m in modes)),
             both(*(f"{pdm[m]['cls'] - base[m]['cls']:.2f}" for m in modes))]]

    def step(label, cls, delta, road, fault):
        rows.append([label, both(*(f"{cls[m]:.2f}" for m in modes)), " / ".join(ci(*delta[m]) for m in modes),
                     both(*(road[m] for m in modes)), both(*(fault[m] for m in modes)),
                     both(*(f"{pdm[m]['cls'] - cls[m]:.2f}" for m in modes))])

    cm, sm, tm = comfort["modes"], shift["modes"], turn["modes"]
    step("+ comfort limits", {m: cm[m]["comfort_cls"] for m in modes}, {m: (cm[m]["delta"], cm[m]["delta_ci95"]) for m in modes},
         {m: cm[m]["road_failures"][1] for m in modes}, {m: cm[m]["at_fault_cases"][1] for m in modes})
    step("+ lateral shift", {m: sm[m]["shift_cls"] for m in modes}, {m: (sm[m]["delta"], sm[m]["delta_ci95"]) for m in modes},
         {m: sm[m]["road_failures"][1] for m in modes}, {m: tm[m]["shift50"]["at_fault_cases"] for m in modes})
    step("+ `turn_limit`", {m: tm[m]["tl50"]["cls"] for m in modes},
         {m: (tm[m]["tl50"]["delta_vs_shift50"], tm[m]["tl50"]["delta_vs_shift50_ci95"]) for m in modes},
         {m: tm[m]["tl50"]["road_failures"] for m in modes}, {m: tm[m]["tl50"]["at_fault_cases"] for m in modes})
    step("+ `heading_extent` (tuned profile)", {m: tm[m]["het50"]["cls"] for m in modes},
         {m: (tm[m]["het50_vs_tl50"]["delta"], tm[m]["het50_vs_tl50"]["ci95"]) for m in modes},
         {m: tm[m]["het50"]["road_failures"] for m in modes}, {m: tm[m]["het50"]["at_fault_cases"] for m in modes})
    out.append(table(["HAE-Sync setting", "CLS NR / R", "Change from the row above, NR / R (95 % interval)",
                      "Road failures NR / R", "At-fault scenarios NR / R", "Gap to PDM-Closed NR / R"], rows) + "\n")
    cb = shift["callback_replan_ms_p50_p99_n_logs"]
    out.append(f"The tuned profile is `{', '.join(best['profile'])}`. It is the default of `hae_planner`, "
               "`async_hae_planner` and `no_hae_planner`; the `*_baseline` configs hold the untuned settings. `route_end_stop`, "
               "added later to the tuned `hae_planner` and `scored_hae_planner` defaults only, is not part of any result in this "
               "document (docs/nuplan.md, Val14). Replanning "
               f"callback of the lateral-shift run ({cb['nr'][2]:,} callbacks per mode): p50 / p99 {cb['nr'][0]:.1f} / "
               f"{cb['nr'][1]:.0f} ms NR, {cb['r'][0]:.1f} / {cb['r'][1]:.0f} ms R. Untuned and comfort runs: "
               + "; ".join(f"{k.replace('control', 'untuned').replace('_nr', ' NR').replace('_r', ' R')} {v[0]:.1f} / {v[1]:.0f} ms"
                           for k, v in comfort["callback_ms_p50_p99"].items())
               + ".\n")
    out.append("### All schedules and the ablation, untuned and tuned profile\n")
    rows = []
    for key in VAL14_NAMES:
        p = {m: best["modes"][m]["planners"][key] for m in modes}
        rows.append([VAL14_NAMES[key], both(*(f"{p[m]['cls']:.2f}" for m in modes)),
                     both(*(p[m]["road_failures"] for m in modes)), both(*(p[m]["at_fault_cases"] for m in modes)),
                     both(*(p[m]["no_progress"] for m in modes)), both(*(f"{p[m]['gap_to_pdm']:.2f}" for m in modes))])
    out.append(table(["Planner", "CLS NR / R", "Road failures NR / R", "At-fault scenarios NR / R",
                      "No-progress scenarios NR / R", "Gap to PDM-Closed NR / R"], rows) + "\n")
    for m, label in (("nr", "non-reactive"), ("r", "reactive")):
        rows = [[VAL14_NAMES[k]] + [f"{best['modes'][m]['planners'][k]['metrics'][name]:.3f}" for name, _ in VAL14_METRICS]
                for k in VAL14_NAMES]
        out.append(f"Metric means ({label} agents):\n")
        out.append(table(["Planner"] + [text for _, text in VAL14_METRICS], rows) + "\n")
    out.append("Paired differences in CLS points (95 % interval):\n")
    pairs = {m: best["modes"][m]["pairs"] for m in modes}
    rows = [list(r) for r in VAL14_BASELINE_PAIRS]
    rows += [[n.replace("default", "untuned").replace("best", "tuned"), ci(pairs["nr"][n]["delta"], pairs["nr"][n]["ci95"]),
              ci(pairs["r"][n]["delta"], pairs["r"][n]["ci95"])] for n in pairs["nr"]]
    out.append(table(["Difference", "NR", "R"], rows, ["---", "---:", "---:"]) + "\n")
    out.append("With the tuned profile the recovery levels make no measurable difference in non-reactive traffic and help in "
               "reactive traffic (fewer at-fault scenarios) at the cost of more no-progress scenarios; the two schedules are "
               "not separable. Tuning and confirmation of the lateral shift (mini logs, then 96 Singapore drives):\n")
    tune = shift["tuning_and_confirmation"]
    sg, pooled = tune["singapore_96_pooled"], tune["mini_tuning_pooled_157_nr"]
    trip = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    rows = [["`shift_tracking=0.25`", trip(pooled["sh25"]), f"{sg['sh25']['nr']:+.2f} / {sg['sh25']['r']:+.2f}"],
            ["`shift_tracking=0.5` (chosen before confirmation)", trip(pooled["sh50"]),
             f"{trip(sg['sh50']['nr'])} / {trip(sg['sh50']['r'])}"],
            ["`shift_tracking=0.75`", trip(pooled["sh75"]), "-"]]
    out.append(table(["Setting", "Mini tuning, 157 NR scenarios", "Singapore, 96 drives NR / R"], rows,
                     ["---", "---:", "---:"]) + "\n")


def val14_cutin(out):
    d = load("nuplan_official", "val14_cutin_relax.json")
    src = d["source"]
    out.append("### Cut-in margin and tracker check on Val14\n")
    out.append(f"Source: `val14_cutin_relax.json` (`{src['run']}`, source `{src['source_revision']}`), built by "
               "`sim/nuplan_official/val14_paired.py`. Four runs on one frozen source and the devkit LQR tracker: the tuned "
               "profile (control) and the tuned profile with `cutin_relax=0.5`, each with non-reactive and reactive agents. "
               "The control was rerun on this source. `archived tuned` is the earlier tuned-profile run of the table above, "
               "which used the project's `AEBReleaseTracker`; the merged `run_official.sh` now defaults to the devkit LQR "
               "tracker (`AEB_TRACKER=1` restores the earlier one). "
               f"{src['caveat']}\n")
    rows = []
    for label, key in (("`cutin_relax=0.5` against the control", "cutin_relax"),
                       ("Control (LQR) against archived tuned (AEBReleaseTracker)", "tracker")):
        cells = []
        for mode in ("nr", "r"):
            p = d["pairs"][f"{key}_{mode}"]
            cells.append(p)
        rows.append([label, " / ".join(ci(p["delta_cls"], p["ci95"], 3) for p in cells),
                     " / ".join(str(p["changed"]) for p in cells),
                     " / ".join(arrow(*p["road_failures"]) for p in cells),
                     " / ".join(arrow(*p["at_fault_cases"]) + f" (+{p['new_at_fault']}/-{p['lost_at_fault']})" for p in cells),
                     " / ".join(arrow(*p["no_progress"]) for p in cells),
                     " / ".join(arrow(*(f"{v:.4f}" for v in p["comfort"])) for p in cells)])
    out.append(table(["Comparison", "CLS change NR / R (95 % interval)", "Scenarios changed NR / R",
                      "Road failures NR / R", "At-fault scenarios NR / R (new / lost)", "No-progress NR / R",
                      "Comfort rate NR / R"], rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:"]) + "\n")
    arms = d["arms"]
    out.append("CLS of the four runs: control " + " / ".join(f"{arms['control_' + m]['cls']:.2f}" for m in ("nr", "r"))
               + ", `cutin_relax` " + " / ".join(f"{arms['cutin_relax_' + m]['cls']:.2f}" for m in ("nr", "r"))
               + ", archived tuned " + " / ".join(f"{arms['archived_best_' + m]['cls']:.2f}" for m in ("nr", "r"))
               + " (the control is a separate run from the final-code rerun in the next subsection, which scored "
               "81.02 / 83.07). `cutin_relax` changes about 3-4 % of the scenarios and its interval includes zero in both modes, "
               "so it stays off by default; the swap of tracker changes more scenarios and moves the mean by about "
               "-0.15 to -0.18 points, also within the interval.\n")


def val14_final(out):
    d = load("nuplan_official", "val14_tuned_final.json")
    src, arms, pairs = d["source"], d["arms"], d["pairs"]
    out.append("### Tuned defaults on the final code, devkit LQR tracker\n")
    out.append(f"Source: `val14_tuned_final.json` (`{src['run']}`, source `{src['source_revision']}`), built by "
               "`sim/nuplan_official/val14_paired.py`. HAE-Sync, No HAE and HAE-Async with the tuned defaults (the tuned profile "
               "above), run once each per traffic mode on one frozen source and the devkit LQR tracker, the same tracker as "
               "PDM-Closed. The earlier rows used the project's `AEBReleaseTracker` on earlier code. This is the eleventh look at "
               "Val14 and not an independent holdout.\n")
    rows = []
    for label, key in (("PDM-Closed", "pdm_closed"), ("HAE-Sync, untuned", "hae_untuned"), ("HAE-Async, untuned", "async_untuned"),
                       ("HAE-Sync, tuned", "hae_tuned"), ("HAE-Async, tuned", "async_tuned"), ("No HAE, tuned", "no_hae_tuned")):
        a = {m: arms[f"{key}_{m}"] for m in ("nr", "r")}
        pdm = {m: arms[f"pdm_closed_{m}"]["cls"] for m in ("nr", "r")}
        rows.append([label, both(*(f"{a[m]['cls']:.2f}" for m in a)), both(*(a[m]["road_failures"] for m in a)),
                     both(*(a[m]["at_fault_cases"] for m in a)), both(*(a[m]["no_progress"] for m in a)),
                     both(*(f"{pdm[m] - a[m]['cls']:.2f}" for m in a)),
                     both(*(f"{a[m]['comfort']:.3f}" for m in a))])
    out.append(table(["Planner", "CLS NR / R", "Road failures NR / R", "At-fault scenarios NR / R", "No-progress NR / R",
                      "Gap to PDM-Closed NR / R", "Comfort rate NR / R"], rows) + "\n")
    names = [("hae_tuned_minus_untuned", "HAE-Sync, tuned - untuned"), ("async_tuned_minus_untuned", "HAE-Async, tuned - untuned"),
             ("hae_tuned_minus_pdm", "HAE-Sync, tuned - PDM-Closed"), ("hae_tuned_minus_no_hae_tuned", "HAE-Sync - No HAE (tuned)"),
             ("async_tuned_minus_hae_tuned", "HAE-Async - HAE-Sync (tuned)"),
             ("hae_final_minus_earlier", "HAE-Sync, final code (LQR) - earlier code (AEBReleaseTracker)")]
    rows = [[label, *(ci(pairs[f"{key}_{m}"]["delta_cls"], pairs[f"{key}_{m}"]["ci95"]) for m in ("nr", "r"))]
            for key, label in names]
    out.append("Paired differences in CLS points (whole-log bootstrap, 95 % interval):\n")
    out.append(table(["Difference", "NR", "R"], rows, ["---", "---:", "---:"]) + "\n")
    r = {k: arms[f"{k}_tuned_r"] for k in ("hae", "async", "no_hae")}
    out.append("The tuned planners are well above the untuned ones and still below PDM-Closed in both modes; the three tuned "
               "planners are not separable in CLS. In reactive traffic the counts differ: HAE-Sync and HAE-Async have "
               f"{r['hae']['at_fault_cases']} and {r['async']['at_fault_cases']} at-fault scenarios against "
               f"{r['no_hae']['at_fault_cases']} for No HAE, and No HAE has fewer no-progress scenarios "
               f"({r['no_hae']['no_progress']} against {r['hae']['no_progress']} and {r['async']['no_progress']}).\n")


def scored_final(out):
    """The pre-registered single test of candidate scoring (`run_scored_final.sh`); skipped until its result exists."""
    d = load_optional("nuplan_official", "scored_final.json")
    if d is None:
        return
    pairs, verdict = d["pairs"], d["verdict"]
    out.append("### Candidate scoring (`scored_hae_planner`), pre-registered single test\n")
    out.append(f"Source: `scored_final.json` (revision `{d['source']['revision'][:7]}`), built by "
               "`sim/nuplan_official/run_scored_final.sh`: the frozen setting (version 3) against tuned HAE-Sync, both run on "
               "the same commit and machine with the devkit LQR tracker. Criteria fixed before the run (docs/nuplan.md): on "
               "Val14 (the twelfth look) an improvement only if the interval's lower end is above zero in both modes and "
               "at-fault cases do not increase; on interPlan the hold-out adoption rule (no new road failure, no new at-fault "
               "case, mean score not lower). Development bases are shown for reference only.\n")
    rows = []
    for key, label in (("val14_nr", "Val14, NR"), ("val14_r", "Val14, R"), ("interplan_holdout", "interPlan hold-out bases"),
                       ("interplan_dev", "interPlan development bases (reference)")):
        q = pairs[key]
        rows.append([label, q["n"], ci(q["delta_cls"], q["ci95"]), arrow(*q["road_failures"]) + f" (+{q['new_road']})",
                     arrow(*q["at_fault_cases"]) + f" (+{q['new_at_fault']})", arrow(*q["no_progress"])])
    out.append(table(["Comparison", "n", "CLS change (95 % interval)", "Road failures (new)", "At-fault scenarios (new)",
                      "No-progress"], rows, ["---", "---:", "---:", "---:", "---:", "---:"]) + "\n")
    val14 = ("improves HAE-Sync on Val14" if verdict["val14_improves"] and verdict["val14_no_more_at_fault"]
             else "no established improvement on Val14")
    hold = "passes" if verdict["interplan_holdout_passes"] else "does not pass"
    out.append(f"Verdict by the pre-registered criteria: {val14}; the interPlan hold-out rule {hold}. "
               "`scored_hae_planner` stays an opt-in configuration either way.\n")


def option_rows(out, heading, text, studies, labels):
    """One table per option group: CLS change per pooled view, with new road / at-fault / no-progress counts."""
    out.append(f"### {heading}\n")
    if text:
        out.append(text + "\n")
    views = ("pilot_nr", "eval_nr", "eval_r")
    rows, seen = [], set()
    for study_ in studies:
        for arm, v in study_["arms"].items():
            if (study_["base"], arm) in seen:
                continue
            seen.add((study_["base"], arm))
            cells = []
            for view in views:
                x = v.get(view)
                cells.append("-" if x is None else f"{ci(x['delta_cls'], x['ci95'])}; road +{x['new_road']}, "
                             f"at-fault +{x['new_at_fault']}/-{x['lost_at_fault']}, no-progress +{x['new_no_progress']}")
            rows.append([labels.get(arm, arm), f"{study_['base']} -> {arm}"] + cells)
    out.append(table(["Option", "Base -> arm", "Pilot + pilotx, 157 NR scenarios", "Eval, 216 NR scenarios",
                      "Eval, 216 R scenarios"], rows, ["---"] * 5) + "\n")


MINI_LABELS = {
    "tl": "`turn_limit`", "tl2": "`turn_limit`, 1.5 m look-back (reverted)", "he": "`heading_extent` with speed ramp",
    "het": "`heading_extent` + `turn_limit`", "cv20": "`curve_a_lat=2.0`", "shh": "`shift_heading`",
    "sd": "safe distances: front 1 s, rear 1 s, lateral 0.3 m + 0.03 s", "sdl": "lateral safe distance only",
    "sdlon": "front / rear safe distance only", "wld": "`comfort_w_ld=1`", "wld10": "`comfort_w_ld=10`",
    "wld30": "`comfort_w_ld=30`", "wld100": "`comfort_w_ld=100`", "wld300": "`comfort_w_ld=300`",
    "crow": "`drivable_rows` + `rows_yaw=0.17`", "alm": "`adjacent_tol=0.5`", "hetr": "rerun after the rest-speed change",
    "ffh": "`yaw_ff=0.45`", "ffs": "`yaw_ff=0.45` + `shift_heading`", "cfh": "`curv_ff=0.4`",
    "cfs": "`curv_ff=0.4` + `shift_heading`", "inv6": "`brake_inversion=6`", "inv8": "`brake_inversion=8`",
    "cr05": "`cutin_relax=0.5`", "cr10": "`cutin_relax=1.0`", "cg10": "`cutin_relax=0.5` + `cutin_gain=1`",
    "cg20": "`cutin_relax=0.5` + `cutin_gain=2`", "cc05": "`cutin_relax=0.5` + `cutin_coast`",
    "ca12": "`cutin_relax=0.5` + `cutin_coast` + `cutin_anticipate=12`"}


def development(out):
    out.append("## 11. Development studies behind the Val14 profile (mini and Singapore)\n")
    out.append("All of these are development evidence: they chose or rejected the options of section 10 before the Val14 "
               "runs, or screened further options afterwards. Cohorts are disjoint from Val14 unless stated. Each study's "
               "decision is as recorded in its archive; defaults changed only through section 10.\n")
    al = load("nuplan_official", "aligned_profile_development.json")
    out.append("### nuPlan-aligned comfort limits, drivable-area rows and a TTC margin\n")
    out.append(f"Source: `aligned_profile_development.json` (`{al['source_run']}`). {al['design']} Evaluation split: 216 "
               "scenarios. Arms: `comfort` (acceleration 2.2 / jerk 3.8 / braking -3.8, yaw-rate cap 0.85, jerk weight 0.6), "
               "`road` (`drivable_rows`), `ttc` (`ttc_tau=1`), `all` (the three).\n")
    rows = []
    for stage, label in (("eval_nr", "NR"), ("eval_r", "R")):
        for arm in ("control", "comfort", "road", "ttc", "all"):
            a = al["stages"][stage].get(arm)
            if a is None:
                continue
            rows.append([label, arm, f"{a['score_100']:.2f}",
                         "-" if arm == "control" else ci(a["delta_vs_control"], a["delta_ci95"]),
                         f"{a['road_failures']} (+{a['new_road']}/-{a['lost_road']})",
                         f"{a['fault_cases']} (+{a['new_fault_cases']}/-{a['lost_fault_cases']})",
                         f"{a['comfort_rate']:.3f}", f"{a['ttc_rate']:.3f}"])
    out.append(table(["Mode", "Arm", "CLS", "Change (95 % interval)", "Road failures (new / lost)",
                      "At-fault scenarios (new / lost)", "Comfort rate", "TTC rate"], rows,
                     ["---", "---"] + ["---:"] * 6) + "\n")
    out.append(f"{al['comfort_choice']}\n")
    sgc = load("nuplan_official", "comfort_singapore_check.json")
    out.append("### Comfort profile on Singapore training drives\n")
    out.append("Source: `comfort_singapore_check.json`. 96 drives from three cohorts of official Singapore training logs "
               "(none in Val14 or mini); comfort profile against default HAE-Sync.\n")
    rows = []
    for mode, label in (("nr", "NR"), ("r", "R")):
        for cohort in ("new", "prop", "rel", "pooled"):
            x = sgc["modes"][mode][cohort]
            rows.append([label, cohort, x["n"], ci(x["delta"], x["delta_ci95"]), both(*x["road_failures"]),
                         both(*x["fault_cases"]), both(*(f"{v:.2f}" for v in x["comfort_rate"])),
                         f"{x['progress_delta']:+.4f}"])
    out.append(table(["Mode", "Cohort", "Drives", "CLS change (95 % interval)", "Road failures before / after",
                      "At-fault cases before / after", "Comfort rate before / after", "Mean progress change"], rows,
                     ["---", "---"] + ["---:"] * 6) + "\n")
    te = load("nuplan_official", "turn_entry_development.json")
    out.append("### Turn-entry study (55 mini scenarios, 27 logs disjoint from Val14)\n")
    out.append(f"Source: `turn_entry_development.json` (frozen runs {', '.join(f'`{r}`' for r in te['frozen_runs'])}); "
               f"{te['n_scored_simulations']} scored simulations. Arms: `turn_speed` (two-second footprint forecast choosing "
               "lower speeds in the same corridor), `comfort` (nominal / L1 limits tightened), `rear_axle` (exploratory "
               f"rear-axle heading variant). Decision: {te['decision'].replace('_', ' ')}.\n")
    rows = []
    for mode, label in (("nr", "NR"), ("r", "R")):
        for arm in ("control", "turn_speed", "comfort", "rear_axle", "pdm"):
            a = te["modes"][mode]["arms"][arm]
            c = te["modes"][mode]["contrasts"].get(arm)
            rows.append([label, arm, f"{a['score_100']:.2f}",
                         "-" if c is None else ci(c["delta_points"], c["ci95_log_bootstrap"]), a["road"], a["fault_cases"],
                         f"{a['progress']:.4f}", f"{a['comfort']:.3f}",
                         "-" if c is None else f"{len(c['road_rescues'])} / {len(c['new_road'])} / {len(c['new_fault_cases'])}"])
    out.append(table(["Mode", "Arm", "CLS", "Change (95 % interval)", "Road failures", "At-fault cases", "Mean progress",
                      "Comfort rate", "Road rescues / new road / new at-fault"], rows,
                     ["---", "---"] + ["---:"] * 7) + "\n")
    out.append("### Singapore proposal, return and release studies\n")
    out.append("Sources: `singapore_proposal_development.json`, `singapore_guarded_followup.json`, "
               "`singapore_release_development.json`. 28 development drives (7 types x 4) of fresh Singapore training logs per "
               "study, scored arms per traffic mode; a separate 14-drive reserve was scored once for the frozen candidate "
               "and is consumed. Intervals are 5000 paired drive resamples and descriptive only. The change is against "
               "default HAE-Sync in the same mode.\n")

    def outcome_rows(label, outcomes):
        rows_ = []
        for mode, mlabel in (("nr", "NR"), ("r", "R")):
            o = outcomes[mode]
            for arm, a in o["arms"].items():
                c = o["contrasts"].get(arm)
                rows_.append([label, mlabel, arm, f"{a['score_100']:.2f}",
                              "-" if c is None else ci(c["delta_points"], c["paired_95"]), a["road"], a["fault_cases"],
                              a["no_progress"], f"{a['progress']:.4f}",
                              "-" if c is None else f"{len(c['rescued_road'])} / {len(c['new_road'])}",
                              "-" if c is None else ("yes" if c["qualifies"] else "no")])
        return rows_

    prop = load("nuplan_official", "singapore_proposal_development.json")
    guard = load("nuplan_official", "singapore_guarded_followup.json")
    rel = load("nuplan_official", "singapore_release_development.json")
    rows = outcome_rows("Proposals (28 drives)", prop["outcomes"])
    for stage, label in (("return_development", "Return room (28 drives)"),
                         ("return_reserve", "Return room, reserve (14 drives)")):
        rows += outcome_rows(label, guard["stages"][stage]["outcomes"])
    rows += outcome_rows("Yield release (28 drives)", rel["outcomes"])
    out.append(table(["Study", "Mode", "Arm", "CLS", "Change (95 % interval)", "Road failures", "At-fault cases",
                      "No-progress", "Mean progress", "Road rescues / new", "Passes gates"], rows,
                     ["---", "---", "---"] + ["---:"] * 8) + "\n")
    out.append(f"Decisions: proposals {prop['decision'].replace('_', ' ')}; return room "
               f"{guard['stages']['return_reserve']['decision'].replace('_', ' ')} on the reserve; yield release "
               f"{rel['decision'].replace('_', ' ')}. The single-drive diagnostics of the same studies "
               "(`singapore_release_replay.json`, `singapore_release_sweep_intervals.json`, "
               "`singapore_release_offset_approach.json`, `singapore_one_command_fork.json`, "
               "`singapore_offset_shadow_screen.json`, `singapore_lane_change_replan_audit.json`, "
               "`singapore_continuation_shadow.json`) are archived next to them.\n")
    ms = load("nuplan_official", "mini_option_screens.json")
    by_name = {s["name"]: s for s in ms["studies"]}
    out.append("### Further option screens on the mini development splits\n")
    out.append("Source: `mini_option_screens.json`, built by `sim/nuplan_official/mini_option_screens.py` from the per-case "
               f"results of the development runs (run directories and manifest hashes are in the file). {ms['design']} The base "
               "arm is the profile in force when the option was screened: `sh50` is comfort + lateral shift, `tl` adds "
               "`turn_limit`, `het` is the tuned profile. Cells give the CLS change with its interval and the counts of new "
               "road failures, new / lost at-fault scenarios and new no-progress scenarios. Only the turn-limit and "
               "heading-margin rows led to the Val14 runs of section 10; none of the other options was adopted.\n")
    groups = [("Turn limit and heading margin", ["turn_limit", "turn_limit_v2", "heading_extent_ramp", "heading_with_turn_limit",
                                                   "heading_with_turn_limit_vs_turn_limit"]),
              ("Shift heading margin and curve speed", ["shift_heading_and_curve_speed"]),
              ("Safe front / rear / left / right distances", ["safe_distances"]),
              ("Lateral dynamics: lateral-speed cost, yaw-aware rows, adjacent lane", ["lateral_dynamics"]),
              ("Predicted heading margins", ["predicted_heading_margins"]),
              ("Brake inversion", ["brake_inversion"]),
              ("Cut-in margin, lift-off and anticipation (all base `het`)",
               ["cutin_relax", "cutin_gain", "cutin_coast", "cutin_anticipate"])]
    for title, names_ in groups:
        option_rows(out, title, "", [by_name[n] for n in names_], MINI_LABELS)
    cutin_family(out)


def cutin_family(out):
    d = load("nuplan_official", "cutin_family.json")
    g = d["grid"]
    out.append("### Cut-in family with faster cut-in vehicles (synthetic)\n")
    out.append(f"Source: `cutin_family.json`, built by `sim/cutin_family.py`. {d['design']} Grid: {len(g['gaps'])} centre gaps "
               f"({g['gaps'][0]:g}-{g['gaps'][-1]:g} m; contact at 4.5 m, margin 6.5 m) x {len(g['dvs'])} relative speeds dv = ego - "
               f"cut-in speed ({g['dvs'][0]:g} to {g['dvs'][-1]:+g} m/s) x {len(g['tcuts'])} cut-in times x {len(g['vegos'])} ego speeds = "
               f"{len(d['cells'])} cells, {g['sim_t']:g} s each, lane change not allowed. Comfort pass = peak deceleration <= "
               f"{d['limits']['decel']} m/s^2, peak acceleration <= {d['limits']['accel']} m/s^2 and peak jerk <= "
               f"{d['limits']['jerk']} m/s^3. Arms: `plain` default limits, `control` comfort limits (a_max 2.2, j_max 3.8, "
               "a_min -3.8, jerk weight 0.6), `relax` `cutin_relax=0.5`, `gain` `cutin_relax=0.5` + `cutin_gain=1`, `coast` "
               "`relax` + `cutin_coast`, `all` `gain` + `coast`. `cutin_anticipate` needs the heading of a neighbouring-lane "
               "vehicle, which the synthetic obstacle has only after it starts to slew, so it is not in this family.\n")
    rows = []
    for cls, arms in d["summary"].items():
        for arm, x in arms.items():
            rows.append([cls, arm, x["cells"], x["collisions"], f"{x['comfort_pass']:.3f}", f"{x['decel_mean']:.2f}",
                         f"{x['decel_p95']:.2f}", f"{x['jerk_mean']:.2f}", x["gentler_than_control"], x["harsher_than_control"],
                         x["new_collisions_vs_control"]])
    out.append(table(["Cut-in speed class", "Arm", "Cells", "Collisions", "Comfort pass", "Peak decel mean (m/s^2)",
                      "Peak decel p95 (m/s^2)", "Peak jerk mean (m/s^3)", "Cells gentler than control",
                      "Cells harsher than control", "New collisions vs control"], rows,
                     ["---", "---"] + ["---:"] * 9) + "\n")
    changed = [c for c in d["cells"] if c["relax"]["decel"] < c["control"]["decel"] - 0.05]
    collided = [c for c in d["cells"] if c["control"]["collided"]]
    out.append(f"`cutin_relax` changes {len(changed)} of {len(d['cells'])} cells, all with a gap of "
               f"{min(c['gap'] for c in changed):g}-{max(c['gap'] for c in changed):g} m, i.e. a cut-in inside the "
               "6.5 m margin, and in every one it removes the braking; the minimum gap kept in those cells is "
               f"{min(c['relax']['min_gap'] for c in changed):g} m against {min(c['control']['min_gap'] for c in changed):g} m "
               f"for the control. The {len(collided)} collisions (a {min(c['gap'] for c in collided):g} m cut-in by a slower "
               "vehicle) are the same in every arm. The proportional `gain` rule only acts when the cut-in vehicle is faster "
               "(at equal speed its margin stays 6.5 m), and `coast` adds nothing here because the relaxed corridor already "
               "removes the braking.\n")


def main():
    out = ["# Detailed results\n",
           "Generated by `sim/make_results_md.py` from the archived result files; do not edit by hand. The manuscript reports a "
           "subset of these numbers under its page limit. All results are simulation: a point-mass / kinematic-bicycle model "
           "and a single-process Python prototype (with a C++ implementation of HAE-async, section 9), so timings validate the "
           "algorithm on a laptop, not a deployment.\n",
           "Sections 1-6 come from one batch on one host (source revision `runs-2026-11-29`), except the official PDM-Closed and "
           "IDMPlanner runs, which come from an earlier run of the same protocol; a complete rerun on `rerun-2026-11-29`, these two "
           "planners included, reproduced every non-timing number, and the golden regression of the current defaults "
           "matches it. Sections 7 and 8 were run separately on another host. Sections 10 and 11 come from later nuPlan runs "
           "(December 2026, runs named in each archive) and describe the tuned profile that is now the default of the "
           "`hae_planner` configs (without `route_end_stop`, which was added to the tuned HAE-sync defaults afterwards); "
           "sections 1-9 were produced with the untuned (`*_baseline`) settings. Timings vary with the host and its load.\n",
           "Names: **HAE** is the four-level recovery ladder. **HAE-sync** is the coupled QP with the ladder run inside "
           "the control loop (`CoupledSingleStageHAE`, key `hae`, nuPlan planner `hae_planner`); **HAE-async** runs the same "
           "ladder off the loop (`CoupledAsyncHAE`, `async_hae`, `async_hae_planner`); **Coupled, no HAE** is the same QP "
           "without the ladder (`CoupledSingleStage`, `no_hae`, `no_hae_planner`). Sections 1 (except the HAE-async row), "
           "4, 7 and the robustness map use HAE-sync; the adversarial events use HAE-async; sections 2, 5 and 6 report "
           "both.\n",
           "Contents: 6 official nuPlan simulation - 7 interPlan - 8 opt-in experiments - 9 C++ implementation - 10 full Val14. "
           "Archive: 1 designed scenarios - 2 larger sample and comfort - 3 asynchronous schedule, adversarial events and the "
           "L4 certificate - 4 robustness map, threshold sensitivity, bicycle replay - 5 nuPlan replay - 11 development studies.\n"]
    note = ("Sections 1-5 and 11 (designed scenarios, replay protocols, development studies) are in "
            "[docs/results_archive.md](docs/results_archive.md) under the same numbers.\n")
    out.insert(1, note)
    for section in (official, interplan, experiments, cpp, val14, val14_cutin, val14_final, scored_final):
        section(out)
    archive = ["# Results archive\n",
               "Sections 1-5 and 11 of the detailed results, kept under their original numbers; the headline tables "
               "(sections 6-10) are in [RESULTS.md](../RESULTS.md). Generated by `sim/make_results_md.py`; do not "
               "edit by hand.\n"]
    for section in (synthetic, larger_sample, asynchronous, robustness, replay, development):
        section(archive)
    for name, parts in (("RESULTS.md", out), (os.path.join("docs", "results_archive.md"), archive)):
        target = os.path.join(ROOT, name)
        with open(target, "w") as f:
            f.write("\n".join(parts))
        print("wrote", target)


if __name__ == "__main__":
    main()

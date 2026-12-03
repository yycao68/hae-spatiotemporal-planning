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
    a, b = (NAMES[x.replace("_planner", "")] for x in pair.split("-"))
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
OFFICIAL = [("pdm_closed_planner", "PDM-Closed"), ("idm_planner", "IDMPlanner (devkit)"), ("no_hae_planner", "Coupled, no HAE"),
            ("ssc_planner", "SSC (reimpl.)"), ("hae_planner", "HAE-sync"), ("async_hae_planner", "HAE-async"),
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
INTERPLAN = dict(rev="d028fb9", hae_off=34.63, hae_on=35.82, ssc_off=33.15, ssc_on=33.73,
                 published=[("PDM-Closed", 42), ("IDM", 31), ("IDM + MOBIL", 31), ("DTPP", 25), ("PDM-Open", 25),
                            ("GameFormer", 11), ("GC-PGP", 10), ("Urban Driver, open-loop reimpl.", 4)])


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
               "Source: `sim/nuplan_official/official_results.json` (`summarize.py`).\n")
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
            if run is None or "planner" not in run or not run["planner"].get("latency_ms"):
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
    out.append("### CLS-NR per scenario type\n")
    out.append(table(["Scenario type", "n", "HAE-sync", "PDM-Closed"],
                     [[t.replace("_", " "), v["n"], f"{v['score']:.3f}", f"{pdm[t]['score']:.3f}"]
                      for t, v in sorted(hae.items(), key=lambda kv: -kv[1]["n"])]) + "\n")


def interplan(out):
    i = INTERPLAN
    out.append("## 7. interPlan benchmark (80 scenarios, `interplan10`)\n")
    out.append(f"Runs at `{i['rev']}` on the nuPlan test databases (`sim/nuplan_official/run_interplan.sh`), scores out of 100. "
               "The published baselines come from the interPlan authors' runs, not from this repository, so the comparison "
               "is not paired. Same-protocol PDM-Closed and IDM runs (`run_interplan_matrix.sh`) are pending.\n")
    out.append(table(["Planner", "Score", "With experimental static bypass"],
                     [["HAE-sync", i["hae_off"], i["hae_on"]], ["SSC (reimpl.)", i["ssc_off"], i["ssc_on"]]]
                     + [[n + " (published)", v, "-"] for n, v in i["published"]]) + "\n")
    out.append("The bypass changed one parked-vehicle case for HAE-sync (0 to 95.6) and introduced no new at-fault or "
               "drivable-area failures; it stays off by default.\n")


def experiments(out):
    out.append("## 8. Opt-in experiments (off by default)\n")
    out.append("These ran on the official mini cohort (interPlan for the bypass) and are not part of the default planners. "
               "The acceleration and corner-reset trials fixed their decision rule and a held-out log split before the runs. "
               "None was adopted.\n")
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
        ["Static-obstacle bypass", "`static_bypass`", "Section 7: one interPlan case solved, no new failures."],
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


def main():
    out = ["# Detailed results\n",
           "Generated by `sim/make_results_md.py` from the archived result files; do not edit by hand. The manuscript reports a "
           "subset of these numbers under its page limit. All results are simulation: a point-mass / kinematic-bicycle model "
           "and a single-process Python prototype (with a C++ implementation of HAE-async, section 9), so timings validate the "
           "algorithm on a laptop, not a deployment.\n",
           "Sections 1-6 come from one batch on one host (source revision `6c575d3`), except the official PDM-Closed and "
           "IDMPlanner runs, which come from an earlier run of the same protocol; a complete rerun on `99d2fd6`, these two "
           "planners included, reproduced every non-timing number, and the golden regression of the current defaults "
           "matches it. Sections 7 and 8 were run separately on another host. Timings vary with the host and its load.\n",
           "Names: **HAE** is the four-level recovery ladder. **HAE-sync** is the coupled QP with the ladder run inside "
           "the control loop (`CoupledSingleStageHAE`, key `hae`, nuPlan planner `hae_planner`); **HAE-async** runs the same "
           "ladder off the loop (`CoupledAsyncHAE`, `async_hae`, `async_hae_planner`); **Coupled, no HAE** is the same QP "
           "without the ladder (`CoupledSingleStage`, `no_hae`, `no_hae_planner`). Sections 1 (except the HAE-async row), "
           "4, 7 and the robustness map use HAE-sync; the adversarial events use HAE-async; sections 2, 5 and 6 report "
           "both.\n",
           "Contents: 1 designed scenarios - 2 larger sample and comfort - 3 asynchronous schedule, adversarial events and the "
           "L4 certificate - 4 robustness map, threshold sensitivity, bicycle replay - 5 nuPlan replay - 6 official nuPlan "
           "simulation - 7 interPlan - 8 opt-in experiments - 9 C++ implementation.\n"]
    for section in (synthetic, larger_sample, asynchronous, robustness, replay, official, interplan, experiments, cpp):
        section(out)
    with open(os.path.join(ROOT, "RESULTS.md"), "w") as f:
        f.write("\n".join(out))
    print("wrote", os.path.join(ROOT, "RESULTS.md"))


if __name__ == "__main__":
    main()

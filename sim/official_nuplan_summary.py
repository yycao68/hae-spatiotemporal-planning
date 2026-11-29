"""Summarize the official nuPlan runs of official_nuplan_run.sh into nuplan_results/official_baseline.json.

Run with the devkit environment (pandas + pyarrow):  ~/nuplan-env/bin/python official_nuplan_summary.py
"""
import glob
import json
import os

import pandas as pd

EXP = os.path.expanduser(os.environ.get("NUPLAN_EXP_ROOT", "~/data/nuplan/official/exp")) + "/exp/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nuplan_results", "official_baseline.json")
RUNS = {"idm_nr": "idm_nonreactive", "idm_r": "idm_reactive", "log_replay_nr": "logreplay_nonreactive"}
METRICS = ["no_ego_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "ego_is_making_progress", "time_to_collision_within_bound", "ego_progress_along_expert_route",
           "speed_limit_compliance", "ego_is_comfortable", "score"]

summary, per_scenario = {}, {}
for key, folder in RUNS.items():
    path = sorted(glob.glob(EXP + folder + "/*/*/aggregator_metric/*.parquet"))[-1]
    df = pd.read_parquet(path)
    final = df[df.scenario == "final_score"].iloc[0]
    rows = df[df.log_name.notna()].set_index("scenario")
    nc = rows["no_ego_at_fault_collisions"].astype(float)
    summary[key] = {m: float(final[m]) for m in METRICS}
    summary[key].update(n_scenarios=int(final["num_scenarios"]), scenarios_with_at_fault=int((nc < 1).sum()),
                        scenarios_with_at_fault_vehicle=int((nc == 0).sum()))
    per_scenario[key] = rows
tags = per_scenario["idm_nr"][["log_name", "scenario_type"]]
both = {k: int(((per_scenario[k]["no_ego_at_fault_collisions"] < 1)
                & (per_scenario["log_replay_nr"]["no_ego_at_fault_collisions"] < 1)).sum()) for k in ("idm_nr", "idm_r")}
summary["idm_at_fault_also_in_log_replay"] = both
summary["scenarios"] = [dict(token=t, log=r.log_name, type=r.scenario_type,
                             nc_idm_nr=float(per_scenario["idm_nr"].at[t, "no_ego_at_fault_collisions"]),
                             nc_idm_r=float(per_scenario["idm_r"].at[t, "no_ego_at_fault_collisions"]),
                             nc_log_replay=float(per_scenario["log_replay_nr"].at[t, "no_ego_at_fault_collisions"]))
                        for t, r in tags.iterrows()]
json.dump(summary, open(OUT, "w"), indent=1)
for k in RUNS:
    print(k, {m: round(v, 4) for m, v in summary[k].items()})
print("idm at-fault scenarios that the log replay also has:", both)
print("wrote", OUT)

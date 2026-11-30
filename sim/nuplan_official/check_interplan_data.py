"""Check that the nuPlan databases contain interPlan's base scenarios.

Run with the devkit Python:  ~/nuplan-env/bin/python sim/nuplan_official/check_interplan_data.py
Looks for each base lidar_pc token of the interPlan scenario filter (default interplan10) in every .db under
$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval (or the directories given as arguments) and reports where it is.
"""
import argparse
import glob
import os
import re
import sqlite3
import sys


def base_tokens(interplan_root, scenario_filter):
    path = os.path.join(interplan_root, "interplan/planning/script/config/common/scenario_filter",
                        scenario_filter + ".yaml")
    text = open(path).read()
    return sorted({t.split("-")[0] for t in re.findall(r"^\s*-\s*([0-9a-f]{16}-\S+)", text, re.M)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--interplan-root", default=os.path.expanduser(os.environ.get("INTERPLAN_ROOT", "~/interPlan")))
    ap.add_argument("--filter", default="interplan10")
    args = ap.parse_args()
    data = os.environ.get("NUPLAN_DATA_ROOT", os.path.expanduser("~/data/nuplan/data"))
    dirs = args.dirs or [os.path.join(data, "nuplan-v1.1", "trainval")]
    tokens = base_tokens(args.interplan_root, args.filter)
    dbs = [f for d in dirs for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "*.db"), recursive=True)]
    print(f"{len(tokens)} base scenarios, {len(dbs)} databases")
    found = {}
    for db in dbs:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for t in tokens:
            if t not in found and con.execute("select 1 from lidar_pc where token=? limit 1",
                                               (bytes.fromhex(t),)).fetchone():
                found[t] = os.path.basename(db)
        con.close()
    for t in tokens:
        print(f"  {t}  {found.get(t, 'MISSING')}")
    missing = len(tokens) - len(found)
    print("all found" if not missing else f"{missing} missing")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()

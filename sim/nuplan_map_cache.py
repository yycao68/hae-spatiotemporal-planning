"""
One-off preprocessing: nuPlan map lane centrelines -> UTM .npz cache.

The nuPlan map.gpkg stores geometry in WGS84; the logs use the local UTM zone.
Run once with any Python that has shapely + pyproj (e.g. the nuplan-devkit env):
    ~/nuplan-env/bin/python -I nuplan_map_cache.py
Writes ~/data/nuplan/derived/<map>.npz with, per centreline (lane or lane
connector): concatenated UTM points, offsets, speed limit and a connector flag.
"""
import glob
import os
import sqlite3

import numpy as np
import pyproj
import shapely.wkb

MAPS = os.path.expanduser("~/data/nuplan/maps")
OUT = os.path.expanduser("~/data/nuplan/derived")
EPSG = {"us-nv-las-vegas-strip": 32611, "us-ma-boston": 32619,
        "us-pa-pittsburgh-hazelwood": 32617, "sg-one-north": 32648}


def gpkg_geom(b):
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(b[3] >> 1) & 7]
    return shapely.wkb.loads(bytes(b[8 + env:]))


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, epsg in EPSG.items():
        path = glob.glob(os.path.join(MAPS, name, "*", "map.gpkg"))[0]
        tf = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        lane_v = dict(con.execute("select lane_fid, speed_limit_mps from lanes_polygons"))
        conn_v = dict(con.execute("select fid, speed_limit_mps from lane_connectors"))
        pts, off, vlim, is_conn = [], [0], [], []
        for geom, lane_fid, conn_fid in con.execute(
                "select geom, lane_fid, lane_connector_fid from baseline_paths"):
            g = gpkg_geom(geom)
            x, y = tf.transform(*np.array(g.coords)[:, :2].T)
            pts.append(np.stack([x, y], 1))
            off.append(off[-1] + len(x))
            if lane_fid is not None:
                vlim.append(lane_v.get(int(lane_fid)) or np.nan); is_conn.append(False)
            else:
                vlim.append(conn_v.get(int(conn_fid)) or np.nan); is_conn.append(True)
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), pts=np.vstack(pts),
                            off=np.array(off), vlim=np.array(vlim, float),
                            is_conn=np.array(is_conn))
        print(name, len(vlim), "centrelines")


if __name__ == "__main__":
    main()

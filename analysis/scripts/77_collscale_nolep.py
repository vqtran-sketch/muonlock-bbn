"""77 — Collision-rate stress test without V_lep at the A = 1 benchmark xi = (0, +A1, -A1), normal ordering.
Momentum-resolved code with full collisions (run_job of script 31), all collision rates scaled by 0.5 and 2. The runs with V_lep are
output/31_fullcoll/new_ximu+0.6758_lep1_x{0.5,2}.json.
Output: analysis/output/31_fullcoll/new_ximu+0.6758_lep0_x{0.5,2}.json
Run: python 77_collscale_nolep.py"""
import os, sys, importlib.util
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s31", os.path.join(HERE, "31_fullcoll_benchmarks.py"))
s31 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s31)
CFG = dict(scales=(0.5, 2.0), workers=2)
def one(s):
    return s31.run_job(dict(tag=s31.tagf("new", s31.A1, 0, s), kind="new", xmu=s31.A1, lep=0, scale=s))
if __name__ == "__main__":
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        for r in ex.map(one, CFG["scales"]): print(r, flush=True)

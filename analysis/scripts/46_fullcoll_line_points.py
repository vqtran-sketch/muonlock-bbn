"""46 — Points of the momentum-resolved code with full collisions along L_mu - L_tau (circles of Letter Fig. 2(a) and SM Fig. S1).
run_job of script 31 (N = 40 uniform, start 20 MeV, end 0.8 MeV, physical collision rates), normal ordering.
With V_lep: xi_mu = +0.10, +0.25, +0.35, +0.50, +1.0, +1.2, +1.5 and -0.01, -0.02, -0.03, -0.04, -0.045, -0.25, -0.35, -0.5, -1.0, -1.2,
-1.5 (the points +-0.0354 to +-0.18 and +-0.6758 come from scripts 31 and 33).
Without V_lep: xi_mu = +0.97, +1.23, where the approximate-collision synchronized code gives the wrong sign of xi_e. If this code fails
there as well, the failure comes from the synchronization assumption and not from the collision terms.
Output: analysis/output/46_fullcoll_line_points.txt. Columns: xi_mu | xi_e(1.5 MeV) xi_e(0.8 MeV) | COFLASY-C xi_e^BBN (interpolated) |
ratio | minimum synchronization margin
Run: OMP_NUM_THREADS=1 python 46_fullcoll_line_points.py"""
import os, sys, json, glob, importlib.util
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
_spec = importlib.util.spec_from_file_location("s31", os.path.join(HERE, "31_fullcoll_benchmarks.py")); _m = importlib.util.module_from_spec(_spec)
sys.modules["s31"] = _m; _spec.loader.exec_module(_m); S31 = vars(_m)
CFG = dict(on=[0.10, 0.25, 0.35, 0.50, 1.0, 1.2, 1.5, -0.01, -0.02, -0.03, -0.04, -0.045, -0.25, -0.35, -0.5, -1.0, -1.2, -1.5], off=[0.97, 1.23], workers=3)
if __name__ == "__main__":
    J = [dict(tag=S31["tagf"]("new", x, 1), kind="new", xmu=x, lep=1) for x in CFG["on"]] + [dict(tag=S31["tagf"]("new", x, 0), kind="new", xmu=x, lep=0) for x in CFG["off"]]
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        for t, msg in ex.map(S31["run_job"], J): print(t, msg, flush=True)
    rows = [l.split() for fn in ("06f_line_rev1.txt", "34_line_extension.txt", "40_line_refine.txt") for l in open(os.path.join(B, "output", fn)) if not l.startswith("#")]
    out = ["# " + __doc__.splitlines()[0], "# case xi_mu | option A xi_e(1.5) xi_e(0.8) | COFLASY xi_e^BBN (1.5 MeV) | ratio(1.5) | min sync margin"]
    for case, lep in (("full", 1), ("off", 0)):
        c = sorted((float(r[5]), float(r[12])) for r in rows if r[0] == case and r[1] == "NH" and r[12] != "nan"); cx, cy = np.array(c).T
        for f in sorted(glob.glob(os.path.join(B, f"output/31_fullcoll/new_ximu*_lep{lep}_x1.json")), key=lambda f: json.load(open(f))["job"]["xmu"]):
            d = json.load(open(f)); j = d["job"]
            if j.get("N", 40) != 40 or j.get("stepfac", 1.0) != 1.0: continue
            x = j["xmu"]; v = float(np.interp(x, cx, cy))
            out.append(f"{case:4s} {x:+.4f} | {d['xie_1p5']:+.5f} {d['xie_end']:+.5f} | {v:+.5f} | {d['xie_1p5'] / v:.3f} | {d.get('sync_margin_min')}")
    open(os.path.join(B, "output/46_fullcoll_line_points.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

"""33 — Bounds along L_mu - L_tau with V_lep (normal ordering) from the momentum-resolved code with full collisions.
Runs with run_job of script 31 (N = 40 uniform, start 20 MeV, end 0.8 MeV) at xi_mu = +0.040, +0.045, +0.050, +0.060, -0.055, -0.060,
-0.075, -0.080, -0.10, -0.12, -0.14, +-0.16, +-0.18, and with collision rates scaled by 0.5 and 2 at xi_mu = -0.065.
Bound: likelihood of script 06g (LBT Y_p 0.2458 +- 0.0013 (+) PRIMAT 0.00017, N_eff 3.01 +- 0.11, 1 dof, Delta chi2 = 3.84 relative to
chi2_min = 0.0959), with xi_e from this code: Y_p = 0.2470283 - 0.237 xi_e + 0.013 (N_eff - 3.04407), N_eff from COFLASY-C with V_lep
(output/06f_line_rev1.txt, interpolated in |xi_mu|). Variants: xi_e read at 1.5 or 0.8 MeV; theory error none, or 14% collision (+) 2%.
Also the criteria of Domcke et al. (-0.040 < xi_e < 0.042, dN_eff < 0.23).
Output: analysis/output/33_fullcoll_bounds.txt
Run: OMP_NUM_THREADS=1 python 33_fullcoll_bounds.py"""
import os, sys, json, glob, runpy
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
import importlib.util   # register script 31 as an importable module so that ProcessPool workers can unpickle run_job (spawn on macOS)
_spec = importlib.util.spec_from_file_location("s31", os.path.join(HERE, "31_fullcoll_benchmarks.py")); _m = importlib.util.module_from_spec(_spec)
sys.modules["s31"] = _m; _spec.loader.exec_module(_m); S31 = vars(_m)
CFG = dict(extra=[0.040, 0.045, 0.050, 0.060, -0.055, -0.060, -0.075, -0.080, 0.16, 0.18, -0.16, -0.18, -0.10, -0.12, -0.14], coll=[(-0.065, 0.5), (-0.065, 2.0)], workers=3,
           Yp=0.2458, sY=0.0013, sth=0.00017, slope=0.237, dYdN=0.013, Neff=3.01, sN=0.11, base=(0.2470283, 3.04407), cmin=0.0959, dchi2=3.84,
           coll_err=0.14, build=0.02, dom=(-0.040, 0.042, 0.23))
def jobs():
    J = [dict(tag=S31["tagf"]("new", x, 1), kind="new", xmu=x, lep=1) for x in CFG["extra"]]
    J += [dict(tag=S31["tagf"]("new", x, 1, s), kind="new", xmu=x, lep=1, scale=s) for x, s in CFG["coll"]]
    return J
def table():
    pts = {}
    for f in glob.glob(os.path.join(B, "output/31_fullcoll/new_ximu*_lep1_x1.json")):
        d = json.load(open(f)); j = d["job"]
        if j.get("N", 40) != 40 or j.get("stepfac", 1.0) != 1.0: continue
        pts[j["xmu"]] = (d["xie_1p5"], d["xie_end"], d.get("sync_margin_min"))
    return dict(sorted(pts.items()))
def neff_cof(xmu):
    rows = [l.split() for l in open(os.path.join(B, "output/06f_line_rev1.txt")) if not l.startswith("#")]
    r = sorted((abs(float(x[5])), float(x[10])) for x in rows if x[0] == "full" and x[1] == "NH" and (float(x[5]) > 0) == (xmu > 0) and x[10] != "nan")
    a, n = np.array(r).T; return float(np.interp(abs(xmu), a, n))
def bounds(P, which, th):
    out = {}
    for sgn in (+1, -1):
        X = sorted((abs(x), v[which]) for x, v in P.items() if np.sign(x) == sgn)
        c0 = (CFG["base"][0] - CFG["Yp"])**2 / (CFG["sY"]**2 + CFG["sth"]**2) + ((CFG["base"][1] - CFG["Neff"]) / CFG["sN"])**2 - CFG["cmin"]
        prev = (0.0, c0); b = None
        for a, xe in X:
            Ne = neff_cof(sgn * a); s = np.hypot(CFG["coll_err"], CFG["build"]) * xe if th else 0.0
            c = (CFG["base"][0] - CFG["slope"] * xe + CFG["dYdN"] * (Ne - CFG["base"][1]) - CFG["Yp"])**2 / (CFG["sY"]**2 + CFG["sth"]**2 + (CFG["slope"] * s)**2) \
                + ((Ne - CFG["Neff"]) / CFG["sN"])**2 - CFG["cmin"]
            if c > CFG["dchi2"] and b is None: b = prev[0] + (CFG["dchi2"] - prev[1]) / (c - prev[1]) * (a - prev[0])
            prev = (a, c)
        bd = None; prev = (0.0, True)
        for a, xe in X:
            ok = CFG["dom"][0] < xe < CFG["dom"][1] and neff_cof(sgn * a) - CFG["base"][1] < CFG["dom"][2]
            if not ok and bd is None: bd = (prev[0], a)
            prev = (a, ok)
        out[sgn] = (b, bd)
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        for t, msg in ex.map(S31["run_job"], jobs()): print(t, msg, flush=True)
    P = table(); L = ["# " + __doc__.splitlines()[0], "# xi_mu | sfqke_fc xi_e(1.5) xi_e(0.8) | min sync margin"]
    L += [f"{x:+.4f} | {v[0]:+.5f} {v[1]:+.5f} | {v[2] if v[2] is None else round(v[2], 1)}" for x, v in P.items()]
    for which, lab in ((0, "xi_e at 1.5 MeV"), (1, "xi_e at 0.8 MeV")):
        for th in (False, True):
            r = bounds(P, which, th)
            L.append(f"# bound ({lab}, theory error {'14%(+)2%' if th else 'none'}): xi_mu>0 |xi_mu| < {r[1][0]}, xi_mu<0 |xi_mu| < {r[-1][0]}"
                     f" | Domcke criteria first failing between {r[1][1]} (xi_mu>0) and {r[-1][1]} (xi_mu<0)")
    for x, s in CFG["coll"]:
        d = json.load(open(os.path.join(B, "output/31_fullcoll", S31["tagf"]("new", x, 1, s) + ".json")))
        L.append(f"# collisions x{s:g} at xi_mu={x:+.3f}: xi_e(1.5) {d['xie_1p5']:+.5f} ({d['xie_1p5'] / P[x][0] - 1:+.1%}), xi_e(0.8) {d['xie_end']:+.5f} ({d['xie_end'] / P[x][1] - 1:+.1%})")
    L.append("# COFLASY-based bounds (Letter): xi_mu>0 0.035, xi_mu<0 0.065 (with theory error); Domcke criteria 0.171 / 0.165")
    open(os.path.join(B, "output/33_fullcoll_bounds.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

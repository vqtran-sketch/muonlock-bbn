"""85 — Width of the band around xi_e = xi_mu (phi = 45 deg in the plane of zero total lepton number) in which V_lep has no effect.
COFLASY-C r187z, normal ordering, A = 0.1, phi = 45 deg + delta, without (lep0) and with (lep1) V_lep; xi_e at BBN (T = 1.5 MeV).
Output: analysis/output/85_band_xie_eq_ximu.txt
Run: python 85_band_xie_eq_ximu.py"""
import sys, os, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import coflasy_driver as cd
from scipy.optimize import brentq
CFG = dict(base=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"), A=0.1, deltas=[0.0, 0.001, -0.001, 0.01, -0.01, 0.1, -0.1, 1.0, -1.0])
B = os.path.join(os.path.dirname(__file__), ".."); OUTD = os.path.join(B, "output", "85_band"); os.makedirs(OUTD, exist_ok=True)
def xi_dir(A, phi):
    p = np.radians(phi); th = np.arctan2(-1.0, np.cos(p) + np.sin(p)); th = th + np.pi if th < 0 else th
    y = A * np.array([np.cos(p) * np.sin(th), np.sin(p) * np.sin(th), np.cos(th)])
    return tuple(brentq(lambda x: x + x**3 / np.pi**2 - yy, -5, 5) for yy in y)
def job(a):
    dl, lep = a; f = os.path.join(OUTD, f"d{dl:+.3f}_lep{lep}.json")
    if os.path.exists(f): return json.load(open(f))
    xi = xi_dir(CFG["A"], 45.0 + dl); r = cd.run(xi, "NH", lep, 1.0, base=CFG["base"])
    out = dict(delta=dl, lep=lep, xi=xi, dxi=xi[1] - xi[0], xie=r["xie"]); json.dump(out, open(f, "w")); return out
if __name__ == "__main__":
    with Pool(3) as p: R = p.map(job, [(d, l) for d in CFG["deltas"] for l in (0, 1)])
    lines = ["# " + __doc__.splitlines()[0], "# A=0.1  dphi[deg]  xi_mu-xi_e (initial)   xi_e^BBN without   with V_lep   ratio"]
    for d in sorted(CFG["deltas"]):
        a = [r for r in R if r["delta"] == d and r["lep"] == 0][0]; b = [r for r in R if r["delta"] == d and r["lep"] == 1][0]
        lines.append(f"{d:+7.3f}  {a['dxi']:+.3e}   {a['xie']:+.5f}   {b['xie']:+.5f}   {b['xie']/a['xie']:+.3f}")
    open(os.path.join(B, "output", "85_band_xie_eq_ximu.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

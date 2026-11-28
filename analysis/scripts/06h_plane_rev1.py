"""06h — Scan of the plane of zero total lepton number with and without V_lep (COFLASY-C r185), for SM Fig. S3.
Same parametrization and helpers as script 06. The lep column gives the case: 0 = no charged-lepton potential, 1 = muon + baryon terms.
Output: analysis/output/06h_plane_rev1.txt (resumable). Columns: H lep A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec
Run: python 06h_plane_rev1.py [workers]"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import brentq
import coflasy_driver as cd
CFG = dict(As=[0.05, 0.1, 0.25, 0.5, 1.0], dphi=10, H=("NH",), lep=(0, 1), timeout=600)
REV1 = dict(off=(0, 0), full=(1, 1))   # lep column: 1 = muon + baryon terms (COFLASY_NP=1)
OUT = os.path.join(os.path.dirname(__file__), "..", "output", "06h_plane_rev1.txt")

def xis(A, phid):
    phi = np.radians(phid); x = -np.cos(phi) - np.sin(phi); th = np.arctan2(1.0, x)
    xt = A * np.array([np.cos(phi) * np.sin(th), np.sin(phi) * np.sin(th), np.cos(th)])
    return [brentq(lambda z: z + z**3 / np.pi**2 - v, -40, 40) for v in xt]

def done():
    s = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            if not l.startswith("#"):
                p = l.split(); s.add((p[0], int(p[1]), float(p[2]), int(float(p[3]))))
    return s

def job(a):
    H, lep, A, ph = a
    xi = xis(A, ph)
    r = cd.run(xi, H, lep, 1.0, timeout=CFG["timeout"], np_=lep)
    if not r["ok"]:
        return f"{H} {lep} {A:g} {ph} " + " ".join(f"{v:.6f}" for v in xi) + f" nan nan nan nan nan nan 1 {r['sec']:.0f}\n"
    return (f"{H} {lep} {A:g} {ph} " + " ".join(f"{v:.6f}" for v in xi) + " " + " ".join(f"{v:.8f}" for v in r["dn"]) +
            f" {r['Neff']:.6f} {r['Yp']:.6f} {r['xie']:.6f} {int(r['warn'])} {r['sec']:.0f}\n")

if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if not os.path.exists(OUT):
        open(OUT, "w").write("# H lep A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec\n")
    d = done()
    todo = [(H, lep, A, ph) for A in CFG["As"] for H in CFG["H"] for lep in CFG["lep"] for ph in range(0, 360, CFG["dphi"])
            if (H, lep, A, ph) not in d]
    print("todo", len(todo), flush=True)
    with ThreadPoolExecutor(W) as ex:
        for line in ex.map(job, todo):
            open(OUT, "a").write(line)

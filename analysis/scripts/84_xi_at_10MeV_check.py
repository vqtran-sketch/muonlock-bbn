"""84 — Check that the neutrino asymmetries at T = 10 MeV equal the inputs set at T = 20 MeV.
COFLASY-C traces (asym_evolve_*.dat: T and the diagonal Delta n_alpha/T^3) without and with V_lep, normal ordering, for: L_mu - L_tau at
A = 1 and the tauphobic point (traces of script 07a, r185), and the generic directions A = 1, phi = 30 deg and A = 0.1, phi = 200 deg
(new runs with r187z).
Output: analysis/output/84_xi_at_10MeV_check.txt
Run: python 84_xi_at_10MeV_check.py"""
import sys, os, shutil, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import coflasy_driver as cd
CFG = dict(base=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"), Tcheck=(15.0, 12.0, 10.0, 8.0), new={"gen_A1_phi30": (1.0, 30.0), "gen_A0.1_phi200": (0.1, 200.0)})
B = os.path.join(os.path.dirname(__file__), ".."); TR = os.path.join(B, "output", "traces")
def xi_dir(A, phi):
    p = np.radians(phi); th = np.arctan2(-1.0, np.cos(p) + np.sin(p))
    if th < 0: th += np.pi
    y = A * np.array([np.cos(p) * np.sin(th), np.sin(p) * np.sin(th), np.cos(th)])
    from scipy.optimize import brentq
    return tuple(brentq(lambda x: x + x**3 / np.pi**2 - yy, -5, 5) if abs(yy) > 0 else 0.0 for yy in y)
def job(a):
    name, (A, phi), lep = a; fn = f"chk84_{name}_lep{lep}"
    out = os.path.join(TR, f"asym_evolve_{fn}.dat")
    if not os.path.exists(out):
        cd.run(xi_dir(A, phi), "NH", lep, 1.0, fname=fn, base=CFG["base"])
        shutil.copy(f"{CFG['base']}/output/asym_evolve_{fn}.dat", out)
    return out
if __name__ == "__main__":
    jobs = [(n, v, l) for n, v in CFG["new"].items() for l in (0, 1)]
    with Pool(3) as p: files = p.map(job, jobs)
    files = [os.path.join(TR, f"asym_evolve_fig1_{n}_NH_lep{l}.dat") for n in ("LmLt", "tauph") for l in (0, 1)] + files
    lines = ["# " + __doc__.splitlines()[0], "# file | max over flavors of |Dn(T)/Dn(20 MeV) - 1| (flavors with |Dn|>1e-3 of max) at T = 15, 12, 10, 8 MeV"]
    for f in files:
        d = np.loadtxt(f); T = d[:, 0]; D = d[:, 1:4]; d0 = D[0]; big = np.abs(d0) > 1e-3 * np.abs(d0).max()
        row = []
        for t in CFG["Tcheck"]:
            i = np.argmin(abs(T - t)); row.append(np.max(np.abs(D[i, big] / d0[big] - 1)))
        lines.append(f"{os.path.basename(f):45s} " + " ".join(f"{x:.2e}" for x in row) + f"   start xi-ish {np.round(d0,4)}")
    open(os.path.join(B, "output", "84_xi_at_10MeV_check.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

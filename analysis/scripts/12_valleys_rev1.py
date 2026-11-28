"""12 — Valleys (zeros of xi_e^BBN) in the plane of zero total lepton number, normal ordering, without and with V_lep.
For each amplitude A and case, sign changes of xi_e^BBN(phi) are bracketed on a coarse grid (output/06h_plane_rev1.txt, 10 deg, A <= 1;
output/06_plane_scan_coarse15.txt, an earlier 15 deg scan with the same COFLASY-C build, A >= 1.5) and bisected with COFLASY-C to
|dphi| < 0.4 deg. At each zero: phi*, xi_e, N_eff, Y_p and Delta chi2 (likelihood of script 06g, 2-parameter criterion 5.99 relative
to the standard point). Also runs the tauphobic line phi = 135, 315 deg for A = 0.05, 0.1, 0.25, 0.5, 1.
Outputs: analysis/output/12_valleys_rev1.txt, analysis/output/12_tauphobic_line.txt
Run: python 12_valleys_rev1.py [workers]"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, importlib.util
from concurrent.futures import ThreadPoolExecutor
import coflasy_driver as cd
spec = importlib.util.spec_from_file_location("ps6", os.path.join(os.path.dirname(__file__), "06_X6_plane_scan.py")); ps6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps6)
B = os.path.join(os.path.dirname(__file__), "..")
CFG = dict(As=[0.5, 1.0, 1.5, 2.0, 2.5], tol=0.4, Yp=0.2458, sLBT=0.0013, sth=0.00017, slope=0.237, Neff=3.01, sNeff=0.11, base=(0.2470283, 3.04407), floor=0.003,
           tau_As=[0.05, 0.1, 0.25, 0.5, 1.0], cases={"off": (0, 0), "full": (1, 1)})
def chi2(Yp, Ne, xe, case="full"):
    # statistic of script 06g: collision 14%, reproducibility 2% (with V_lep) / 15% (without), 10% code-difference proxy
    s = abs(xe) * np.sqrt(0.14**2 + (0.02 if case == "full" else 0.15)**2 + 0.10**2)
    return (Yp - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * s)**2) + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2
c0 = (CFG["base"][0] - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2) + ((CFG["base"][1] - CFG["Neff"]) / CFG["sNeff"])**2
def cref(case):
    """global minimum: standard point and all plane points of this case (A <= 1)"""
    v = [c0]
    for l in open(os.path.join(B, "output/06h_plane_rev1.txt")):
        x = l.split()
        if x[0] == "NH" and int(x[1]) == (1 if case == "full" else 0) and x[11] != "nan": v.append(chi2(float(x[11]), float(x[10]), float(x[12]), case))
    return min(v)
def run(case, A, ph):
    lep, np_ = CFG["cases"][case]; r = cd.run(ps6.xis(A, ph), "NH", lep, 1.0, np_=np_, timeout=900)
    return (r["xie"], r["Neff"], r["Yp"]) if r["ok"] else (np.nan, np.nan, np.nan)
def coarse(case, A):
    pts = {}
    if A <= 1.0:
        for l in open(os.path.join(B, "output/06h_plane_rev1.txt")):
            x = l.split()
            if x[0] == "NH" and int(x[1]) == (1 if case == "full" else 0) and abs(float(x[2]) - A) < 1e-9 and x[12] != "nan": pts[float(x[3])] = float(x[12])
    else:
        for l in open(os.path.join(B, "output/06_plane_scan_coarse15.txt")):
            x = l.split()
            if l.startswith("#") or x[0] != "NH" or int(x[1]) != (1 if case == "full" else 0) or abs(float(x[2]) - A) > 1e-9 or x[7] == "nan": continue
            dn = float(x[7]); pts[float(x[3])] = 6 * dn   # sign only
    ph = sorted(pts); return ph, [pts[p] for p in ph]
def bisect(case, A, a, b, fa):
    while b - a > CFG["tol"]:
        m = 0.5 * (a + b); fm = run(case, A, m)
        if np.isnan(fm[0]): return None
        if np.sign(fm[0]) == np.sign(fa): a, fa = m, fm[0]
        else: b = m
        last = (m, fm)
    m, f = last
    return m, f
def valleys(task):
    case, A = task; ph, v = coarse(case, A); out = []
    ph2 = ph + [ph[0] + 360]; v2 = v + [v[0]]
    for i in range(len(ph)):
        if np.sign(v2[i]) != np.sign(v2[i + 1]) and v2[i] != 0:
            r = bisect(case, A, ph2[i], ph2[i + 1], v2[i])
            if r is None: out.append(f"{case} A={A:g} bracket [{ph2[i]:g},{ph2[i+1]:g}] FAILED"); continue
            m, (xe, Ne, Yp) = r; d = chi2(Yp, Ne, xe, case) - cref(case)
            out.append(f"{case} A={A:g} phi*={m % 360:7.2f} xi_e={xe:+.4f} Neff={Ne:.4f} Yp={Yp:.4f} dchi2={d:6.2f} {'ALLOWED' if d < 5.99 else 'excluded'}")
    return out
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "tau"):
        with ThreadPoolExecutor(3) as ex:
            tj = [(c, A, ph) for A in CFG["tau_As"] for ph in (135, 315) for c in CFG["cases"]]
            res = list(ex.map(lambda t: (t, run(*t)), tj))
        lines = [f"{c} A={A:g} phi={ph} xi_e={r[0]:+.5f} Neff={r[1]:.4f} Yp={r[2]:.4f}" for (c, A, ph), r in res]
        open(os.path.join(B, "output/12_tauphobic_line.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines), flush=True)
    if which in ("all", "val"):
        tasks = [(c, A) for A in CFG["As"] for c in CFG["cases"]]
        with ThreadPoolExecutor(3) as ex:
            for out in ex.map(valleys, tasks):
                open(os.path.join(B, "output/12_valleys_rev1.txt"), "a").write("\n".join(out) + "\n"); print("\n".join(out), flush=True)

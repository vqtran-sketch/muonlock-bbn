"""15 — Tauphobic direction (xi_e = -xi_mu, xi_tau = 0) against a first-order QCD transition and tauphobic leptoflavorgenesis.
Bounds on the initial |xi_e| along phi = 135 deg (xi_mu > 0) and 315 deg (xi_mu < 0), normal ordering, with three statistics:
  obs: LBT Y_p 0.2458 +- 0.0013 (+) PRIMAT 0.00017 (+) 0.237 sig_xi, N_eff 3.01 +- 0.11, Delta chi2 = 3.84 relative to the global minimum
  exp: same errors with the data set to the standard-BBN prediction, Delta chi2 = 3.84 relative to xi = 0
  dom: criteria of Domcke et al. (arXiv:2502.14960), -0.040 < xi_e^BBN < 0.042
Thresholds from the literature: a first-order QCD transition along l_e = -l_mu, l_tau = 0 needs l_e >= 1.36e-3 (Gao & Oldengott,
arXiv:2106.11991, Tab. 1), times 3 as in Gao et al. (arXiv:2407.17549, Sec. 4.3). Converted with (4 pi^2/15) g* Y = xi + xi^3/pi^2,
g* = 10.75 (neglects the charged-lepton share of l_e). Tauphobic leptoflavorgenesis: xi_e = -xi_mu = 0.23 (Domcke et al. Eq. 4.2).
Input: output/12_tauphobic_line.txt. Output: analysis/output/15_tauphobic_QCD.txt
Run: python 15_tauphobic_QCD.py"""
import os, re, numpy as np, importlib.util
from scipy.optimize import brentq
B = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("p", os.path.join(os.path.dirname(__file__), "06_X6_plane_scan.py")); p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
CFG = dict(Yp=0.2458, sLBT=0.0013, sth=0.00017, slope=0.237, Neff=3.01, sNeff=0.11, base=(0.2470283, 3.04407), dchi2=3.84,
           dom=(-0.040, 0.042), lQCD=1.36e-3, fQCD=3.0, gstar=10.75, xiLFG=0.23)
D = {}
for l in open(os.path.join(B, "output/12_tauphobic_line.txt")):
    m = re.match(r"(\w+) A=([\d.]+) phi=(\d+) xi_e=([-+\w.]+) Neff=([\w.]+) Yp=([\w.]+)", l)
    if m and m.group(4) not in ("+nan", "nan"):
        D.setdefault((m.group(1), int(m.group(3))), []).append(tuple(float(m.group(i)) for i in (2, 4, 5, 6)))
def sig(xe, case): return abs(xe) * np.sqrt(0.14**2 + (0.02 if case == "full" else 0.15)**2 + 0.10**2)
def chi2(Yp, Ne, xe, case, Y0, N0):
    return (Yp - Y0)**2 / (CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * sig(xe, case))**2) + ((Ne - N0) / CFG["sNeff"])**2
def cross(pts, thr):
    for (A0, d0), (A1, d1) in zip(pts[:-1], pts[1:]):
        if d1 > thr >= d0: return A0 + (thr - d0) / (d1 - d0) * (A1 - A0)
    return None
xi_of = lambda A, ph: abs(p.xis(A, ph)[0])
out = []
thr = {k: brentq(lambda x: x + x**3 / np.pi**2 - 4 * np.pi**2 / 15 * CFG["gstar"] * f * CFG["lQCD"], 0, 5) for k, f in (("RL", 1.0), ("x3", CFG["fQCD"]))}
out.append(f"# QCD thresholds on xi_e = -xi_mu (> 0 only): RL {thr['RL']:.3f}, x3 {thr['x3']:.3f}; leptoflavorgenesis point xi_e = {CFG['xiLFG']}")
for case in ("off", "full"):
    for ph in (135, 315):
        R = sorted(D[(case, ph)]); res = {}
        # observed
        allp = [r for q in (135, 315) for r in D[(case, q)]]
        cmin = min([chi2(*CFG["base"], 0.0, case, CFG["Yp"], CFG["Neff"])] + [chi2(Yp, Ne, xe, case, CFG["Yp"], CFG["Neff"]) for A, xe, Ne, Yp in allp])
        pts = [(0.0, chi2(*CFG["base"], 0.0, case, CFG["Yp"], CFG["Neff"]) - cmin)] + [(A, chi2(Yp, Ne, xe, case, CFG["Yp"], CFG["Neff"]) - cmin) for A, xe, Ne, Yp in R]
        res["obs"] = cross(pts, CFG["dchi2"])
        pts = [(0.0, 0.0)] + [(A, chi2(Yp, Ne, xe, case, *CFG["base"])) for A, xe, Ne, Yp in R]
        res["exp"] = cross(pts, CFG["dchi2"])
        # Domcke criteria: excess of xi_e^BBN beyond the window (negative inside); xi = 0 is inside
        pts = [(0.0, -min(-CFG["dom"][0], CFG["dom"][1]))] + [(A, max(xe - CFG["dom"][1], CFG["dom"][0] - xe)) for A, xe, Ne, Yp in R]
        res["dom"] = cross(pts, 0.0)
        xs = {k: (xi_of(v, ph) if v else float("nan")) for k, v in res.items()}
        # xi_e^BBN at the leptoflavorgenesis point (phi = 315 only)
        extra = ""
        if ph == 315:
            Al = brentq(lambda A: xi_of(A, 315) - CFG["xiLFG"], 0.01, 2)
            xb = np.interp(Al, [r[0] for r in R], [r[1] for r in R]); Yb = np.interp(Al, [r[0] for r in R], [r[3] for r in R])
            s = np.sqrt(CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * sig(xb, case))**2)
            extra = (f" | LFG point (A={Al:.3f}): xi_e^BBN={xb:+.3f}, Y_p={Yb:.4f}: obs pull {(Yb - CFG['Yp']) / s:+.1f} sig, "
                     f"exp pull {(Yb - CFG['base'][0]) / s:+.1f} sig")
        out.append(f"{case:4s} phi={ph} (xi_mu {'>' if ph == 135 else '<'} 0): |xi_e^ini| < {xs['obs']:.3f} (obs) {xs['exp']:.3f} (exp) {xs['dom']:.3f} (Domcke crit){extra}")
open(os.path.join(B, "output/15_tauphobic_QCD.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

"""14 — Bound along the tauphobic line xi_e = -xi_mu, xi_tau = 0 (phi = 135 deg: xi_mu > 0; 315 deg: xi_mu < 0), normal ordering.
From the line runs of script 12 (output/12_tauphobic_line.txt) and the point xi = 0. Likelihood of script 06g with
sig_xi = |xi_e| sqrt(0.14^2 + r^2 + 0.10^2) (10% code-difference proxy, r = 2% with V_lep and 15% without), global minimum over both
half-lines, Delta chi2 = 3.84, linear interpolation in A between the run amplitudes.
Output: analysis/output/14_tauphobic_bound.txt
Run: python 14_tauphobic_bound.py"""
import os, re, numpy as np, importlib.util
B = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("p", os.path.join(os.path.dirname(__file__), "06_X6_plane_scan.py")); p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
CFG = dict(Yp=0.2458, sLBT=0.0013, sth=0.00017, slope=0.237, Neff=3.01, sNeff=0.11, base=(0.2470283, 3.04407), dchi2=3.84)
D = {}
for l in open(os.path.join(B, "output/12_tauphobic_line.txt")):
    m = re.match(r"(\w+) A=([\d.]+) phi=(\d+) xi_e=([-+\w.]+) Neff=([\w.]+) Yp=([\w.]+)", l)
    if m and m.group(4) not in ("+nan", "nan"): D.setdefault((m.group(1), int(m.group(3))), []).append((float(m.group(2)), float(m.group(4)), float(m.group(5)), float(m.group(6))))
def chi2(Yp, Ne, xe, case):
    s = abs(xe) * np.sqrt(0.14**2 + (0.02 if case == "full" else 0.15)**2 + 0.10**2)
    return (Yp - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * s)**2) + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2
out = []
for case in ("off", "full"):
    c0 = chi2(*CFG["base"], 0.0, case)
    cmin = min([c0] + [chi2(Yp, Ne, xe, case) for ph in (135, 315) for A, xe, Ne, Yp in D.get((case, ph), [])])
    for ph in (135, 315):
        pts = [(0.0, c0 - cmin)] + [(A, chi2(Yp, Ne, xe, case) - cmin) for A, xe, Ne, Yp in sorted(D.get((case, ph), []))]
        Amax = None
        for (A0, d0), (A1, d1) in zip(pts[:-1], pts[1:]):
            if d1 > CFG["dchi2"] >= d0: Amax = A0 + (CFG["dchi2"] - d0) / (d1 - d0) * (A1 - A0); break
        if Amax is None: out.append(f"{case} phi={ph}: no exclusion up to A={pts[-1][0]}"); continue
        xi = p.xis(Amax, ph)
        out.append(f"{case} phi={ph} (xi_mu {'>' if xi[1] > 0 else '<'} 0): A < {Amax:.3f}  ->  |xi_mu| = |xi_e| < {abs(xi[1]):.3f}")
open(os.path.join(B, "output/14_tauphobic_bound.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

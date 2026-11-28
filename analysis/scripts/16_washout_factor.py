"""16 — Washout over the plane of zero total lepton number, without and with V_lep (normal ordering).
Domcke et al. (arXiv:2502.14960, Eq. 3.8) write xi_e^BBN = 0.171 A f1(phi) with |f1| <= 1, so the minimal washout factor is 1/0.171 ~ 6.
From the plane scan (output/06h_plane_rev1.txt, 10 deg grid, A = 0.05 to 1) this script gives max_phi |xi_e^BBN|/A, its rms over phi,
min_phi dN_eff/(0.14 A^2) and the fraction of directions in which V_lep reverses the sign of xi_e^BBN.
Output: analysis/output/16_washout_factor.txt
Run: python 16_washout_factor.py"""
import os, numpy as np
B = os.path.join(os.path.dirname(__file__), "..")
CFG = dict(Neff0=3.04407, cN=0.14)
rows = [l.split() for l in open(os.path.join(B, "output/06h_plane_rev1.txt")) if not l.startswith("#")]
d = {(r[1], float(r[2]), int(r[3])): (float(r[12]), float(r[10])) for r in rows if r[12] != "nan"}
out = ["# A  case  max|xi_e|/A (phi)  rms|xi_e|/A  f2_min  | sign-reversed fraction of phi (both cases finite)"]
for A in sorted({k[1] for k in d}):
    for c, name in (("0", "off"), ("1", "full")):
        ph = sorted(k[2] for k in d if k[0] == c and k[1] == A); x = np.array([d[(c, A, q)][0] for q in ph]) / A
        n = np.array([d[(c, A, q)][1] for q in ph]) - CFG["Neff0"]; i = int(np.argmax(abs(x)))
        line = f"{A:<5g} {name:4s} {abs(x[i]):.3f} ({ph[i]:3d})  {np.sqrt(np.mean(x**2)):.3f}  {n.min() / CFG['cN'] / A**2:.2f}"
        if c == "1":
            com = [q for q in ph if ("0", A, q) in d]
            rev = [q for q in com if np.sign(d[("0", A, q)][0]) != np.sign(d[("1", A, q)][0])]
            line += f"  | {len(rev)}/{len(com)} reversed"
        out.append(line)
open(os.path.join(B, "output/16_washout_factor.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

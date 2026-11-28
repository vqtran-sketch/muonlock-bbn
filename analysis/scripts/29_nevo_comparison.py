"""29 — Comparison with the full neutrino transport of Froustey & Pitrou (arXiv:2405.06509; NEVO + PRIMAT grids, Zenodo
10.5281/zenodo.11123225, CC-BY-4.0; files in refs/data/froustey_pitrou_2405.06509). Their transport has full collision terms, is momentum
resolved (N_y = 30), normal ordering, delta_CP = 0, T_in ~ 25 MeV, and no charged-lepton asymmetry potential.
1) L_mu - L_tau line: final xi_e (from eta_e = (xi + xi^3/pi^2)/6), N_eff and Y_p against COFLASY-C without V_lep (output/06f_line_rev1.txt),
   and the bounds without V_lep with our likelihood (LBT Y_p 0.2458 +- 0.0013 (+) PRIMAT 0.00017, N_eff 3.01 +- 0.11, no theory error,
   1 dof; Y_p = 0.2470283 + (Y_NEVO - Y_NEVO(0))) and with the criteria of Domcke et al.
2) Universal grid: slope -dY_p/dxi_e with the N_eff part removed (0.013 per unit N_eff), against the 0.237 used in our likelihood.
Output: analysis/output/29_nevo_comparison.txt
Run: python 29_nevo_comparison.py"""
import os, numpy as np
from scipy.optimize import brentq
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = dict(dir=os.path.join(B, "../refs/data/froustey_pitrou_2405.06509"), Yp=0.2458, sY=0.0013, sth=0.00017, Neff=3.01, sN=0.11,
           base=(0.2470283, 3.04407), slope=0.237, dYdN=0.013, dchi2=3.84, dom=(-0.040, 0.042, 0.23))
xi = lambda t: brentq(lambda z: z + z**3 / np.pi**2 - t, -10, 10)
s2 = CFG["sY"]**2 + CFG["sth"]**2
chi = lambda Y, N: (Y - CFG["Yp"])**2 / s2 + ((N - CFG["Neff"]) / CFG["sN"])**2
out = ["# " + __doc__.splitlines()[0]]
d = np.loadtxt(os.path.join(CFG["dir"], "NEVO_PRIMAT_grid_ximu_xitau.csv"), delimiter=",", comments="#")
L = d[(np.abs(d[:, 0]) < 1e-9) & (np.abs(d[:, 1]) < 1e-9)]; L = L[np.argsort(L[:, 4])]
i0 = np.argmin(np.abs(L[:, 4])); Y0 = L[i0, 7]
rows = [l.split() for l in open(os.path.join(B, "output/06f_line_rev1.txt")) if not l.startswith("#")]
cof = sorted((float(r[5]), float(r[12]), float(r[11]), float(r[10])) for r in rows if r[0] == "off" and r[1] == "NH" and r[12] != "nan")
cx = np.array([c[0] for c in cof])
out.append("# 1) line: xi_mu(20-25 MeV) | NEVO xi_e_fin, dY_p(PRIMAT), N_eff | COFLASY off xi_e^BBN, dY_p(fit), N_eff (interpolated) | ratio xi_e COF/NEVO")
for r in L:
    xm = r[4]
    if abs(xm) > 1.6: continue
    xe = xi(6 * r[11]); ce, cy, cn = (np.interp(xm, cx, [c[k] for c in cof]) for k in (1, 2, 3))
    out.append(f"{xm:+.3f} | {xe:+.5f} {r[7] - Y0:+.5f} {r[6]:.4f} | {ce:+.5f} {cy - CFG['base'][0]:+.5f} {cn:.4f} | {ce / xe if abs(xe) > 1e-6 else float('nan'):.2f}")
cmin = min(chi(CFG["base"][0] + r[7] - Y0, r[6]) for r in L)   # minimum along the NEVO line itself
# (the universal-xi_e minimum at standard N_eff, 0.0959, lies outside this line; line minimum 0.1357)
for sgn, lab in ((-1, "xi_mu<0"), (1, "xi_mu>0")):
    R = L[sgn * L[:, 4] >= 0]; R = R[np.argsort(np.abs(R[:, 4]))]; xm = np.abs(R[:, 4])
    dc = np.array([chi(CFG["base"][0] + r[7] - Y0, r[6]) for r in R]) - cmin
    k = np.argmax(dc > CFG["dchi2"]); b = np.interp(CFG["dchi2"], dc[k - 1:k + 1], xm[k - 1:k + 1]) if dc[k] > CFG["dchi2"] else np.inf
    xe = np.array([xi(6 * r[11]) for r in R]); ok = (xe > CFG["dom"][0]) & (xe < CFG["dom"][1]) & (R[:, 6] - 3.044 < CFG["dom"][2])
    kD = np.argmax(~ok)
    out.append(f"# off bound {lab}: our likelihood (no theory error) |xi_mu| < {b:.3f}; Domcke criteria between grid points {xm[kD - 1]:.3f} and {xm[kD]:.3f}")
e = np.loadtxt(os.path.join(CFG["dir"], "NEVO_PRIMAT_grid_equalxi.csv"), delimiter=",", comments="#"); e = e[np.argsort(e[:, 3])]
j0 = np.argmin(np.abs(e[:, 3])); sl = []
for r in e:
    xe = xi(6 * r[11])
    if abs(xe) > 1e-3: sl.append((xe, -((r[7] - e[j0, 7]) - CFG["dYdN"] * (r[6] - e[j0, 6])) / xe))
sl = np.array(sl); near = sl[np.abs(sl[:, 0]) < 0.02]
out.append(f"# 2) universal grid: slope -dY_p/dxi_e = {near[:, 1].min():.3f}-{near[:, 1].max():.3f} for |xi_e|<0.02, {sl[:, 1].min():.3f}-{sl[:, 1].max():.3f} for |xi_e|<0.1 (ours {CFG['slope']})")
open(os.path.join(B, "output/29_nevo_comparison.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

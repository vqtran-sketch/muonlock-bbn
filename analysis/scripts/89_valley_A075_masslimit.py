"""89 — Mass limits for the valley at A = 0.75 (phi* = 158.2 deg, |L_mu| = 0.0086, nu_mu mixing, with V_lep; runs of script 86),
with the X-ray limits and the rule of script 44, compared with the L_mu - L_tau bounds. Variants of script 44: base (observed, strong /
ref / weak profile), exp_noF (median expected NuSTAR + SPI), spi95. Also lists the allowed mass windows.
Output: analysis/output/89_valley_A075_masslimit.txt
Run: python 89_valley_A075_masslimit.py"""
import os, runpy, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
g = runpy.run_path(os.path.join(HERE, "44_mass_edge_variants.py"), run_name="lib")
floor, edges, limit = g["ns"]["floor"], g["edges"], g["limit"]
CFG = dict(inputs={"valley A=0.75 (with V_lep)": "v_mu_on_A075_158_m*", "L_mu-L_tau 0.0023 (with V_lep)": "mu_L0.0023_m*", "L_mu-L_tau 0.0061 (criteria)": "mu_L0.0061_m*",
                   "valley A=1 (with V_lep)": "v_mu_on_A1_155_m*", "L_mu-L_tau 0.032 (without)": "mu_L0.032_m*"})
def windows(P, var, prof):
    mg = np.geomspace(5.0, P[-1, 0], 6000); s = np.exp(np.interp(np.log(mg), np.log(P[:, 0]), np.log(P[:, 1]))); ok = s < limit(mg, var, prof)
    iv, i = [], 0
    while i < len(mg):
        if ok[i]:
            j = i
            while j + 1 < len(mg) and ok[j + 1]: j += 1
            iv.append(f"{mg[i]:.1f}-{mg[j]:.1f}"); i = j + 1
        else: i += 1
    return iv
lines = ["# " + __doc__.splitlines()[0], "# input [masses] | observed m_cont strong/ref/weak ; m_max | expected (exp_noF) m_cont ; m_max | allowed windows (observed ref; expected)"]
for lab, pat in CFG["inputs"].items():
    P = floor(pat)
    ob = [edges(P, "base", p) for p in ("strong", "ref", "weak")]; ex = edges(P, "exp_noF", "ref")
    lines.append(f"{lab:32s} [{','.join(f'{m:g}' for m in P[:, 0])}] | {'/'.join(x[0] for x in ob)} ; {'/'.join(x[1] for x in ob)} | {ex[0]} ; {ex[1]} | {windows(P,'base','ref')} ; {windows(P,'exp_noF','ref')}")
open(os.path.join(B, "output", "89_valley_A075_masslimit.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

"""23 — Sterile-neutrino DM angle per input (nu_mu mixing) and its crossing with the INTEGRAL/SPI limit.
sin^2 2theta_DM(m) per input from the runs of scripts 18, 21, 22, 32, 37, 41, 43 (per mass the run closest to Omega_DM). Its first part
(the function floor and the input list) is reused by script 44, and through it by scripts 79 and 89. Here the crossing with each SPI halo-profile curve
(Fischer et al., arXiv:2211.06200, 3 sigma, m_s >= 40.52 keV) is found by brentq, interpolating both curves linearly in (log m, log s)
between computed masses only (a crossing outside the computed range is reported as '<m_lo' or '>m_hi'). The angle is also scaled by
0.7 and 1.3 (production uncertainty).
Output: analysis/output/23_sterileDM_mass_edge.txt
Run: python 23_sterileDM_mass_edge.py"""
import os, glob, json, numpy as np
from scipy.optimize import brentq
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
X = os.path.join(B, "..", "refs", "data", "xray")
CFG = dict(inputs={"0.06": "mu_L0.06_m*", "0.039": "mu_L0.039_m*", "0.032": "mu_L0.032_m*", "0.0061": "mu_L0.0061_m*", "0.0023": "mu_L0.0023_m*",
                   "univLBT": "mu_LunivLBT_m*", "univD": "mu_LunivD_m*", "univ1e-3": "mu_Luniv_m*", "valleyA1_155": "v_mu_on_A1_155_m*", "e_valleyA1_155": "v_e_on_A1_155_m*", "e_valleyA2_334": "v_e_on_A2_334_m*", "valleyA2_157": "v_mu_on_A2_157_m*", "e_valleyA2_157": "v_e_on_A2_157_m*",
                   # valley without V_lep at the largest amplitude computed, reference for the valleys
                   "valley_off_A2.5_147": "v_mu_off_A2.5_147_m*", "e_valley_off_A2.5_147": "v_e_off_A2.5_147_m*"},
           scale=(0.7, 1.3), mmin_spi=40.5,
           # collision-rate sensitivity of the term-on floors [estimate]: transfer fraction x0.6 / x1.4 (halving / doubling all rates, Letter)
           # -> BBN bound on L x1/0.6, x1/1.4 -> floor x0.6^1.15 = 0.556, x1.4^1.15 = 1.473 (L exponent 1.15 of the floor, X9 sec. 6)
           coll=(0.556, 1.473), pairs=[("0.032", "0.0023"), ("0.039", "0.0061")],
           # [LIT] released nu_e-mixing floors of Akita+ (case (i), L_e = -L_mu), sterile-dm-lfa/Analytic solver/data, for comparison
           lit={"AHO_e_0.1": os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "sterile-dm-lfa/Analytic solver/data/OmegaDM_0.1_Kensuke.txt"),
                "AHO_e_0.035": os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "sterile-dm-lfa/Analytic solver/data/OmegaDM_0.035_Kensuke.txt")})
def floor(pattern):
    best = {}
    for f in glob.glob(os.path.join(B, "output/sdm", pattern + ".json")):
        d = json.load(open(f)); m = d["ms"]; q = abs(np.log(d["Omega_ratio"]))
        if m not in best or q < best[m][0]: best[m] = (q, d["s22th"] / d["Omega_ratio"], d["Omega_ratio"])
    return np.array(sorted((m, v[1], v[2]) for m, v in best.items()))
spi = {os.path.basename(f)[len("spi_Mixing_"):-4]: np.loadtxt(f) for f in sorted(glob.glob(os.path.join(X, "spi_Mixing_*.txt")))}
def lim(prof, m):
    d = spi[prof]; return np.exp(np.interp(np.log(m), np.log(d[:, 0]), np.log(d[:, 1])))
def edge(P, prof, sc=1.0):
    lm, ls = np.log(P[:, 0]), np.log(P[:, 1] * sc)
    g = lambda m: np.interp(np.log(m), lm, ls) - np.log(lim(prof, m))
    lo, hi = max(P[0, 0], CFG["mmin_spi"]), P[-1, 0]
    if lo >= hi: return None, "no computed range >= 40.5 keV"
    if g(lo) > 0: return lo, f"<{lo:g}"
    # first crossing from below = upper end of the contiguous allowed window (robust against bumps of the SPI curve at high mass)
    mg = np.linspace(lo, hi, 2001); gv = np.array([g(m) for m in mg]); k = np.argmax(gv > 0)
    if gv[k] <= 0: return hi, f">{hi:g}"
    m = brentq(g, mg[k - 1], mg[k]); return m, f"{m:.1f}"
out = ["# " + __doc__.splitlines()[0], "# input: computed masses [Omega/Omega_DM of the run used] | edge per halo profile (min..max over profiles) | x0.7 / x1.3"]
def lit(path):
    d = np.loadtxt(path, delimiter=","); d = d[np.argsort(d[:, 0])]; return np.column_stack([d[:, 0], d[:, 1], np.ones(len(d))])
for key, pat in list(CFG["inputs"].items()) + [(k, None) for k in CFG["lit"]]:
    P = floor(pat) if pat else lit(CFG["lit"][key])
    if len(P) == 0: out.append(f"{key}: no runs"); continue
    pts = " ".join(f"{m:g}:{s:.3e}[{r:.2f}]" for m, s, r in P)
    res = {}
    for sc in (1.0,) + CFG["scale"]:
        e = [edge(P, prof, sc) for prof in spi]
        if any(x[0] is None for x in e): res[sc] = "n/a"; continue
        ms = [x[0] for x in e]; tags = [x[1] for x in e]
        bounded = any(t.startswith(("<", ">")) for t in tags)
        res[sc] = f"{min(ms):.1f}..{max(ms):.1f}" + (" (some profiles outside computed range: " + ",".join(sorted(set(t for t in tags if t[0] in '<>'))) + ")" if bounded else "")
    out.append(f"{key}: {pts} | edge {res[1.0]} | x0.7 {res[0.7]} | x1.3 {res[1.3]}")
out.append("# per-profile edges (keV) and shift for like-for-like pairs (without -> with H_lep); collision-rate variants for the term-on floor [estimate]")
for off, on in CFG["pairs"]:
    Po, Pn = floor(CFG["inputs"][off]), floor(CFG["inputs"][on])
    for prof in spi:
        eo, eo_t = edge(Po, prof); en, en_t = edge(Pn, prof); c = [edge(Pn, prof, sc)[1] for sc in CFG["coll"]]
        out.append(f"  {off}->{on} {prof:8s}: {eo_t} -> {en_t}  shift {eo - en:.1f}{' (lower bound)' if en_t.startswith('<') else ''} | coll x0.556 {c[0]}, x1.473 {c[1]}")
open(os.path.join(B, "output/23_sterileDM_mass_edge.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

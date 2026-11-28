"""18 — Sterile-neutrino DM mixing with nu_mu along L_mu = -L_tau, with the code of Akita et al. (arXiv:2507.20659).
Inputs |L_mu|: 0.06 (the input of Akita et al.), 0.0023 (our bound with V_lep, likelihood), 0.0061 (our bound with V_lep, criteria of
Domcke et al.), and the flavor-universal L_e = L_mu = L_tau = 1e-3 for comparison.
Method: one run at a guess s0 from the scaling sin^2 2theta ~ |L|^-1.25 m^-1.4, normalized to their table point L_e = -L_mu = 0.1,
m_s = 50.11 keV (3.82e-16); then sin^2 2theta_DM = s0/(Omega/Omega_DM), assuming Omega ~ sin^2 2theta (checked by a second run).
Outputs: analysis/output/sdm/*.json, analysis/output/18_sterileDM_Lmu.txt
Run: python 18_sterileDM_Lmu.py [extra | extra2]   (extra: the bounds without V_lep, 0.032 and 0.039; extra2: masses >= 40 keV)"""
import os, sys, json, subprocess
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = sys.executable
CFG = dict(ref=(0.1, 50.11, 3.82e-16), jobs=[(0.0023, 50), (0.06, 50), ("univ", 50), (0.0023, 10), (0.06, 10), ("univ", 10), (0.0061, 50),
           (0.0061, 10), (0.06, 20), (0.0023, 20), ("univ", 20), (0.0061, 20), (0.06, 5), (0.0023, 5), ("univ", 5), (0.0061, 5)])  # more masses for the figure
def guess(L, m): return CFG["ref"][2] * (L / CFG["ref"][0])**-1.25 * (m / CFG["ref"][1])**-1.4
def run(m, s, L, tag):
    Le, Lmu, Ltau = (1e-3, 1e-3, 1e-3) if L == "univ" else (0.0, L, -L)
    p = os.path.join(B, "output/sdm", tag + ".json")
    if not os.path.exists(p):
        subprocess.run(["nice", "-n", "15", PY, os.path.join(B, "src/sdm_driver.py"), str(m), f"{s:.4e}", str(Le), str(Lmu), str(Ltau), "mu", tag],
                       env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1"), check=True)
    return json.load(open(p))
# like-for-like term-off inputs (our own bounds without the term: 0.032 = LBT 95%, 0.039 = Domcke criteria), run as a second instance:
#   python scripts/18_sterileDM_Lmu.py extra   -> summary output/18_sterileDM_Lmu_extra.txt
EXTRA = [(0.039, 50), (0.032, 50), (0.039, 10), (0.032, 10)]
# masses in the INTEGRAL/SPI range (>= 40.5 keV): python 18_sterileDM_Lmu.py extra2
EXTRA2 = [(0.0061, 40), (0.0023, 40), (0.039, 60), (0.06, 60), (0.032, 60)]
jobs, summ = {"extra": (EXTRA, "output/18_sterileDM_Lmu_extra.txt"), "extra2": (EXTRA2, "output/18_sterileDM_Lmu_extra2.txt")}.get(
    (sys.argv[1:] or [""])[0], (CFG["jobs"], "output/18_sterileDM_Lmu.txt"))
out = []
for k, (L, m) in enumerate(jobs):
    Lg = 1e-3 if L == "univ" else L; s0 = guess(Lg, m); tag = f"mu_L{L}_m{m}"
    r = run(m, s0, L, tag); sDM = s0 / r["Omega_ratio"]
    line = f"L_mu={L} m_s={m} keV: s0={s0:.3e} Omega/Omega_DM={r['Omega_ratio']:.3f} -> sin^2 2theta_DM = {sDM:.3e} ({r['sec']:.0f}s)"
    if k == 0 and jobs is CFG["jobs"]:
        r2 = run(m, sDM, L, tag + "_check"); line += f" | linearity check at s_DM: Omega/Omega_DM = {r2['Omega_ratio']:.3f}"
    out.append(line); print(line, flush=True)
    open(os.path.join(B, summ), "w").write("\n".join(out) + "\n")

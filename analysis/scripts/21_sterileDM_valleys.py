"""21 — Sterile-neutrino DM in the narrow BBN-allowed valley directions (normal ordering), mixing with nu_mu and with nu_e.
Valley directions (initial xi from Domcke et al. Eq. 3.3, L = (xi + xi^3/pi^2)/28.3):
  on_A1_155   : with V_lep, A = 1, phi = 155 deg
  on_A2_334   : with V_lep, A = 2, phi = 334 deg
  off_A2.5_147: without V_lep, A = 2.5, phi = 147 deg
Also reruns the flavor-universal point. Method as script 18; the guess uses L_eff = |2 L_a + sum_{b != a} L_b| in the scaling of
Akita et al., and the run fixes sin^2 2theta_DM.
Outputs: analysis/output/sdm/v_*.json, analysis/output/21_sterileDM_valleys.txt
Run: python 21_sterileDM_valleys.py"""
import os, sys, json, subprocess
import numpy as np, importlib.util
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = sys.executable
spec = importlib.util.spec_from_file_location("p", os.path.join(B, "scripts/06_X6_plane_scan.py")); p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
CFG = dict(ref=(0.1, 50.11, 3.82e-16), m=50, dirs={"on_A1_155": (1.0, 155.0), "on_A2_334": (2.0, 334.0), "off_A2.5_147": (2.5, 147.0)},
           flavors=["mu", "e"], univ_iter=dict(m=50, s=1.830e-14))
Lof = lambda x: (x + x**3 / np.pi**2) / 28.3
def guess(Leff, m): return CFG["ref"][2] * (Leff / CFG["ref"][0])**-1.25 * (m / CFG["ref"][1])**-1.4
def run(m, s, Le, Lmu, Ltau, fl, tag):
    f = os.path.join(B, "output/sdm", tag + ".json")
    if not os.path.exists(f):
        subprocess.run(["nice", "-n", "15", PY, os.path.join(B, "src/sdm_driver.py"), str(m), f"{s:.4e}", f"{Le:.6f}", f"{Lmu:.6f}", f"{Ltau:.6f}", fl, tag],
                       env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1"), check=True)
    return json.load(open(f))
out = []
def emit(line):
    out.append(line); print(line, flush=True); open(os.path.join(B, "output/21_sterileDM_valleys.txt"), "w").write("\n".join(out) + "\n")
u = CFG["univ_iter"]; r = run(u["m"], u["s"], 1e-3, 1e-3, 1e-3, "mu", "mu_Luniv_m50_iter")
emit(f"universal nu_mu m=50: rerun at s_DM={u['s']:.3e} -> Omega/Omega_DM = {r['Omega_ratio']:.3f} -> s_DM(iter) = {u['s']/r['Omega_ratio']:.3e}")
for fl in CFG["flavors"]:
    for name, (A, ph) in CFG["dirs"].items():
        L = [Lof(x) for x in p.xis(A, ph)]; ia = {"e": 0, "mu": 1, "tau": 2}[fl]
        if L[ia] < 0: L = [-x for x in L]   # CP-conjugate direction: same production; avoids the anti-nu rate interpolation in their code (System_SterileNuDM.py l.141,143 use Gamma_a_Table)
        Leff = abs(2 * L[ia] + sum(L[j] for j in range(3) if j != ia)); s0 = guess(Leff, CFG["m"])
        r = run(CFG["m"], s0, *L, fl, f"v_{fl}_{name}_m{CFG['m']}")
        emit(f"{fl} {name} L=({L[0]:+.4f},{L[1]:+.4f},{L[2]:+.4f}) Leff={Leff:.4f} m={CFG['m']}: s0={s0:.3e} Omega/Omega_DM={r['Omega_ratio']:.3f}"
             f" -> sin^2 2theta_DM = {s0 / r['Omega_ratio']:.3e} La_fin={r['La_fin']:.4g} ({r['sec']:.0f}s)")

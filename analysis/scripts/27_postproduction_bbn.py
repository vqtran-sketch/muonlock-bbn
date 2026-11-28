"""27 — Effect of sterile-neutrino production on BBN (depletion of L_mu).
Production through nu_mu mixing depletes L_mu only (La_fin in the output of the code of Akita et al.). For a flavor-universal input
this makes xi_mu < xi_e and switches V_lep on; along L_mu = -L_tau it adds a small total lepton number. COFLASY-C (V_lep + baryon term,
normal ordering) is run at the BBN-bound inputs before production and with the depleted L_mu after production (largest depletion, at 5 keV):
  universal 5.67e-4 (xi = 0.016): La_fin/La = 0.845;  universal 1.484e-3 (xi = 0.042): 0.940
  L_mu = -L_tau 0.0023 (xi_mu = -0.065): 0.962;  0.0061 (xi_mu = 0.171): 0.986
Initial xi; depletion converted with 28.3 L = xi + xi^3/pi^2 (linear here).
Output: analysis/output/27_postproduction_bbn.txt (case, xi in, xi_e^BBN, Y_p, N_eff)
Run: python 27_postproduction_bbn.py"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from concurrent.futures import ThreadPoolExecutor
import numpy as np, coflasy_driver as cd
from scipy.optimize import brentq
def xi_of(L): return brentq(lambda x: x + x**3 / np.pi**2 - 28.3 * L, -5, 5)
def L_of(x): return (x + x**3 / np.pi**2) / 28.3
CFG = dict(cases={
    "univLBT_pre": (0.016, 0.016, 0.016), "univLBT_post5": (0.016, xi_of(0.845 * L_of(0.016)), 0.016),
    "univD_pre": (0.042, 0.042, 0.042), "univD_post5": (0.042, xi_of(0.940 * L_of(0.042)), 0.042),
    "line0.0023_pre": (0.0, -0.065, 0.065), "line0.0023_post5": (0.0, xi_of(0.962 * L_of(-0.065)), 0.065),
    "line0.0061_pre": (0.0, 0.171, -0.171), "line0.0061_post5": (0.0, xi_of(0.986 * L_of(0.171)), -0.171)}, timeout=1800)
def job(item):
    k, xi = item; r = cd.run(list(xi), "NH", 1, 1.0, timeout=CFG["timeout"], np_=1)
    return f"{k:18s} " + " ".join(f"{v:+.5f}" for v in xi) + (f" | xi_e^BBN {r['xie']:+.6f} Yp {r['Yp']:.6f} Neff {r['Neff']:.5f}" if r["ok"] else " | failed")
if __name__ == "__main__":
    with ThreadPoolExecutor(2) as ex: res = list(ex.map(job, CFG["cases"].items()))
    out = ["# " + __doc__.splitlines()[0], "# case xi_e xi_mu xi_tau (20 MeV) | results (NH, with H_lep)"] + res
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "27_postproduction_bbn.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

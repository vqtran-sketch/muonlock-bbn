"""41 — Sterile-neutrino DM angle at 60 and 70 keV for every input of Letter Fig. 2(b) and the SM, where missing.
Inputs (L_alpha and mixing flavor as in scripts 18 to 22): L_mu - L_tau with nu_mu mixing, 0.0023 and 0.0061 (with V_lep), 0.032 and 0.039 (without),
0.06 (input of Akita et al.); flavor-universal 5.67e-4 and 1.484e-3; valleys A = 1, phi = 155 and A = 2, phi = 157 with V_lep, and
A = 2.5, phi = 147 without, each with nu_mu and nu_e mixing. The curves start at 5 keV, the lower end of validity of the code.
Code of Akita et al. via src/sdm_driver.py (run and floor helpers of script 38), iterated to |Omega/Omega_DM - 1| < 5% (at most 3
iterations). Initial guess: the highest computed mass scaled as m^-1.5.
Output: analysis/output/41_sterileDM_to70keV.txt
Run: python 41_sterileDM_to70keV.py"""
import os, importlib.util, math, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
_s = importlib.util.spec_from_file_location("s38", os.path.join(HERE, "38_sterileDM_valley_nustar.py")); S38 = importlib.util.module_from_spec(_s); _s.loader.exec_module(S38)
line = {f"mu_L{k}": ((0.0, float(k), -float(k)), "mu") for k in ("0.0023", "0.0061", "0.032", "0.039", "0.06")}
univ = {"mu_LunivLBT": ((5.67e-4,) * 3, "mu"), "mu_LunivD": ((1.484e-3,) * 3, "mu")}
CFG = dict(inputs={**line, **univ, **S38.CFG["inputs"]}, masses=[60, 70], tol=0.05, maxit=3, slope=-1.5, workers=3)
def one(job):
    base, m = job; L, fl = CFG["inputs"][base]; F = S38.floor(base)
    if any(abs(k - m) < 1e-9 for k in F): return f"{base} m={m}: exists"
    m0 = max(F); s = F[m0] * (m / m0) ** CFG["slope"]; tag0 = f"{base}_m{m}"
    r = S38.run(m, s, L, fl, tag0); hist = [(s, r["Omega_ratio"])]
    for k in range(1, CFG["maxit"] + 1):
        if abs(hist[-1][1] - 1) < CFG["tol"]: break
        s = hist[-1][0] / hist[-1][1]; r = S38.run(m, s, L, fl, f"{tag0}_it{k}"); hist.append((s, r["Omega_ratio"]))
    return f"{base} m={m}: " + " -> ".join(f"s={a:.3e}:{b:.3f}" for a, b in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.4e}"
if __name__ == "__main__":
    jobs = [(b, m) for m in CFG["masses"] for b in CFG["inputs"]]
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, jobs))
    out = ["# " + __doc__.splitlines()[0]] + res
    open(os.path.join(B, "output/41_sterileDM_to70keV.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

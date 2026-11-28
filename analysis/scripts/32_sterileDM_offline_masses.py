"""32 — Sterile-neutrino DM angle without V_lep (L_mu = -L_tau = 0.032, likelihood; 0.039, criteria) at 5, 20 and 40 keV.
Uses the run and converge helpers of script 22 (code of Akita et al. via src/sdm_driver.py, nu_mu mixing), iterated to
|Omega/Omega_DM - 1| < 5% (at most 3 iterations). Initial guess: the 10 keV value of the same input scaled with the mass dependence of
the L_mu = 0.06 curve.
Outputs: analysis/output/32_sterileDM_offline_masses.txt, analysis/output/sdm/mu_L{key}_m{m}[_it{k}].json
Run: python 32_sterileDM_offline_masses.py"""
import os, sys, json, glob, math
from concurrent.futures import ThreadPoolExecutor
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(os.path.join(B, "scripts/22_sterileDM_univ_consistent.py")).read()
ns = {"__file__": os.path.join(B, "scripts/22_sterileDM_univ_consistent.py"), "__name__": "s22"}
exec(src.split("PART = ")[0], ns)
CFG = dict(keys=["0.032", "0.039"], masses=[5, 20, 40], workers=3, ref="0.06")
def floor(key, m):
    best = None
    for f in glob.glob(os.path.join(B, "output/sdm", f"mu_L{key}_m{m}*.json")):
        d = json.load(open(f))
        if abs(d["ms"] - m) > 1e-9: continue
        q = abs(math.log(d["Omega_ratio"]))
        if best is None or q < best[0]: best = (q, d["s22th"] / d["Omega_ratio"])
    return best[1] if best else None
jobs = []
for key in CFG["keys"]:
    for m in CFG["masses"]:
        if floor(key, m) is not None: continue
        rm = sorted(mm for mm in (5, 10, 20, 50, 60) if floor(CFG["ref"], mm) is not None)   # log-log interpolation of the reference curve
        lr = lambda x: math.exp(__import__("numpy").interp(math.log(x), [math.log(v) for v in rm], [math.log(floor(CFG["ref"], v)) for v in rm]))
        guess = floor(key, 10) * lr(m) / lr(10)
        jobs.append((key, m, guess))
def one(j):
    key, m, s = j; hist, r = ns["converge"](key, m, s, f"mu_L{key}_m{m}")
    return f"{key} m={m}: " + " -> ".join(f"s={a:.3e}:{b:.3f}" for a, b in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.4e}"
if __name__ == "__main__":
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, jobs))
    out = ["# " + __doc__.splitlines()[0]] + res
    open(os.path.join(B, "output/32_sterileDM_offline_masses.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

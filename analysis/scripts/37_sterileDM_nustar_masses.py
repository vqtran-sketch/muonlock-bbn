"""37 — Sterile-neutrino DM angle at masses in the NuSTAR range, so that crossings with NuSTAR limits are computed, not interpolated.
With V_lep (0.0023 likelihood, 0.0061 criteria) and flavor-universal (5.67e-4, 1.484e-3) at 22, 25 and 30 keV; without V_lep (0.032,
0.039) at 25 keV. nu_mu mixing, helpers of script 22, iterated to |Omega/Omega_DM - 1| < 5%. Initial guess: log-log interpolation of
the same input's computed angle.
Outputs: analysis/output/37_sterileDM_nustar_masses.txt, analysis/output/sdm/*.json
Run: python 37_sterileDM_nustar_masses.py"""
import os, json, glob, math
import numpy as np
from concurrent.futures import ThreadPoolExecutor
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(os.path.join(B, "scripts/22_sterileDM_univ_consistent.py")).read()
ns = {"__file__": os.path.join(B, "scripts/22_sterileDM_univ_consistent.py"), "__name__": "s22"}
exec(src.split("PART = ")[0], ns)
CFG = dict(jobs=[(k, m) for k in ("0.0023", "0.0061", "univLBT", "univD") for m in (22, 25, 30)] + [("0.032", 25), ("0.039", 25)], workers=3)
def floor(key):
    best = {}
    for f in glob.glob(os.path.join(B, "output/sdm", f"mu_L{key}_m*.json")):
        d = json.load(open(f)); m = d["ms"]; q = abs(math.log(d["Omega_ratio"]))
        if m not in best or q < best[m][0]: best[m] = (q, d["s22th"] / d["Omega_ratio"])
    return np.array(sorted((m, v[1]) for m, v in best.items()))
def one(j):
    key, m = j; P = floor(key)
    if np.any(np.abs(P[:, 0] - m) < 1e-9): return f"{key} m={m}: exists"
    s0 = math.exp(np.interp(math.log(m), np.log(P[:, 0]), np.log(P[:, 1])))
    hist, r = ns["converge"](key, m, s0, f"mu_L{key}_m{m}")
    return f"{key} m={m}: " + " -> ".join(f"s={a:.3e}:{b:.3f}" for a, b in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.4e}"
if __name__ == "__main__":
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, CFG["jobs"]))
    out = ["# " + __doc__.splitlines()[0]] + res
    open(os.path.join(B, "output/37_sterileDM_nustar_masses.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

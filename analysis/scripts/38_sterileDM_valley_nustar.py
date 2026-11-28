"""38 — Sterile-neutrino DM angle in the valley directions at 25, 30, 35 and 40 keV. Also a helper for scripts 41 and 43.
Inputs (same L_alpha and mixing flavor as script 21, CP-flipped so that the mixing flavor has L_a > 0): with V_lep A = 1, phi = 155 deg
and A = 2, phi = 157 deg; without V_lep A = 2.5, phi = 147 deg; each with nu_mu and with nu_e mixing.
Code of Akita et al. via src/sdm_driver.py, iterated to |Omega/Omega_DM - 1| < 5% (at most 3 iterations). Initial guess: the computed
angle at the lowest existing mass scaled as m^-1.5.
Outputs: analysis/output/38_sterileDM_valley_nustar.txt, analysis/output/sdm/<tag>_m<m>[_it{k}].json
Run: python 38_sterileDM_valley_nustar.py"""
import os, json, glob, math, subprocess
from concurrent.futures import ThreadPoolExecutor
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = "/opt/anaconda3/envs/heptools/bin/python3"
CFG = dict(inputs={"v_mu_on_A1_155": ((-0.02883, 0.013443, 0.015386), "mu"), "v_e_on_A1_155": ((0.02883, -0.013443, -0.015386), "e"),
                   "v_mu_on_A2_157": ((-0.057485, 0.024401, 0.033084), "mu"), "v_e_on_A2_157": ((0.057485, -0.024401, -0.033084), "e"),
                   "v_mu_off_A2.5_147": ((-0.071079, 0.046159, 0.02492), "mu"), "v_e_off_A2.5_147": ((0.071079, -0.046159, -0.02492), "e")},
           masses=[25, 30, 35, 40], tol=0.05, maxit=3, slope=-1.5, workers=3)
def run(m, s, L, fl, tag):
    f = os.path.join(B, "output/sdm", tag + ".json")
    if not os.path.exists(f):
        subprocess.run(["nice", "-n", "15", PY, os.path.join(B, "src/sdm_driver.py"), str(m), f"{s:.4e}", *[f"{x:.6g}" for x in L], fl, tag],
                       env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"), check=True)
    return json.load(open(f))
def floor(base):
    best = {}
    for f in glob.glob(os.path.join(B, "output/sdm", f"{base}_m*.json")):
        d = json.load(open(f)); m = d["ms"]; q = abs(math.log(d["Omega_ratio"]))
        if m not in best or q < best[m][0]: best[m] = (q, d["s22th"] / d["Omega_ratio"])
    return dict(sorted((m, v[1]) for m, v in best.items()))
def one(job):
    base, m = job; L, fl = CFG["inputs"][base]; F = floor(base)
    if m in F: return f"{base} m={m}: exists"
    m0 = min(F); s = F[m0] * (m / m0) ** CFG["slope"]; tag0 = f"{base}_m{m}"
    r = run(m, s, L, fl, tag0); hist = [(s, r["Omega_ratio"])]
    for k in range(1, CFG["maxit"] + 1):
        if abs(hist[-1][1] - 1) < CFG["tol"]: break
        s = hist[-1][0] / hist[-1][1]; r = run(m, s, L, fl, f"{tag0}_it{k}"); hist.append((s, r["Omega_ratio"]))
    return f"{base} m={m}: " + " -> ".join(f"s={a:.3e}:{b:.3f}" for a, b in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.4e}"
if __name__ == "__main__":
    jobs = [(b, m) for m in CFG["masses"] for b in CFG["inputs"]]
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, jobs))
    out = ["# " + __doc__.splitlines()[0]] + res
    open(os.path.join(B, "output/38_sterileDM_valley_nustar.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

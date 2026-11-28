"""86 — Sterile-neutrino DM mixing with nu_mu in the BBN-allowed valley with V_lep at A = 0.75, the largest |L_mu| resolved
in the plane of zero total lepton number. Valley at phi* = 158.20 deg (CP mirror of 337.73 deg; output/12b_valleys_A075.txt, Delta chi2 = 2.94).
L_alpha = (xi + xi^3/pi^2)/28.3 from the initial degeneracies (Eq. S1); with zero total lepton number the nu_mu resonance potential is
proportional to 2 L_mu + L_e + L_tau = L_mu. Code of Akita et al. via src/sdm_driver.py, iterated to |Omega/Omega_DM - 1| < 5% (at most 3
iterations). Initial guess: log-log interpolation in L_mu between the computed angles for L_mu = 0.0061 and 0.0122.
Outputs: analysis/output/sdm/v_mu_on_A075_158_m<m>[_it{k}].json, analysis/output/86_sterileDM_valley_A075.txt. Mass limits: script 89.
Run: python 86_sterileDM_valley_A075.py"""
import os, json, glob, math, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import brentq
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = "/opt/anaconda3/envs/heptools/bin/python3"
CFG = dict(A=0.75, phi=158.20, base="v_mu_on_A075_158", masses=[5, 10, 15, 20, 22, 25, 30, 35, 40, 45, 50], tol=0.05, maxit=3, workers=3,
           guess_lo=("mu_L0.0061", 0.0061), guess_hi=("v_mu_on_A1_155", None))
def xi_dir(A, phi):
    p = math.radians(phi); th = math.atan2(-1.0, math.cos(p) + math.sin(p)); th = th + math.pi if th < 0 else th
    y = A * np.array([math.cos(p) * math.sin(th), math.sin(p) * math.sin(th), math.cos(th)])
    return [brentq(lambda x: x + x**3 / math.pi**2 - v, -5, 5) for v in y]
L = [(x + x**3 / math.pi**2) / 28.3 for x in xi_dir(CFG["A"], CFG["phi"])]
def floor(base):
    best = {}
    for f in glob.glob(os.path.join(B, "output/sdm", f"{base}_m*.json")):
        d = json.load(open(f)); m = d["ms"]; q = abs(math.log(d["Omega_ratio"]))
        if m not in best or q < best[m][0]: best[m] = (q, d["s22th"] / d["Omega_ratio"], d.get("La_ini", None))
    return dict(sorted((m, v) for m, v in best.items()))
def run(m, s, tag):
    f = os.path.join(B, "output/sdm", tag + ".json")
    if not os.path.exists(f):
        subprocess.run(["nice", "-n", "15", PY, os.path.join(B, "src/sdm_driver.py"), str(m), f"{s:.4e}", *[f"{x:.6g}" for x in L], "mu", tag],
                       env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"), check=True)
    return json.load(open(f))
def guess(m):
    lo, hi = floor(CFG["guess_lo"][0]), floor(CFG["guess_hi"][0])
    ms_lo, ms_hi = np.array(list(lo)), np.array(list(hi))
    slo = math.exp(np.interp(math.log(m), np.log(ms_lo), np.log([lo[k][1] for k in lo])))
    shi = math.exp(np.interp(math.log(m), np.log(ms_hi), np.log([hi[k][1] for k in hi])))
    Llo, Lhi = 0.0061, 0.0122   # |L_mu| of the two reference inputs
    t = (math.log(abs(L[1])) - math.log(Llo)) / (math.log(Lhi) - math.log(Llo))
    return math.exp((1 - t) * math.log(slo) + t * math.log(shi))
def one(m):
    tag0 = f"{CFG['base']}_m{m}"; s = guess(m); r = run(m, s, tag0); hist = [(s, r["Omega_ratio"])]
    for k in range(1, CFG["maxit"] + 1):
        if abs(hist[-1][1] - 1) < CFG["tol"]: break
        s = hist[-1][0] / hist[-1][1]; r = run(m, s, f"{tag0}_it{k}"); hist.append((s, r["Omega_ratio"]))
    return f"m={m}: " + " -> ".join(f"s={a:.3e}:{b:.3f}" for a, b in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.4e}"
if __name__ == "__main__":
    head = [f"# {__doc__.splitlines()[0]}", f"# A={CFG['A']} phi={CFG['phi']} L=({L[0]:+.6f},{L[1]:+.6f},{L[2]:+.6f})"]
    print("\n".join(head), flush=True)
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, CFG["masses"]))
    open(os.path.join(B, "output/86_sterileDM_valley_A075.txt"), "w").write("\n".join(head + res) + "\n"); print("\n".join(res))

"""93 — The illustrative Lyman-alpha guide of Akita et al. (arXiv:2507.20659, App. F, Eq. F3) for our asymmetries.
Eq. F3 maps the thermal-relic limit m_WDM > 3.1 keV onto m_Lya = 7.56 keV (m_WDM/3 keV)^(4/3) sqrt(<q^2>)/<q> <p>_0/T_0
= 7.56 keV (3.1/3)^(4/3) sqrt(<q^2>) pfac, with <p>_0/T_0 = <q> pfac and pfac = (s_today/s0)^(1/3) (their normalization; src/sdm_driver.py).
Check: a spectrum that follows the active neutrinos (sqrt<p^2>_0/T_0 = 3.60 (4/11)^(1/3) = 2.57) gives m_Lya = 20.3 keV, the usual
mapping for nonresonant production (4.43 keV x 3.1^(4/3) = 20.0 keV).
Runs of their code (unmodified) at the DM angle: L = (0, 0.0023, -0.0023) (our bound with V_lep) at m_s = 10 and 16 keV, and
L = (0, 0.032, -0.032) (our bound without V_lep) at 16 keV.
Outputs: analysis/output/93_lyman_alpha_guide.txt, analysis/output/sdm/lya_*.json
Run: python 93_lyman_alpha_guide.py"""
import os, sys, json, glob, math, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); PY = "/opt/anaconda3/envs/heptools/bin/python3"
CFG = dict(jobs=[("mu_L0.0023", (0.0, 0.0023, -0.0023), 10), ("mu_L0.0023", (0.0, 0.0023, -0.0023), 16), ("mu_L0.032", (0.0, 0.032, -0.032), 16)],
           mwdm=3.1, c=7.56, workers=2)
def floor(base):
    best = {}
    for f in glob.glob(os.path.join(B, "output/sdm", f"{base}_m*.json")):
        d = json.load(open(f)); m = d["ms"]; q = abs(math.log(d["Omega_ratio"]))
        if m not in best or q < best[m][0]: best[m] = (q, d["s22th"] / d["Omega_ratio"])
    ms = np.array(sorted(best)); return ms, np.array([best[m][1] for m in ms])
def one(job):
    base, L, m = job; ms, s = floor(base); s0 = math.exp(np.interp(math.log(m), np.log(ms), np.log(s))); tag = f"lya_{base}_m{m}"
    f = os.path.join(B, "output/sdm", tag + ".json")
    if not os.path.exists(f):
        subprocess.run(["nice", "-n", "15", PY, os.path.join(B, "src/sdm_driver.py"), str(m), f"{s0:.4e}", *[f"{x:.6g}" for x in L], "mu", tag],
                       env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"), check=True)
    d = json.load(open(f)); mly = CFG["c"] * (CFG["mwdm"] / 3.0) ** (4 / 3) * math.sqrt(d["q2"]) * d["pfac"]
    return f"{base} m_s={m} keV: Omega/Omega_DM={d['Omega_ratio']:.3f} <p>0/T0={d['q1']*d['pfac']:.3f} sqrt<p^2>0/T0={math.sqrt(d['q2'])*d['pfac']:.3f} -> m_Lya={mly:.1f} keV"
if __name__ == "__main__":
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, CFG["jobs"]))
    out = ["# " + __doc__.splitlines()[0]] + res
    open(os.path.join(B, "output", "93_lyman_alpha_guide.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

"""43 — Sterile-neutrino DM angle in the valley directions at 5, 10, 15 and 20 keV, so that the first excluded mass is found.
Inputs, flavors and helpers of script 38 (CP-flipped so that the mixing flavor has L_a > 0, i.e. phi = 155 stands for 155 and 335,
assuming production is symmetric under L -> -L): with V_lep A = 1, phi = 155 and A = 2, phi = 157; without V_lep A = 2.5, phi = 147;
each with nu_mu and nu_e mixing. Iterated to |Omega/Omega_DM - 1| < 15% (at most 2 iterations), then rescaled by Omega/Omega_DM.
Scaling the angle by 0.7 to 1.3 moves the mass limits by less than 1 keV.
Initial guess: the valley angle at 25 keV times the shape s_ref(m)/s_ref(25) of the line run with V_lep for the same flavor (nu_mu:
mu_L0.0061; nu_e: mu_LunivD as a shape proxy), closer than a power law at low mass, where Omega_s is not linear in the angle.
Outputs: analysis/output/43_sterileDM_valley_lowmass.txt, analysis/output/sdm/<tag>_m<m>[_it{k}].json
Run: python 43_sterileDM_valley_lowmass.py"""
import os, importlib.util
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
_s = importlib.util.spec_from_file_location("s38", os.path.join(HERE, "38_sterileDM_valley_nustar.py")); S38 = importlib.util.module_from_spec(_s); _s.loader.exec_module(S38)
CFG = dict(inputs=S38.CFG["inputs"], masses=[5, 10, 15, 20], tol=0.15, maxit=2, mref=25, shape={"mu": "mu_L0.0061", "e": "mu_LunivD"}, workers=3)
def shape(fl, m):
    import numpy as np
    F = S38.floor(CFG["shape"][fl]); ms = np.array(sorted(F)); ss = np.array([F[k] for k in ms])
    f = lambda x: float(np.exp(np.interp(np.log(x), np.log(ms), np.log(ss))))
    return f(m) / f(CFG["mref"])
def one(job):
    base, m = job; L, fl = CFG["inputs"][base]; F = S38.floor(base)
    if m in F:   # skip only if the best stored run is within tolerance; otherwise resume iterating from it
        import glob, json, math   # select by the stored mass (the pattern _m5* also matches m50 and m55) and successful finite runs
        C = [d for d in (json.load(open(f)) for f in glob.glob(os.path.join(B, "output/sdm", f"{base}_m{m}*.json")))
             if abs(d.get("ms", -1) - m) < 1e-9 and d.get("ok", False) and math.isfinite(d.get("Omega_ratio", float("nan"))) and d["Omega_ratio"] > 0]
        best = min(C, key=lambda d: abs(math.log(d["Omega_ratio"])))
        if abs(best["Omega_ratio"] - 1) < CFG["tol"]: return f"{base} m={m}: exists"
        hist = []
        for k in range(CFG["maxit"]):   # distinct tags, so that a continuation that stays unconverged can advance on restart
            s = best["s22th"] / best["Omega_ratio"]; best = S38.run(m, s, L, fl, f"{base}_m{m}_res{len(C)}_{k}"); hist.append(best["Omega_ratio"])
            if abs(best["Omega_ratio"] - 1) < CFG["tol"]: break
        return f"{base} m={m}: resumed -> " + " -> ".join(f"{v:.3f}" for v in hist)
    s = F[CFG["mref"]] * shape(fl, m); tag0 = f"{base}_m{m}"
    r = S38.run(m, s, L, fl, tag0); hist = [(s, r["Omega_ratio"])]
    for k in range(1, CFG["maxit"] + 1):
        if abs(hist[-1][1] - 1) < CFG["tol"]: break
        s = hist[-1][0] / hist[-1][1]; r = S38.run(m, s, L, fl, f"{tag0}_it{k}"); hist.append((s, r["Omega_ratio"]))
    return f"{base} m={m}: " + " -> ".join(f"s={a:.3e}:{b:.3f}" for a, b in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.4e}"
if __name__ == "__main__":
    jobs = [(b, m) for m in CFG["masses"] for b in CFG["inputs"]]
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, jobs))
    out = ["# " + __doc__.splitlines()[0]] + res
    open(os.path.join(B, "output/43_sterileDM_valley_lowmass.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

"""22 — Flavor-universal bound with the statistics of the L_mu - L_tau bounds, and iterated sterile-neutrino DM runs.
For xi_e = xi_mu = xi_tau = xi there is no flavor transfer and V_lep reduces to the baryonic term, so xi_e^BBN = xi.
Likelihood of script 06g: Y_p = 0.2470283 - 0.237 xi + 0.013 dN_eff, LBT 0.2458 +- 0.0013 (+) 0.00017, N_eff = 3.01 +- 0.11, no
oscillation theory error, Delta chi2 = 3.84 from the global minimum (xi = 0.0052). Result: xi < 0.01604, i.e. L < 5.67e-4 (weaker sign);
xi > -0.00566 for the other sign. Criteria of Domcke et al. (xi_e < 0.042): L < 1.484e-3. L = (xi + xi^3/pi^2)/28.3.
DM runs as script 18 (nu_mu mixing), iterated at s/(Omega/Omega_DM) until |Omega/Omega_DM - 1| < CFG['tol'] (at most CFG['maxit'] steps).
Run tags mu_L{key}_m{m}[_it{k}].json; the figure and table scripts take, per mass, the run closest to Omega_DM.
Outputs: analysis/output/sdm/*.json, analysis/output/22_sterileDM_univ_consistent[_A|_B|_C].txt
Run: python 22_sterileDM_univ_consistent.py [A | B]   (A: universal at 50, 40 keV and the valley at 45 keV; B: universal at 10, 20, 5 keV
and the iterations; no argument: all)"""
import os, sys, json, subprocess
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = sys.executable
# universal 1e-3 floors from script 18 (base for the guess) and the effective L exponent of the floor (X9 sec. 6: 1.0-1.25)
CFG = dict(tol=0.05, maxit=3, Lexp=1.15, base_univ={50: 1.710e-14, 40: 2.39e-14, 20: 6.462e-14, 10: 2.336e-13, 5: None},
           univ={"univLBT": 5.67e-4, "univD": 1.484e-3}, masses=[50, 40, 10, 20, 5],
           # valley A = 1, phi = 155 deg with H_lep (script 21 inputs) near the SPI crossing
           valley=dict(tag="v_mu_on_A1_155", L=(-0.02883, 0.013443, 0.015386), s50=4.341e-15, masses=[45]),
           iterate=[("0.0023", 10), ("0.0023", 20), ("0.0061", 20), ("0.0023", 5), ("0.0061", 5), ("0.06", 5), ("univ", 5)])
def run(m, s, L, tag):
    f = os.path.join(B, "output/sdm", tag + ".json")
    if not os.path.exists(f):
        subprocess.run(["nice", "-n", "15", PY, os.path.join(B, "src/sdm_driver.py"), str(m), f"{s:.4e}", *[f"{x:.6g}" for x in L], "mu", tag],
                       env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"), check=True)
    return json.load(open(f))
def Lvec(key):
    if key == "valley": return CFG["valley"]["L"]
    if key == "univ": return (1e-3,) * 3
    if key in CFG["univ"]: return (CFG["univ"][key],) * 3
    return (0.0, float(key), -float(key))
def converge(key, m, s, tag0):
    r = run(m, s, Lvec(key), tag0); hist = [(s, r["Omega_ratio"])]
    for k in range(1, CFG["maxit"] + 1):
        if abs(hist[-1][1] - 1) < CFG["tol"]: break
        s = hist[-1][0] / hist[-1][1]; r = run(m, s, Lvec(key), f"{tag0}_it{k}"); hist.append((s, r["Omega_ratio"]))
    return hist, r
PART = (sys.argv[1:] or [""])[0]
if PART == "C":   # iterate the points with V_lep that set the mass limits, the valley point, and univD at 5 keV
    CFG["iterate"] = [("0.0023", 40), ("0.0061", 10), ("0.0061", 40), ("0.0061", 50)]   # disjoint from part B (which covers univ at 5 keV and 0.0061 at 20 keV)
    CFG["univ"] = {"univD": CFG["univ"]["univD"]}; CFG["base_univ"][5] = 8.1e-13 * (5.67e-4 / 1e-3)**CFG["Lexp"]   # 1e-3-equivalent from univLBT at 5 keV (about 8.1e-13, script 22 B)
SEL = {"A": dict(masses=[50, 40], valley=True, iterate=False), "B": dict(masses=[10, 20, 5], valley=False, iterate=True),
       "C": dict(masses=[], valley=False, iterate=True, valley_iter=True)}.get(
    PART, dict(masses=CFG["masses"], valley=True, iterate=True))
out = []
def emit(line):
    out.append(line); print(line, flush=True); open(os.path.join(B, f"output/22_sterileDM_univ_consistent{'_' + PART if PART else ''}.txt"), "w").write("\n".join(out) + "\n")
def last_json(key, m):
    """latest existing run for (key, m): returns (s, Omega_ratio) of the run closest to Omega_DM"""
    import glob, math
    best = None
    for f in glob.glob(os.path.join(B, "output/sdm", f"mu_L{key}_m{m}.json")) + glob.glob(os.path.join(B, "output/sdm", f"mu_L{key}_m{m}_*.json")):
        d = json.load(open(f))
        if abs(d["ms"] - m) > 1e-9: continue
        q = abs(math.log(d["Omega_ratio"]))
        if best is None or q < best[0]: best = (q, d["s22th"], d["Omega_ratio"], os.path.basename(f)[:-5])
    return best
for m in SEL["masses"]:
    b = CFG["base_univ"][m]
    if b is None:
        lj = last_json("univ", m); b = lj[1] / lj[2] if lj else 2.336e-13 * (m / 10)**-1.5
    for key, L in CFG["univ"].items():
        s0 = b * (L / 1e-3)**-CFG["Lexp"]
        hist, r = converge(key, m, s0, f"mu_L{key}_m{m}")
        emit(f"{key} L={L:.4g} m={m}: " + " -> ".join(f"s={s:.3e}:{q:.3f}" for s, q in hist) +
             f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.3e} La_fin/La={r['La_fin'] / L:.3f}")
v = CFG["valley"]
for m in (v["masses"] if SEL["valley"] else []):
    hist, r = converge("valley", m, v["s50"] * (m / 50)**-1.4, f"{v['tag']}_m{m}")
    emit(f"valley {v['tag']} L={v['L']} m={m}: " + " -> ".join(f"s={s:.3e}:{q:.3f}" for s, q in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.3e}")
if SEL.get("valley_iter"):
    f = os.path.join(B, "output/sdm", f"{v['tag']}_m50.json"); d = json.load(open(f))
    hist, r = converge("valley", 50, d["s22th"] / d["Omega_ratio"], f"{v['tag']}_m50_iter")
    emit(f"valley {v['tag']} m=50 iterated from {d['Omega_ratio']:.3f}: " + " -> ".join(f"s={s:.3e}:{q:.3f}" for s, q in hist) + f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.3e}")
for key, m in (CFG["iterate"] if SEL["iterate"] else []):
    lj = last_json(key, m)
    if lj is None: emit(f"{key} m={m}: no base run, skipped"); continue
    q, s, ratio, tag = lj
    if abs(ratio - 1) < CFG["tol"]: emit(f"{key} m={m}: already converged ({tag}: {ratio:.3f})"); continue
    hist, r = converge(key, m, s / ratio, f"mu_L{key}_m{m}_iter")
    emit(f"{key} m={m} iterated from {tag} ({ratio:.3f}): " + " -> ".join(f"s={s:.3e}:{q:.3f}" for s, q in hist) +
         f" => sin^2 2theta_DM = {hist[-1][0] / hist[-1][1]:.3e}")

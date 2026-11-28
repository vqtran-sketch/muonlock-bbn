"""90 — Role of the e+- thermal potential at the V_lep level crossing, along L_mu - L_tau with V_lep (normal ordering).
(i) Collisionless crossing model (src/crossing.py, X12 in the output; thermal term on or off), start T = 7 MeV.
(ii) Momentum-resolved code with full collisions (settings of script 31) with the e+- (rho + P) column of the thermodynamic table set to
     zero; that column enters only the e+- thermal term of Omega_p, and the collision rates are unchanged.
Points: xi_mu = -0.065 and +0.03535 (the bounds) and -0.6758 (A = 1, Fig. 1). Output: xi_e at T = 1.5 MeV (oscillation averaged), the
crossing temperature T_x (first T at which |D_ee| reaches half its maximum) and, for (i), the fraction of the adiabatic transfer
xi_e/(0.656 |xi_tau|), with 0.656 = |U_e1|^2 - |U_e3|^2.
Outputs: analysis/output/90_thermal_e_off.txt, JSON in analysis/output/90_thermal/
Run: python 90_thermal_e_off.py"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(points=[-0.065, 0.0353508629538, -0.6758305943504437], par=dict(th12=0.587, th13=0.148, th23=0.831, dm21=7.53e-17, dm31=2.534e-15),
           N=40, ymax=20.0, Tend=1.5, n_out=400, steps=dict(c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3), adiab=0.656)
OUTD = os.path.join(B, "output", "90_thermal"); os.makedirs(OUTD, exist_ok=True)
def tx(T, dee):
    a = np.abs(np.asarray(dee)); i = int(np.argmax(a >= 0.5 * a.max())); return float(np.asarray(T)[i])
def job(a):
    code, xmu, th = a; p = os.path.join(OUTD, f"{code}_{xmu:+.4f}_th{th}.json")
    if os.path.exists(p): return json.load(open(p))
    t0 = time.time(); xi = [0.0, xmu, -xmu]
    if code == "X12":
        import crossing as cr
        r = cr.Crossing(CFG["par"], lep=1.0, bary=1.0, thermal=float(th)).run(xi, T_start=7.0, T_end=1.4)
        out = dict(xie=r["xie_mass"], Tx=tx(r["T"], r["dee"]), frac=r["xie_mass"] / (CFG["adiab"] * abs(xmu)))
    else:
        import sfqke, sfqke_fc as sf
        lT, tab = sf.thermo_table(T0=20.0, Tmin=0.5); tab = tab.copy()
        if th == 0: tab[:, 1] = -690.0                      # (rho+P)_e -> 0: e+- thermal term off
        m = sf.SFQKE_FC("NH", N=CFG["N"], ymax=CFG["ymax"], lep=1.0, bary=1.0, table=(lT, tab))
        r = m.run(xi, Tend=CFG["Tend"], n_out=CFG["n_out"], **CFG["steps"])
        T = np.array(r["T"]); D = np.array(r["D"]); k = int(np.argmin(abs(T - 1.5)))
        out = dict(xie=float(sfqke.xi_from_dn(r["dnavg"][k][0])), Tx=tx(T, D[:, 0, 0].real))
    out.update(code=code, xmu=xmu, thermal=th, sec=time.time() - t0); json.dump(out, open(p, "w")); return out
if __name__ == "__main__":
    jobs = [(c, x, t) for c in ("SFC", "X12") for x in CFG["points"] for t in (1, 0)]
    with Pool(3) as pl: R = pl.map(job, jobs)
    L = ["# " + __doc__.splitlines()[0], "# code xi_mu | thermal on: xi_e  T_x  [frac] | off: xi_e  T_x  [frac] | ratio off/on"]
    for c in ("SFC", "X12"):
        for x in CFG["points"]:
            on = [r for r in R if r["code"] == c and r["xmu"] == x and r["thermal"] == 1][0]; of = [r for r in R if r["code"] == c and r["xmu"] == x and r["thermal"] == 0][0]
            fr = lambda r: f" frac {r['frac']:.3f}" if "frac" in r else ""
            L.append(f"{c} {x:+.4f} | {on['xie']:+.5f} Tx {on['Tx']:.2f}{fr(on)} | {of['xie']:+.5f} Tx {of['Tx']:.2f}{fr(of)} | {of['xie']/on['xie']:.3f}")
    open(os.path.join(B, "output", "90_thermal_e_off.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

"""87 — Dependence of xi_e at BBN on the start temperature T0 of the evolution.
Momentum-resolved code with full collisions (settings of script 31), normal ordering, with V_lep, initial degeneracies
xi = (0, -0.065, +0.065) (bound for xi_mu < 0) imposed at T0 = 30, 20, 15, 10, 8, 6, 5 MeV; xi_e (oscillation averaged) at T = 1.5 MeV.
Outputs: analysis/output/87_start_temperature.txt, JSON in analysis/output/87_T0/
Run: python 87_start_temperature.py"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(T0s=[30.0, 20.0, 15.0, 10.0, 8.0, 6.0, 5.0], xi=(0.0, -0.065, 0.065), N=40, ymax=20.0, Tend=1.5, n_out=300,
           steps=dict(c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3))
OUTD = os.path.join(B, "output", "87_T0"); os.makedirs(OUTD, exist_ok=True)
def run(T0):
    import sfqke, sfqke_fc as sf
    p = os.path.join(OUTD, f"T0_{T0:g}.json")
    if os.path.exists(p): return json.load(open(p))
    t = time.time(); tab = sf.thermo_table(T0=max(T0, 20.0), Tmin=0.5)
    m = sf.SFQKE_FC("NH", N=CFG["N"], ymax=CFG["ymax"], T0=T0, lep=1.0, bary=1.0, table=tab)
    r = m.run(list(CFG["xi"]), Tend=CFG["Tend"], n_out=CFG["n_out"], **CFG["steps"])
    T = np.array(r["T"]); k = int(np.argmin(abs(T - 1.5)))
    out = dict(T0=T0, T=float(T[k]), xie=float(sfqke.xi_from_dn(r["dnavg"][k][0])), sec=time.time() - t); json.dump(out, open(p, "w")); return out
if __name__ == "__main__":
    with Pool(3) as pl: R = pl.map(run, CFG["T0s"])
    ref = [r for r in R if r["T0"] == 20.0][0]["xie"]
    lines = ["# " + __doc__.splitlines()[0], "# T0[MeV]  xi_e(1.5 MeV)  ratio to T0=20"] + [f"{r['T0']:5.0f}  {r['xie']:+.6f}  {r['xie']/ref:.4f}" for r in R]
    open(os.path.join(B, "output", "87_start_temperature.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

"""58 — ATAO-(J+-V) solver with V_lep (src/atao.py), the scheme of the full transport of Froustey & Pitrou (arXiv:2110.11889,
2405.06509), at the benchmarks of the momentum-resolved code. In the output headers, B1 = this ATAO solver and option A = the momentum-
resolved code with full collisions (src/sfqke_fc.py, output/31_fullcoll).
Stage val: without V_lep at xi_mu = +-0.283, +-0.554, +-0.804 (grid points of the full transport, src/nevo_grid.py).
Stage lep: with V_lep at xi_mu = -0.065, +0.0354, -0.676, and with the switch at T_trans = 1.6 MeV.
Stages tt and line: other switch temperatures, and points along the line above the bound for xi_mu > 0 without switch.
Grid and steps as script 31 (N = 40, y <= 20, T 20 -> 0.8 MeV). xi_e from the oscillation-averaged asymmetry. T_trans = 2.2 MeV in T_cm
(arXiv:2405.06509 uses 2.2 MeV / z_mix; z_mix - 1 < 2% for |xi| <= 0.8).
Outputs: analysis/output/58_atao_<stage>.txt, raw runs analysis/output/58_atao/*.json
Run: python 58_atao_benchmarks.py [val | lep | tt | line | all]"""
import os, sys, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(N=40, ymax=20.0, Tend=0.8, n_out=300, Ttrans=2.2,
           steps=dict(c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3, gap_floor=1e-3),
           val=[(-0.804, 0, 2.2), (-0.554, 0, 2.2), (-0.283, 0, 2.2), (0.283, 0, 2.2), (0.554, 0, 2.2), (0.804, 0, 2.2)],
           lep=[(-0.065, 1, 2.2), (0.0353508629538, 1, 2.2), (-0.6758, 1, 2.2), (-0.065, 1, 1.6), (-0.804, 0, 1.6)],
           tt=[(0.283, 0, 1.6), (0.554, 0, 1.6), (0.0353508629538, 1, 1.6), (0.283, 0, 1.2), (0.0353508629538, 1, 1.2),
              (0.0353508629538, 1, 1.0), (0.0353508629538, 1, 0.8), (-0.065, 1, 0.8)],   # Tt = 0.8 = Tend: no switch
           line=[(0.040, 1, 0.8), (0.045, 1, 0.8), (0.050, 1, 0.8)],   # ATAO along the line above the bound for xi_mu > 0, no switch
           workers=3)
# xi = 0 is not run: A = 0 is exactly degenerate, the floored gaps force tiny steps,
# and xi_e = 0 there by symmetry.
OUTD = os.path.join(B, "output", "58_atao"); os.makedirs(OUTD, exist_ok=True)


def tag(x, lep, Tt):
    return f"ximu{x:+.4f}_lep{lep}_Tt{Tt:g}"


def one(job):
    x, lep, Tt = job
    f = os.path.join(OUTD, tag(*job) + ".json")
    if os.path.exists(f):
        return json.load(open(f))
    import atao, sfqke
    t0 = time.time()
    m = atao.ATAO("NH", N=CFG["N"], ymax=CFG["ymax"], lep=lep, bary=lep)
    r = m.run([0.0, x, -x], Tend=CFG["Tend"], Ttrans=Tt, n_out=CFG["n_out"], **CFG["steps"])
    T = r["T"]; k15 = int(np.argmin(abs(T - 1.5)))
    out = dict(ximu=x, lep=lep, Ttrans=Tt, xie_1p5=sfqke.xi_from_dn(r["dnavg"][k15][0]), xie_end=sfqke.xi_from_dn(r["dnavg"][-1][0]),
               xie_1p5_inst=sfqke.xi_from_dn(r["dn"][k15][0]), mismatch_max=float(np.max(r["mismatch"])),
               mismatch_1p5=float(r["mismatch"][k15]), resid_max=float(r["resid_max"]), nsteps=int(r["nsteps"]), nmacro=int(r["nmacro"]),
               T=T.tolist(), dnavg=r["dnavg"].tolist(), sec=time.time() - t0)
    json.dump(out, open(f, "w"))
    return out


def optionA(x, lep):
    f = os.path.join(B, "output", "31_fullcoll", f"new_ximu{x:+.4f}_lep{lep}_x1.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f)); return d.get("xie_1p5"), d.get("xie_end")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = (CFG["val"] if stage in ("val", "all") else []) + (CFG["lep"] if stage in ("lep", "all") else []) + (CFG["tt"] if stage in ("tt", "all") else []) + (CFG["line"] if stage in ("line", "all") else [])
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        res = list(ex.map(one, jobs))
    import nevo_grid
    nev = {}
    for sg in (+1, -1):
        nx, ne = nevo_grid.line(sg, 1.6)
        for a, b in zip(nx, ne):
            nev[round(float(a), 3)] = float(b)
    L = ["# " + __doc__.splitlines()[0], f"# {time.strftime('%Y-%m-%d %H:%M')}; CFG {json.dumps(CFG)}",
         "# xi_mu | lep | Ttrans | B1 xi_e(1.5) xi_e(end) | option A xi_e(1.5) xi_e(end) | NEVO xi_e final | B1/A (1.5) | B1(end)/NEVO | "
         "max |A - A_rec|/|A| | max O(1/R) residual | steps | time"]
    for r in res:
        oa = optionA(r["ximu"], r["lep"]); nv = nev.get(round(r["ximu"], 3)) if r["lep"] == 0 else None
        a15, aend = oa if oa else (np.nan, np.nan)
        L.append(f"  {r['ximu']:+.4f} | {r['lep']} | {r['Ttrans']:g} | {r['xie_1p5']:+.5f} {r['xie_end']:+.5f} | {a15:+.5f} {aend:+.5f} | "
                 f"{(nv if nv is not None else np.nan):+.5f} | {r['xie_1p5'] / a15 if a15 == a15 and a15 else np.nan:6.3f} | "
                 f"{r['xie_end'] / nv if nv else np.nan:6.3f} | {r['mismatch_max']:.2e} | {r['resid_max']:.2e} | {r['nsteps']} | {r['sec']:.0f}s")
    out = os.path.join(B, "output", f"58_atao_{stage}.txt")
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))

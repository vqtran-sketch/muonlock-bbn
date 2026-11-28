"""17 — Shifted valleys at large amplitude with COFLASY-C (r185), normal ordering.
Fine grid in phi (0.5 deg) across the valleys shifted by V_lep (phi ~ 157, 337 deg) at A = 1 and 2, with V_lep (muon + baryon terms),
and across the valleys without V_lep at the same amplitudes. Momentum-resolved runs on the same points are listed in
output/sfqke/R5_jobs.json and run with src/sfqke_batch.py.
Output: analysis/output/17_valley_largeA.txt (resumable). Columns: H lep A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie warn sec
Run: python 17_valley_largeA.py [workers]"""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, importlib.util
from concurrent.futures import ThreadPoolExecutor
import coflasy_driver as cd
spec = importlib.util.spec_from_file_location("p", os.path.join(os.path.dirname(__file__), "06_X6_plane_scan.py")); p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
B = os.path.join(os.path.dirname(__file__), "..")
CFG = dict(As=[1.0, 2.0], full=[(152.0, 163.0), (332.0, 343.0)], off=[(144.0, 152.0), (324.0, 332.0)], step=0.5, timeout=900)
OUT = os.path.join(B, "output", "17_valley_largeA.txt")
def grid():
    g = []
    for A in CFG["As"]:
        for lep, rngs in ((1, CFG["full"]), (0, CFG["off"])):
            for a, b in rngs:
                for ph in np.arange(a, b + 1e-9, CFG["step"]): g.append((lep, A, round(float(ph), 2)))
    return g
def job(a):
    lep, A, ph = a; xi = p.xis(A, ph); r = cd.run(xi, "NH", lep, 1.0, timeout=CFG["timeout"], np_=lep)
    head = f"NH {lep} {A:g} {ph:.2f} " + " ".join(f"{v:.6f}" for v in xi)
    if not r["ok"]: return head + f" nan nan nan nan nan nan 1 {r['sec']:.0f}\n"
    return head + " " + " ".join(f"{v:.8f}" for v in r["dn"]) + f" {r['Neff']:.6f} {r['Yp']:.6f} {r['xie']:.6f} {int(r['warn'])} {r['sec']:.0f}\n"
if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if not os.path.exists(OUT): open(OUT, "w").write("# H lep A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec\n")
    done = {(int(l.split()[1]), float(l.split()[2]), float(l.split()[3])) for l in open(OUT) if not l.startswith("#")}
    todo = [g for g in grid() if g not in done]
    # sfqke job list for the with-term points (every 1 deg) and term-off (every 2 deg)
    jobs = [dict(tag=f"R5_A{A:g}_phi{ph:.1f}_NH_{'full' if l else 'off'}", H="NH", lep=l, bary=l, xi=[float(v) for v in p.xis(A, ph)], N=8, c_osc=0.0025)
            for l, A, ph in grid() if (l == 1 and abs(ph - round(ph)) < 1e-9) or (l == 0 and abs(ph / 2 - round(ph / 2)) < 1e-9)]
    json.dump(jobs, open(os.path.join(B, "output/sfqke/R5_jobs.json"), "w"), indent=0)
    print("coflasy todo", len(todo), "sfqke jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(W) as ex:
        for line in ex.map(job, todo): open(OUT, "a").write(line)

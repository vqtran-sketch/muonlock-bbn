"""34 — Extension of the L_mu - L_tau line (normal ordering) to |xi_mu| = 0.01 and 1.8 to 3.0.
COFLASY-C (r185) as script 06f, without (lep 0, np 0) and with V_lep (lep 1, np 1), phi = 90 and 270 deg, at A = 0.01414 (|xi_mu| = 0.01)
and A = 3.381, 4.637, 6.195, 8.111 (|xi_mu| = 1.8, 2.2, 2.6, 3.0); initial xi from Domcke et al. Eq. 3.3 (helper of script 06).
Approximate-collision momentum-resolved code (N = 8, c_osc = 0.0025, end 0.8 MeV) at phi = 90 deg and the same A.
Outputs: analysis/output/34_line_extension.txt (format of 06f), analysis/output/sfqke/E_LmLt_A{A}_phi90_NH_{off|full}.json
Run: python 34_line_extension.py   (3 workers)"""
import sys, os, json, importlib.util
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
spec = importlib.util.spec_from_file_location("ps6", os.path.join(HERE, "06_X6_plane_scan.py")); ps6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps6)
CFG = dict(As=[0.01414, 3.38125, 4.63702, 6.19542, 8.11147], phis=[90, 270], cases={"off": (0, 0), "full": (1, 1)}, timeout=3600, workers=3,
           sf=dict(N=8, c_osc=0.0025), out=os.path.join(B, "output/34_line_extension.txt"))
def cof_job(a):
    import coflasy_driver as cd
    case, A, ph = a; lep, np_ = CFG["cases"][case]
    xi = ps6.xis(A, ph); r = cd.run(xi, "NH", lep, 1.0, timeout=CFG["timeout"], np_=np_)
    head = f"{case} NH {A:g} {ph} " + " ".join(f"{v:.6f}" for v in xi)
    if not r["ok"]: return head + f" nan nan nan nan nan nan 1 {r['sec']:.0f}\n"
    return head + " " + " ".join(f"{v:.8f}" for v in r["dn"]) + f" {r['Neff']:.6f} {r['Yp']:.6f} {r['xie']:.6f} {int(r['warn'])} {r['sec']:.0f}\n"
def sf_job(a):
    import sfqke_batch
    case, A = a; lep = CFG["cases"][case][0]
    job = dict(tag=f"E_LmLt_A{A:g}_phi90_NH_{case}", H="NH", lep=lep, bary=lep, xi=ps6.xis(A, 90), N=CFG["sf"]["N"], c_osc=CFG["sf"]["c_osc"])
    return sfqke_batch.one(job, os.path.join(B, "output/sfqke"))
if __name__ == "__main__":
    if not os.path.exists(CFG["out"]): open(CFG["out"], "w").write("# case H A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec  (06f format; script 34)\n")
    done = set(tuple(l.split()[:4]) for l in open(CFG["out"]) if not l.startswith("#"))
    cj = [(c, A, ph) for A in CFG["As"] for c in CFG["cases"] for ph in CFG["phis"] if (c, "NH", f"{A:g}", str(ph)) not in done]
    sj = [(c, A) for A in CFG["As"] for c in CFG["cases"]]
    with ThreadPoolExecutor(CFG["workers"]) as ex:
        for line in ex.map(cof_job, cj): open(CFG["out"], "a").write(line); print(line.strip(), flush=True)
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        for t, msg in ex.map(sf_job, sj): print(t, msg, flush=True)

"""40 — Finer amplitude grid along L_mu - L_tau, densest at small |xi_mu| (COFLASY-C r185, normal ordering).
Settings of scripts 06f and 34: without (lep 0, np 0) and with V_lep (lep 1, np 1), phi = 90 and 270 deg, at A = 0.016 to 0.11 (15 values)
and 0.175 to 2.25 (8 values). Together with 06f and 34 it defines the amplitudes of the final line scan (script 53).
Output: analysis/output/40_line_refine.txt (format of 06f)
Run: python 40_line_refine.py"""
import sys, os, importlib.util
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
spec = importlib.util.spec_from_file_location("ps6", os.path.join(HERE, "06_X6_plane_scan.py")); ps6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps6)
CFG = dict(As=[0.016, 0.018, 0.022, 0.025, 0.028, 0.035, 0.045, 0.055, 0.065, 0.07, 0.075, 0.09, 0.11, 0.0175, 0.0265,
               0.175, 0.225, 0.35, 0.45, 0.7, 0.9, 1.75, 2.25],
           phis=[90, 270], cases={"off": (0, 0), "full": (1, 1)}, timeout=1800, workers=3, out=os.path.join(B, "output/40_line_refine.txt"))
def job(a):
    import coflasy_driver as cd
    case, A, ph = a; lep, np_ = CFG["cases"][case]
    xi = ps6.xis(A, ph); r = cd.run(xi, "NH", lep, 1.0, timeout=CFG["timeout"], np_=np_)
    head = f"{case} NH {A:g} {ph} " + " ".join(f"{v:.6f}" for v in xi)
    if not r["ok"]: return head + f" nan nan nan nan nan nan 1 {r['sec']:.0f}\n"
    return head + " " + " ".join(f"{v:.8f}" for v in r["dn"]) + f" {r['Neff']:.6f} {r['Yp']:.6f} {r['xie']:.6f} {int(r['warn'])} {r['sec']:.0f}\n"
if __name__ == "__main__":
    if not os.path.exists(CFG["out"]): open(CFG["out"], "w").write("# case H A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec  (06f format; script 40)\n")
    done = set(tuple(l.split()[:4]) for l in open(CFG["out"]) if not l.startswith("#"))
    jobs = [(c, A, ph) for A in sorted(CFG["As"]) for c in CFG["cases"] for ph in CFG["phis"] if (c, "NH", f"{A:g}", str(ph)) not in done]
    with ThreadPoolExecutor(CFG["workers"]) as ex:
        for line in ex.map(job, jobs): open(CFG["out"], "a").write(line); print(line.strip(), flush=True)

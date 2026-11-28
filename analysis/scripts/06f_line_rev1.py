"""06f — Line scan along L_mu - L_tau with the patched COFLASY-C (build r185).
Cases: 'off' = no charged-lepton potential (COFLASY_LEP=0, COFLASY_NP=0); 'full' = V_lep with the muon and baryon terms (LEP=1, NP=1).
Used for the benchmark table, the expected bounds (script 78) and the code-difference error.
Output: analysis/output/06f_line_rev1.txt. Columns: case H A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec
Run: python 06f_line_rev1.py [workers]"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("ps6", os.path.join(os.path.dirname(__file__), "06_X6_plane_scan.py")); ps6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps6)
from concurrent.futures import ThreadPoolExecutor
import coflasy_driver as cd
CFG = dict(As=[0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5],
           phis=[90, 270], cases={"off": (0, 0), "full": (1, 1)}, timeout=900)
OUT = os.path.join(os.path.dirname(__file__), "..", "output", "06f_line_rev1.txt")
def job(a):
    case, H, A, ph = a; lep, np_ = CFG["cases"][case]
    xi = ps6.xis(A, ph); r = cd.run(xi, H, lep, 1.0, timeout=CFG["timeout"], np_=np_)
    head = f"{case} {H} {A:g} {ph} " + " ".join(f"{v:.6f}" for v in xi)
    if not r["ok"]: return head + f" nan nan nan nan nan nan 1 {r['sec']:.0f}\n"
    return head + " " + " ".join(f"{v:.8f}" for v in r["dn"]) + f" {r['Neff']:.6f} {r['Yp']:.6f} {r['xie']:.6f} {int(r['warn'])} {r['sec']:.0f}\n"
if __name__ == "__main__":
    if not os.path.exists(OUT): open(OUT, "w").write("# case H A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec\n")
    done = set(tuple(l.split()[:4]) for l in open(OUT) if not l.startswith("#"))
    todo = [(c, H, A, ph) for A in CFG["As"] for H in ("NH", "IH") for c in CFG["cases"] for ph in CFG["phis"] if (c, H, f"{A:g}", str(ph)) not in done]
    print("todo", len(todo), flush=True)
    with ThreadPoolExecutor(2) as ex:
        for line in ex.map(job, todo): open(OUT, "a").write(line)

"""53 — Final line scan along L_mu - L_tau with COFLASY-C r187z (lines of Letter Fig. 2(a) and SM Fig. S1; the quoted bounds).
Same points, cases (without V_lep: lep 0, np 0; with V_lep: lep 1, np 1), orderings and phi as scripts 06f, 34 and 40, whose outputs give
the amplitudes. The build r187z solves the closure for dz_nu/dt self-consistently by secant iteration (COFLASY_FIX_DZNU=1), uses the
physical degeneracy in the muon potential (COFLASY_FIX_ZNU=1), and is compiled with -ftrivial-auto-var-init=zero, which makes repeated
runs reproducible (see external/coflasy/README.md).
Output: analysis/output/53_line_r187.txt (format of 06f, resumable)
Run: python 53_line_r187.py"""
import os, sys, importlib.util
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
os.environ.update(COFLASY_BASE=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"), COFLASY_FIX_DZNU="1", COFLASY_FIX_ZNU="1")   # r187z: r187 compiled with -ftrivial-auto-var-init=zero (reproducible runs)
import coflasy_driver as cd
spec = importlib.util.spec_from_file_location("ps6", os.path.join(HERE, "06_X6_plane_scan.py")); ps6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps6)
CFG = dict(src=("06f_line_rev1.txt", "34_line_extension.txt", "40_line_refine.txt"), cases={"off": (0, 0), "full": (1, 1)}, workers=3, timeout=1800,
           out=os.path.join(B, "output/53_line_r187.txt"))
def job(a):
    case, H, A, ph = a; lep, np_ = CFG["cases"][case]; xi = ps6.xis(A, ph)
    r = cd.run(xi, H, lep, 1.0, timeout=CFG["timeout"], np_=np_)
    head = f"{case} {H} {A:g} {ph} " + " ".join(f"{v:.6f}" for v in xi)
    if not r["ok"]: return head + " nan nan nan nan nan nan 1 0\n"
    return head + " " + " ".join(f"{v:.8f}" for v in r["dn"]) + f" {r['Neff']:.6f} {r['Yp']:.6f} {r['xie']:.6f} {int(r['warn'])} {r['sec']:.0f}\n"
if __name__ == "__main__":
    pts = sorted({(r[0], r[1], float(r[2]), int(r[3])) for fn in CFG["src"] for r in (l.split() for l in open(os.path.join(B, "output", fn))) if r and not r[0].startswith("#")})
    done = set()
    if os.path.exists(CFG["out"]):
        done = {(r[0], r[1], f"{float(r[2]):g}", r[3]) for r in (l.split() for l in open(CFG["out"]))   # only successful rows
                if r and not r[0].startswith("#") and r[12] != "nan" and r[13] == "0"}
    else:
        open(CFG["out"], "w").write("# case H A phi xi_e xi_mu xi_tau dn_e dn_mu dn_tau Neff Yp xie_BBN warn sec   [r187: FIX_DZNU=1 (secant), FIX_ZNU=1]\n")
    jobs = [p for p in pts if (p[0], p[1], f"{p[2]:g}", str(p[3])) not in done]
    print(len(pts), "points,", len(jobs), "to run", flush=True)
    with ThreadPoolExecutor(CFG["workers"]) as ex:
        for line in ex.map(job, jobs):
            open(CFG["out"], "a").write(line)

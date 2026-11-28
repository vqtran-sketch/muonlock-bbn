"""88 — Data for Letter Fig. 1 at A = 1, phi = 270 deg, xi = (0, -A1, +A1) (the sign used for the DM results).
(1) COFLASY-C r187z traces without and with V_lep -> output/traces/asym_evolve_fig1_LmLtneg_NH_lep{0,1}.dat
(2) momentum-resolved code with full collisions (settings of script 31) without V_lep, dense output (n_out = 3000)
    -> output/68_fig1_optA/new_ximu-0.6758_lep0_x1_dense.json
(3) with V_lep: the run output/31_fullcoll/new_ximu-0.6758_lep1_x1.json, copied to output/68_fig1_optA/
Run: python 88_fig1_negative.py"""
import os, sys, shutil, importlib.util
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
spec = importlib.util.spec_from_file_location("s31", os.path.join(HERE, "31_fullcoll_benchmarks.py")); s31 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s31)
CFG = dict(xmu=-s31.A1, base=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"), out=os.path.join(B, "output", "68_fig1_optA"), tr=os.path.join(B, "output", "traces"))
def cof(lep):
    import coflasy_driver as cd
    fn = f"fig1_LmLtneg_NH_lep{lep}"; dst = os.path.join(CFG["tr"], f"asym_evolve_{fn}.dat")
    if not os.path.exists(dst):
        r = cd.run((0.0, CFG["xmu"], -CFG["xmu"]), "NH", lep, 1.0, fname=fn, base=CFG["base"])
        shutil.copy(f"{CFG['base']}/output/asym_evolve_{fn}.dat", dst); return f"coflasy lep{lep}: xie={r.get('xie')}"
    return f"coflasy lep{lep}: cached"
def optA0(_):
    s31.OUTD = CFG["out"]; s31.CONFIG["n_out"] = 3000
    return str(s31.run_job(dict(tag=s31.tagf("new", CFG["xmu"], 0, 1.0, "_dense"), kind="new", xmu=CFG["xmu"], lep=0)))
def job(k):
    return cof(k) if k in (0, 1) else optA0(k)
if __name__ == "__main__":
    src = os.path.join(B, "output", "31_fullcoll", "new_ximu-0.6758_lep1_x1.json"); shutil.copy(src, os.path.join(CFG["out"], os.path.basename(src)))
    with Pool(3) as p: print("\n".join(p.map(job, [0, 1, 2])), flush=True)

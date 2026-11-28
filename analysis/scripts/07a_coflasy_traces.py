"""07a — COFLASY-C (r185) evolution traces for the benchmarks xi = (0, +A1, -A1) (A = 1, phi = 90 deg) and the tauphobic point
xi = (0.23, -0.23, 0), normal ordering, without and with V_lep. Used by script 84.
Outputs: analysis/output/traces/{asym_evolve,coflasy}_fig1_{LmLt,tauph}_NH_lep{0,1}.dat (copied from the COFLASY-C output directory)
Run: python 07a_coflasy_traces.py"""
import sys, os, shutil; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coflasy_driver as cd
CFG = {"LmLt_NH": ((0.0, 0.675831, -0.675831), "NH"), "tauph_NH": ((0.23, -0.23, 0.0), "NH")}
dst = os.path.join(os.path.dirname(__file__), "..", "output", "traces"); os.makedirs(dst, exist_ok=True)
for name, (xi, H) in CFG.items():
    for lep in (0, 1):
        fn = f"fig1_{name}_lep{lep}"
        r = cd.run(xi, H, lep, 1.0, fname=fn)
        print(fn, r.get("xie"), r.get("Neff"))
        for pre in ("asym_evolve_", "coflasy_"):
            src = f"{cd.BASE}/output/{pre}{fn}.dat"
            if os.path.exists(src):
                shutil.copy(src, os.path.join(dst, f"{pre}{fn}.dat"))

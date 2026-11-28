"""70 — Circles of Letter Fig. 2(a) without V_lep: momentum-resolved code with full collisions (N = 40) at xi_mu < 0.
Points: the xi_mu values of the full-transport grid of Froustey & Pitrou (src/nevo_grid.py) plus fill points. Runs stop at T_cm = 1.5 MeV,
where xi_e is read for all points of Fig. 2(a); otherwise as script 31 (run_job).
Output: analysis/output/31_fullcoll/new_ximu<x>_lep0_x1.json
Run: python 70_fig2a_offA_points.py   (one worker)"""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s31", os.path.join(HERE, "31_fullcoll_benchmarks.py")); s31 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s31)
CFG = dict(Tend=1.5, xmu=[-0.921, -1.032, -1.237, -1.509, -0.143, -0.421, -0.682, -0.2, -0.35, -0.48, -1.137, -1.332, -1.423, -1.592])
s31.CONFIG["Tend"] = CFG["Tend"]
for x in CFG["xmu"]:
    job = dict(tag=s31.tagf("new", x, 0), kind="new", xmu=x, lep=0, Tend=CFG["Tend"])
    print(s31.run_job(job), flush=True)

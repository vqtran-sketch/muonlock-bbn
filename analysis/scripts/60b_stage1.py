"""60b — Stage 1 of script 60 alone (state of the momentum-resolved code at T_start and the reference on the same grid).
Run: python 60b_stage1.py TAG XIMU T_START [key=value ...]   (same keys and OUTDIR as 60_fullqke_run.py)"""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r60", os.path.join(HERE, "60_fullqke_run.py")); r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
tag, ximu, Tst, cfg = r.parse(sys.argv)
outd = os.environ.get("OUTDIR", os.path.join(HERE, "..", "output", "60_fullqke")); os.makedirs(outd, exist_ok=True)
r.stage1(os.path.join(outd, tag + "_init.npz"), ximu, Tst, cfg); print(f"stage 1 done {tag}", flush=True)

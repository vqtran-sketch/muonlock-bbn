"""12b — Valley bisection at A = 0.75 (normal ordering), with brackets from the A = 0.5 and A = 1 zeros of script 12.
Output: analysis/output/12b_valleys_A075.txt
Run: python 12b_valleys_A075.py"""
import sys, os, importlib.util
sys.path.insert(0, os.path.dirname(__file__))
spec = importlib.util.spec_from_file_location("v", os.path.join(os.path.dirname(__file__), "12_valleys_rev1.py")); v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
import numpy as np
from concurrent.futures import ThreadPoolExecutor
BR = {"full": [(150, 165), (330, 345)], "off": [(85, 95), (140, 155), (265, 275), (320, 335)]}
def task(t):
    case, (a, b) = t; A = 0.75
    fa = v.run(case, A, a)[0]; fb = v.run(case, A, b)[0]
    if np.sign(fa) == np.sign(fb): return f"{case} A=0.75 bracket [{a},{b}] no sign change (xi_e {fa:+.4f}, {fb:+.4f})"
    r = v.bisect(case, A, a, b, fa)
    if r is None: return f"{case} A=0.75 bracket [{a},{b}] FAILED"
    m, (xe, Ne, Yp) = r; d = v.chi2(Yp, Ne, xe, case) - v.cref(case)
    return f"{case} A=0.75 phi*={m:7.2f} xi_e={xe:+.4f} Neff={Ne:.4f} Yp={Yp:.4f} dchi2={d:6.2f} {'ALLOWED' if d < 5.99 else 'excluded'}"
tasks = [(c, br) for c in BR for br in BR[c]]
with ThreadPoolExecutor(3) as ex:
    out = list(ex.map(task, tasks))
open(os.path.join(v.B, "output/12b_valleys_A075.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

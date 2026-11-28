"""76 — Effect of the baryonic term sqrt2 G_F n_p in V_lep on xi_e at BBN near the two bounds along L_mu - L_tau (normal ordering).
COFLASY-C r187z (as script 53), V_lep on, with (COFLASY_NP=1) and without (NP=0) the baryonic term.
Output: analysis/output/76_baryon_term_bounds.txt
Run: python 76_baryon_term_bounds.py"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ.update(COFLASY_BASE=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"), COFLASY_FIX_DZNU="1", COFLASY_FIX_ZNU="1")
import coflasy_driver as cd
from concurrent.futures import ThreadPoolExecutor
CFG = dict(points=(0.035, -0.065, 0.68), timeout=3600, out=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "76_baryon_term_bounds.txt"))
jobs = [(x, np_) for x in CFG["points"] for np_ in (1, 0)]
def one(j):
    x, np_ = j; r = cd.run((0.0, x, -x), "NH", 1, 1.0, timeout=CFG["timeout"], np_=np_); return x, np_, r.get("xie"), r.get("sec")
with ThreadPoolExecutor(3) as ex:
    res = list(ex.map(one, jobs))
with open(CFG["out"], "w") as fo:
    fo.write("# xi_mu  np  xi_e(BBN)  sec\n")
    for x, np_, xe, s in res: fo.write(f"{x:+.4f} {np_} {xe:+.6f} {s:.0f}\n")
for x in CFG["points"]:
    a = [r for r in res if r[0] == x]; d = {r[1]: r[2] for r in a}
    print(f"xi_mu={x:+.3f}: with n_p {d[1]:+.5f}, without {d[0]:+.5f}, shift {(d[1]-d[0])/abs(d[0]):+.1%}")

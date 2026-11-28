"""54 — Plane and valley points recomputed with COFLASY-C r187z, with V_lep (lep 1, np 1), normal ordering.
Valley directions A = 1, phi = 152-159 and 333-339 deg, and A = 2, phi = 154-158 and 334-338 deg; generic directions A = 0.25 and 1 at
phi = 0, 40, 80, 120, 200, 240, 280, 320 deg. Each value is compared with the r185 value of the same point (from output/17_valley_largeA.txt
for the valleys and output/06_X6_plane_scan.txt for the generic points), with the same baryon switch as the stored run.
Output: analysis/output/54_plane_valley_r187.txt. Columns: A phi | xi_e r187z | xi_e r185 | same sign
Run: python 54_plane_valley_r187.py"""
import os, sys, importlib.util
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
os.environ.update(COFLASY_BASE=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"), COFLASY_FIX_DZNU="1", COFLASY_FIX_ZNU="1")   # r187z: r187 compiled with -ftrivial-auto-var-init=zero (reproducible runs)
import coflasy_driver as cd
spec = importlib.util.spec_from_file_location("ps6", os.path.join(HERE, "06_X6_plane_scan.py")); ps6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps6)
CFG = dict(pts=[(1, p) for p in list(range(152, 160)) + list(range(333, 340))] + [(2, p) for p in list(range(154, 159)) + list(range(334, 339))]
           + [(A, p) for A in (0.25, 1.0) for p in (0, 40, 80, 120, 200, 240, 280, 320)], workers=3)
def stored():
    S = {}
    for l in open(os.path.join(B, "output/24_valley_linestat.txt")):
        r = l.split()
        if r and r[0] == "1": S[(float(r[1]), float(r[2]))] = float(r[4])
    for l in open(os.path.join(B, "output/06_X6_plane_scan.txt")):
        r = l.split()
        if len(r) > 12 and r[0] == "NH" and r[1] == "1": S.setdefault((float(r[2]), float(r[3])), float(r[12]))
    return S
GEN = (0, 40, 80, 120, 200, 240, 280, 320)   # generic plane points: np_=0 as script 06; valley points: np_=1 as script 17
def job(a):
    A, p = a; r = cd.run(ps6.xis(A, p), "NH", 1, 1.0, np_=(0 if p in GEN else 1), timeout=1800); return A, p, (r["xie"] if r["ok"] else float("nan"))
if __name__ == "__main__":
    S = stored()
    with ThreadPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(job, CFG["pts"]))
    out = ["# " + __doc__.splitlines()[0], "# A phi | xi_e r187z | xi_e r185 stored | same sign"]
    for A, p, x in res:
        s = S.get((float(A), float(p)), float("nan"))
        out.append(f"{A:g} {p} | {x:+.5f} | {s:+.5f} | {'' if s != s else ('yes' if x * s > 0 else 'NO')}")
    open(os.path.join(B, "output/54_plane_valley_r187.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

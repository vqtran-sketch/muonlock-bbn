"""80 — Full-matrix code (code C, self-interaction scaled by musc) through the level crossing, 6 -> 3 MeV, against the
momentum-resolved code with full collisions and the physical self-interaction (option A) on the same grid.
Inputs: output/60_crossing/60_fullqke/<cid>.txt (rows of script 60) and <cid>_init.npz (reference trajectory refT, refdnavg).
xi_e is the mass-basis (oscillation-averaged) read-out, xi = 6 dn/T^3 + O(xi^3), the same in both codes.
Output: analysis/output/80_crossing_codeC_vs_sync.txt
Run: python 80_crossing_codeC_vs_sync.py"""
import os, glob, numpy as np
B = os.path.dirname(os.path.abspath(__file__)) + "/.."
D = os.path.join(B, "output/60_crossing/60_fullqke")
CFG = dict(Tlist=[6.0, 5.5, 5.0, 4.5, 4.0, 3.5, 3.0])
def xi(dn): return 6 * dn   # leading order; the cubic term is < 1e-4 relative here
out = ["# " + __doc__.splitlines()[0], "# cid | xi_e code C (A: option A) at T = " + ", ".join(f"{t:g}" for t in CFG["Tlist"]) + " MeV | max desync"]
for f in sorted(glob.glob(os.path.join(D, "x6_*.txt"))):
    cid = os.path.basename(f)[:-4]; d = np.loadtxt(f, ndmin=2); z = np.load(os.path.join(D, cid + "_init.npz"))
    T, xc = d[:, 0], d[:, 7]; rT, rx = z["refT"], xi(z["refdnavg"][:, 0])
    oc = np.argsort(T); orr = np.argsort(rT)
    c = [np.interp(t, T[oc], xc[oc]) for t in CFG["Tlist"]]; a = [np.interp(t, rT[orr], rx[orr]) for t in CFG["Tlist"]]
    out.append(f"{cid:22s} C: " + " ".join(f"{v:+.5f}" for v in c) + f" | desync max {d[:, 9].max():.1e}")
    out.append(f"{'':22s} A: " + " ".join(f"{v:+.5f}" for v in a))
    out.append(f"{'':22s} C/A: " + " ".join(f"{(u / w if abs(w) > 1e-6 else np.nan):6.3f}" for u, w in zip(c, a)))
open(os.path.join(B, "output/80_crossing_codeC_vs_sync.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

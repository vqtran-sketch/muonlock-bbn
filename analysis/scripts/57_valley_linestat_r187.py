"""57 — Status of the valley directions with COFLASY-C r187z values (output/54_plane_valley_r187.txt) in the statistic of script 24.
Line-bound likelihood, 1 dof, Delta chi2 = 3.84; sig_xi with and without the code difference; criteria of Domcke et al.
N_eff from the r185 run of the same point (output/17_valley_largeA.txt; Delta N_eff <= 0.09 at these points, and the build changes N_eff by
less than 0.002); Y_p(COFLASY) from the linear formula, as for the other code. Momentum-resolved values from output/sfqke/R5_*.json.
Output: analysis/output/57_valley_linestat_r187.txt
Run: python 57_valley_linestat_r187.py"""
import os, importlib.util, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location("s24", os.path.join(HERE, "24_valley_linestat.py"))
src = open(os.path.join(HERE, "24_valley_linestat.py")).read().split("out = [f\"# chi2_min")[0]
ns = {"__file__": os.path.join(HERE, "24_valley_linestat.py")}; exec(src, ns)
CFG, chi2, Yp_of, cmin, cof, sf = ns["CFG"], ns["chi2"], ns["Yp_of"], ns["cmin"], ns["cof"], ns["sf"]
new = {}
for l in open(os.path.join(B, "output/54_plane_valley_r187.txt")):
    if l.startswith("#"): continue
    t = l.replace("|", " ").split(); new[(1, float(t[0]), float(t[1]))] = float(t[2])
out = ["# " + __doc__.splitlines()[0], f"# chi2_min = {cmin:.4f}; lep A phi | xi_COF(r187z) [r185] xi_sf | dchi2 COF sf incl. code diff -> | dchi2 without code diff -> | Domcke | dNeff"]
cnt = {}
for k in sorted(new):
    if k not in sf or k not in cof: continue
    xc, xs, Ne = new[k], sf[k], cof[k]["Ne"]; lep = 1; res = []
    for incl in (True, False):
        row = []
        for xe in (xc, xs):
            s = np.sqrt((abs(xc - xs) if incl else 0.0)**2 + (CFG["coll"] * xe)**2 + (CFG["build"][lep] * xe)**2)
            row.append(chi2(Yp_of(xe, Ne), Ne, s) - cmin)
        res.append(row)
    dN = Ne - CFG["base"][1]
    dom = ["Y" if (CFG["dom"][0] < x < CFG["dom"][1] and dN < CFG["dNeff_max"]) else "n" for x in (xc, xs)]
    ok = ["Y" if d < CFG["dchi2"] else "n" for d in res[0]]; ok2 = ["Y" if d < CFG["dchi2"] else "n" for d in res[1]]
    out.append(f"1 {k[1]:g} {k[2]:.0f} | {xc:+.4f} [{cof[k]['xe']:+.4f}] {xs:+.4f} | {res[0][0]:5.2f} {res[0][1]:5.2f} -> {''.join(ok)} | {res[1][0]:5.2f} {res[1][1]:5.2f} -> {''.join(ok2)} | {''.join(dom)} | {dN:.3f}")
    z = cnt.setdefault(k[1], [0, 0, 0, 0]); z[0] += 1; z[1] += ok == ["Y", "Y"]; z[2] += ok2 == ["Y", "Y"]; z[3] += dom == ["Y", "Y"]
out.append("# counts per A: n, allowed by both codes incl. code diff, allowed by both without code diff, Domcke allowed by both")
out += [f"# A={a:g}: {v}" for a, v in sorted(cnt.items())]
open(os.path.join(B, "output/57_valley_linestat_r187.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

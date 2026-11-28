"""24 — Status of the shifted valley directions with the statistic of the line bounds (script 06g). Also a helper for script 57.
Per direction (A, phi) and per code (COFLASY-C runs of script 17; momentum-resolved runs output/sfqke/R5_*.json):
  chi2 = (Y_p - 0.2458)^2 / (0.0013^2 + 0.00017^2 + (0.237 sig_xi)^2) + ((N_eff - 3.01)/0.11)^2,
  sig_xi = |xi_COF - xi_sf| (+) 0.14 |xi_e| (collision rates) (+) r |xi_e| (reproducibility, r = 0.02 with V_lep and 0.15 without),
  N_eff from the COFLASY-C run, Y_p(momentum-resolved) = Y_SBBN - 0.237 xi_e + 0.013 (N_eff - 3.044).
  Allowed if chi2 - chi2_min < 3.84, chi2_min = global minimum over xi_e at standard N_eff (0.096, as in script 22).
  Variant 'noth': without the code-difference term.
Criteria of Domcke et al.: -0.040 < xi_e < 0.042 and Delta N_eff = N_eff - 3.044 < 0.23.
Inputs: output/17_valley_largeA.txt, output/sfqke/R5_*.json. Output: analysis/output/24_valley_linestat.txt
Run: python 24_valley_linestat.py"""
import os, re, json, glob, numpy as np
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = dict(Yp=0.2458, sLBT=0.0013, sth=0.00017, slope=0.237, Neff=3.01, sNeff=0.11, base=(0.2470283, 3.04407), dYdN=0.013, dchi2=3.84,
           coll=0.14, build={1: 0.02, 0: 0.15}, dom=(-0.040, 0.042), dNeff_max=0.23)
def Yp_of(xe, Ne): return CFG["base"][0] - CFG["slope"] * xe + CFG["dYdN"] * (Ne - CFG["base"][1])
def chi2(Yp, Ne, s):
    return (Yp - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * s)**2) + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2
xg = np.linspace(-0.05, 0.05, 20001)
cmin = min(chi2(Yp_of(x, CFG["base"][1]), CFG["base"][1], 0.0) for x in xg)
cof, sf = {}, {}
for l in open(os.path.join(B, "output/17_valley_largeA.txt")):
    if l.startswith("#"): continue
    s = l.split(); cof[(int(s[1]), float(s[2]), float(s[3]))] = dict(Ne=float(s[10]), Yp=float(s[11]), xe=float(s[12]))
for f in glob.glob(os.path.join(B, "output/sfqke/R5_*.json")):
    m = re.search(r"R5_A([\d.]+)_phi([\d.]+)_NH_(full|off)\.json", f)
    if not m: continue
    d = json.load(open(f)); xe = d.get("xie_end", d.get("xie"))
    if xe is not None: sf[(1 if m.group(3) == "full" else 0, float(m.group(1)), float(m.group(2)))] = float(xe)
out = [f"# chi2_min = {cmin:.4f}; columns: lep A phi | xi_COF xi_sf | dchi2 COF, sf (line-bound sigma incl. code diff) -> Y/n | dchi2 without code diff | Domcke (xi and dNeff) COF/sf | dNeff"]
cnt = {}
for k in sorted(sf):
    if k not in cof or not np.isfinite(cof[k]["xe"]): continue
    lep = k[0]; c = cof[k]; xc, xs, Ne = c["xe"], sf[k], c["Ne"]
    res = []
    for incl in (True, False):
        row = []
        for code, xe, Yp in (("cof", xc, c["Yp"]), ("sf", xs, Yp_of(xs, Ne))):
            s = np.sqrt((abs(xc - xs) if incl else 0.0)**2 + (CFG["coll"] * xe)**2 + (CFG["build"][lep] * xe)**2)
            row.append(chi2(Yp, Ne, s) - cmin)
        res.append(row)
    dN = Ne - CFG["base"][1]
    dom = ["Y" if (CFG["dom"][0] < x < CFG["dom"][1] and dN < CFG["dNeff_max"]) else "n" for x in (xc, xs)]
    ok = ["Y" if d < CFG["dchi2"] else "n" for d in res[0]]
    out.append(f"{lep} {k[1]:g} {k[2]:.1f} | {xc:+.4f} {xs:+.4f} | {res[0][0]:5.2f} {res[0][1]:5.2f} -> {''.join(ok)} | {res[1][0]:5.2f} {res[1][1]:5.2f} | {''.join(dom)} | {dN:.3f}")
    z = cnt.setdefault((lep, k[1]), [0, 0, 0, 0]); z[0] += 1; z[1] += ok == ["Y", "Y"]; z[2] += dom == ["Y", "Y"]; z[3] += (ok == ["Y", "Y"] and dom == ["Y", "Y"])
out.append("# counts (lep, A): n_points, allowed by both codes (line-bound LBT), allowed by both codes (Domcke), allowed by both codes under both")
out += [f"# {k}: {v}" for k, v in sorted(cnt.items())]
open(os.path.join(B, "output/24_valley_linestat.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

"""06g — Helium and N_eff bounds along L_mu - L_tau (SM Table SIV, Letter bounds).
Likelihood per point: chi2 = (Y_p - 0.2458)^2/sY^2 + (N_eff - 3.01)^2/0.11^2, with
  sY^2 = 0.0013^2 (LBT, Aver et al. arXiv:2601.22238) + 0.00017^2 (PRIMAT theory, Pitrou et al. arXiv:1801.08023) + (0.237 sig_xi)^2,
  sig_xi = |xi_COF - xi_sf| (+) 0.15|xi_e| (collision rates scaled by 0.8 and 1.25) (+) 0.02|xi_e| (reproducibility) (+) floor,
  floor = 0 (NH), 0.01 (IH, phase sensitivity). N_eff from CMB and BAO without abundances (Goldstein & Hill, arXiv:2603.13226).
xi_COF: momentum-averaged line scan; xi_sf: momentum-resolved runs (output/sfqke/R1_*.json), both read at T_cm = 1.5 MeV.
Both signs share A = 0, and chi2 is taken relative to the minimum over the whole line. Bound: 95% CL, Delta chi2 = 3.84 along each
half-line. Baryon density fixed in both codes. Also gives the criteria of Domcke et al. (-0.040 < xi_e < 0.042, dN_eff < 0.23).
The quoted bounds use the final line scan: python 06g_bounds_rev2.py output/53_line_r187.txt output/06g_bounds_r187.txt
Run: python 06g_bounds_rev2.py [line file] [output file]   (defaults: output/06f_line_rev1.txt, output/06g_bounds_rev2.txt)"""
import os, glob, json, numpy as np
B = os.path.join(os.path.dirname(__file__), "..")
CFG = dict(Yp=0.2458, sLBT=0.0013, sth=0.00017, slope=0.237, Neff=3.01, sNeff=0.11, dchi2=3.84, coll=None, build={'full': 0.02, 'off': 0.15},
           floor={"NH": 0.0, "IH": 0.01}, Neff0={"NH": 3.04407, "IH": 3.04424}, base={"NH": (0.2470283, 3.04407), "IH": (0.24703558, 3.04424)})
import sys   # optional argv[1] = line file, argv[2] = output file
LINE = sys.argv[1] if len(sys.argv) > 1 else "output/06f_line_rev1.txt"; OUT = sys.argv[2] if len(sys.argv) > 2 else "output/06g_bounds_rev2.txt"
rows = [l.split() for l in open(os.path.join(B, LINE)) if not l.startswith("#") and (len(l.split()) < 14 or l.split()[13] == "0")]
sf = {}
for pat, keep in (("R1_LmLt_A*_phi*_*_off.json", "off"), ("R2_LmLt_A*_phi*_*_full.json", "full")):
    for f in glob.glob(os.path.join(B, "output/sfqke", pat)):
        t = os.path.basename(f)[:-5].split("_")
        if len(t) != 6: continue
        A = float(t[2][1:]); ph = int(t[3][3:]); H = t[4]
        sf[(keep, H, ph, A)] = json.load(open(f))["xie_1p5"]
def _x(tag):
    p = os.path.join(B, "output/sfqke", tag + ".json"); return json.load(open(p))["xie_end"] if os.path.exists(p) else None
cs = []
for nom, a, b in (("C_LmLt_A1_NH_lep1_N8", "D_LmLt_A1_NH_lep1_N8_coll0.8", "D_LmLt_A1_NH_lep1_N8_coll1.25"),
                  ("R2_LmLt_A0.1_phi90_NH_full", "R2X_LmLt_A0.1_phi90_NH_full_coll0.8", "R2X_LmLt_A0.1_phi90_NH_full_coll1.25"),
                  ("R2_LmLt_A0.1_phi270_NH_full", "R2X_LmLt_A0.1_phi270_NH_full_coll0.8", "R2X_LmLt_A0.1_phi270_NH_full_coll1.25")):
    x0, x1, x2 = _x(nom), _x(a), _x(b)
    if None not in (x0, x1, x2): cs.append(max(abs(x1 / x0 - 1), abs(x2 / x0 - 1)))
CFG["coll"] = max(cs) if cs else 0.15
print("collision fractional error used:", round(CFG["coll"], 3), "from", [round(c, 3) for c in cs])
def sig_code(case, H, ph, A, xc):
    pts = sorted((a, v) for (c, h, p, a), v in sf.items() if c == case and h == H and p == ph)
    if not pts: return np.nan
    As = np.array([p[0] for p in pts]); d = np.array([abs(xc_of(case, H, ph, a) - v) for a, v in pts])
    if A <= As[0]: return d[0] * A / As[0]
    if A >= As[-1]: return d[-1] * A / As[-1]
    return np.interp(np.log(A), np.log(As), d)
def xc_of(case, H, ph, A):
    for r in rows:
        if r[0] == case and r[1] == H and int(r[3]) == ph and abs(float(r[2]) - A) < 1e-9 and r[12] != "nan": return float(r[12])
    # interpolate
    pts = sorted((float(r[2]), float(r[12])) for r in rows if r[0] == case and r[1] == H and int(r[3]) == ph and r[12] != "nan")
    a, v = np.array(pts).T; return np.interp(A, a, v)
out = ["# " + __doc__.splitlines()[0], "# line data: " + LINE]
def bound(pts, ok):
    prev = None
    for A, xm, g in pts:
        if g < 0:
            if prev is None: return 0.0, 0.0
            A0, x0, g0 = prev; f = g0 / (g0 - g); return A0 + f * (A - A0), abs(x0 + f * (xm - x0))
        prev = (A, xm, g)
    return np.inf, abs(pts[-1][1])
for H in ("NH", "IH"):
    for case in ("off", "full"):
        allc = {}
        for mode in ("noth", "th", "cons"):
            vals = []
            for ph in (90, 270):
                for r in rows:
                    if r[0] == case and r[1] == H and int(r[3]) == ph and r[11] != "nan":
                        A, xe, Yp, Ne = float(r[2]), float(r[12]), float(r[11]), float(r[10]); s_ = 0.0
                        if mode == "cons": s_ = 0.016
                        if mode == "th":
                            sc = sig_code(case, H, ph, A, xe); sc = 0.0 if np.isnan(sc) else sc
                            s_ = np.sqrt(sc**2 + (CFG["coll"] * xe)**2 + (CFG["build"][case] * xe)**2 + CFG["floor"][H]**2)
                        vals.append((Yp - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * s_)**2) + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2)
            allc[mode] = min(vals)
        for ph in (90, 270):
            R = sorted([(float(r[2]), float(r[5]), float(r[12]), float(r[11]), float(r[10])) for r in rows
                        if r[0] == case and r[1] == H and int(r[3]) == ph and r[11] != "nan"])
            res = {}
            for mode in ("noth", "th", "cons"):
                ch = [((CFG["base"][H][0] - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2) + ((CFG["base"][H][1] - CFG["Neff"]) / CFG["sNeff"])**2)]
                for A, xm, xe, Yp, Ne in R:
                    s = 0.0
                    if mode == "cons": s = 0.016          # Domcke+ generic momentum-averaging error on xi_e (conservative variant)
                    if mode == "th":
                        sc = sig_code(case, H, ph, A, xe); sc = 0.0 if np.isnan(sc) else sc
                        s = np.sqrt(sc**2 + (CFG["coll"] * xe)**2 + (CFG["build"][case] * xe)**2 + CFG["floor"][H]**2)
                    sY2 = CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * s)**2
                    ch.append((Yp - CFG["Yp"])**2 / sY2 + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2)
                ch = np.array(ch); cmin = min(ch.min(), allc[mode])
                pts = [(0.0, 0.0, CFG["dchi2"] - (ch[0] - cmin))] + [(R[k][0], R[k][1], CFG["dchi2"] - (ch[k + 1] - cmin)) for k in range(len(R))]
                res[mode] = bound(pts, None)
                isl = [R[k][0] for k in range(len(R)) if R[k][0] > res[mode][0] and ch[k + 1] - cmin < CFG["dchi2"]]
                res[mode + "_isl"] = isl
            pD = [(0.0, 0.0, 1.0)] + [(A, xm, min(xe + 0.040, 0.042 - xe, 0.23 - (Ne - CFG["Neff0"][H]))) for A, xm, xe, Yp, Ne in R]
            res["dom"] = bound(pD, None)
            fb = lambda r: (f"none up to {r[1]:.3f}" if np.isinf(r[0]) else f"{r[1]:.3f}")   # no crossing of the threshold means no bound
            out.append(f"{H} {case:4s} xi_mu{'>' if ph == 90 else '<'}0: |xi_mu| < {fb(res['noth'])} (no th) | {fb(res['th'])} (with th)"
                       f"{' islands ' + str(res['th_isl']) if res['th_isl'] else ''} | conservative sig_xi=0.016: {fb(res['cons'])}{' (islands)' if res['cons_isl'] else ''} | Domcke criteria {fb(res['dom'])}")
open(os.path.join(B, OUT), "w").write("\n".join(out) + "\n"); print("\n".join(out))

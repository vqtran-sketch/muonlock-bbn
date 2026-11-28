"""26 — Statistical variants of the L_mu - L_tau bounds (SM Table SIV).
Reuses the data, error model and bound finder of script 06g (first part of its source) and adds:
  th      : as 06g (code difference + 14% collision + reproducibility in sig_xi, Gaussian chi2 without normalization), a reproduction check
  th_marg : sig_xi as a marginalized Gaussian prediction error, -2 ln L = chi2 + ln(sY^2/sY0^2), sY0^2 = LBT + PRIMAT
  cof     : momentum-averaged code alone, without the code-difference term
  sf      : momentum-resolved code alone at its computed amplitudes, Y_p = Y_p^COF - 0.237 (xi_sf - xi_COF), sig_xi as in 'cof'
All: N_eff from COFLASY-C at each point, 1 dof, Delta(-2 ln L) = 3.84 relative to the global minimum over the line (A = 0 included).
The quoted variants use the final line scan: python 26_bounds_stat_variants.py output/53_line_r187.txt output/26_bounds_stat_variants_r187.txt
Run: python 26_bounds_stat_variants.py [line file] [output file]"""
import os, numpy as np
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(os.path.join(B, "scripts/06g_bounds_rev2.py")).read()
ns = {"__file__": os.path.join(B, "scripts/06g_bounds_rev2.py")}
exec(src.split("for H in (\"NH\", \"IH\"):")[0], ns)
CFG, rows, sf, sig_code, bound = ns["CFG"], ns["rows"], ns["sf"], ns["sig_code"], ns["bound"]
sY0 = CFG["sLBT"]**2 + CFG["sth"]**2
def m2lnL(Yp, Ne, s, marg):
    sY2 = sY0 + (CFG["slope"] * s)**2
    return (Yp - CFG["Yp"])**2 / sY2 + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2 + (np.log(sY2 / sY0) if marg else 0.0)
def pts_for(case, H, ph, mode):
    R = sorted([(float(r[2]), float(r[5]), float(r[12]), float(r[11]), float(r[10])) for r in rows
                if r[0] == case and r[1] == H and int(r[3]) == ph and r[11] != "nan"])
    out = []
    for A, xm, xe, Yp, Ne in R:
        own = np.hypot(CFG["coll"] * xe, CFG["build"][case] * xe)
        if mode in ("th", "th_marg"):
            sc = sig_code(case, H, ph, A, xe); sc = 0.0 if np.isnan(sc) else sc
            out.append((A, xm, Yp, Ne, np.hypot(sc, own)))
        elif mode == "cof":
            out.append((A, xm, Yp, Ne, own))
        elif mode == "sf":
            v = sf.get((case, H, ph, A))
            if v is None: continue
            out.append((A, xm, Yp - CFG["slope"] * (v - xe), Ne, np.hypot(CFG["coll"] * v, CFG["build"][case] * v)))
    return out
res_lines = ["# " + __doc__.splitlines()[0], "# line data: " + ns["LINE"], "# H case sign | |xi_mu| bound: th | th_marg | cof | sf   (06g 'with th' for comparison in the first column)"]
for H in ("NH",):
    for case in ("off", "full"):
        b = {}
        for mode in ("th", "th_marg", "cof", "sf"):
            marg = mode == "th_marg"
            P = {ph: pts_for(case, H, ph, mode) for ph in (90, 270)}
            base = m2lnL(CFG["base"][H][0], CFG["base"][H][1], 0.0, False)
            cmin = min([base] + [m2lnL(Yp, Ne, s, marg) for ph in P for A, xm, Yp, Ne, s in P[ph]])
            for ph in (90, 270):
                pts = [(0.0, 0.0, CFG["dchi2"] - (base - cmin))] + [(A, xm, CFG["dchi2"] - (m2lnL(Yp, Ne, s, marg) - cmin)) for A, xm, Yp, Ne, s in P[ph]]
                bb = bound(pts, None); b[(mode, ph)] = (">" if np.isinf(bb[0]) else "") + f"{bb[1]:.3f}"  # ">" = no crossing within the sampled range
        for ph in (90, 270):
            res_lines.append(f"{H} {case:4s} xi_mu{'>' if ph == 90 else '<'}0 | " + " | ".join(b[(m, ph)] for m in ("th", "th_marg", "cof", "sf")))
import sys   # argv[1] = line file passed to the 06g part; argv[2] = output file
open(os.path.join(B, sys.argv[2] if len(sys.argv) > 2 else "output/26_bounds_stat_variants.txt"), "w").write("\n".join(res_lines) + "\n"); print("\n".join(res_lines))

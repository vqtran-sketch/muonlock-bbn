"""09b — Tauphobic benchmark xi = (0.23, -0.23, 0): COFLASY-C without and with V_lep, and the momentum-resolved code with V_lep.
Output: analysis/output/09b_tauph_rev1.txt
Run: python 09b_tauph_rev1.py"""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coflasy_driver as cd, sfqke
TP = (0.23, -0.23, 0.0); out = []
for H in ("NH", "IH"):
    for case, (lep, np_) in (("off", (0, 0)), ("full", (1, 1))):
        r = cd.run(TP, H, lep, np_=np_); out.append(f"COFLASY {H} {case} xie={r['xie']:+.4f} Yp={r['Yp']:.4f} Neff={r['Neff']:.4f}")
        print(out[-1], flush=True)
    tab = sfqke.thermo_table(); m = sfqke.SFQKE(H, N=8, lep=1.0, table=tab, bary=1.0)
    rr = m.run(TP, Tend=0.8, c_osc=0.0025); out.append(f"sfqke {H} full xie={sfqke.xi_from_dn(rr['dnavg'][-1][0]):+.4f}"); print(out[-1], flush=True)
open(os.path.join(os.path.dirname(__file__), "..", "output", "09b_tauph_rev1.txt"), "w").write("\n".join(out) + "\n")

"""10 — SM Fig. S3: allowed directions in the plane of zero total lepton number, normal ordering, without and with V_lep.
Parametrization of Domcke et al. (arXiv:2502.14960): amplitude A radial, angle phi. Criterion: 95% CL for two parameters, Delta chi2 < 5.99
relative to the global minimum of each case. chi2 from LBT Y_p (+ PRIMAT theory + 0.237 sig_xi) and N_eff = 3.01 +- 0.11, with
sig_xi = |xi_e| sqrt(0.14^2 + r^2 + 0.10^2), r = 2% with V_lep and 15% without (reproducibility).
The zeros of xi_e^BBN from scripts 12 and 12b are overlaid. With V_lep they are shown only for A <= 0.75; at A >= 1 they are not determined.
Inputs: output/06h_plane_rev1.txt (lep column: 0 = without, 1 = with V_lep), output/12_valleys_rev1.txt, output/12b_valleys_A075.txt
Outputs: analysis/plots/10_fig3_plane.{pdf,png}, analysis/output/10_plane_summary.txt
Run: python 10_fig3_plane.py"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import paper_plotstyle as ps
ps.apply(); B = os.path.join(os.path.dirname(__file__), "..")
CFG = dict(Yp=0.2458, sLBT=0.0013, sth=0.00017, slope=0.237, Neff=3.01, sNeff=0.11, dchi2=5.99, base=(0.2470283, 3.04407), floor=0.003)
rows = [l.split() for l in open(os.path.join(B, "output/06h_plane_rev1.txt")) if not l.startswith("#") and l.split()[0] == "NH"]
def chi2(Yp, Ne, xe, lep=1):
    s = abs(xe) * np.sqrt(0.14**2 + (0.02 if lep == 1 else 0.15)**2 + 0.10**2)     # same statistic as scripts 06g and 12
    return (Yp - CFG["Yp"])**2 / (CFG["sLBT"]**2 + CFG["sth"]**2 + (CFG["slope"] * s)**2) + ((Ne - CFG["Neff"]) / CFG["sNeff"])**2
c0 = chi2(*CFG["base"], 0.0)
cmin = {lep: min([c0] + [chi2(float(r[11]), float(r[10]), float(r[12]), lep) for r in rows if int(r[1]) == lep and r[11] != "nan"]) for lep in (0, 1)}   # global minimum
As = sorted(set(float(r[2]) for r in rows)); phis = sorted(set(int(float(r[3])) for r in rows))
cmap = ListedColormap(["#1baf7a", "#f4c7cf", "0.8"])
fig, axs = plt.subplots(1, 2, figsize=(ps.W1, 2.2), subplot_kw=dict(projection="polar"))
summ = []
for ax, lep, lab in ((axs[0], 0, "(a) without"), (axs[1], 1, r"(b) with $V_{\rm lep}$")):
    G = np.full((len(As), len(phis)), np.nan)
    for r in rows:
        if int(r[1]) != lep: continue
        k, l = As.index(float(r[2])), phis.index(int(float(r[3])))
        G[k, l] = 2 if r[11] == "nan" else (0 if chi2(float(r[11]), float(r[10]), float(r[12]), lep) - cmin[lep] < CFG["dchi2"] else 1)
    edges = np.concatenate([[0], [np.sqrt(As[i] * As[i + 1]) for i in range(len(As) - 1)], [As[-1] * 1.3]])
    rr = np.zeros_like(edges); rr[1:] = np.log10(edges[1:] / 0.03)
    dphi = np.radians(phis[1] - phis[0]); th = np.radians(np.array(phis)) - dphi / 2; th = np.append(th, th[-1] + dphi)
    ax.pcolormesh(th, rr, np.ma.masked_invalid(G), cmap=cmap, vmin=-0.5, vmax=2.5, shading="flat")
    ax.set_rticks(np.log10(np.array([0.1, 1.0, 2.5]) / 0.03)); ax.set_yticklabels(["0.1", "1", "2.5"], fontsize=5.5); ax.set_rlim(0, np.log10(2.9 / 0.03))
    ax.set_thetagrids([0, 90, 135, 270, 315], [r"$0^\circ$", r"$90^\circ$", r"$135^\circ$", r"$270^\circ$", r"$315^\circ$"], fontsize=5.5)
    ax.tick_params(pad=-1); ax.set_rlabel_position(22); ax.text(0.5, -0.24, lab, transform=ax.transAxes, ha="center", fontsize=7)
    # overlay the bisected zeros of xi_e^BBN (scripts 12 and 12b)
    import re
    for fn in ("output/12_valleys_rev1.txt", "output/12b_valleys_A075.txt"):
        fp = os.path.join(B, fn)
        if not os.path.exists(fp): continue
        for l in open(fp):
            m = re.match(r"(\w+) A=([\d.]+) phi\*=\s*([\d.]+) .* (ALLOWED|excluded)", l)
            if not m or (m.group(1) == "full") != (lep == 1): continue
            A = float(m.group(2)); ph = np.radians(float(m.group(3)))
            if lep == 1 and A >= 1.0: continue          # region with V_lep where the zeros are not determined
            rr_ = np.log10(A / 0.03)
            if m.group(4) == "ALLOWED": ax.plot(ph, rr_, marker="*", ms=4.5, color="k", mew=0)
            else: ax.plot(ph, rr_, marker="x", ms=3.5, color="k", mew=0.8)
    for k, A in enumerate(As):
        summ.append(f"NH lep={lep} A={A:g}: allowed {int(np.sum(G[k] == 0))}/{len(phis)}, failed {int(np.sum(G[k] == 2))}, missing {int(np.sum(np.isnan(G[k])))}")
fig.legend(handles=[Patch(color=cmap(0), label="allowed"), Patch(color=cmap(1), label="excluded"),
                    plt.Line2D([], [], ls="none", marker="*", color="k", ms=4.5, label="valley, allowed"),
                    plt.Line2D([], [], ls="none", marker="x", color="k", ms=3.5, label="valley, excluded")],
           loc="upper center", ncol=4, fontsize=5.5, handlelength=1.0, columnspacing=0.8)
fig.subplots_adjust(left=0.06, right=0.94, top=0.83, bottom=0.17, wspace=0.42)
ps.save(fig, os.path.join(B, "plots", "10_fig3_plane"))
open(os.path.join(B, "output/10_plane_summary.txt"), "w").write("\n".join(summ) + "\n"); print("\n".join(summ))

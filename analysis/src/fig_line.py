"""Drawing of xi_e at BBN along L_mu - L_tau, normal ordering: Letter Fig. 2(a) (scripts/20_fig_letter.py, xi_mu < 0, the sign of the
weaker bound) and SM Fig. S1 (scripts/47_fig_sm_line.py, xi_mu > 0).
Lines: momentum-averaged COFLASY-C r187z (output/53_line_r187.txt; 'full' = with V_lep, 'off' = no charged-lepton potential), xi_e at
T_cm = 1.5 MeV. Circles: momentum-resolved code with full collision integrals (src/sfqke_fc.py; scripts 31, 33, 46, 70), xi_e at 1.5 MeV.
Squares (letter=False only): the same code without V_lep. Crosses: full transport of Froustey & Pitrou without V_lep (src/nevo_grid.py).
Gray: |xi_e| where Y_p alone leaves its 2-sigma range, Y_SBBN - 0.237 xi_e = 0.2458 -+ 2 (0.0013 (+) 0.00017) (as script 22).
Vertical lines: L_mu = 0.06 (input of Akita+) and 0.018 (Simons Observatory reach quoted there), with 28.3 L = xi + xi^3/pi^2.
letter=True: y label xi_e (positive at every plotted point for xi_mu < 0), line labels |L_mu| (production and N_eff depend only on
|L_mu|), one-column legend without the helium entries, the Y_p-alone line without shading (the full likelihood, with sigma_xi and N_eff,
is not a line in this plane), and open circles without V_lep for |xi_mu| in off_range, where the momentum-resolved code agrees with the
full transport."""
import os, glob, json
import numpy as np, matplotlib.pyplot as plt
from scipy.optimize import brentq
import paper_plotstyle as ps
import nevo_grid
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_sY = (0.0013**2 + 0.00017**2)**0.5; _d = 0.2470283 - 0.2458
EDGE = {"neg": abs((_d - 2 * _sY) / 0.237), "pos": (_d + 2 * _sY) / 0.237}
COL = {"off": ps.COL["c1"], "full": ps.COL["c2"]}
FILES = ("output/53_line_r187.txt",)   # COFLASY-C r187z
def _rows():
    return [r for fn in FILES if os.path.exists(os.path.join(B, fn)) for l in open(os.path.join(B, fn)) if not l.startswith("#")
            for r in [l.split()] if len(r) < 14 or r[13] == "0"]   # drop points with a solver warning
def optionA(sign, lep, xmin):
    pts = []
    for f in glob.glob(os.path.join(B, f"output/31_fullcoll/new_ximu{'+' if sign > 0 else '-'}*_lep{lep}_x1.json")):
        d = json.load(open(f)); jb = d["job"]
        if jb.get("N", 40) != 40 or jb.get("stepfac", 1.0) != 1.0 or abs(jb["xmu"]) < xmin: continue
        pts.append((abs(jb["xmu"]), abs(d["xie_1p5"])))
    return np.array(sorted(pts))
def draw(ax, sign, xlim=(1e-2, 2), ylim=(3e-5, 1), circle_min=0.04, off_optionA=False, nevo_xmax=1.6, legend=True, L_marks=(0.06, 0.018), label_y=3.6e-5,
         letter=False, off_range=None):
    rows = _rows(); ph = 90 if sign > 0 else 270
    for case in ("off", "full"):
        r = sorted([(abs(float(x[5])), abs(float(x[12]))) for x in rows if x[0] == case and x[1] == "NH" and int(x[3]) == ph and x[12] != "nan"])
        X, Y = np.array(r).T; ax.plot(X, np.maximum(Y, 1e-5), color=COL[case], lw=ps.LW["main"])
    P = optionA(sign, 1, circle_min)
    if len(P): ax.plot(P[:, 0], P[:, 1], "o", ms=3, mfc="none", mec=COL["full"], mew=0.8, zorder=5)
    if off_range is not None:
        Q = optionA(sign, 0, off_range[0]); Q = Q[Q[:, 0] <= off_range[1]] if len(Q) else Q
        if len(Q): ax.plot(Q[:, 0], Q[:, 1], "o", ms=3, mfc="none", mec=COL["off"], mew=0.8, zorder=5)
    if off_optionA:
        Q = optionA(sign, 0, 0.0)
        if len(Q): ax.plot(Q[:, 0], Q[:, 1], "s", ms=2.8, mfc=COL["off"], mec=COL["off"], zorder=6)
    nx, ne = nevo_grid.line(sign, nevo_xmax); ax.plot(np.abs(nx), np.abs(ne), ls="none", marker="x", ms=3.2, mew=0.8, color=COL["off"], zorder=5)
    if letter and sign > 0:   # SM Fig. S1: xi_e < 0 at every plotted point except |xi_mu| < 0.018 with V_lep,
        # where xi_e > 0 but |xi_e| lies far below both helium edges, so only the xi_e < 0 edge is drawn
        ax.axhline(EDGE["neg"], color=ps.COL["ref"], lw=ps.LW["ref"] * 1.3, ls="-.")   # no shading: the Y_p-alone line is not the exclusion
    elif letter:
        ax.axhline(EDGE["pos"], color=ps.COL["ref"], lw=ps.LW["ref"] * 1.3, ls="-.")   # no shading
    if letter:   # label just above the line at the left edge instead of a legend entry
        ax.text(0.02, EDGE["neg" if sign > 0 else "pos"] * 1.12, r"$Y_p$ (BBN) at $2\sigma$", transform=ax.get_yaxis_transform(),
                fontsize=5.6, color="0.3", ha="left", va="bottom")
    else:
        if sign > 0:   # both signs of xi_e occur for xi_mu > 0
            ax.axhspan(EDGE["neg"], 10, color="0.93", lw=0, zorder=-2); ax.axhline(EDGE["neg"], color=ps.COL["ref"], lw=ps.LW["ref"] * 1.3, ls=":")
        ax.axhspan(EDGE["pos"], 10, color="0.84", lw=0, zorder=-1); ax.axhline(EDGE["pos"], color=ps.COL["ref"], lw=ps.LW["ref"] * 1.3, ls="-.")
    for L in L_marks:
        x = brentq(lambda z: z + z**3 / np.pi**2 - 28.3 * L, 0, 5); ax.axvline(x, color=ps.COL["ref"], lw=ps.LW["ref"], ls="-", zorder=0)
        ax.text(x / 1.04, label_y, (rf"$|L_\mu|={L:g}$" if letter else rf"$L_\mu={L:g}$"), rotation=90, va="bottom", ha="right", fontsize=5.5, color="0.35")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel(r"initial $|\xi_{\nu_\mu}|$")   # initial degeneracies, defined through L_alpha
    ax.set_ylabel(r"$\xi_{\nu_e}^{\rm BBN}$" if (letter and sign < 0) else r"$|\xi_{\nu_e}^{\rm BBN}|$")   # notation xi^BBN
    if not legend: return
    if letter:
        h = [plt.Line2D([], [], color=COL["full"], lw=ps.LW["main"], label=r"with $V_{\rm lep}$"),
             plt.Line2D([], [], color=COL["off"], lw=ps.LW["main"], label=r"without $V_{\rm lep}$"),
             plt.Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec="k", label="momentum resolved"),
             plt.Line2D([], [], ls="none", marker="x", ms=3.2, mew=0.8, color="k", label="full transport")]
        ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=5.6, ncol=1, framealpha=1, labelspacing=0.25, borderpad=0.3)
        return
    h = [plt.Line2D([], [], color=COL["full"], lw=ps.LW["main"], label=r"with $V_{\rm lep}$"),
         plt.Line2D([], [], color=COL["off"], lw=ps.LW["main"], label=r"without $V_{\rm lep}$"),
         plt.Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec="k", label="ours, momentum resolved")]
    if off_optionA: h.append(plt.Line2D([], [], ls="none", marker="s", ms=2.8, mfc="k", mec="k", label=r"ours, without $V_{\rm lep}$"))
    h.append(plt.Line2D([], [], ls="none", marker="x", ms=3.2, mew=0.8, color="k", label="full transport"))
    if sign > 0: h.append(plt.Line2D([], [], color=ps.COL["ref"], ls=":", lw=ps.LW["ref"] * 1.3, label=r"helium $2\sigma$, $\xi_{\nu_e}<0$"))
    h.append(plt.Line2D([], [], color=ps.COL["ref"], ls="-.", lw=ps.LW["ref"] * 1.3, label=r"helium $2\sigma$, $\xi_{\nu_e}>0$"))
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=5.6, ncol=2, framealpha=1, labelspacing=0.25, borderpad=0.3)

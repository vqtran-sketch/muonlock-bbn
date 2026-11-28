"""91b — SM Fig. S2: levels of the V_lep crossing for A = 1 (xi = (0, -0.6758, +0.6758)) with (a) and without (b) the e+- thermal potential.
Plot only. Data from script 91 (output/91_levels.json, output/91_levels_th0.json): eigenvalues of H_eff and its flavor-diagonal entries in
the collisionless crossing model, in units of omega = dm31/(2 * 3.15 T).
Output: analysis/plots/91b_fig_sm_levels.{pdf,png}
Run: python 91b_fig_sm_levels.py"""
import os, sys, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.ticker; import matplotlib.pyplot as plt
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(B, "src")); import paper_plotstyle as ps
CFG = dict(case="A1", files=(("91_levels.json", r"(a) with the $e^\pm$ potential"), ("91_levels_th0.json", r"(b) without it")), linthresh=0.01, ylim=(-3e2, 3e2))
ps.apply(); fig, axs = plt.subplots(2, 1, figsize=(ps.W1, 4.0), sharex=True)
col = [ps.COL["c1"], ps.COL["c2"], ps.COL["c3"]]
for ax, (fn, lab) in zip(axs, CFG["files"]):
    R = json.load(open(os.path.join(B, "output", fn)))[CFG["case"]]; T = np.array(R["T"]); E = np.array(R["eig"]); Dg = np.array(R["diag"])
    for j in range(3): ax.plot(T, E[:, j], color="0.25", lw=ps.LW["main"] * 0.8, zorder=2, label="eigenvalues" if j == 0 else None)
    for a, nm in enumerate((r"\nu_e", r"\nu_\mu", r"\nu_\tau")): ax.plot(T, Dg[:, a], ls="--", lw=ps.LW["second"], color=col[a], zorder=3, label=rf"${nm}$")
    ax.set_yscale("symlog", linthresh=CFG["linthresh"]); ax.set_ylim(*CFG["ylim"]); ax.set_ylabel(r"level$\,/\,\omega$"); ps.panel(ax, lab, "upper right")
axs[1].set_xscale("log"); axs[1].set_xlim(7, 2); axs[1].set_xticks([7, 5, 4, 3, 2]); axs[1].set_xticklabels(["7", "5", "4", "3", "2"])
axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[1].set_xlabel(r"$T$ [MeV]")
axs[0].legend(fontsize=5.5, loc="lower right", ncol=2)   # legend lower right
fig.subplots_adjust(hspace=0.08, left=0.18, right=0.97, top=0.98, bottom=0.1)
ps.save(fig, os.path.join(B, "plots", "91b_fig_sm_levels"))

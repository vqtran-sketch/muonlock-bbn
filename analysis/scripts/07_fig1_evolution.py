"""07 — Letter Fig. 1: evolution of the flavor asymmetries dn_alpha = (n - nbar)/T_cm^3 along L_mu - L_tau.
Benchmark xi = (0, -A1, +A1) at A = 1 (phi = 270 deg), normal ordering. (a) without V_lep, (b) with V_lep.
Lines: momentum-averaged COFLASY-C (r187z). Circles: momentum-resolved code with full collision integrals (src/sfqke_fc.py, N = 40).
In (a) the circles are spaced by 0.054 in ln T above 6.2 MeV and 0.012 from 6.2 to 4 MeV, and omitted below 4 MeV, where the mu-tau
oscillation is faster than the circle spacing.
Inputs (made by script 88): output/traces/asym_evolve_fig1_LmLtneg_NH_lep{0,1}.dat, output/68_fig1_optA/new_ximu-0.6758_lep{0,1}_*.json
Output: analysis/plots/07_fig1_evolution.{pdf,png}
Run: python 07_fig1_evolution.py"""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.ticker; import matplotlib.pyplot as plt
import paper_plotstyle as ps
ps.apply(); B = os.path.join(os.path.dirname(__file__), "..")
CFG = dict(a_dlnT_hi=0.054, a_Tsplit=6.2, a_dlnT_lo=0.012, a_Tmin=4.0, b_every=5, Tmin=1.45, Tmax=10.0)   # the axis starts at T = 10 MeV, where the initial degeneracies are defined
FLAV = [("e", ps.COL["c1"]), (r"\mu", ps.COL["c2"]), (r"\tau", ps.COL["c3"])]
fig, axs = plt.subplots(2, 1, figsize=(ps.W1, 3.9), sharex=True)
for ax, lep, lab in ((axs[0], 0, r"(a) without $V_{\rm lep}$"), (axs[1], 1, r"(b) with $V_{\rm lep}$")):
    d = np.loadtxt(os.path.join(B, "output/traces", f"asym_evolve_fig1_LmLtneg_NH_lep{lep}.dat"))
    T = d[:, 0]; m = (T > CFG["Tmin"]) & (T <= CFG["Tmax"])
    for a, (nm, c) in enumerate(FLAV):
        ax.plot(T[m], d[m, 1 + a], color=c, lw=ps.LW["main"] if a == 0 else ps.LW["second"], label=rf"$\nu_{nm}$", zorder=3 if a == 0 else 2)
    if lep == 0:
        j = json.load(open(os.path.join(B, "output/68_fig1_optA", "new_ximu-0.6758_lep0_x1_dense.json")))
        Tj = np.array(j["T"]); dn = np.array(j["dn"])
        tgt = np.exp(np.concatenate([np.arange(np.log(CFG["Tmax"]), np.log(CFG["a_Tsplit"]), -CFG["a_dlnT_hi"]),
                                     np.arange(np.log(CFG["a_Tsplit"]), np.log(CFG["a_Tmin"]), -CFG["a_dlnT_lo"])]))
        k = np.unique([np.argmin(abs(Tj - t)) for t in tgt])
    else:
        j = json.load(open(os.path.join(B, "output/68_fig1_optA", f"new_ximu-0.6758_lep{lep}_x1.json")))
        Tj = np.array(j["T"]); dn = np.array(j["dn"]); k = np.arange(0, len(Tj), CFG["b_every"]); k = k[(Tj[k] > CFG["Tmin"]) & (Tj[k] <= CFG["Tmax"])]
    for a, (nm, c) in enumerate(FLAV):
        ax.plot(Tj[k], dn[k, a], "o", ms=2.3, mfc="none", mec=c, mew=0.6, zorder=4)
    ax.axhline(0, color=ps.COL["ref"], lw=ps.LW["ref"])
    ax.set_ylabel(r"$(n_{\nu_\alpha}-\bar n_{\nu_\alpha})/T^3$"); ax.set_ylim(-0.135, 0.135)
    ps.panel(ax, lab, "upper right")
ax = axs[1]
ax.set_xscale("log"); ax.set_xlim(CFG["Tmax"], 1.5); ax.set_xticks([10, 7, 5, 3, 2]); ax.set_xticklabels(["10", "7", "5", "3", "2"])
ax.set_xlabel(r"$T$ [MeV]"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=1, fontsize=6)
hm = [plt.Line2D([], [], ls="none", marker="o", ms=2.3, mfc="none", mec="k", mew=0.6, label="momentum resolved"), plt.Line2D([], [], color="k", lw=ps.LW["second"], label="momentum averaged")]
axs[1].legend(handles=hm, loc="lower right", fontsize=6, ncol=1)   # legend: methods only, lower right (flavors labelled in (a))
fig.subplots_adjust(hspace=0.06, left=0.19, right=0.97, top=0.98, bottom=0.1)
ps.save(fig, os.path.join(B, "plots", "07_fig1_evolution"))

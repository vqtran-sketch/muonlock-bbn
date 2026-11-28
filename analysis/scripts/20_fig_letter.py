"""20 — Letter Fig. 2. (a) xi_e at BBN along L_mu - L_tau, xi_mu < 0, normal ordering, without (c1) and with (c2) V_lep.
Lines: COFLASY-C r187z (output/53_line_r187.txt). Circles: momentum-resolved code with full collisions (output/31_fullcoll, scripts 31, 46,
70); without V_lep only for 0.14 < |xi_mu| < 0.81, where it agrees with the full transport within 5%. Crosses: full transport of Froustey &
Pitrou without V_lep (refs/data/froustey_pitrou_2405.06509). Gray line: Y_p alone at 2 sigma. Vertical lines: |L_mu| = 0.06 (input of
Akita et al., arXiv:2507.20659) and 0.018 (reach quoted there for the Simons Observatory).
(b) sin^2 2theta at which sterile neutrinos mixing with nu_mu make up all DM, from the code of Akita et al. (output/sdm; per mass the run
with Omega/Omega_DM closest to 1, sin^2 2theta_DM = s/(Omega/Omega_DM)), at the bounds L_mu = -L_tau = 0.032 (without V_lep) and 0.0023
(with V_lep), and the flavor-universal bound 5.67e-4, all with our likelihood. X-ray: NuSTAR and INTEGRAL/SPI (src/xray_limits.py; dark:
weakest halo profile, light: spread over profiles).
Drawn with src/fig_line.py and src/fig_dm.py. Output: analysis/plots/20_fig_letter.{pdf,png}
Run: python 20_fig_letter.py"""
import sys, os, json, glob; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.ticker; import matplotlib.pyplot as plt
from scipy.optimize import brentq
import paper_plotstyle as ps
ps.apply(); B = os.path.join(os.path.dirname(__file__), "..")
# helium 2-sigma lines from Y_p alone: Y_SBBN - 0.237 xi_e = 0.2458 -+ 2 (0.0013 (+) 0.00017), inputs of script 06g
_sY = (0.0013**2 + 0.00017**2)**0.5; _d = 0.2470283 - 0.2458
CFG = dict(edge_neg=abs((_d - 2 * _sY) / 0.237), edge_pos=(_d + 2 * _sY) / 0.237, bounds_NH={"full": (0.035, 0.065), "off": (0.293, 0.835)}, g=28.3,
           L_marks={"0.06": 0.06, "0.018": 0.018}, L_label_y={"0.018": 3.6e-5, "0.06": 3.6e-5}, xlim_a=(1e-2, 2), ylim_a=(3e-5, 1), mr_min=0.04, mr_min_neg=0.04, mr_max_off=0.8, nevo_xmax=1.6, off_range=(0.14, 0.81), mrange=(5, 70), srange=(1e-16, 1e-10), a_label_y=0.01, b_legend="lower left", spi_xy=(44, 7e-13),   # mrange: from 5 keV (lower end of validity of the code of Akita et al.) to 70 keV
           # (b): color = physical case, line style = BBN statistic (solid: our likelihood, dashed: criteria of Domcke et al.), dotted = input of Akita et al.
           # universal curve drawn first, so that the coinciding curves with V_lep stay visible on top
           valley=("v_mu_on_A1_155_m*", "c2"))
COL = {"off": ps.COL["c1"], "full": ps.COL["c2"]}
xi_of_L = lambda L: brentq(lambda x: x + x**3 / np.pi**2 - CFG["g"] * L, 0, 5)   # Domcke et al. Eq. (4.1), g* = 10.75
fig, axs = plt.subplots(2, 1, figsize=(ps.W1, 4.6))
# (a) xi_mu < 0 only (both signs in SM Fig. S1, script 47); circles = momentum-resolved code with full collisions,
# crosses = full transport of Froustey & Pitrou without V_lep
import fig_line
ax = axs[0]; fig_line.draw(ax, -1, xlim=CFG["xlim_a"], ylim=CFG["ylim_a"], circle_min=CFG["mr_min_neg"], nevo_xmax=CFG["nevo_xmax"],
                                letter=True, off_range=CFG["off_range"]); ax.text(0.03, CFG["a_label_y"], "(a)", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
# (a) circles without V_lep only in off_range (0.14, 0.81), where the momentum-resolved code agrees with the full transport within 5%;
# it gives xi_e < 0 from |xi_mu| = 0.92 on (script 70). (b) m_s from 5 keV, gray X-ray regions, no markers.
# (b) Letter version: no Hitomi shading, no curves for the criteria of Domcke et al. or for L_mu = 0.06
import fig_dm
ax = axs[1]; fig_dm.draw(ax, mrange=CFG["mrange"], srange=CFG["srange"], curves=fig_dm.LETTER, hitomi=False, valley=None, letter=True,
                           legend_loc=CFG["b_legend"], spi_xy=CFG["spi_xy"]); ps.panel(ax, "(b)", "upper right")   # valley stars only in the full version
fig.subplots_adjust(hspace=0.32, bottom=0.09, top=0.985, left=0.17, right=0.97)
ps.save(fig, os.path.join(B, "plots", "20_fig_letter"))

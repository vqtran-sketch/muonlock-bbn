"""47 — SM Fig. S1: xi_e at BBN along L_mu - L_tau for normal ordering and xi_mu > 0, in the style of Letter Fig. 2(a).
Drawn by src/fig_line.py (draw with letter=True). Circles of the momentum-resolved code are shown where it is consistent with the line:
  with V_lep: |xi_mu| >= 0.035 (all converged runs from the bound up); they agree with the line to <= 4.5% for |xi_mu| >= 0.1 and differ by
  7-51% at 0.035-0.071, where the crossing is partly non-adiabatic;
  without V_lep: 0.28 <= |xi_mu| <= 0.81, where the code agrees with the full transport (crosses) to <= 2%; it fails from 0.97 on.
Output: analysis/plots/47_fig_sm_line.{pdf,png}
Run: python 47_fig_sm_line.py"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import paper_plotstyle as ps, fig_line
CFG = dict(xlim=(1e-2, 2), ylim=(3e-5, 1), circle_min=0.035, off_range=(0.28, 0.81), size=(ps.W1, 2.45))
ps.apply(); B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
fig, ax = plt.subplots(1, 1, figsize=CFG["size"])
fig_line.draw(ax, +1, xlim=CFG["xlim"], ylim=CFG["ylim"], circle_min=CFG["circle_min"], letter=True, off_range=CFG["off_range"])
fig.subplots_adjust(bottom=0.17, top=0.975, left=0.17, right=0.97)
ps.save(fig, os.path.join(B, "plots", "47_fig_sm_line"))

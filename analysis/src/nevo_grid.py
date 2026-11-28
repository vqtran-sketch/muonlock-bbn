"""Full-transport reference along L_mu - L_tau without V_lep: NEVO + PRIMAT public grid of Froustey & Pitrou, arXiv:2405.06509,
Zenodo 10.5281/zenodo.11123225 (refs/data/froustey_pitrou_2405.06509/NEVO_PRIMAT_grid_ximu_xitau.csv; momentum resolved, full collisions,
NH, no charged-lepton asymmetry potential). Same conventions as scripts/29_nevo_comparison.py: line = rows with xit_av = 0 and xit_e - xit_av = 0;
final xi_e from eta_e = (xi + xi^3/pi^2)/6 (eta = (n - nbar)/T_cm^3). Dimensionless degeneracies."""
import os, numpy as np
from scipy.optimize import brentq
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "refs", "data", "froustey_pitrou_2405.06509", "NEVO_PRIMAT_grid_ximu_xitau.csv")
_xi = lambda t: brentq(lambda z: z + z**3 / np.pi**2 - t, -10, 10)
def line(sign=+1, xmax=1.6):
    """Returns arrays (xi_mu initial, xi_e final) along xi_e = 0, xi_tau = -xi_mu, for sign(xi_mu) = sign and 0 < |xi_mu| <= xmax."""
    d = np.loadtxt(F, delimiter=",", comments="#")
    L = d[(np.abs(d[:, 0]) < 1e-9) & (np.abs(d[:, 1]) < 1e-9)]
    L = L[(sign * L[:, 4] > 0) & (np.abs(L[:, 4]) <= xmax)]; L = L[np.argsort(np.abs(L[:, 4]))]
    return L[:, 4], np.array([_xi(6 * r[11]) for r in L])

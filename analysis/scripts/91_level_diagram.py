"""91 — Levels of the V_lep crossing: eigenvalues of the effective Hamiltonian H_eff that rotates the asymmetry matrix in the
synchronized limit, against T, from the collisionless crossing model (src/crossing.py), normal ordering, with V_lep.
Benchmarks: A = 1 (Fig. 1, xi = (0, -0.6758, +0.6758)) and the bound xi_mu = -0.065.
Construction: in the eigenbasis of d = D/T^3 (eigenvalues d_a, degeneracies xi_a), [A, f(d)] = [A o G, d] with G_ab = (f_b - f_a)/(d_b - d_a)
for a != b and G_aa = f'(d_a) (continuous choice; G_aa does not affect the dynamics). Hence H_eff = h_lep + (M' o G2)/(8 pi^2 T)
+ T v_c (E' o G4), with f2 = xi^2, f4 = xi^2/4 + xi^4/(8 pi^2), M' = Q^T M Q, E' = Q^T diag(1,0,0) Q (the terms of SM Eq. S10).
Levels in units of omega = dm31/(2 * 3.15 T); the flavor-diagonal entries of H_eff (dashed) are the unmixed levels.
Outputs: analysis/output/91_levels.json (and 91_levels_th0.json with the e+- thermal term off), analysis/plots/91_level_diagram.{pdf,png}
Run: python 91_level_diagram.py [thermal scale]   (0 = e+- thermal term off)"""
import os, sys, json
import numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src")); sys.path.insert(0, HERE)
import crossing as cr
CFG = dict(par=dict(th12=0.587, th13=0.148, th23=0.831, dm21=7.53e-17, dm31=2.534e-15), cases={"A1": -0.6758305943504437, "bound": -0.065},
           T_start=7.0, T_end=2.0, nT=400, rtol=1e-10, atol=1e-14)
def heff(C, T, d):
    d = 0.5 * (d + d.conj().T); lam, Q = np.linalg.eigh(d); xi = cr.xi_of(lam)
    dd = lambda x: 1.0 / 6.0 + x**2 / (2.0 * np.pi**2)                     # d(d)/d(xi)
    def G(f, fp):
        g = np.empty((3, 3))
        for a in range(3):
            for b in range(3):
                g[a, b] = fp[a] / dd(xi[a]) if a == b or abs(lam[b] - lam[a]) < 1e-14 else (f[b] - f[a]) / (lam[b] - lam[a])
        return g
    f2, f2p = xi**2, 2 * xi
    f4, f4p = xi**2 / 4 + xi**4 / (8 * np.pi**2), xi / 2 + xi**3 / (2 * np.pi**2)
    Mp = Q.conj().T @ C.M @ Q; Ep = Q.conj().T @ np.diag([1.0, 0, 0]) @ Q
    vc = C.thermal * cr.VC0 * T**5
    h = cr.hlep_diag(T, d.diagonal().real, C.bary) * C.lep
    H = Q @ ((Mp * G(f2, f2p)) / (8 * np.pi**2 * T) + vc * (Ep * G(f4, f4p))) @ Q.conj().T + np.diag(h)
    return 0.5 * (H + H.conj().T)
def run(xmu, thermal=1.0):
    C = cr.Crossing(CFG["par"], thermal=thermal); xi0 = np.array([0.0, xmu, -xmu]); H0 = lambda T: cr.hubble(T, xi0)
    def f(x, yv):
        T = CFG["T_start"] * np.exp(-x); d = (yv[:9] + 1j * yv[9:]).reshape(3, 3); r = C.rhs_matrix(T, d, H0(T)).ravel()
        return np.concatenate([r.real, r.imag])
    d0 = np.diag(cr.dnu(xi0)).astype(complex); y0 = np.concatenate([d0.ravel().real, d0.ravel().imag])
    sol = solve_ivp(f, (0, np.log(CFG["T_start"] / CFG["T_end"])), y0, method="DOP853", rtol=CFG["rtol"], atol=CFG["atol"], dense_output=True)
    Ts = np.geomspace(CFG["T_start"], CFG["T_end"], CFG["nT"]); out = dict(T=Ts.tolist(), eig=[], diag=[], dee=[])
    for T in Ts:
        yv = sol.sol(np.log(CFG["T_start"] / T)); d = (yv[:9] + 1j * yv[9:]).reshape(3, 3); H = heff(C, T, d)
        om = CFG["par"]["dm31"] / (2 * 3.15 * T)
        out["eig"].append((np.linalg.eigvalsh(H) / om).tolist()); out["diag"].append((H.diagonal().real / om).tolist()); out["dee"].append(float(d[0, 0].real))
    return out
if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import paper_plotstyle as ps
    TH = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0   # optional e+- thermal scale (0 = off)
    sfx = "" if TH == 1.0 else f"_th{TH:g}"
    R = {k: run(x, TH) for k, x in CFG["cases"].items()}
    json.dump(R, open(os.path.join(B, "output", f"91_levels{sfx}.json"), "w"))
    ps.apply(); fig, axs = plt.subplots(2, 1, figsize=(ps.W1, 4.2), sharex=True)
    col = [ps.COL["c1"], ps.COL["c2"], ps.COL["c3"]]
    for ax, (k, lab) in zip(axs, (("A1", r"(a) $A=1$"), ("bound", r"(b) $\xi_{\nu_\mu}=-0.065$"))):
        T = np.array(R[k]["T"]); E = np.array(R[k]["eig"]); Dg = np.array(R[k]["diag"])
        for a, nm in enumerate((r"\nu_e", r"\nu_\mu", r"\nu_\tau")): ax.plot(T, Dg[:, a], ls="--", lw=ps.LW["second"], color=col[a], label=rf"${nm}$ (flavor)")
        for j in range(3): ax.plot(T, E[:, j], color="k", lw=ps.LW["main"] * 0.7, label="eigenvalues" if j == 0 else None)
        ax.set_yscale("symlog", linthresh=0.01); ax.set_ylabel(r"level$/\omega$"); ps.panel(ax, lab, "upper right")
    axs[1].set_xscale("log"); axs[1].set_xlim(CFG["T_start"], CFG["T_end"]); axs[1].set_xlabel(r"$T$ [MeV]")
    axs[1].set_xticks([7, 5, 4, 3, 2]); axs[1].set_xticklabels(["7", "5", "4", "3", "2"]); axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].legend(fontsize=5.5, loc="lower left")
    ps.save(fig, os.path.join(B, "plots", f"91_level_diagram{sfx}"))

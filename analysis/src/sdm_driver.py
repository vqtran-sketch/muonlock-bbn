"""Driver for Akita & Ovchynnikov's public sterile-dm-lfa code (arXiv:2507.20659, github.com/KensukeAkita/sterile-dm-lfa,
commit 2dc1840, cloned to external/sterile-dm-lfa; their code is NOT modified). Replicates the cells of their
Solver_SterileDM.ipynb as a function. Reference check: L_e=-L_mu=0.1, m=50.11 keV, s22th=3.82e-16 (their OmegaDM_0.1 table) -> 0.963.
omega(ms_keV, s22th, Le, Lmu, Ltau, flavor) -> Omega_nus / Omega_DM today (their normalisation: Omega_DM = 0.265, h = 0.673).
Inputs: ms in keV, s22th = sin^2(2 theta), L_alpha = n_{L_alpha}/s primordial, flavor in 'e','mu','tau' (nu_s mixing).
Integration T = 1e4 -> 15 MeV as in their notebook. Usage: python sdm_driver.py ms s22th Le Lmu Ltau flavor tag"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"
SDM = os.environ.get("SDM_PATH", os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "sterile-dm-lfa"))   # SDM_PATH: convergence copy with more bins
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "sdm")


def omega(ms_keV, s22th, Le, Lmu, Ltau, flavor):
    cwd = os.getcwd(); os.chdir(SDM); sys.path.insert(0, SDM)
    try:
        import numpy as np, scipy as sp
        from scipy.integrate import solve_ivp
        from Thermodynamics.DOF import gs_below120MeV
        from System_SterileNuDM import System_SterileNuDM
        from Make_Rate_Table import Make_Table
        from Asy_Redistribution import eqs_redist
        from Thermodynamics.Thermo_quantities import Thermo_quantities
        from Setup_Bins import n, y_sterile, dy_sterile
        from Tolerances import atol_ivp, rtol_ivp, tol_root
        La = {"e": Le, "mu": Lmu, "tau": Ltau}[flavor]; m = ms_keV * 1e-3; U = s22th ** 0.5
        G, Ga = Make_Table(La, Le, Lmu, Ltau, flavor)
        Tini, Tfin = 1e4, 15
        x = sp.optimize.root(eqs_redist, np.zeros(5), args=(Tini, La, Le, Lmu, Ltau, flavor), method="hybr", tol=tol_root).x
        rho0, s0, *_ = Thermo_quantities(Tini, x[0], x[1], x[2], x[3], x[4], flavor)
        y0 = np.concatenate((np.zeros(n), np.zeros(n), [La]))
        sol = solve_ivp(System_SterileNuDM, [Tini, Tfin], y0, t_eval=[Tfin], args=[G, Ga, s0, m, U, Le, Lmu, Ltau, flavor],
                        method="RK23", atol=atol_ivp, rtol=rtol_ivp)
        nn = sum(dy_sterile[i] * y_sterile[i]**2 * (sol.y[i, -1] + sol.y[i + n, -1]) for i in range(n)) / (2 * np.pi**2)
        s_today = 2 * np.pi**2 / 45 * gs_below120MeV(1e-2); Tt = 2.73 * 8.617e-5 * 1e-6; h = 0.673
        rho_cr = 1.878e-29 * h**2 * (0.511 * 3.862e-11)**3 * (0.511 / 9.109 * 1e28)   # g cm^-3 -> MeV^4, as in their notebook
        # number-weighted moments of the final nu_s + nu_s-bar spectrum in their comoving variable q = y_sterile, and the factor
        # (s_today/s0)^(1/3) that converts q into p0/T0 today (same normalisation as their Omega formula above), for the m_WDM mapping (their Eq. F3)
        fq = [sol.y[i, -1] + sol.y[i + n, -1] for i in range(n)]
        N0 = sum(dy_sterile[i] * y_sterile[i]**2 * fq[i] for i in range(n))
        mom = dict(q1=float(sum(dy_sterile[i] * y_sterile[i]**3 * fq[i] for i in range(n)) / N0),
                   q2=float(sum(dy_sterile[i] * y_sterile[i]**4 * fq[i] for i in range(n)) / N0), pfac=float((s_today / s0) ** (1.0 / 3.0)))
        return float(m * Tt**3 * (s_today / s0) / rho_cr * nn / 0.265), float(sol.y[2 * n, -1]), bool(sol.success), mom
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    ms, s, Le, Lmu, Ltau = map(float, sys.argv[1:6]); fl = sys.argv[6]; tag = sys.argv[7]
    os.makedirs(OUT, exist_ok=True); p = os.path.join(OUT, tag + ".json")
    if os.path.exists(p): print("cached", tag); sys.exit()
    t0 = time.time(); om, Lfin, ok, mom = omega(ms, s, Le, Lmu, Ltau, fl)
    json.dump(dict(ms=ms, s22th=s, Le=Le, Lmu=Lmu, Ltau=Ltau, flavor=fl, Omega_ratio=om, La_fin=Lfin, ok=ok, sec=time.time() - t0, **mom), open(p, "w"))
    print(tag, f"Omega/Omega_DM={om:.4g} La_fin={Lfin:.4g} ok={ok} t={time.time()-t0:.0f}s", flush=True)

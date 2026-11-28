"""Semi-analytic, collisionless synchronized model of the V_lep level crossing (the crossing model; X12 in output headers).

Independent of COFLASY-C, sfqke_fc and atao: imports only units.py (constants) and scipy.
Evolves d = D/T^3 (3x3 Hermitian asymmetry matrix over T^3) in x = ln(T0/T) by
    dd/dx = -(i/H) { [M, Xi^2]/(8 pi^2 T) + T [v_c, Xi^2/4 + Xi^4/(8 pi^2)] + [H_lep, d] },   d = Xi/6 + Xi^3/(6 pi^2).
Units: MeV. Validity: 1.5 MeV <~ T <~ 8 MeV (no e+- heating, massless e+-, muons in chemical equilibrium), no collisions.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import kn
from units import GF, MW, MMU, MPL, ZETA3

ETA_B, QNP = 6.1e-10, 1.29333      # baryon-to-photon ratio today, n-p mass difference [MeV]
VC0 = -8.0 * np.sqrt(2.0) * GF / (3.0 * MW**2) * 7.0 * np.pi**2 / 60.0   # v_c / T^4 for the ee entry (Notzold-Raffelt, CC part)


def pmns_real(th12, th13, th23):
    """Real PMNS matrix R23 R13 R12 (delta_CP = 0)."""
    c12, s12, c13, s13, c23, s23 = np.cos(th12), np.sin(th12), np.cos(th13), np.sin(th13), np.cos(th23), np.sin(th23)
    R23 = np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]])
    R13 = np.array([[c13, 0, s13], [0, 1, 0], [-s13, 0, c13]])
    R12 = np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]])
    return R23 @ R13 @ R12


def dnu(xi):
    """(n - nbar)/T^3 of one massless neutrino flavor: (xi + xi^3/pi^2)/6."""
    return (xi + xi**3 / np.pi**2) / 6.0


def xi_of(lam):
    """Inverse of dnu (monotonic cubic), Newton iteration, vectorized."""
    lam = np.asarray(lam, float); x = 6.0 * lam
    for _ in range(30):
        f = dnu(x) - lam; x = x - f / ((1.0 + 3.0 * x**2 / np.pi**2) / 6.0)
        if np.all(abs(f) < 1e-16 + 1e-14 * abs(lam)):
            break
    return x


def dn_muon(T, eta, kmax=4):
    """Net muon density, two spin states, Bessel series (PRD Eq. dnmu) [MeV^3]."""
    z = MMU / T
    return 2.0 * MMU**2 * T / np.pi**2 * sum((-1) ** (k + 1) * kn(2, k * z) * np.sinh(k * np.clip(eta, -40.0, 40.0)) / k for k in range(1, kmax + 1))


def n_proton(T):
    """n_p = (11/4) eta_B n_gamma X_p before e+- annihilation [MeV^3]."""
    return 2.75 * ETA_B * 2.0 * ZETA3 * T**3 / np.pi**2 / (1.0 + np.exp(-QNP / T))


def hlep_diag(T, ddiag, bary=1.0):
    """Diagonal of H_lep = sqrt2 G_F diag(n_p - Dn_mu, Dn_mu, 0) [MeV], PRD Eqs. cheq, dnmu, Hlep.
    ddiag: real diagonal of d = D/T^3. Neutrality Dn_e + Dn_mu = n_p by one linearized step (eta_e << xi below 8 MeV)."""
    xe, xm = xi_of(ddiag[0]), xi_of(ddiag[1])
    np_ = bary * n_proton(T)
    eta_e = 0.0
    for _ in range(2):
        dm = dn_muon(T, xm - xe + eta_e)
        eta_e = 3.0 * (np_ - dm) / T**3          # Dn_e = T^3 eta_e/3 to first order (massless, 2 spins)
    dm = dn_muon(T, xm - xe + eta_e)
    return np.sqrt(2.0) * GF * np.array([np_ - dm, dm, 0.0])


def hubble(T, xis):
    """H = sqrt(8 pi rho/3)/M_Pl [MeV], massless gamma + e+- + three neutrino flavours with degeneracies xis."""
    g = 2.0 + 3.5 + 1.75 * sum(1.0 + 30.0 / 7.0 * (x / np.pi) ** 2 + 15.0 / 7.0 * (x / np.pi) ** 4 for x in xis)
    return np.sqrt(8.0 * np.pi**3 * g / 90.0) * T**2 / MPL


class Crossing:
    """Collisionless synchronized model.  par: dict(th12, th13, th23, dm21, dm31 [MeV^2])."""

    def __init__(self, par, lep=1.0, bary=1.0, thermal=1.0):
        self.U = pmns_real(par["th12"], par["th13"], par["th23"])
        self.M = self.U @ np.diag([0.0, par["dm21"], par["dm31"]]) @ self.U.T
        self.lep, self.bary, self.thermal = lep, bary, thermal

    def rhs_matrix(self, T, d, H):
        d = 0.5 * (d + d.conj().T)
        lam, V = np.linalg.eigh(d)
        xi = xi_of(lam)
        X2 = (V * xi**2) @ V.conj().T
        X4 = (V * xi**4) @ V.conj().T
        G = self.M @ X2 - X2 @ self.M
        G = G / (8.0 * np.pi**2 * T)
        if self.thermal:
            F = X2 / 4.0 + X4 / (8.0 * np.pi**2)
            vc = self.thermal * VC0 * T**4 * T        # T v_c, ee entry
            G = G + vc * (np.outer([1, 0, 0], F[0]) - np.outer(F[:, 0], [1, 0, 0]))
        if self.lep:
            h = self.lep * hlep_diag(T, d.diagonal().real, self.bary)
            G = G + (h[:, None] - h[None, :]) * d
        return -1j * G / H

    def run(self, xi0, T_start=7.0, T_end=1.4, rtol=1e-10, atol=1e-14, T_read=1.5, window=(1.6, 1.4), nwin=40000):
        xi0 = np.asarray(xi0, float)
        H0 = lambda T: hubble(T, xi0)                 # spectrum is conserved, so g* is constant
        d0 = np.diag(dnu(xi0)).astype(complex)

        def f(x, yv):
            T = T_start * np.exp(-x)
            d = (yv[:9] + 1j * yv[9:]).reshape(3, 3)
            if not np.all(np.isfinite(d)):
                return np.full(18, 1e30)                  # absurd trial step: force rejection by the error control
            try:
                r = self.rhs_matrix(T, d, H0(T)).ravel()
            except np.linalg.LinAlgError:
                return np.full(18, 1e30)
            if not np.all(np.isfinite(r)):
                return np.full(18, 1e30)
            return np.concatenate([r.real, r.imag])

        y0 = np.concatenate([d0.ravel().real, d0.ravel().imag])
        xe = np.log(T_start / T_end)
        sol = solve_ivp(f, (0.0, xe), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        dof = lambda x: (sol.sol(x)[:9] + 1j * sol.sol(x)[9:]).reshape(3, 3)
        out = dict(nfev=sol.nfev, status=sol.status)
        # (a) mass-basis average at T_read
        dr = dof(np.log(T_start / T_read))
        dm = self.U.T @ dr @ self.U
        out["xie_mass"] = float(xi_of(sum(self.U[0, k] ** 2 * dm[k, k].real for k in range(3))))
        out["xie_inst"] = float(xi_of(dr[0, 0].real))
        # (b) time average of d_ee over the window
        xs = np.linspace(np.log(T_start / window[0]), np.log(T_start / window[1]), nwin)
        Y = sol.sol(xs)
        out["xie_tavg"] = float(xi_of(np.mean(Y[0])))           # Y[0] = Re d_ee
        Dw = (Y[:9] + 1j * Y[9:]).T.reshape(-1, 3, 3)
        eem = np.einsum("k,nkk->n", self.U[0] ** 2, np.einsum("ak,nab,bl->nkl", self.U, Dw, self.U).real)
        out["xie_mass_tavg"] = float(xi_of(np.mean(eem)))        # window average of the mass-basis projection
        out["xie_tmin"], out["xie_tmax"] = float(xi_of(Y[0].min())), float(xi_of(Y[0].max()))
        # spectrum conservation and hermiticity
        lam_end = np.linalg.eigvalsh(0.5 * (dr + dr.conj().T))
        out["spec_err"] = float(np.max(abs(np.sort(lam_end) - np.sort(dnu(xi0)))) / np.max(abs(dnu(xi0))))
        out["herm_err"] = float(np.max(abs(dr - dr.conj().T)))
        # trajectory of d_ee, log spaced in T, for plots
        Tg = np.geomspace(T_start, T_end, 200)
        out["T"] = Tg.tolist()
        out["dee"] = [float(sol.sol(np.log(T_start / t))[0]) for t in Tg]
        return out

"""Synchronized-frame, momentum-resolved 3-flavor QKE with lepton asymmetries and the approximate collision terms of mqke.py.
Equations S1-S4 below.

Starting point: the momentum-resolved QKE of mqke.py (conjugate convention for rhob):
   d rho_i/dt  = -i[ Omega_i + V, rho_i ] + C_i,     d rhob_i/dt = -i[ -Omega_i + V, rhob_i ] + Cb_i,
   Omega_i = M/(2 p_i) + Vth(p_i),  V = V_s + H_lep,  V_s = sqrt2 G_F (N - Nbar) = sqrt2 G_F T^3 D.
Synchronised limit (V_s |d_a - d_b| >> |Omega_i|, collision rates): every rho_i, rhob_i commutes with D (corrections
O(Omega/V_s) ~ 1e-5). Write D = Q diag(d) Q^dag, rho_i = Q diag(n_i) Q^dag, rhob_i = Q diag(nb_i) Q^dag.   (S1)
Exact identity: dD/dt = -i sum_i wt_i [Omega_i, rho_i + rhob_i] - i [H_lep, D] + sum_i wt_i (C_i - Cb_i)       (S2)
(V_s drops out). Matching off-diagonal (frame) parts gives dQ/dt = -i Heff Q with                         (S3)
   Heff = H_lep + Q K Q^dag,  K_ab = [ sum_i wt_i Omega'_i,ab (s_i,b - s_i,a) + i X^C_ab ] / (d_b - d_a)  (a != b)
   s = n + nb, Omega' = Q^dag Omega Q, X^C = Q^dag sum_i wt_i (C_i - Cb_i) Q;  K_aa = 0 (gauge).
Populations: dn_i,a/dt = (Q^dag C_i Q)_aa, dnb_i,a/dt = (Q^dag Cb_i Q)_aa.                                    (S4)
Two-flavour check: Heff = lambda L + omega (S.D/D^2) B  (standard synchronised result).
Collision terms C are identical to mqke.py (Eqs. Q6-Q9). Units MeV; time variable s = ln a; wt_i = w_i/(2 pi^2).
"""
import numpy as np
import numba as nb
import mqke
from mqke import species_rhs, xi_of_dn, fit_xi, mm, GL_E, GL_MU, GR, HIER, DM21, TH12, TH13, pmns
from units import GF, MW, MMU, MPL


def thermo_table(T0=20.0, Tmin=0.5, n=4000):
    th = mqke.Thermo(T0=T0, Tmin=Tmin * 0.9)
    lT = np.linspace(np.log(Tmin), np.log(T0), n)
    tab = np.zeros((n, 13))
    for k, l in enumerate(lT):
        Tg, rpe, rpm, rpl, K2 = th.at(np.exp(l))
        tab[k, 0] = Tg / np.exp(l); tab[k, 1] = np.log(rpe); tab[k, 2] = np.log(max(rpm, 1e-300)); tab[k, 3] = np.log(rpl)
        tab[k, 4:12] = np.log(np.maximum(K2, 1e-300))
    return lT, tab


@nb.njit(cache=True)
def interp(lT, tab, l):
    k = int((l - lT[0]) / (lT[1] - lT[0]))
    if k < 0: k = 0
    if k > lT.size - 2: k = lT.size - 2
    u = (l - lT[k]) / (lT[1] - lT[0])
    return tab[k] * (1 - u) + tab[k + 1] * u


@nb.njit(cache=True)
def expmh(Hm, h):
    """exp(-i Hm h) for Hermitian 3x3 Hm."""
    ev, V = np.linalg.eigh(Hm)
    E = np.zeros((3, 3), np.complex128)
    for a in range(3):
        E[a, a] = np.exp(-1j * ev[a] * h)
    return V @ E @ V.conj().T


@nb.njit(cache=True)
def derivs(Tcm, row, Q, n, nb_, y, w, M, lep, coll, dmin_frac, bary=1.0):
    """Returns (Heff [flavour basis, per e-fold], dn/ds, dnb/ds, H, |K|, Gmax, ndegen, D_flavour)."""
    N = y.size
    Tg = row[0] * Tcm; rpe = np.exp(row[1]); rpm = np.exp(row[2]); rpl = np.exp(row[3])
    K2 = np.exp(row[4:12])
    wt = w / (2 * np.pi**2)
    # flavour-basis matrices
    Qh = Q.conj().T
    R = np.zeros((N, 3, 3), np.complex128); Rb = np.zeros((N, 3, 3), np.complex128)
    for i in range(N):
        Dn = np.zeros((3, 3), np.complex128); Db = np.zeros((3, 3), np.complex128)
        for a in range(3):
            Dn[a, a] = n[i, a]; Db[a, a] = nb_[i, a]
        R[i] = Q @ Dn @ Qh; Rb[i] = Q @ Db @ Qh
    d = np.zeros(3)
    for a in range(3):
        for i in range(N):
            d[a] += wt[i] * (n[i, a] - nb_[i, a])
    Dd = np.zeros((3, 3), np.complex128)
    for a in range(3):
        Dd[a, a] = d[a]
    Dfl = Q @ Dd @ Qh
    # Hubble
    e = 0.0
    for i in range(N):
        for a in range(3):
            e += w[i] * y[i] * (n[i, a] + nb_[i, a])
    rho_nu = e * Tcm**4 / (2 * np.pi**2)
    H = np.sqrt(8 * np.pi * (rpl + rho_nu) / 3.0) / MPL
    # H_lep
    xie = xi_of_dn(Dfl[0, 0].real); xim = xi_of_dn(Dfl[1, 1].real)
    Hlep = np.zeros((3, 3), np.complex128)
    if lep != 0.0:
        xe = 0.0; Dnmu = 0.0
        for it in range(3):
            delta = (xim - xie) * Tcm / Tg + xe
            sser = 0.0
            for k in range(1, 9):
                sser += (-1.0) ** (k + 1) * np.sinh(k * delta) * K2[k - 1] / k
            Dnmu = 2.0 * MMU * MMU * Tg / np.pi**2 * sser
            xe = -3.0 * Dnmu / Tg**3
        lam = lep * np.sqrt(2.0) * GF * Dnmu
        Hlep[0, 0] = -lam; Hlep[1, 1] = lam
    if bary != 0.0:      # baryon-induced electron excess: Dn_e = n_p - Dn_mu; n_p = (11/4) eta_0 n_gamma X_p before e+e- annihilation (eta_0 = 6.1e-10)
        ng = 2.0 * 1.2020569031595942 / np.pi**2 * Tg**3
        Hlep[0, 0] += bary * np.sqrt(2.0) * GF * (6.1e-10 * 11.0 / 4.0) * ng / (1.0 + np.exp(-1.29333 / Tg))
    # partner averages for collisions
    Rp = np.zeros((3, 3), np.complex128); Rbp = np.zeros((3, 3), np.complex128); norm_p = 0.0
    for i in range(N):
        Rp += w[i] * y[i] * R[i]; Rbp += w[i] * y[i] * Rb[i]; norm_p += w[i] * y[i] / (np.exp(y[i]) + 1.0)
    Rp /= norm_p; Rbp /= norm_p
    r = Tcm / Tg
    xh = np.zeros(3); xhb = np.zeros(3)
    if coll[3] != 0.0:
        wy = w * y
        for a in range(3):
            ta = 0.0; tb = 0.0
            for i in range(N):
                ta += wy[i] * R[i, a, a].real; tb += wy[i] * Rb[i, a, a].real
            xh[a] = fit_xi(y, wy, ta, r); xhb[a] = fit_xi(y, wy, tb, r)
    gk = np.array([GL_E**2 + GR * GR, GL_MU**2 + GR * GR, GL_MU**2 + GR * GR])
    GLm = np.zeros((3, 3), np.complex128); GLm[0, 0] = GL_E; GLm[1, 1] = GL_MU; GLm[2, 2] = GL_MU
    Z = np.zeros((3, 3), np.complex128)
    G2 = GF * GF; Tg4 = Tg**4; Tc4 = Tcm**4
    sqrt2GF = np.sqrt(2.0) * GF
    XC = np.zeros((3, 3), np.complex128)
    Ksum = np.zeros((3, 3), np.complex128)
    dn = np.zeros((N, 3)); dnb = np.zeros((N, 3))
    Gmax = 0.0
    for i in range(N):
        p = y[i] * Tcm
        feq = 1.0 / (np.exp(y[i] * r) + 1.0)
        Ci = species_rhs(R[i], Z, Rbp, GLm, GR * GR, coll, G2, Tg4, Tc4, p, feq, Tg, Tcm, xh, y[i] * r, gk)
        Cbi = species_rhs(Rb[i], Z, Rp, GLm, GR * GR, coll, G2, Tg4, Tc4, p, feq, Tg, Tcm, xhb, y[i] * r, gk)
        Cp = Qh @ Ci @ Q; Cbp = Qh @ Cbi @ Q
        for a in range(3):
            dn[i, a] = Cp[a, a].real / H; dnb[i, a] = Cbp[a, a].real / H
        XC += wt[i] * (Cp - Cbp)
        # Omega projected
        Om = M / (2.0 * p)
        Om[0, 0] += -2 * sqrt2GF * p * rpe / MW**2; Om[1, 1] += -2 * sqrt2GF * p * rpm / MW**2
        Omp = Qh @ Om @ Q
        for a in range(3):
            for b in range(3):
                if a != b:
                    Ksum[a, b] += wt[i] * Omp[a, b] * ((n[i, b] + nb_[i, b]) - (n[i, a] + nb_[i, a]))
        G = coll[1] * 8.0 / (3 * np.pi**3) * G2 * Tc4 * p + 64.0 / (3 * np.pi**3) * G2 * Tg4 * p * (coll[3] + coll[0])
        if G / H > Gmax:
            Gmax = G / H
    K = np.zeros((3, 3), np.complex128)
    dscale = np.max(np.abs(d)) + 1e-30
    ndeg = 0
    for a in range(3):
        for b in range(3):
            if a != b:
                dd = d[b] - d[a]
                if abs(dd) < dmin_frac * dscale:
                    ndeg += 1
                    continue
                K[a, b] = (Ksum[a, b] + 1j * XC[a, b]) / dd
    Kfl = Q @ K @ Qh
    Heff = (Hlep + Kfl) / H
    knorm = np.sqrt(np.sum(np.abs(Kfl) ** 2)) / H
    return Heff, dn, dnb, H, knorm, Gmax, ndeg, Dfl


@nb.njit(cache=True)
def evolve(T0, Tend, Q, n, nb_, y, w, M, lep, coll, lT, tab, c_osc, c_coll, hmax, s_out, dmin_frac, bary=1.0):
    """Second-order (midpoint) exponential integrator. Returns snapshots of D_flavour at s_out, plus diagnostics."""
    s = 0.0; s_end = np.log(T0 / Tend)
    nout = s_out.size
    Dout = np.zeros((nout, 3, 3), np.complex128); Eout = np.zeros(nout); kout = 0
    nsteps = 0; ndeg_tot = 0
    while s < s_end and kout < nout:
        Tcm = T0 * np.exp(-s)
        row = interp(lT, tab, np.log(Tcm))
        Heff, dn, dnb, H, knorm, Gmax, ndeg, Dfl = derivs(Tcm, row, Q, n, nb_, y, w, M, lep, coll, dmin_frac, bary)
        while kout < nout and s_out[kout] <= s:
            Dout[kout] = Dfl
            e = 0.0
            for i in range(y.size):
                for a in range(3):
                    e += w[i] * y[i] * (n[i, a] + nb_[i, a])
            Eout[kout] = e / (2 * np.pi**2)
            kout += 1
        h = hmax
        if knorm > 0:
            h = min(h, c_osc / knorm)
        if Gmax > 0:
            h = min(h, c_coll / Gmax)
        if s + h > s_end:
            h = s_end - s
        # midpoint predictor
        Qm = expmh(Heff, 0.5 * h) @ Q
        nm = n + 0.5 * h * dn; nbm = nb_ + 0.5 * h * dnb
        Tcm2 = T0 * np.exp(-(s + 0.5 * h))
        row2 = interp(lT, tab, np.log(Tcm2))
        Heff2, dn2, dnb2, H2, k2, G2_, ndeg2, D2 = derivs(Tcm2, row2, Qm, nm, nbm, y, w, M, lep, coll, dmin_frac, bary)
        Q = expmh(Heff2, h) @ Q
        n = n + h * dn2; nb_ = nb_ + h * dnb2
        # re-unitarise Q (Gram-Schmidt) to control round-off
        for a in range(3):
            for b in range(a):
                c = 0j
                for k in range(3):
                    c += np.conj(Q[k, b]) * Q[k, a]
                for k in range(3):
                    Q[k, a] -= c * Q[k, b]
            nr = 0.0
            for k in range(3):
                nr += abs(Q[k, a]) ** 2
            for k in range(3):
                Q[k, a] /= np.sqrt(nr)
        s += h; nsteps += 1; ndeg_tot += ndeg2
    while kout < nout:
        Tcm = T0 * np.exp(-s)
        row = interp(lT, tab, np.log(Tcm))
        Heff, dn, dnb, H, knorm, Gmax, ndeg, Dfl = derivs(Tcm, row, Q, n, nb_, y, w, M, lep, coll, dmin_frac, bary)
        Dout[kout] = Dfl
        e = 0.0   # terminal energy
        for i in range(y.size):
            for a in range(3):
                e += w[i] * y[i] * (n[i, a] + nb_[i, a])
        Eout[kout] = e / (2 * np.pi**2)
        kout += 1
    return Dout, Eout, Q, n, nb_, nsteps, ndeg_tot


class SFQKE:
    def __init__(self, hier="NH", N=12, T0=20.0, lep=1.0, coll=(1.0, 1.0, 1.0, 1.0), table=None, bary=1.0):
        from scipy.special import roots_genlaguerre
        self.N, self.T0, self.lep, self.coll, self.bary = N, T0, float(lep), np.array(coll, float), float(bary)
        h = HIER[hier]
        self.U = pmns(TH12, TH13, h["th23"])
        self.M = (self.U @ np.diag([0.0, DM21, h["dm31"]]) @ self.U.T).astype(np.complex128)
        x, wl = roots_genlaguerre(N, 2.0)
        self.y, self.w = x, wl * np.exp(x)
        self.lT, self.tab = table if table is not None else thermo_table(T0=T0)

    def run(self, xi, Tend=1.0, n_out=400, c_osc=0.05, c_coll=0.3, hmax=2e-3, dmin_frac=1e-8):
        xi = np.asarray(xi, float)
        n = np.array([[1 / (np.exp(yy - xa) + 1) for xa in xi] for yy in self.y])
        nb_ = np.array([[1 / (np.exp(yy + xa) + 1) for xa in xi] for yy in self.y])
        Q = np.eye(3, dtype=np.complex128)
        s_out = np.linspace(0, np.log(self.T0 / Tend), n_out)
        Dout, Eout, Q, n, nb_, nsteps, ndeg = evolve(self.T0, Tend, Q, n, nb_, self.y, self.w, self.M, self.lep, self.coll,
                                                     self.lT, self.tab, c_osc, c_coll, hmax, s_out, dmin_frac, self.bary)
        T = self.T0 * np.exp(-s_out)
        dn = np.array([np.real(np.diag(D)) for D in Dout])
        dnavg = np.array([[sum(self.U[a, k] ** 2 * (self.U.T @ D @ self.U)[k, k].real for k in range(3)) for a in range(3)] for D in Dout])
        return dict(T=T, dn=dn, dnavg=dnavg, E=Eout, nsteps=nsteps, ndeg=ndeg, n=n, nb=nb_, Q=Q)


def xi_from_dn(dn):
    from scipy.optimize import brentq
    return brentq(lambda x: (x + x**3 / np.pi**2) / 6 - dn, -20, 20)

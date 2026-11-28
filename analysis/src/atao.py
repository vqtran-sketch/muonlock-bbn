"""ATAO-(J+-V) solver with V_lep (B1 in output headers).

Method of Froustey & Pitrou 2110.11889 [LIT], Eqs. (13), (20), (21), rewritten in the conjugate convention of sfqke/sfqke_fc
(d rho_i/dt = -i[Omega_i + V, rho_i] + C_i,  d rhob_i/dt = -i[-Omega_i + V, rhob_i] + Cb_i,  V = mu A + H_lep, mu = sqrt2 G_F T_cm^3):
  * the asymmetry matrix A = sum_i wt_i (rho_i - rhob_i) (dimensionless, n/T_cm^3) is an independent variable with the exact equation
        dA/dt = -i[H_lep, A] - i sum_i wt_i [Omega_i, rho_i + rhob_i] + sum_i wt_i (C_i - Cb_i)              (2110.11889 Eq. 13)
    The self-interaction drops out because it is proportional to A.  H_lep (muon asymmetry, CP odd) enters like the
    self-interaction in this convention, so it acts on A = rho - rhob, not on rho + rhob (NEVO's V = H_0 + thermal H_lep is CP even).
  * every rho_i is diagonal in the eigenbasis of its own Hamiltonian H_i = Omega_i + mu A + H_lep, rhob_i in that of
    Hb_i = -Omega_i + mu A + H_lep (Eq. 20).  Populations are labelled by the ascending eigenvalue order (adiabatic following through
    avoided crossings, the ATAO assumption) and change only by collisions, d n_ik/dt = (U_i^dag C_i U_i)_kk  (Eq. 21).
  * below T_trans the scheme switches to ATAO-V: bases of Omega_i + H_lep and -Omega_i + H_lep, A no longer independent
    (A = sum wt (rho - rhob)); at the switch rho_i is projected onto the new bases (2405.06509 Sec. II.2.2: T_trans = 2.2 MeV / z_mix).
Differences from the synchronized code (sfqke_fc): no common frame (per-mode bases, O(1/R) tilts), A integrated directly (no division
by eigenvalue gaps of D), and the ATAO-V switch.  Same thermodynamics, grid, collision integrals (fullcoll.collisions_core on the full
flavour matrices) and H_lep(D) as sfqke_fc.  [DERIVED: reformulation; tests in tests/test_atao.py]

Numerics.  Time variable s = ln a, rates divided by H.  dA/ds = -i[G, A] + F(A) with G = (H_lep + K_fl)/H, where K_fl is the
synchronized-frame rotation of sfqke_fc (eigenbasis of A, gaps floored at gap_floor * max|d|) and F the remainder (the O(1/R) part
of the precession term, plus collisions).  This split is exact for any K_fl; it lets the fast H_lep and synchronized rotations be
integrated exactly (integrating-factor midpoint, "Lawson RK2"):
    A_m   = E_{h/2} (A + h/2 F(A)) E_{h/2}^dag,     A_new = E_h A E_h^dag + h E_{h/2} F(A_m) E_{h/2}^dag,   E_h = exp(-i G_m h).
Collisions use the multirate macro step of sfqke_fc.evolve_fc (frozen in the flavour basis, explicit midpoint).  With fast=True
(default) the nu-nu terms are evaluated in the eigenframe of A while J is on (coll_frame; 15x faster at N = 40); full matrices otherwise.
Units MeV.  Validity: homogeneous, isotropic; ATAO (populations follow the instantaneous eigenbases adiabatically).
"""
import numpy as np
import numba as nb
import sfqke_fc as sf
from sfqke_fc import interp, expmh, ek_at, xi_of_dn, HIER, DM21, TH12, TH13, pmns, uniform_grid, thermo_table, ekern_table
import fullcoll as fc
from units import GF, MW, MMU, MPL, ME, SW2


@nb.njit(cache=True)
def hlep_of(Tcm, row, A, lep, bary):
    """H_lep [MeV] (diagonal): muon term from the flavour diagonal of A (as sfqke_fc.derivs_fc) plus the baryon term."""
    Tg = row[0] * Tcm
    K2 = np.exp(row[4:12])
    Hl = np.zeros((3, 3), np.complex128)
    if lep != 0.0:
        xie = xi_of_dn(A[0, 0].real); xim = xi_of_dn(A[1, 1].real)
        xe = 0.0; Dnmu = 0.0
        for it in range(3):
            delta = (xim - xie) * Tcm / Tg + xe
            sser = 0.0
            for k in range(1, 9):
                sser += (-1.0) ** (k + 1) * np.sinh(k * delta) * K2[k - 1] / k
            Dnmu = 2.0 * MMU * MMU * Tg / np.pi**2 * sser
            xe = -3.0 * Dnmu / Tg**3
        lam = lep * np.sqrt(2.0) * GF * Dnmu
        Hl[0, 0] = -lam; Hl[1, 1] = lam
    if bary != 0.0:
        ng = 2.0 * 1.2020569031595942 / np.pi**2 * Tg**3
        Hl[0, 0] += bary * np.sqrt(2.0) * GF * (6.1e-10 * 11.0 / 4.0) * ng / (1.0 + np.exp(-1.29333 / Tg))
    return Hl


@nb.njit(cache=True)
def omegas(Tcm, row, y, M):
    """Omega_i = M/(2p) + thermal potentials [MeV], as sfqke_fc.derivs_fc."""
    N = y.size
    rpe = np.exp(row[1]); rpm = np.exp(row[2])
    s2 = np.sqrt(2.0) * GF
    Om = np.zeros((N, 3, 3), np.complex128)
    for i in range(N):
        p = y[i] * Tcm
        Om[i] = M / (2.0 * p)
        Om[i, 0, 0] += -2 * s2 * p * rpe / MW**2; Om[i, 1, 1] += -2 * s2 * p * rpm / MW**2
    return Om


@nb.njit(cache=True)
def bases(Om, A, Hl, mu, useJ):
    """Per-mode eigenbases (columns, ascending eigenvalues) of H_i = Omega_i + mu A + H_lep and Hb_i = -Omega_i + mu A + H_lep
    (useJ = False: A dropped, ATAO-V)."""
    N = Om.shape[0]
    U = np.zeros((N, 3, 3), np.complex128); Ub = np.zeros((N, 3, 3), np.complex128)
    J = mu * A if useJ else np.zeros((3, 3), np.complex128)
    for i in range(N):
        Hn = Om[i] + J + Hl; Hb = -Om[i] + J + Hl
        Hn = 0.5 * (Hn + Hn.conj().T); Hb = 0.5 * (Hb + Hb.conj().T)
        _, V = np.linalg.eigh(Hn); U[i] = V
        _, V = np.linalg.eigh(Hb); Ub[i] = V
    return U, Ub


@nb.njit(cache=True)
def rhos(U, Ub, n, nb_):
    N = n.shape[0]
    R = np.zeros((N, 3, 3), np.complex128); Rb = np.zeros((N, 3, 3), np.complex128)
    for i in range(N):
        Dn = np.zeros((3, 3), np.complex128); Db = np.zeros((3, 3), np.complex128)
        for a in range(3):
            Dn[a, a] = n[i, a]; Db[a, a] = nb_[i, a]
        R[i] = U[i] @ Dn @ U[i].conj().T; Rb[i] = Ub[i] @ Db @ Ub[i].conj().T
    return R, Rb


@nb.njit(cache=True)
def project(U, R):
    """Populations of R[i] in the bases U[i]: (U^dag R U)_kk."""
    N = R.shape[0]
    out = np.zeros((N, 3))
    for i in range(N):
        X = U[i].conj().T @ R[i] @ U[i]
        for a in range(3):
            out[i, a] = X[a, a].real
    return out


@nb.njit(cache=True)
def hubble(Tcm, row, y, w, n, nb_):
    e = 0.0
    for i in range(y.size):
        for a in range(3):
            e += w[i] * y[i] * (n[i, a] + nb_[i, a])
    return np.sqrt(8 * np.pi * (np.exp(row[3]) + e * Tcm**4 / (2 * np.pi**2)) / 3.0) / MPL


@nb.njit(cache=True)
def rhs(Tcm, row, A, n, nb_, y, w, M, lep, bary, useJ, C, Cb, gap_floor):
    """Right-hand side in s = ln a with collisions (C, Cb, flavour basis, MeV) frozen.
    Returns G [3,3] (rotation generator, per e-fold), F [3,3] (rest of dA/ds), dn/ds, dnb/ds, H, |K|/H, R, Rb, Hl, resid
    (|F without collisions| / |K_fl A| : size of the O(1/R) part)."""
    N = y.size
    wt = w / (2 * np.pi**2)
    H = hubble(Tcm, row, y, w, n, nb_)
    mu = np.sqrt(2.0) * GF * Tcm**3
    Om = omegas(Tcm, row, y, M)
    Hl = hlep_of(Tcm, row, A, lep, bary)
    U, Ub = bases(Om, A, Hl, mu, useJ)
    R, Rb = rhos(U, Ub, n, nb_)
    prec = np.zeros((3, 3), np.complex128); coll = np.zeros((3, 3), np.complex128)
    dn = np.zeros((N, 3)); dnb = np.zeros((N, 3))
    for i in range(N):
        S = R[i] + Rb[i]
        prec += wt[i] * (-1j) * (Om[i] @ S - S @ Om[i])
        coll += wt[i] * (C[i] - Cb[i])
        X = U[i].conj().T @ C[i] @ U[i]; Xb = Ub[i].conj().T @ Cb[i] @ Ub[i]
        for a in range(3):
            dn[i, a] = X[a, a].real / H; dnb[i, a] = Xb[a, a].real / H
    # synchronized rotation K_fl from the eigenbasis of A (exact split: F carries the remainder)
    G = Hl / H
    knorm = 0.0
    if useJ:
        Ah = 0.5 * (A + A.conj().T)
        d, Q = np.linalg.eigh(Ah)
        Pp = Q.conj().T @ prec @ Q
        dscale = np.max(np.abs(d)) + 1e-300
        K = np.zeros((3, 3), np.complex128)
        for a in range(3):
            for b in range(3):
                if a != b:
                    dd = d[b] - d[a]
                    if abs(dd) < gap_floor * dscale:
                        dd = gap_floor * dscale if dd >= 0 else -gap_floor * dscale
                    K[a, b] = 1j * Pp[a, b] / dd          # (-i[K,D])_ab = -i K_ab (d_b - d_a) = Pp_ab
        K = 0.5 * (K + K.conj().T)
        Kfl = Q @ K @ Q.conj().T
        knorm = np.sqrt(np.sum(np.abs(Kfl) ** 2)) / H
        G = G + Kfl / H
        rot = -1j * (Kfl @ A - A @ Kfl)
        F0 = prec - rot
    else:
        F0 = prec
    rn = np.sqrt(np.sum(np.abs(prec) ** 2)) + 1e-300
    resid = np.sqrt(np.sum(np.abs(F0) ** 2)) / rn
    F = (F0 + coll) / H
    return G, F, dn, dnb, H, knorm, R, Rb, Hl, resid


@nb.njit(cache=True)
def _herm(X):
    return 0.5 * (X + X.conj().T)


@nb.njit(cache=True)
def _advance(T0, s, s_tgt, A, n, nb_, y, w, M, lep, bary, useJ, lT, tab, C, Cb, c_osc, hmax, gap_floor):
    """Advance (A, n, nb) with frozen collisions (Lawson midpoint for A, explicit midpoint for populations).  In ATAO-V
    (useJ False) the caller rebuilds A from the populations at each macro-step boundary.
    Known limitation: inside a macro step A is still advanced as an auxiliary variable, and
    its midpoint value enters H_lep(A) and hence the ATAO-V bases; the closure A = sum w (rho - rhob) is not enforced
    there.  A enters ATAO-V only through the muon term of H_lep, which is suppressed by ~exp(-m_mu/T) < 1e-20 below the
    2.2 MeV switch, so the effect on the stored runs is negligible (estimate).  The runs at the two bounds use no switch,
    and the runs without H_lep have no state-dependent potential.  This must be changed before ATAO-V is used with a
    state-dependent potential at higher temperature."""
    nsub = 0; rmax = 0.0
    while s < s_tgt - 1e-15:
        Tcm = T0 * np.exp(-s); row = interp(lT, tab, np.log(Tcm))
        G, F, dn, dnb, H, knorm, R, Rb, Hl, resid = rhs(Tcm, row, A, n, nb_, y, w, M, lep, bary, useJ, C, Cb, gap_floor)
        h = hmax
        if knorm > 0:
            h = min(h, c_osc / knorm)
        if s + h > s_tgt:
            h = s_tgt - s
        E2 = expmh(G, 0.5 * h)
        Am = _herm(E2 @ (A + 0.5 * h * F) @ E2.conj().T)
        nm = n + 0.5 * h * dn; nbm = nb_ + 0.5 * h * dnb
        Tm = T0 * np.exp(-(s + 0.5 * h)); rowm = interp(lT, tab, np.log(Tm))
        G2, F2, dn2, dnb2, H2, k2, R2, Rb2, Hl2, resid2 = rhs(Tm, rowm, Am, nm, nbm, y, w, M, lep, bary, useJ, C, Cb, gap_floor)
        E1 = expmh(G2, h); E2 = expmh(G2, 0.5 * h)
        A = _herm(E1 @ A @ E1.conj().T + h * (E2 @ F2 @ E2.conj().T))
        n = n + h * dn2; nb_ = nb_ + h * dnb2
        s += h; nsub += 1
        if resid2 > rmax:
            rmax = resid2
    return A, n, nb_, s, nsub, rmax


@nb.njit(cache=True)
def coll_full(Tcm, Tg, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd):
    """All collision terms on the full flavour matrices (no common frame)."""
    x = ME / Tcm; z = Tg / Tcm
    ek = ek_at(np.log(Tcm), lTk, KA, KB, PLL, PRR, PLR, y, om, z)
    return fc.collisions_core(R, Rb, x, z, Tcm, y, ek, nnk, procs, scale, 1.0, GLd, GRd, GF)


@nb.njit(cache=True)
def coll_frame(Tcm, Tg, A, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd):
    """Speed-up used while J is on (as sfqke_fc.coll_eval): nu-e+- terms on the full flavour matrices; nu-nu terms on the
    populations in the eigenframe Q of A, rotated back.  Exact for a common frame (U(3) covariance of the nu-nu terms); drops the
    O(1/R) per-mode tilt coherences in the nu-nu terms only."""
    N = y.size
    x = ME / Tcm; z = Tg / Tcm
    pe = np.array([procs[0], procs[1], 0.0, 0.0, 0.0]); pn = np.array([0.0, 0.0, procs[2], procs[3], procs[4]])
    C = np.zeros((N, 3, 3), np.complex128); Cb = np.zeros((N, 3, 3), np.complex128)
    if procs[0] != 0.0 or procs[1] != 0.0:
        ek = ek_at(np.log(Tcm), lTk, KA, KB, PLL, PRR, PLR, y, om, z)
        C, Cb = fc.collisions_core(R, Rb, x, z, Tcm, y, ek, nnk, pe, scale, 1.0, GLd, GRd, GF)
    if procs[2] != 0.0 or procs[3] != 0.0 or procs[4] != 0.0:
        _, Q = np.linalg.eigh(0.5 * (A + A.conj().T))
        Qh = Q.conj().T
        Dn = np.zeros((N, 3, 3), np.complex128); Db = np.zeros((N, 3, 3), np.complex128)
        for i in range(N):
            X = Qh @ R[i] @ Q; Xb = Qh @ Rb[i] @ Q
            for a in range(3):
                Dn[i, a, a] = X[a, a].real; Db[i, a, a] = Xb[a, a].real
        ek0 = (np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
               np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)))
        Cn, Cbn = fc.collisions_core(Dn, Db, x, z, Tcm, y, ek0, nnk, pn, scale, 1.0, GLd, GRd, GF)
        for i in range(N):
            C[i] += Q @ Cn[i] @ Qh; Cb[i] += Q @ Cbn[i] @ Qh
    return C, Cb


@nb.njit(cache=True)
def coll_any(useJ, fast, Tcm, Tg, A, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd):
    if useJ and fast:
        return coll_frame(Tcm, Tg, A, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
    return coll_full(Tcm, Tg, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)


@nb.njit(cache=True)
def state_rho(Tcm, row, A, n, nb_, y, M, lep, bary, useJ):
    mu = np.sqrt(2.0) * GF * Tcm**3
    Om = omegas(Tcm, row, y, M); Hl = hlep_of(Tcm, row, A, lep, bary)
    U, Ub = bases(Om, A, Hl, mu, useJ)
    R, Rb = rhos(U, Ub, n, nb_)
    return R, Rb, U, Ub


@nb.njit(cache=True)
def asym(R, Rb, w):
    wt = w / (2 * np.pi**2)
    A = np.zeros((3, 3), np.complex128)
    for i in range(R.shape[0]):
        A += wt[i] * (R[i] - Rb[i])
    return A


@nb.njit(cache=True)
def evolve(T0, Tend, Ttrans, A, n, nb_, y, w, om, M, lep, bary, lT, tab, c_osc, c_coll, c_cr, hmax, hcmax, s_out, gap_floor,
           lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd, gam_coef, fast):
    """Integrate from T0 to Tend.  Returns A_flavour at s_out (in ATAO-V: rebuilt from the populations), the mismatch
    |A - sum wt (rho - rhob)| / |A| at s_out, final state, counters, and the largest O(1/R) residual seen."""
    s = 0.0; s_end = np.log(T0 / Tend); s_tr = np.log(T0 / Ttrans) if Ttrans > 0 else 1e30
    nout = s_out.size
    Aout = np.zeros((nout, 3, 3), np.complex128); mis = np.zeros(nout); kout = 0
    nsub_tot = 0; nmacro = 0; rmax = 0.0
    ymax = y[y.size - 1]
    psum = 0.0
    for q in range(5):
        psum = max(psum, procs[q])
    useJ = s_tr > 0.0
    while kout < nout:
        Tcm = T0 * np.exp(-s); row = interp(lT, tab, np.log(Tcm))
        R, Rb, U, Ub = state_rho(Tcm, row, A, n, nb_, y, M, lep, bary, useJ)
        if not useJ:
            A = asym(R, Rb, w)
        while kout < nout and s_out[kout] <= s + 1e-12:
            Aout[kout] = A
            A2 = asym(R, Rb, w)
            mis[kout] = np.sqrt(np.sum(np.abs(A - A2) ** 2)) / (np.sqrt(np.sum(np.abs(A) ** 2)) + 1e-300)
            kout += 1
        if kout >= nout or s >= s_end - 1e-15:
            break
        if useJ and s >= s_tr - 1e-15:
            # switch to ATAO-V: project rho, rhob on the bases of +-Omega_i + H_lep
            useJ = False
            R, Rb, U, Ub = state_rho(Tcm, row, A, n, nb_, y, M, lep, bary, True)
            Om = omegas(Tcm, row, y, M); Hl = hlep_of(Tcm, row, A, lep, bary)
            U, Ub = bases(Om, A, Hl, 0.0, False)
            n = project(U, R); nb_ = project(Ub, Rb)
            R, Rb = rhos(U, Ub, n, nb_)
            A = asym(R, Rb, w)
        Tg = row[0] * Tcm
        C0, Cb0 = coll_any(useJ, fast, Tcm, Tg, A, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
        G, F, dn, dnb, H, knorm, R_, Rb_, Hl, resid = rhs(Tcm, row, A, n, nb_, y, w, M, lep, bary, useJ, C0, Cb0, gap_floor)
        hc = min(hcmax, s_end - s)
        if useJ and s_tr - s > 1e-15:
            hc = min(hc, s_tr - s)
        if kout < nout:
            hc = min(hc, max(s_out[kout] - s, 1e-12))
        gam = gam_coef * scale * psum * GF * GF * Tg**4 * Tcm * ymax / H
        if gam > 0:
            hc = min(hc, c_coll / gam)
        if knorm > 0:
            hc = min(hc, c_cr / knorm)
        Ah, nh, nbh, sh, ns1, r1 = _advance(T0, s, s + 0.5 * hc, A.copy(), n.copy(), nb_.copy(), y, w, M, lep, bary, useJ, lT, tab,
                                            C0, Cb0, c_osc, hmax, gap_floor)
        Tm = T0 * np.exp(-sh); rowm = interp(lT, tab, np.log(Tm))
        Rm, Rbm, Um, Ubm = state_rho(Tm, rowm, Ah, nh, nbh, y, M, lep, bary, useJ)
        C1, Cb1 = coll_any(useJ, fast, Tm, rowm[0] * Tm, Ah, Rm, Rbm, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
        A, n, nb_, s, ns2, r2 = _advance(T0, s, s + hc, A, n, nb_, y, w, M, lep, bary, useJ, lT, tab, C1, Cb1, c_osc, hmax, gap_floor)
        nsub_tot += ns1 + ns2; nmacro += 1
        rmax = max(rmax, r2)
    return Aout, mis, A, n, nb_, nsub_tot, nmacro, rmax


class ATAO:
    """Driver (same grid conventions and tables as sfqke_fc.SFQKE_FC).  Ttrans: ATAO-V switch temperature T_cm [MeV]
    (<= 0: never switch)."""

    def __init__(self, hier="NH", N=40, ymax=20.0, T0=20.0, lep=1.0, bary=1.0, procs=(1, 1, 1, 1, 1), scale=1.0,
                 table=None, ektab=None, nT=600, gam_coef=2.0):
        self.N, self.T0, self.lep, self.bary = N, T0, float(lep), float(bary)
        self.procs = np.array(procs, float); self.scale = float(scale); self.gam_coef = float(gam_coef)
        h = HIER[hier]
        self.U = pmns(TH12, TH13, h["th23"])
        self.M = (self.U @ np.diag([0.0, DM21, h["dm31"]]) @ self.U.T).astype(np.complex128)
        self.y, self.w = uniform_grid(N, ymax)
        self.om = self.w / self.y**2
        self.lT, self.tab = table if table is not None else thermo_table(T0=T0)
        self.ektab = ektab if ektab is not None else ekern_table(self.y, self.om, self.lT, self.tab, nT=nT, T0=T0)
        self.nnk = fc.nunu_kernels(self.y, self.om, interp="logit", extrap=False)
        gl = SW2 - 0.5
        self.GLd = np.array([gl + 1.0, gl, gl]); self.GRd = np.array([SW2, SW2, SW2])

    def initial(self, xi):
        """Flavour-diagonal Fermi-Dirac start projected on the initial ATAO bases."""
        xi = np.asarray(xi, float)
        Rf = np.zeros((self.N, 3, 3), complex); Rbf = np.zeros((self.N, 3, 3), complex)
        for i, yy in enumerate(self.y):
            Rf[i] = np.diag(1 / (np.exp(yy - xi) + 1)); Rbf[i] = np.diag(1 / (np.exp(yy + xi) + 1))
        A = asym(Rf, Rbf, self.w)
        row = interp(self.lT, self.tab, np.log(self.T0))
        _, _, U, Ub = state_rho(self.T0, row, A, np.zeros((self.N, 3)), np.zeros((self.N, 3)), self.y, self.M, self.lep, self.bary, True)
        return A, project(U, Rf), project(Ub, Rbf)

    def run(self, xi, Tend=0.8, Ttrans=2.2, n_out=300, c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3, gap_floor=1e-3, fast=True):
        A, n, nb_ = self.initial(xi)
        s_out = np.linspace(0, np.log(self.T0 / Tend), n_out)
        lTk, KA, KB, PLL, PRR, PLR = self.ektab
        Aout, mis, A, n, nb_, nsub, nmacro, rmax = evolve(
            self.T0, Tend, Ttrans, A, n, nb_, self.y, self.w, self.om, self.M, self.lep, self.bary, self.lT, self.tab,
            c_osc, c_coll, c_cr, hmax, hcmax, s_out, gap_floor, lTk, KA, KB, PLL, PRR, PLR, self.nnk, self.procs, self.scale,
            self.GLd, self.GRd, self.gam_coef, fast)
        T = self.T0 * np.exp(-s_out)
        dn = np.array([np.real(np.diag(D)) for D in Aout])
        dnavg = np.array([[sum(self.U[a, k] ** 2 * (self.U.T @ D @ self.U)[k, k].real for k in range(3)) for a in range(3)]
                          for D in Aout])
        return dict(T=T, dn=dn, dnavg=dnavg, A=Aout, mismatch=mis, nsteps=nsub, nmacro=nmacro, resid_max=rmax, n=n, nb=nb_)

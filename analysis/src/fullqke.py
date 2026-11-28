"""Full-matrix code (code C in output headers): direct momentum-resolved mean-field QKE with V_lep, without the synchronized or adiabatic ansatz.

Equations (conjugate convention of sfqke_fc / atao; units MeV; time variable s = ln a, rates divided by H):
    d rho_i/dt  = -i[ Omega_i + mu A + H_lep(A), rho_i ]  + C_i
    d rhob_i/dt = -i[-Omega_i + mu A + H_lep(A), rhob_i ] + Cb_i
    A = sum_i wt_i (rho_i - rhob_i),  wt_i = w_i / (2 pi^2),  mu = sqrt2 G_F T_cm^3
Omega_i (vacuum + thermal e/mu potentials), H_lep (muon + baryon term), Hubble rate, thermodynamic table, grid and collision
integrals (fullcoll.collisions_core on the full flavour matrices, no common-frame projection) are those of atao.py / sfqke_fc.py.
It differs from the synchronized code (sfqke_fc.py) and ATAO (atao.py) only in how the flavor evolution of the individual modes is
solved: every rho_i, rhob_i is an independent 3x3 matrix (same physics; tests in tests/test_fullqke.py).

Numerics.
  * Oscillation substep (collisions C frozen, flavour basis, MeV): exponential midpoint (2nd-order Magnus).  The midpoint
    Hamiltonian uses A_m predicted from the exact asymmetry equation dA/ds = -i[H_lep,A]/H - i sum wt [Omega_i, rho_i+rhob_i]/H
    + sum wt (C_i - Cb_i)/H, in which mu drops out, so the predictor is not stiff.  Then per mode
        rho_i <- E_i (rho_i + h C_i/(2H)) E_i^dag + h C_i/(2H),   E_i = exp(-i h (Omega_i + mu A_m + H_lep(A_m))/H)  at s + h/2,
    which is unitary in the collisionless limit and second order (the collision source is injected continuously, not kicked,
    so its rapidly rotating part is not aliased).  After every substep A is rebuilt from the rho_i (exact closure).
    Step: h = theta / lambda, lambda = sqrt2 (mu |A|_0 + |H_lep|_0 + max_i |Omega_i|_0) / H, |X|_0 = Frobenius norm of the
    traceless part (an upper bound of the eigenvalue spread / sqrt2), i.e. theta = largest phase advance per substep.
  * Collision macro step: C evaluated at the macro-step start, half-step evolution, C re-evaluated there (cext = 0, default; the
    linear extrapolation cext = 1 fails to converge for large fast components); full step with the midpoint C.  hc <= hcmax (default 5e-4), c_coll/Gamma, c_cr/(slow rotation rate of A).  Default damp = 0: the full collision term is
    frozen as a source (exactly conservative); the fast components are then not damped by collisions (see coll_split, damp = 1).
  * The midpoint Hubble rate includes the collisional trace change (hubble_mid); with damp = 1 the predictor includes the damping
    contribution to dA/ds lagged by one substep; damp = 0 is the default of this module.
Validity: homogeneous, isotropic mean field.  No adiabatic or synchronization assumption; instabilities of homogeneous modes are
followed nonlinearly.  Cost ~ (mu gap / H) / theta substeps per e-fold.
"""
import numpy as np
import numba as nb
from sfqke_fc import interp, expmh, uniform_grid, thermo_table, ekern_table, HIER, DM21, TH12, TH13, pmns
import atao as at
import fullcoll as fc
from units import GF, MPL, SW2


@nb.njit(cache=True)
def _herm(X):
    return 0.5 * (X + X.conj().T)


@nb.njit(cache=True)
def _fro0(X):
    """Frobenius norm of the traceless part of a 3x3 matrix."""
    tr = (X[0, 0] + X[1, 1] + X[2, 2]) / 3.0
    s = 0.0
    for a in range(3):
        for b in range(3):
            v = X[a, b] - (tr if a == b else 0.0)
            s += v.real**2 + v.imag**2
    return np.sqrt(s)


@nb.njit(cache=True)
def asym(R, Rb, w):
    wt = w / (2 * np.pi**2)
    A = np.zeros((3, 3), np.complex128)
    for i in range(R.shape[0]):
        A += wt[i] * (R[i] - Rb[i])
    return A


@nb.njit(cache=True)
def hubble(Tcm, row, y, w, R, Rb):
    e = 0.0
    for i in range(y.size):
        e += w[i] * y[i] * (R[i, 0, 0].real + R[i, 1, 1].real + R[i, 2, 2].real
                            + Rb[i, 0, 0].real + Rb[i, 1, 1].real + Rb[i, 2, 2].real)
    return np.sqrt(8 * np.pi * (np.exp(row[3]) + e * Tcm**4 / (2 * np.pi**2)) / 3.0) / MPL


@nb.njit(cache=True)
def hubble_mid(Tcm, row, y, w, R, Rb, C, Cb, fac):
    """Hubble rate with the neutrino traces advanced by fac * Tr C (fac = h/(2H): midpoint of a substep with frozen C)."""
    e = 0.0
    for i in range(y.size):
        t = 0.0
        for a in range(3):
            t += R[i, a, a].real + Rb[i, a, a].real + fac * (C[i, a, a].real + Cb[i, a, a].real)
        e += w[i] * y[i] * t
    return np.sqrt(8 * np.pi * (np.exp(row[3]) + e * Tcm**4 / (2 * np.pi**2)) / 3.0) / MPL


@nb.njit(cache=True)
def slow_rhs(Om, R, Rb, w, C, Cb):
    """-i sum wt [Omega_i, rho_i + rhob_i] and sum wt (C_i - Cb_i) [MeV x dimensionless]."""
    wt = w / (2 * np.pi**2)
    prec = np.zeros((3, 3), np.complex128); coll = np.zeros((3, 3), np.complex128)
    for i in range(R.shape[0]):
        S = R[i] + Rb[i]
        prec += wt[i] * (-1j) * (Om[i] @ S - S @ Om[i])
        coll += wt[i] * (C[i] - Cb[i])
    return prec, coll


@nb.njit(cache=True)
def substeps(T0, s, s_tgt, R, Rb, y, w, M, lep, bary, musc, lT, tab, C, Cb, theta, hmax):
    """Advance (R, Rb) from s to s_tgt with collisions C, Cb [MeV, flavour basis] frozen.  musc scales the nu-nu term (1 = physical;
    0 for tests).  Returns R, Rb, s, number of substeps."""
    N = y.size
    nsub = 0
    while s < s_tgt - 1e-15:
        Tcm = T0 * np.exp(-s); row = interp(lT, tab, np.log(Tcm))
        Om = at.omegas(Tcm, row, y, M)
        A = asym(R, Rb, w)
        Hl = at.hlep_of(Tcm, row, A, lep, bary)
        H = hubble(Tcm, row, y, w, R, Rb)
        mu = musc * np.sqrt(2.0) * GF * Tcm**3
        om0 = 0.0
        for i in range(N):
            om0 = max(om0, _fro0(Om[i]))
        lam = np.sqrt(2.0) * (mu * _fro0(A) + _fro0(Hl) + om0) / H
        h = min(hmax, theta / lam)
        if s + h > s_tgt:
            h = s_tgt - s
        # predictor for A at the midpoint (mu-free asymmetry equation, H_lep rotation exact)
        prec, coll = slow_rhs(Om, R, Rb, w, C, Cb)
        E2 = expmh(Hl / H, 0.5 * h)
        Am = _herm(E2 @ (A + 0.5 * h * (prec + coll) / H) @ E2.conj().T)
        sm = s + 0.5 * h
        Tm = T0 * np.exp(-sm); rowm = interp(lT, tab, np.log(Tm))
        Omm = at.omegas(Tm, rowm, y, M)
        Hlm = at.hlep_of(Tm, rowm, Am, lep, bary)
        Hm = hubble_mid(Tm, rowm, y, w, R, Rb, C, Cb, 0.5 * h / H)
        J = musc * np.sqrt(2.0) * GF * Tm**3 * Am + Hlm
        for i in range(N):
            E = expmh(_herm(Omm[i] + J) / Hm, h)
            Eb = expmh(_herm(-Omm[i] + J) / Hm, h)
            Ci = (0.5 * h / Hm) * C[i]; Cbi = (0.5 * h / Hm) * Cb[i]
            R[i] = _herm(E @ (R[i] + Ci) @ E.conj().T + Ci)
            Rb[i] = _herm(Eb @ (Rb[i] + Cbi) @ Eb.conj().T + Cbi)
        s += h; nsub += 1
    return R, Rb, s, nsub


@nb.njit(cache=True)
def jacobi3(H, V, tol, maxsw):
    """In place: cyclic complex Jacobi diagonalization of the Hermitian 3x3 H (H <- W^dag H W, V <- V W).  Each rotation is
    W = diag(1, e^{-i phi}) R_NR (Numerical Recipes real Jacobi rotation after removing the phase of H_pq).  Stops when the
    off-diagonal norm is below tol times the Frobenius norm.  Returns the number of sweeps."""
    nrm = 0.0
    for a in range(3):
        for b in range(3):
            nrm += H[a, b].real**2 + H[a, b].imag**2
    nrm = np.sqrt(nrm) + 1e-300
    for sw in range(maxsw):
        off = abs(H[0, 1])**2 + abs(H[0, 2])**2 + abs(H[1, 2])**2
        if np.sqrt(off) < tol * nrm:
            return sw
        for pq in range(3):
            p = 0 if pq < 2 else 1
            q = 1 if pq == 0 else 2
            h = H[p, q]; ah = abs(h)
            if ah < 1e-300:
                continue
            ec = np.conj(h) / ah                       # e^{-i phi}
            a = H[p, p].real; b = H[q, q].real
            zeta = (b - a) / (2.0 * ah)
            t = 1.0 / (abs(zeta) + np.sqrt(1.0 + zeta * zeta))
            if zeta < 0:
                t = -t
            c = 1.0 / np.sqrt(1.0 + t * t); s = t * c
            wqp = -s * ec; wqq = c * ec                # W[p,p] = c, W[p,q] = s, W[q,p] = wqp, W[q,q] = wqq
            for k in range(3):                         # H <- H W
                hp = H[k, p]; hq = H[k, q]
                H[k, p] = hp * c + hq * wqp; H[k, q] = hp * s + hq * wqq
            for k in range(3):                         # H <- W^dag H
                hp = H[p, k]; hq = H[q, k]
                H[p, k] = c * hp + np.conj(wqp) * hq; H[q, k] = s * hp + np.conj(wqq) * hq
            H[p, q] = 0.0; H[q, p] = 0.0
            for k in range(3):                         # V <- V W
                vp = V[k, p]; vq = V[k, q]
                V[k, p] = vp * c + vq * wqp; V[k, q] = vp * s + vq * wqq
    return maxsw


@nb.njit(cache=True)
def _rotate(X, Vt, ev, h, Cs):
    """Return Vt [e^{-i ev h} (Vt^dag (X + Cs) Vt) e^{+i ev h}] Vt^dag + Cs, Hermitized."""
    Y = Vt.conj().T @ (X + Cs) @ Vt
    for a in range(3):
        for b in range(3):
            Y[a, b] *= np.exp(-1j * (ev[a] - ev[b]) * h)
    Z = Vt @ Y @ Vt.conj().T + Cs
    return 0.5 * (Z + Z.conj().T)


@nb.njit(cache=True, inline="always")
def _mm(A, B, O):
    """O = A B (3x3)."""
    for a in range(3):
        for b in range(3):
            O[a, b] = A[a, 0] * B[0, b] + A[a, 1] * B[1, b] + A[a, 2] * B[2, b]


@nb.njit(cache=True, inline="always")
def _mhm(A, B, O):
    """O = A^dag B (3x3)."""
    for a in range(3):
        for b in range(3):
            O[a, b] = np.conj(A[0, a]) * B[0, b] + np.conj(A[1, a]) * B[1, b] + np.conj(A[2, a]) * B[2, b]


@nb.njit(cache=True, inline="always")
def _mmh(A, B, O):
    """O = A B^dag (3x3)."""
    for a in range(3):
        for b in range(3):
            O[a, b] = A[a, 0] * np.conj(B[b, 0]) + A[a, 1] * np.conj(B[b, 1]) + A[a, 2] * np.conj(B[b, 2])


@nb.njit(cache=True)
def slow_rhs_fast(Om, R, Rb, w, C, Cb):
    """As slow_rhs (explicit loops)."""
    prec = np.zeros((3, 3), np.complex128); coll = np.zeros((3, 3), np.complex128)
    for i in range(R.shape[0]):
        wt = w[i] / (2 * np.pi**2)
        for a in range(3):
            for b in range(3):
                c = 0.0j
                for k in range(3):
                    c += Om[i, a, k] * (R[i, k, b] + Rb[i, k, b]) - (R[i, a, k] + Rb[i, a, k]) * Om[i, k, b]
                prec[a, b] += -1j * wt * c
                coll[a, b] += wt * (C[i, a, b] - Cb[i, a, b])
    return prec, coll


@nb.njit(cache=True)
def substeps_fast(T0, s, s_tgt, R, Rb, y, w, M, lep, bary, musc, lT, tab, C, Cb, theta, hmax, jtol, G, Gb):
    """As substeps, but each per-mode exponential uses the eigenbasis of the common J = mu A_m + H_lep (one LAPACK eigh per
    substep) refined by jacobi3 (the modes are nearly diagonal there).  Exact to the Jacobi tolerance jtol; unitary.
    Explicit 3x3 loops with preallocated work arrays (no BLAS calls in the mode loop).
    G, Gb [MeV] (N,3,3): collisional damping rates of the components of rho_i, rhob_i that are off-diagonal in the mode's own
    eigenbasis (labelled by ascending eigenvalue; see coll_split).  Applied as exact factors exp(-G_ab h/H) after the rotation,
    so the damping co-rotates with these fast components.  G = 0: collisions enter only through the frozen source C."""
    N = y.size
    nsub = 0; maxsw = 0
    T1 = np.empty((3, 3), np.complex128); Ot = np.empty((3, 3), np.complex128); Ht = np.empty((3, 3), np.complex128)
    W = np.empty((3, 3), np.complex128); Vt = np.empty((3, 3), np.complex128); X = np.empty((3, 3), np.complex128)
    Y = np.empty((3, 3), np.complex128); Z = np.empty((3, 3), np.complex128); Cs = np.empty((3, 3), np.complex128)
    ev = np.zeros(3); ph = np.empty(3, np.complex128); rk = np.zeros(3, np.int64)
    Aacc = np.zeros((3, 3), np.complex128); hsum = 0.0
    dY = np.empty((3, 3), np.complex128); dR = np.empty((3, 3), np.complex128)
    dAd = np.zeros((3, 3), np.complex128)          # damping contribution to dA/ds from the previous substep (lagged, per e-fold)
    anyG = False
    for i in range(N):
        for a in range(3):
            for b in range(3):
                if G[i, a, b] > 0.0 or Gb[i, a, b] > 0.0:
                    anyG = True
    wt2 = w / (2 * np.pi**2)
    while s < s_tgt - 1e-15:
        Tcm = T0 * np.exp(-s); row = interp(lT, tab, np.log(Tcm))
        Om = at.omegas(Tcm, row, y, M)
        A = asym(R, Rb, w)
        Hl = at.hlep_of(Tcm, row, A, lep, bary)
        H = hubble(Tcm, row, y, w, R, Rb)
        mu = musc * np.sqrt(2.0) * GF * Tcm**3
        om0 = 0.0
        for i in range(N):
            om0 = max(om0, _fro0(Om[i]))
        lam = np.sqrt(2.0) * (mu * _fro0(A) + _fro0(Hl) + om0) / H
        h = min(hmax, theta / lam)
        if s + h > s_tgt:
            h = s_tgt - s
        prec, coll = slow_rhs_fast(Om, R, Rb, w, C, Cb)
        E2 = expmh(Hl / H, 0.5 * h)
        Am = _herm(E2 @ (A + 0.5 * h * ((prec + coll) / H + dAd)) @ E2.conj().T)
        sm = s + 0.5 * h
        Tm = T0 * np.exp(-sm); rowm = interp(lT, tab, np.log(Tm))
        Omm = at.omegas(Tm, rowm, y, M)
        Hlm = at.hlep_of(Tm, rowm, Am, lep, bary)
        Hm = hubble_mid(Tm, rowm, y, w, R, Rb, C, Cb, 0.5 * h / H)
        J = _herm(musc * np.sqrt(2.0) * GF * Tm**3 * Am + Hlm) / Hm
        jev, VJ = np.linalg.eigh(J)
        VJ = np.ascontiguousarray(VJ)
        cfac = 0.5 * h / Hm
        Aacc += h * Am; hsum += h
        if anyG:
            dAd[:, :] = 0.0
        for i in range(N):
            _mm(Omm[i], VJ, T1); _mhm(VJ, T1, Ot)
            for a in range(3):
                for b in range(3):
                    Ot[a, b] = Ot[a, b] / Hm
            for sg in range(2):
                sgn = 1.0 if sg == 0 else -1.0
                for a in range(3):
                    for b in range(3):
                        Ht[a, b] = sgn * Ot[a, b]
                        W[a, b] = 1.0 if a == b else 0.0
                    Ht[a, a] += jev[a]
                nsw = jacobi3(Ht, W, jtol, 12)
                if nsw > maxsw:
                    maxsw = nsw
                for a in range(3):
                    ph[a] = np.exp(-1j * Ht[a, a].real * h)
                for a in range(3):                      # rank of each eigenvalue (labels of G)
                    r = 0
                    for b in range(3):
                        if Ht[b, b].real < Ht[a, a].real or (Ht[b, b].real == Ht[a, a].real and b < a):
                            r += 1
                    rk[a] = r
                _mm(VJ, W, Vt)
                for a in range(3):
                    for b in range(3):
                        if sg == 0:
                            Cs[a, b] = cfac * C[i, a, b]; X[a, b] = R[i, a, b] + Cs[a, b]
                        else:
                            Cs[a, b] = cfac * Cb[i, a, b]; X[a, b] = Rb[i, a, b] + Cs[a, b]
                _mm(X, Vt, T1); _mhm(Vt, T1, Y)
                for a in range(3):
                    for b in range(3):
                        Y[a, b] *= ph[a] * np.conj(ph[b])
                        dY[a, b] = 0.0
                        if a != b:
                            g = G[i, rk[a], rk[b]] if sg == 0 else Gb[i, rk[a], rk[b]]
                            if g > 0.0:
                                f = np.exp(-g * h / Hm)
                                dY[a, b] = Y[a, b] * (f - 1.0)
                                Y[a, b] *= f
                if anyG:                                # damping change of rho, for the next predictor
                    _mm(Vt, dY, T1); _mmh(T1, Vt, dR)
                    sw_ = wt2[i] / h if sg == 0 else -wt2[i] / h
                    for a in range(3):
                        for b in range(3):
                            dAd[a, b] += sw_ * dR[a, b]
                _mm(Vt, Y, T1); _mmh(T1, Vt, Z)
                for a in range(3):
                    for b in range(3):
                        v = 0.5 * (Z[a, b] + np.conj(Z[b, a])) + Cs[a, b]
                        if sg == 0:
                            R[i, a, b] = v
                        else:
                            Rb[i, a, b] = v
        s += h; nsub += 1
    return R, Rb, s, nsub, maxsw, Aacc, hsum


@nb.njit(cache=True)
def desync(R, Rb, w):
    """Off-diagonal content of all modes in the eigenbasis Q of A, relative to their diagonal content (weighted by wt):
    sqrt(sum wt |offdiag(Q^dag rho Q)|^2 / sum wt |diag(Q^dag rho Q)|^2), rho and rhob together.  ~ O(Omega/(mu gap)) in a
    synchronized state; grows exponentially in a synchronization instability."""
    wt = w / (2 * np.pi**2)
    A = asym(R, Rb, w)
    _, Q = np.linalg.eigh(_herm(A))
    Qh = Q.conj().T
    so = 0.0; sd = 0.0
    for i in range(R.shape[0]):
        for X in (Qh @ R[i] @ Q, Qh @ Rb[i] @ Q):
            for a in range(3):
                for b in range(3):
                    v = abs(X[a, b])**2
                    if a == b:
                        sd += wt[i] * v
                    else:
                        so += wt[i] * v
    return np.sqrt(so / sd)


@nb.njit(cache=True)
def coll_split(Tcm, row, R, Rb, y, w, om, M, lep, bary, musc, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd, gcap):
    """Collision term split for the frozen-collision macro step.  In the eigenbasis U_i of each mode's Hamiltonian
    (Omega_i + mu A + H_lep for rho_i, -Omega_i + mu A + H_lep for rhob_i; atao.bases, ascending eigenvalues) the off-diagonal
    components rotate at ~lambda, so a collision term frozen over a macro step cannot damp them.  With rho_slow_i = U_i diag(U_i^dag
    rho_i U_i) U_i^dag and delta_i = C_i(rho) - C_i(rho_slow) (the response to the fast components):
      source  Csrc_i = C_i(rho_slow) + U_i diag(U_i^dag delta_i U_i) U_i^dag   (applied continuously, frozen),
      damping G_i,ab = max(0, -Re[(U^dag delta U)_ab conj((U^dag rho U)_ab)] / |(U^dag rho U)_ab|^2),  a != b,
    applied in substeps_fast as exp(-G h/H) to the co-rotating components.  Linear-response (decoherence-rate) approximation;
    the off-diagonal response is replaced by a pure damping (its frequency shift, ~G << lambda, is dropped).  G is set to 0 where
    |rho_ab| < 1e-9 sqrt(rho_aa^2 + rho_bb^2) (response not resolved) and capped at gcap [MeV].  Returns Csrc, Cbsrc, G, Gb [MeV]."""
    N = y.size
    Tg = row[0] * Tcm
    Cf, Cbf = at.coll_full(Tcm, Tg, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
    Om = at.omegas(Tcm, row, y, M)
    A = asym(R, Rb, w)
    Hl = at.hlep_of(Tcm, row, A, lep, bary)
    mu = musc * np.sqrt(2.0) * GF * Tcm**3
    U, Ub = at.bases(Om, A, Hl, mu, True)
    Rs = np.zeros_like(R); Rbs = np.zeros_like(Rb)
    for i in range(N):
        for sg in range(2):
            V = U[i] if sg == 0 else Ub[i]
            X = R[i] if sg == 0 else Rb[i]
            Y = V.conj().T @ X @ V
            Dg = np.zeros((3, 3), np.complex128)
            for a in range(3):
                Dg[a, a] = Y[a, a].real
            Xs = V @ Dg @ V.conj().T
            if sg == 0:
                Rs[i] = Xs
            else:
                Rbs[i] = Xs
    Cs, Cbs = at.coll_full(Tcm, Tg, Rs, Rbs, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
    G = np.zeros((N, 3, 3)); Gb = np.zeros((N, 3, 3))
    Csrc = Cs.copy(); Cbsrc = Cbs.copy()
    for i in range(N):
        for sg in range(2):
            V = U[i] if sg == 0 else Ub[i]
            X = R[i] if sg == 0 else Rb[i]
            dl = (Cf[i] - Cs[i]) if sg == 0 else (Cbf[i] - Cbs[i])
            Dm = V.conj().T @ dl @ V
            Y = V.conj().T @ X @ V
            Dg = np.zeros((3, 3), np.complex128)
            for a in range(3):
                Dg[a, a] = Dm[a, a]
                for b in range(3):
                    if a != b:
                        den = abs(Y[a, b]) ** 2
                        if den > 1e-18 * (Y[a, a].real ** 2 + Y[b, b].real ** 2) and den > 0.0:
                            g = -(Dm[a, b] * np.conj(Y[a, b])).real / den
                            g = min(max(g, 0.0), gcap)
                            if sg == 0:
                                G[i, a, b] = g
                            else:
                                Gb[i, a, b] = g
            if sg == 0:
                Csrc[i] += V @ Dg @ V.conj().T
            else:
                Cbsrc[i] += V @ Dg @ V.conj().T
    return Csrc, Cbsrc, G, Gb


@nb.njit(cache=True)
def evolve(T0, s, s_end, R, Rb, y, w, om, M, lep, bary, musc, lT, tab, theta, hmax, hcmax, c_coll, c_cr,
           lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd, gam_coef, jtol, damp, cext):
    """Integrate from s to s_end (s = ln(T0/T_cm)).  jtol > 0: substeps_fast with Jacobi tolerance jtol; jtol <= 0: substeps
    (LAPACK exponential per mode, reference; no damping split).  damp = 1: collision term split by coll_split (frozen source plus
    co-rotating damping of the fast components; its instantaneous flavor non-conservation oscillates with the fast
    components and does not accumulate: against directly evaluated collisions (N = 8, musc = 1e-3) it reproduces the fast
    components to 0.3%, A to 4e-4 and Delta L_e to 0.08%; production default of script 60); damp = 0: the full collision term frozen
    as a source (exactly conservative; under-damps the fast components by 9-12% in the same benchmark).
    cext = 1: the midpoint collision term of a macro step is extrapolated linearly from the collision terms at the starts of this and
    the previous macro step (conservative, no extra evolution).  It does NOT converge when the fast components are large (their
    response is not smooth between macro steps), so it is not used.  cext = 0 (default): half-step evaluation.
    Returns R, Rb, s, substeps, macro steps, max Jacobi sweeps, and the time average of A over [s, s_end] (midpoint values of the
    fast kernel; zero for the reference kernel), which removes the fast ripple of A from the read-out."""
    ymax = y[y.size - 1]
    psum = 0.0
    for q in range(5):
        psum = max(psum, procs[q])
    nsub_tot = 0; nmacro = 0; swmax = 0
    Aint = np.zeros((3, 3), np.complex128); hint = 0.0
    zC = np.zeros_like(R); zG = np.zeros((y.size, 3, 3))
    usedamp = damp != 0 and jtol > 0
    have_prev = False; s_prev = 0.0; Cpv = zC; Cbpv = zC
    while s < s_end - 1e-15:
        Tcm = T0 * np.exp(-s); row = interp(lT, tab, np.log(Tcm)); Tg = row[0] * Tcm
        H = hubble(Tcm, row, y, w, R, Rb)
        gcap = 10.0 * gam_coef * scale * psum * GF * GF * Tg**4 * Tcm * ymax
        G0 = zG; Gb0 = zG
        if psum > 0:
            if usedamp:
                C0, Cb0, G0, Gb0 = coll_split(Tcm, row, R, Rb, y, w, om, M, lep, bary, musc, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale,
                                              GLd, GRd, gcap)
            else:
                C0, Cb0 = at.coll_full(Tcm, Tg, R, Rb, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
        else:
            C0 = zC; Cb0 = zC
        hc = min(hcmax, s_end - s)
        gam = gam_coef * scale * psum * GF * GF * Tg**4 * Tcm * ymax / H
        if gam > 0:
            hc = min(hc, c_coll / gam)
        # slow rotation of A in the flavour basis (collisions are frozen in that basis over hc)
        A = asym(R, Rb, w)
        Om = at.omegas(Tcm, row, y, M)
        prec, coll = slow_rhs(Om, R, Rb, w, C0, Cb0)
        Hl = at.hlep_of(Tcm, row, A, lep, bary)
        rate = (np.sqrt(np.sum(np.abs(prec) ** 2)) / (np.sqrt(np.sum(np.abs(A) ** 2)) + 1e-300) + np.sqrt(2.0) * _fro0(Hl)) / H
        if rate > 0:
            hc = min(hc, c_cr / rate)
        if psum > 0 and cext != 0 and have_prev:
            fx = 0.5 * hc / (s - s_prev)
            C1 = C0 + fx * (C0 - Cpv); Cb1 = Cb0 + fx * (Cb0 - Cbpv); G1 = G0; Gb1 = Gb0
            n1 = 0; sw1 = 0
        elif psum > 0:
            if jtol > 0:
                Rh, Rbh, sh, n1, sw1, _a, _h = substeps_fast(T0, s, s + 0.5 * hc, R.copy(), Rb.copy(), y, w, M, lep, bary, musc, lT, tab, C0, Cb0,
                                                     theta, hmax, jtol, G0, Gb0)
            else:
                Rh, Rbh, sh, n1 = substeps(T0, s, s + 0.5 * hc, R.copy(), Rb.copy(), y, w, M, lep, bary, musc, lT, tab, C0, Cb0, theta, hmax)
                sw1 = 0
            Tm = T0 * np.exp(-sh); rowm = interp(lT, tab, np.log(Tm))
            G1 = zG; Gb1 = zG
            if usedamp:
                C1, Cb1, G1, Gb1 = coll_split(Tm, rowm, Rh, Rbh, y, w, om, M, lep, bary, musc, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale,
                                              GLd, GRd, gcap)
            else:
                C1, Cb1 = at.coll_full(Tm, rowm[0] * Tm, Rh, Rbh, y, om, lTk, KA, KB, PLL, PRR, PLR, nnk, procs, scale, GLd, GRd)
        else:
            C1 = zC; Cb1 = zC; n1 = 0; sw1 = 0; G1 = zG; Gb1 = zG
        if psum > 0:
            Cpv = C0; Cbpv = Cb0; s_prev = s; have_prev = True
        if jtol > 0:
            R, Rb, s, n2, sw2, Aa, ha = substeps_fast(T0, s, s + hc, R, Rb, y, w, M, lep, bary, musc, lT, tab, C1, Cb1, theta, hmax, jtol, G1, Gb1)
            Aint += Aa; hint += ha
        else:
            R, Rb, s, n2 = substeps(T0, s, s + hc, R, Rb, y, w, M, lep, bary, musc, lT, tab, C1, Cb1, theta, hmax)
            sw2 = 0
        nsub_tot += n1 + n2; nmacro += 1; swmax = max(swmax, sw1, sw2)
    if hint > 0:
        Aint = Aint / hint
    return R, Rb, s, nsub_tot, nmacro, swmax, Aint


class FullQKE:
    """Driver.  Same grid, tables and parameters as atao.ATAO / sfqke_fc.SFQKE_FC (NH, N = 40, y <= 20 by default).
    T0 is the reference temperature of the time variable s = ln(T0/T_cm) (the start of the run)."""

    def __init__(self, hier="NH", N=40, ymax=20.0, T0=3.0, lep=1.0, bary=1.0, procs=(1, 1, 1, 1, 1), scale=1.0, musc=1.0,
                 table=None, ektab=None, nT=600, gam_coef=2.0, Ttab=20.0):
        self.N, self.T0, self.lep, self.bary, self.musc = N, float(T0), float(lep), float(bary), float(musc)
        self.procs = np.array(procs, float); self.scale = float(scale); self.gam_coef = float(gam_coef)
        h = HIER[hier]
        self.U = pmns(TH12, TH13, h["th23"])
        self.M = (self.U @ np.diag([0.0, DM21, h["dm31"]]) @ self.U.T).astype(np.complex128)
        self.y, self.w = uniform_grid(N, ymax)
        self.om = self.w / self.y**2
        self.lT, self.tab = table if table is not None else thermo_table(T0=Ttab, Tmin=0.5)
        self.ektab = ektab if ektab is not None else ekern_table(self.y, self.om, self.lT, self.tab, nT=nT, T0=Ttab)
        self.nnk = fc.nunu_kernels(self.y, self.om, interp="logit", extrap=False)
        gl = SW2 - 0.5
        self.GLd = np.array([gl + 1.0, gl, gl]); self.GRd = np.array([SW2, SW2, SW2])

    def state_from_sync(self, Q, n, nb_):
        """rho_i = Q diag(n_i) Q^dag (a synchronized state, e.g. a snapshot of sfqke_fc)."""
        R = np.einsum("ab,ib,cb->iac", Q, n.astype(complex), Q.conj())
        Rb = np.einsum("ab,ib,cb->iac", Q, nb_.astype(complex), Q.conj())
        return np.ascontiguousarray(R), np.ascontiguousarray(Rb)

    def adiabatic(self, R, Rb):
        """Project each mode on the eigenbasis of its own Hamiltonian at T0 (Omega_i + mu A + H_lep for rho_i, -Omega_i + mu A + H_lep
        for rhob_i; atao.bases), keeping its populations there: the adiabatic (ATAO-like) state.  Started from a synchronized state,
        this adds the O(Omega/lambda) tilts and removes most of the fast nutation that the exactly synchronized start excites."""
        from sfqke_fc import interp as _interp
        row = _interp(self.lT, self.tab, np.log(self.T0))
        Om = at.omegas(self.T0, row, self.y, self.M); A = asym(R, Rb, self.w); Hl = at.hlep_of(self.T0, row, A, self.lep, self.bary)
        U, Ub = at.bases(Om, A, Hl, self.musc * np.sqrt(2.0) * GF * self.T0**3, True)
        R2, Rb2 = at.rhos(U, Ub, at.project(U, R), at.project(Ub, Rb))
        return np.ascontiguousarray(R2), np.ascontiguousarray(Rb2)

    def state_fd(self, xi):
        xi = np.asarray(xi, float)
        R = np.array([np.diag(1 / (np.exp(yy - xi) + 1)) for yy in self.y]).astype(complex)
        Rb = np.array([np.diag(1 / (np.exp(yy + xi) + 1)) for yy in self.y]).astype(complex)
        return R, Rb

    @staticmethod
    def seed(R, Rb, eps, rng):
        """Add eps * f_i * (random Hermitian, unit Frobenius norm, traceless) to every rho_i, rhob_i (f_i = trace/3)."""
        R = R.copy(); Rb = Rb.copy()
        for X in (R, Rb):
            for i in range(X.shape[0]):
                Z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
                Z = 0.5 * (Z + Z.conj().T); Z -= np.trace(Z) / 3 * np.eye(3); Z /= np.linalg.norm(Z)
                X[i] += eps * np.trace(X[i]).real / 3 * Z
        return R, Rb

    def advance(self, R, Rb, s, s_end, theta=0.3, hmax=2e-3, hcmax=5e-4, c_coll=0.3, c_cr=0.05, jtol=1e-14, damp=1, cext=0):
        lTk, KA, KB, PLL, PRR, PLR = self.ektab
        return evolve(self.T0, s, s_end, R, Rb, self.y, self.w, self.om, self.M, self.lep, self.bary, self.musc, self.lT, self.tab,
                      theta, hmax, hcmax, c_coll, c_cr, lTk, KA, KB, PLL, PRR, PLR, self.nnk, self.procs, self.scale,
                      self.GLd, self.GRd, self.gam_coef, jtol, int(damp), int(cext))

    def readout(self, R, Rb):
        """A (flavour), its diagonal, the vacuum-mass-basis projection dnavg (as atao.run / scripts 31, 58) and desync."""
        A = asym(R, Rb, self.w)
        U = self.U
        Am = U.T @ A @ U
        dnavg = np.array([sum(U[a, k] ** 2 * Am[k, k].real for k in range(3)) for a in range(3)])
        return A, np.real(np.diag(A)), dnavg, desync(R, Rb, self.w)

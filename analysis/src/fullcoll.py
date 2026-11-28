"""Full 2->2 neutrino collision integrals with Fermi-Dirac statistics, full 3x3 flavour structure, rho != rhobar
(used by the momentum-resolved code sfqke_fc.py and by atao.py and fullqke.py). Equations labelled F1-F12 below.

What is computed
----------------
For every comoving momentum bin y_i = p_i/T_cm the collision terms C_i = (d rho_i/dt)_coll and Cb_i = (d rhob_i/dt)_coll
in MeV (same units and meaning as the collision part of mqke.species_rhs, i.e. BEFORE division by H).
rho[N,3,3], rhob[N,3,3] are complex Hermitian, flavour basis (e, mu, tau); rhob is in the CONJUGATE (Sigl-Raffelt,
"transposed") convention rhob_ij = <b_i^dag b_j>, as in mqke/sfqke and in Froustey-Pitrou-Volpe 2008.01074.
Processes (switch array `procs`, each entry a rate multiplier, 0 = off):
   procs[0]  nu e+- -> nu e+-          (F3, F5)   [LIT 1606.06986 Eqs. (2.8)-(2.10); 2012.02726 Eq. (A.2)]
   procs[1]  nu nubar <-> e- e+        (F4, F6)   [LIT 1606.06986 Eqs. (2.4)-(2.5); 2012.02726 Eq. (A.3)]
   procs[2]  nu nu -> nu nu            (F7)       [LIT 2008.01074 Eqs. (2.22)-(2.23)]
   procs[3]  nu nubar -> nu nubar scattering (F8) [LIT 2008.01074 Eqs. (2.22), (2.24)]
   procs[4]  nu nubar <-> nu' nubar' pair    (F9) [LIT 2008.01074 Eqs. (2.22), (2.25)]
Antineutrino terms: Ib = I with rho <-> rhob and g_L <-> g_R  [LIT 2008.01074 App. E, last bullet] (F10).
e+- : Fermi-Dirac at T_gamma, zero chemical potential, mass m_e kept (x = m_e/T_cm), no QED thermal mass  [ASSUMED].
Overall normalisation: C_phys(y_i) = G_F^2 T_cm^5 / ((2 pi)^3 y_i^2) * I_i   [LIT 1606.06986 App. A; FortEPiaNO
collTermFactor/cf], I_i the dimensionless 2-D integral over (y2, y3).

Kernels (D functions, Pi functions): D1, D2, D3 closed forms transcribed from FortEPiaNO v1.4.0 sources/interactions.f90
(GPL-3; Gariazzo, de Salas, Pastor 1905.11290; Bennett et al. 2012.02726), which implement the integrals of
1606.06986 App. A (checked numerically in tests/test_fullcoll.py).  Pi functions: 2012.02726 Eq. (A.4).

Two quadrature modes for the e+- integrals
   mode "fp":   e+- momentum integrated on the neutrino grid nodes with the grid weights, gain and loss evaluated
                separately at the same points (replicates FortEPiaNO; used to validate against it).
   mode "phys": e+- energy integrated with kink-adapted composite Gauss-Legendre + Gauss-Laguerre tail (accurate to
                ~1e-9); scattering rates for upward transfers set by exact detailed balance from the downward rates
                (F11).  Then C = 0 exactly for Fermi-Dirac at T_gamma with any xi, and nu e scattering conserves each
                flavour's nu and nubar numbers exactly on the grid.
Interpolation of rho(y4) in the nu-nu terms (y4 = y1 + y2 - y3 is off-grid on a Gauss-Laguerre grid)
   interp "fp":    linear in rho_aa/f_FD(y) (diagonal) and in rho_ab (off-diagonal), zero outside [y_1, y_N]
                   (FortEPiaNO get_interpolated_nudens, default build).
   interp "logit": linear interpolation of the matrix logit L = log[rho (1-rho)^-1] (eigen-decomposition); exact for
                   any (rotated) Fermi-Dirac matrix with any temperature and chemical potentials, basis covariant.
                   extrap=True extrapolates linearly in L outside [y_1, y_N]; extrap=False drops those tuples (with a
                   uniform grid y_k = k dy this makes the nu-nu terms conserve N, Nbar, N-Nbar and energy exactly).
Units: MeV; G_F, sin^2 theta_W, m_e from units.py unless overridden.  Validity: T_cm <~ 20 MeV (no mu+- in the collision terms).

Use from numba code: build F = FullCollisions(y, w) once; per step call
   ek = ekern_phys(F.y, F.om, x, z, 1.0, F.ul, F.wl, F.tl, F.wtl, F.nscan)        (njit; depends on T_cm, T_gamma)
   C, Cb = collisions_core(R, Rb, x, z, Tcm, F.y, ek, F.nnk, procs, scale, 1.0, F.GLd, F.GRd, F.gf)
and add C/H, Cb/H to d rho/ds, d rhob/ds (s = ln a).  For sfqke, R_i = Q diag(n_i) Q^dag and the population update is
(Q^dag C_i Q)_aa.  Exact lepton-number conservation by the nu-nu terms needs a uniform grid (interp 'logit' with extrap=False).
"""
import numpy as np
import numba as nb
from units import GF, ME, SW2

# ======================================================================================= D and Pi functions
@nb.njit(cache=True, inline="always")
def D1f(y1, y2, y3, y4):
    """D1 (FortEPiaNO convention = 4 x Dolgov-Hansen-Semikoz)."""
    return (abs(y1 + y2 + y3 - y4) + abs(y1 + y2 - y3 + y4) + abs(y1 - y2 + y3 + y4) + abs(-y1 + y2 + y3 + y4)
            - abs(y1 + y2 - y3 - y4) - abs(y1 - y2 - y3 + y4) - abs(y1 - y2 + y3 - y4) - abs(y1 + y2 + y3 + y4))


@nb.njit(cache=True, inline="always")
def _sgnsq(a):
    return a * abs(a)          # = Fortran sign(a**2, a)


@nb.njit(cache=True)
def D2f(y1, y2, y3, y4):
    p1p2m3m4 = y1 + y2 - y3 - y4
    p1m2m3p4 = y1 - y2 - y3 + y4
    p1m2p3m4 = y1 - y2 + y3 - y4
    m1p2p3p4 = -y1 + y2 + y3 + y4
    p1m2p3p4 = y1 - y2 + y3 + y4
    p1p2m3p4 = y1 + y2 - y3 + y4
    p1p2p3m4 = y1 + y2 + y3 - y4
    p1p2p3p4 = y1 + y2 + y3 + y4
    A1 = abs(p1p2m3m4); A2 = abs(p1m2p3m4); A3 = abs(p1p2p3m4); A4 = abs(p1m2m3p4)
    A5 = abs(p1p2m3p4); A6 = abs(p1m2p3p4); A7 = abs(m1p2p3p4); A8 = abs(p1p2p3p4)
    a = _sgnsq(p1p2m3m4) - _sgnsq(p1p2p3m4) - _sgnsq(p1p2m3p4) + _sgnsq(p1p2p3p4)
    b = -_sgnsq(-m1p2p3p4) + _sgnsq(p1m2p3m4) + _sgnsq(p1m2m3p4) - _sgnsq(p1m2p3p4)
    return -(A1**3 + A2**3 - A3**3 + A4**3 - A5**3 - A6**3 - A7**3 + A8**3
             + 6.0 * y1 * y2 * (A1 - A2 - A3 - A4 - A5 + A6 + A7 + A8)
             - 3.0 * (y1 * (a + b) + y2 * (a - b))) / 6.0


@nb.njit(cache=True)
def D3f(y1, y2, y3, y4):
    p1p2m3m4 = y1 + y2 - y3 - y4
    p1m2m3p4 = y1 - y2 - y3 + y4
    p1m2p3m4 = y1 - y2 + y3 - y4
    m1p2p3p4 = -y1 + y2 + y3 + y4
    p1m2p3p4 = y1 - y2 + y3 + y4
    p1p2m3p4 = y1 + y2 - y3 + y4
    p1p2p3m4 = y1 + y2 + y3 - y4
    p123 = y1 + y2 + y3; p234 = y2 + y3 + y4; p12 = y1 + y2; p23 = y2 + y3; p34 = y3 + y4; m34 = y3 - y4
    y1234 = y1 * y2 * y3 * y4; y12 = y1 * y2; y13 = y1 * y3; y23 = y2 * y3; y34 = y3 * y4
    a1 = abs(p1p2m3m4); a2 = abs(p1m2p3m4); a3 = abs(p1p2p3m4); a4 = abs(p1m2m3p4)
    a5 = abs(p1p2m3p4); a6 = abs(p1m2p3p4); a7 = abs(m1p2p3p4)
    t1 = (y1**5 + y2**5
          - 5 * (y1**2 * ((y2**2 + y3**2 + y4**2) * y1 + (y2**3 + y3**3 + y4**3))
                 + y2**2 * ((y3**2 + y4**2) * y2 + (y3**3 + y4**3)))
          + p34**3 * (y3**2 - 3 * y34 + y4**2)) / 30.0
    t2 = (a7**5 - a1**5 - a2**5 + a3**5 - a4**5 + a5**5 + a6**5) / 120.0
    t3 = (-6 * y1234 * (a7 + a4 + a3 + a2 + a5 + a6 + a1)
          + a7**3 * (y34 + y2 * p34 - y1 * p234)
          + a4**3 * (y1 * (p23 - y4) - y23 + y4 * p23)
          + a3**3 * (y12 + y23 + y13 - y4 * p123)
          + a2**3 * (y2 * m34 + y34 + y1 * (y2 - m34))
          + a5**3 * (-y2 * m34 - y34 + y1 * (y2 - m34))
          + a6**3 * (y34 - y2 * p34 + y1 * (p34 - y2))
          + a1**3 * (y2 * p34 - y34 + y1 * (p34 - y2))) / 6.0
    t4 = (_sgnsq(p1p2m3m4) * (y1**3 + y2**3 + 3 * y1 * (y2**2 + y3**2 + y4**2 + 6 * (y34 - p34 * y2))
                              - p34**3 + 3 * (y2 * (y3**2 + y4**2 + 6 * y34) - y2**2 * p34 + y1**2 * (y2 - p34)))
          + _sgnsq(p1p2m3p4) * (-p1p2m3p4**3 + 12 * (y12 * m34 + p12 * y34))
          + _sgnsq(p1m2p3p4) * (-p1m2p3p4**3 + 12 * (y12 * p34 + (y2 - y1) * y34))
          + _sgnsq(p1p2p3m4) * (3 * ((y2**2 + 6 * y23 + y3**2) * y4 - (p23 - y4) * y1**2 - p23 * y4**2
                                     - (y2**2 + 6 * y23 + y3**2 + y4**2 - 6 * p23 * y4) * y1)
                                + y4**3 - y1**3 - p23**3)
          + _sgnsq(p1m2m3p4) * (3 * ((y2**2 + 6 * y23 + y3**2) * y4 - (p23 - y4) * y1**2 - p23 * y4**2
                                     + (y2**2 + 6 * y23 + y3**2 + y4**2 - 6 * p23 * y4) * y1)
                                + y1**3 + y4**3 - p23**3)
          + _sgnsq(p1m2p3m4) * (3 * (-(y3**2 - 6 * y34 + y4**2) * y2 - (y2 - m34) * y1**2 + m34 * y2**2
                                     + (y2**2 - 6 * m34 * y2 + y3**2 + y4**2 - 6 * y34) * y1)
                                + y1**3 - y2**3 + m34**3)
          + _sgnsq(-m1p2p3p4) * (3 * ((y3**2 + 6 * y34 + y4**2) * y2 + p234 * y1**2 + p34 * y2**2
                                      - (y2**2 + 6 * p34 * y2 + y3**2 + y4**2 + 6 * y34) * y1)
                                 + y2**3 - y1**3 + p34**3)) / 24.0
    return t1 + t2 + t3 + t4


@nb.njit(cache=True)
def pi2_sc(y1, y2, y3, y4, e2, e4):
    """nu(1) e(2) -> nu(3) e(4) and nu nu kernels: returns (Pi2b(y1,y4), Pi2a(y1,y2)) of 2012.02726 Eq. (A.4)."""
    e1 = y1; e3 = y3
    t = e1 * e2 * e3 * e4 * D1f(y1, y2, y3, y4) + D3f(y1, y2, y3, y4)
    p14 = 2.0 * (t + e2 * e3 * D2f(y1, y4, y2, y3) + e1 * e4 * D2f(y2, y3, y1, y4))
    p12 = 2.0 * (t - e1 * e2 * D2f(y3, y4, y1, y2) - e3 * e4 * D2f(y1, y2, y3, y4))
    return p14, p12


@nb.njit(cache=True)
def pi2_ann(y1, y2, y3, y4, e3, e4):
    """nu(1) nubar(2) -> e(3) e(4): returns (Pi2b^ann(y1,y4), Pi2a^ann(y1,y3)) of 2012.02726 Eq. (A.4)."""
    e1 = y1; e2 = y2
    t = e1 * e2 * e3 * e4 * D1f(y1, y2, y3, y4) + D3f(y1, y2, y3, y4)
    p14 = 2.0 * (t + e2 * e3 * D2f(y1, y4, y2, y3) + e1 * e4 * D2f(y2, y3, y1, y4))
    p13 = 2.0 * (t + e1 * e3 * D2f(y2, y4, y1, y3) + e2 * e4 * D2f(y1, y3, y2, y4))
    return p14, p13


@nb.njit(cache=True, inline="always")
def pi1_sc(y1, y2, y3, y4):        # Pi1^sc(y1,y3) = y1 y3 D1 + D2(y1,y3,y2,y4)
    return y1 * y3 * D1f(y1, y2, y3, y4) + D2f(y1, y3, y2, y4)


@nb.njit(cache=True, inline="always")
def pi1_ann(y1, y2, y3, y4):       # Pi1^ann(y1,y2) = y1 y2 D1 - D2(y1,y2,y3,y4)
    return y1 * y2 * D1f(y1, y2, y3, y4) - D2f(y1, y2, y3, y4)


@nb.njit(cache=True, inline="always")
def _triangle_ok(a, b, c, d):
    return not (a > b + c + d or b > a + c + d or c > a + b + d or d > a + b + c)


@nb.njit(cache=True, inline="always")
def _fd(e, pb):                     # FD (pb=1) or MB (pb=0) occupation, argument E/T
    if e > 700.0:
        return 0.0
    return 1.0 / (np.exp(e) + pb)


# ======================================================================================= e+- kernels
# Scattering kernels (particle 1 = nu at y_i, particle 3 = nu at y_k, electron 2 in, 4 out):
#   KlA[i,k] = int dE2 [Pi2a(y_i,p2)+Pi2b(y_i,p4)] f2 (1-f4)       (loss, channel LL+RR)
#   KlB[i,k] = int dE2 [-2 x^2 Pi1^sc(y_i,y_k)] f2 (1-f4)            (loss, channel LR+RL)
#   KgA, KgB : same with f4 (1-f2)                                   (gain)
# Annihilation kernels (nu at y_i, nubar at y_j, e- 3 integrated, e+ 4):
#   PlLL[i,j] = int dE3 Pi2b^ann(y_i,p4) (1-f3)(1-f4),  PlRR: Pi2a^ann(y_i,p3),  PlLR: + x^2 Pi1^ann(y_i,y_j)
#   Pg* : same with f3 f4.
# (dE = p dp / E, so these are exactly the integrals of 2012.02726 Eqs. (A.2), (A.3) at fixed grid partner.)

@nb.njit(cache=True)
def ekern_fp(y, om, x, z):
    """FortEPiaNO quadrature: electron momenta on the grid nodes y with weights om (gain/loss at the same points)."""
    N = y.size
    KgA = np.zeros((N, N)); KlA = np.zeros((N, N)); KgB = np.zeros((N, N)); KlB = np.zeros((N, N))
    PgLL = np.zeros((N, N)); PgRR = np.zeros((N, N)); PgLR = np.zeros((N, N))
    PlLL = np.zeros((N, N)); PlRR = np.zeros((N, N)); PlLR = np.zeros((N, N))
    x2 = x * x
    for i in range(N):
        y1 = y[i]
        for k in range(N):                       # partner neutrino (scattering: nu3 = y_k; annihilation: nubar2 = y_k)
            for b in range(N):                   # electron node
                # --- scattering: y2 = y[b] electron in, y3 = y[k]
                y2 = y[b]; y3 = y[k]
                E2 = np.sqrt(x2 + y2 * y2)
                E4 = y1 + E2 - y3
                if E4 * E4 >= x2:
                    y4 = np.sqrt(E4 * E4 - x2)
                    if _triangle_ok(y1, y2, y3, y4):
                        f2 = _fd(E2 / z, 1.0); f4 = _fd(E4 / z, 1.0)
                        p14, p12 = pi2_sc(y1, y2, y3, y4, E2, E4)
                        A = (p14 + p12) * y2 / E2 * om[b] * om[k]
                        B = -2.0 * x2 * pi1_sc(y1, y2, y3, y4) * y2 / E2 * om[b] * om[k]
                        KgA[i, k] += A * (1 - f2) * f4; KlA[i, k] += A * f2 * (1 - f4)
                        KgB[i, k] += B * (1 - f2) * f4; KlB[i, k] += B * f2 * (1 - f4)
                # --- annihilation: y2 = y[k] (nubar), y3 = y[b] electron
                y2 = y[k]; y3 = y[b]
                E3 = np.sqrt(x2 + y3 * y3)
                E4 = y1 + y2 - E3
                if E4 * E4 >= x2:
                    y4 = np.sqrt(E4 * E4 - x2)
                    if _triangle_ok(y1, y2, y3, y4):
                        f3 = _fd(E3 / z, 1.0); f4 = _fd(E4 / z, 1.0)
                        p14, p13 = pi2_ann(y1, y2, y3, y4, E3, E4)
                        c = y3 / E3 * om[b] * om[k]
                        LR = x2 * pi1_ann(y1, y2, y3, y4)
                        g = f3 * f4; l = (1 - f3) * (1 - f4)
                        PgLL[i, k] += c * p14 * g; PlLL[i, k] += c * p14 * l
                        PgRR[i, k] += c * p13 * g; PlRR[i, k] += c * p13 * l
                        PgLR[i, k] += c * LR * g; PlLR[i, k] += c * LR * l
    return KgA, KlA, KgB, KlB, PgLL, PgRR, PgLR, PlLL, PlRR, PlLR


@nb.njit(cache=True)
def _bisect(fun_id, s, a, b, y1, yk, x, S):
    """Root of combo s.(y1, p, yk, q) on [a,b], E-parametrisation fun_id (0: scattering, 1: annihilation)."""
    fa = _combo(fun_id, s, a, y1, yk, x, S)
    for _ in range(80):
        m = 0.5 * (a + b)
        fm = _combo(fun_id, s, m, y1, yk, x, S)
        if (fm > 0) == (fa > 0):
            a = m; fa = fm
        else:
            b = m
        if b - a < 1e-14 * (1.0 + abs(b)):
            break
    return 0.5 * (a + b)


@nb.njit(cache=True)
def _momenta(fun_id, E, y1, yk, x, S):
    """fun_id 0 (scattering, E = E2): returns (p2, p4, E2, E4) with E4 = E2 + y1 - yk.
       fun_id 1 (annihilation, E = E3): returns (p3, p4, E3, E4) with E4 = S - E3."""
    if fun_id == 0:
        E4 = E + y1 - yk
    else:
        E4 = S - E
    pa = np.sqrt(max(E * E - x * x, 0.0)); pb_ = np.sqrt(max(E4 * E4 - x * x, 0.0))
    return pa, pb_, E, E4


@nb.njit(cache=True)
def _combo(fun_id, s, E, y1, yk, x, S):
    pa, pb_, Ea, Eb = _momenta(fun_id, E, y1, yk, x, S)
    if fun_id == 0:     # momenta (y1, p2, y3, p4)
        return y1 + s[0] * pa + s[1] * yk + s[2] * pb_
    else:               # momenta (y1, y2, p3, p4)
        return y1 + s[0] * yk + s[1] * pa + s[2] * pb_


@nb.njit(cache=True)
def _breakpoints(fun_id, a, b, y1, yk, x, S, nscan):
    """Zeros on [a,b] of the 7 signed momentum combinations that make the D functions non-smooth.  Values below a
    rounding tolerance keep the previous sign (combinations that vanish identically at x = 0 give no breakpoint)."""
    signs = np.array([[1., 1., -1.], [1., -1., 1.], [-1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.],
                      [-1., -1., -1.]])
    bp = np.empty(64); nb_ = 0
    bp[0] = a; nb_ = 1
    for c in range(7):
        s = signs[c]
        sgn_prev = 0
        Eprev = a
        for q in range(0, nscan + 1):
            E = a + (b - a) * q / nscan
            v = _combo(fun_id, s, E, y1, yk, x, S)
            tol = 1e-11 * (y1 + yk + abs(E) + 1.0)
            sg = 1 if v > tol else (-1 if v < -tol else 0)
            if sg != 0:
                if sgn_prev != 0 and sg != sgn_prev and nb_ < 62:
                    bp[nb_] = _bisect(fun_id, s, Eprev, E, y1, yk, x, S); nb_ += 1
                sgn_prev = sg; Eprev = E
    bp[nb_] = b; nb_ += 1
    out = np.sort(bp[:nb_])
    return out


@nb.njit(cache=True)
def _sc_integrand(E2, y1, y3, x, z, pb):
    """Scattering nu(y1) e(E2) -> nu(y3) e(E4): returns (A, B) * f2 (1 - f4), integrand in dE2."""
    p2, p4, _, E4 = _momenta(0, E2, y1, y3, x, 0.0)
    if E4 < x or not _triangle_ok(y1, p2, y3, p4):
        return 0.0, 0.0
    f2 = _fd(E2 / z, pb); f4 = _fd(E4 / z, pb)
    w = f2 * (1.0 - pb * f4)
    p14, p12 = pi2_sc(y1, p2, y3, p4, E2, E4)
    return (p14 + p12) * w, -2.0 * x * x * pi1_sc(y1, p2, y3, p4) * w


@nb.njit(cache=True)
def _ann_integrand(E3, y1, y2, x, z, pb):
    """nu(y1) nubar(y2) -> e(E3) e(E4): returns (Pi2b, Pi2a, x^2 Pi1) * (1-f3)(1-f4), integrand in dE3."""
    S = y1 + y2
    p3, p4, _, E4 = _momenta(1, E3, y1, y2, x, S)
    if E4 < x or E3 < x or not _triangle_ok(y1, y2, p3, p4):
        return 0.0, 0.0, 0.0
    f3 = _fd(E3 / z, pb); f4 = _fd(E4 / z, pb)
    w = (1.0 - pb * f3) * (1.0 - pb * f4)
    p14, p13 = pi2_ann(y1, y2, p3, p4, E3, E4)
    return p14 * w, p13 * w, x * x * pi1_ann(y1, y2, p3, p4) * w


@nb.njit(cache=True)
def ekern_phys(y, om, x, z, pb, ul, wl, tl, wtl, nscan):
    """Accurate e+- kernels.  ul, wl: Gauss-Legendre nodes/weights on [0,1]; tl, wtl: Gauss-Laguerre nodes and
    weights*exp(t).  Each kink-free sub-interval [a,b] is mapped by E = a + (b-a)(3u^2 - 2u^3) (removes sqrt endpoint
    singularities of p = sqrt(E^2 - x^2)).  Scattering computed for downward transfers y_k <= y_i only; upward rates
    from exact detailed balance K(k->i) = K(i->k) exp(-(y_i - y_k)/z) (Eq. F11); annihilation gain from loss by
    exp(-(y_i+y_j)/z).  pb = 1 Fermi-Dirac, 0 Maxwell-Boltzmann."""
    N = y.size
    Kdn_A = np.zeros((N, N)); Kdn_B = np.zeros((N, N))      # rate i -> k for y_k <= y_i
    PlLL = np.zeros((N, N)); PlRR = np.zeros((N, N)); PlLR = np.zeros((N, N))
    nl = ul.size
    for i in range(N):
        y1 = y[i]
        for k in range(N):
            if y[k] > y1:
                continue
            y3 = y[k]
            Emax = x + 2.0 * (y1 + y3) + 40.0 * z
            bps = _breakpoints(0, x, Emax, y1, y3, x, 0.0, nscan)
            # finite part: x .. last kink (at least x + 2z); tail: Gauss-Laguerre from there
            Et = max(bps[bps.size - 2], x + 2.0 * z)
            sA = 0.0; sB = 0.0
            for q in range(bps.size - 1):
                a = bps[q]; b = min(bps[q + 1], Et)
                if b - a <= 0:
                    continue
                nsub = int(np.ceil((b - a) / max(5.0 * z, (b - a) / 8.0)))
                h = (b - a) / nsub
                for sb in range(nsub):
                    a2 = a + sb * h
                    for m in range(nl):
                        u = ul[m]
                        E = a2 + h * (3 * u * u - 2 * u * u * u)
                        J = h * 6 * u * (1 - u) * wl[m]
                        A, B = _sc_integrand(E, y1, y3, x, z, pb)
                        sA += A * J; sB += B * J
            for m in range(tl.size):                          # tail
                E = Et + z * tl[m]
                A, B = _sc_integrand(E, y1, y3, x, z, pb)
                sA += A * z * wtl[m]; sB += B * z * wtl[m]
            Kdn_A[i, k] = sA; Kdn_B[i, k] = sB
    for i in range(N):
        for j in range(i, N):
            y1 = y[i]; y2 = y[j]; S = y1 + y2
            if S <= 2 * x:
                continue
            bps = _breakpoints(1, x, S - x, y1, y2, x, S, nscan)
            sLL = 0.0; sRR = 0.0; sLR = 0.0
            for q in range(bps.size - 1):
                a = bps[q]; b = bps[q + 1]
                if b - a <= 0:
                    continue
                nsub = int(np.ceil((b - a) / max(5.0 * z, (b - a) / 8.0)))
                h = (b - a) / nsub
                for sb in range(nsub):
                    a2 = a + sb * h
                    for m in range(nl):
                        u = ul[m]
                        E = a2 + h * (3 * u * u - 2 * u * u * u)
                        J = h * 6 * u * (1 - u) * wl[m]
                        p14, p13, lr = _ann_integrand(E, y1, y2, x, z, pb)
                        sLL += p14 * J; sRR += p13 * J; sLR += lr * J
            PlLL[i, j] = sLL; PlRR[i, j] = sRR; PlLR[i, j] = sLR
            # (j,i): LL kernel of (j,i) = RR kernel of (i,j) (1<->2 exchange of Eq. A.4); LR symmetric
            PlLL[j, i] = sRR; PlRR[j, i] = sLL; PlLR[j, i] = sLR
    # assemble with partner weights om
    KgA = np.zeros((N, N)); KlA = np.zeros((N, N)); KgB = np.zeros((N, N)); KlB = np.zeros((N, N))
    PgLL = np.zeros((N, N)); PgRR = np.zeros((N, N)); PgLR = np.zeros((N, N))
    for i in range(N):
        for k in range(N):
            if y[k] <= y[i]:
                rA = Kdn_A[i, k]; rB = Kdn_B[i, k]                       # i -> k downward
            else:
                bf = np.exp(-(y[k] - y[i]) / z)
                rA = Kdn_A[k, i] * bf; rB = Kdn_B[k, i] * bf               # i -> k upward
            if y[i] <= y[k]:
                gA = Kdn_A[k, i]; gB = Kdn_B[k, i]                         # gain at i from k = rate k -> i
            else:
                bf = np.exp(-(y[i] - y[k]) / z)
                gA = Kdn_A[i, k] * bf; gB = Kdn_B[i, k] * bf
            KlA[i, k] = rA * om[k]; KlB[i, k] = rB * om[k]
            KgA[i, k] = gA * om[k]; KgB[i, k] = gB * om[k]
            e = np.exp(-(y[i] + y[k]) / z)
            PgLL[i, k] = PlLL[i, k] * e * om[k]; PgRR[i, k] = PlRR[i, k] * e * om[k]; PgLR[i, k] = PlLR[i, k] * e * om[k]
            PlLL[i, k] *= om[k]; PlRR[i, k] *= om[k]; PlLR[i, k] *= om[k]
    return KgA, KlA, KgB, KlB, PgLL, PgRR, PgLR, PlLL, PlRR, PlLR


# ======================================================================================= nu-nu kernels
def nunu_kernels(y, om, interp="logit", extrap=True):
    """Momentum-only nu-nu kernels on the grid (computed once).  For each (i,j,k): y4 = y_i + y_j - y_k,
    ca = om_j om_k Pi2a(y_i,y_j)/4 (nu nu scattering), cb = om_j om_k Pi2b(y_i,y4)/4 (nu nubar processes),
    interpolation bracket l and fraction t, flag ok (0 drop, 1 interpolate, 2 exactly on node l)."""
    return _nunu_kernels(np.asarray(y, float), np.asarray(om, float), 1 if interp == "fp" else 0, bool(extrap))


@nb.njit(cache=True)
def _nunu_kernels(y, om, fp, extrap):
    """flags ok: 0 drop; 1 logit-interpolate between l, l+1; 2 exactly on node l; 3 FortEPiaNO linear interpolation;
    4 FortEPiaNO zero matrix (y4 equal to y_1 within rounding: get_interpolated_nudens returns 0, tuple kept)."""
    N = y.size
    ca = np.zeros((N, N, N)); cb = np.zeros((N, N, N)); tt = np.zeros((N, N, N))
    ll = np.zeros((N, N, N), np.int64); ok = np.zeros((N, N, N), np.int64)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                y4 = y[i] + y[j] - y[k]
                if fp == 1:
                    if y4 < y[0] or y4 > y[N - 1]:
                        continue
                    iy = -1
                    for q in range(N):
                        if y4 > y[q]:
                            iy = q
                    if iy < 0 or iy >= N - 1:
                        flag = 4; l = 0; t = 0.0
                    else:
                        flag = 3; l = iy; t = (y4 - y[iy]) / (y[iy + 1] - y[iy])
                else:
                    if y4 <= 0.0:
                        continue
                    if (y4 < y[0] * (1 - 1e-12) or y4 > y[N - 1] * (1 + 1e-12)) and not extrap:
                        continue
                    l = 0
                    for q in range(N - 1):
                        if y4 >= y[q]:
                            l = q
                    t = (y4 - y[l]) / (y[l + 1] - y[l])
                    flag = 1
                    if abs(t) < 1e-9:
                        flag = 2; t = 0.0
                    elif abs(t - 1.0) < 1e-9:
                        flag = 2; l = l + 1; t = 0.0
                if not _triangle_ok(y[i], y[j], y[k], y4):
                    continue
                p14, p12 = pi2_sc(y[i], y[j], y[k], y4, y[j], y4)
                w = om[j] * om[k] / 4.0
                ca[i, j, k] = p12 * w; cb[i, j, k] = p14 * w
                ll[i, j, k] = l; tt[i, j, k] = t; ok[i, j, k] = flag
    return ca, cb, ll, tt, ok


# ======================================================================================= small matrix helpers
@nb.njit(cache=True, inline="always")
def _mm(A, B, out):
    for a in range(3):
        for b in range(3):
            out[a, b] = A[a, 0] * B[0, b] + A[a, 1] * B[1, b] + A[a, 2] * B[2, b]


@nb.njit(cache=True)
def _logit_mats(R, pb):
    """Matrix logit L = log[R (1-R)^-1] for each node (eigenvalues clipped into (1e-300, 1-1e-15))."""
    N = R.shape[0]
    L = np.zeros((N, 3, 3), np.complex128)
    for n in range(N):
        ev, V = np.linalg.eigh(R[n])
        D = np.zeros(3)
        for a in range(3):
            lam = min(max(ev[a], 1e-300), 1 - 1e-15)
            D[a] = np.log(lam / (1.0 - pb * lam)) if pb > 0 else np.log(lam)
        for a in range(3):
            for b in range(3):
                s = 0j
                for c in range(3):
                    s += V[a, c] * D[c] * np.conj(V[b, c])
                L[n, a, b] = s
    return L


@nb.njit(cache=True)
def _sigmoid(L, pb, out):
    ev, V = np.linalg.eigh(L)
    D = np.zeros(3)
    for a in range(3):
        D[a] = 1.0 / (np.exp(-ev[a]) + pb) if ev[a] > -700 else 0.0
    for a in range(3):
        for b in range(3):
            s = 0j
            for c in range(3):
                s += V[a, c] * D[c] * np.conj(V[b, c])
            out[a, b] = s


@nb.njit(cache=True)
def _interp_all(R, y, ll, tt, ok, pb, isdiag):
    """rho(y4) for every tuple.  ok: 1/2 logit-interpolated / on node; 3 FortEPiaNO-style linear; else unused."""
    N = R.shape[0]
    R4 = np.zeros((N, N, N, 3, 3), np.complex128)
    fpm = False
    for i in range(N):
        for j in range(N):
            for k in range(N):
                if ok[i, j, k] >= 3:
                    fpm = True
    if fpm:                                                   # FortEPiaNO-style interpolation
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    if ok[i, j, k] != 3:
                        continue          # flag 4: zero matrix (FortEPiaNO edge case)
                    l = ll[i, j, k]; t = tt[i, j, k]
                    y4 = y[l] + t * (y[l + 1] - y[l])
                    fd0 = 1.0 / (np.exp(y[l]) + 1); fd1 = 1.0 / (np.exp(y[l + 1]) + 1); fdc = 1.0 / (np.exp(y4) + 1)
                    for a in range(3):
                        R4[i, j, k, a, a] = (R[l, a, a].real / fd0 + t * (R[l + 1, a, a].real / fd1 - R[l, a, a].real / fd0)) * fdc
                        for b in range(a + 1, 3):
                            v = R[l, a, b] + t * (R[l + 1, a, b] - R[l, a, b])
                            R4[i, j, k, a, b] = v; R4[i, j, k, b, a] = np.conj(v)
        return R4
    if isdiag:
        Ld = np.zeros((N, 3))
        for n in range(N):
            for a in range(3):
                lam = min(max(R[n, a, a].real, 1e-300), 1 - 1e-15)
                Ld[n, a] = np.log(lam / (1.0 - pb * lam)) if pb > 0 else np.log(lam)
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    f = ok[i, j, k]
                    if f == 0:
                        continue
                    l = ll[i, j, k]; t = tt[i, j, k]
                    for a in range(3):
                        if f == 2:
                            R4[i, j, k, a, a] = R[l, a, a]
                        else:
                            Lv = (1 - t) * Ld[l, a] + t * Ld[l + 1, a]
                            R4[i, j, k, a, a] = 1.0 / (np.exp(-Lv) + pb) if Lv > -700 else 0.0
        return R4
    L = _logit_mats(R, pb)
    Lm = np.zeros((3, 3), np.complex128); out = np.zeros((3, 3), np.complex128)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                f = ok[i, j, k]
                if f == 0:
                    continue
                l = ll[i, j, k]; t = tt[i, j, k]
                if f == 2:
                    for a in range(3):
                        for b in range(3):
                            R4[i, j, k, a, b] = R[l, a, b]
                    continue
                for a in range(3):
                    for b in range(3):
                        Lm[a, b] = (1 - t) * L[l, a, b] + t * L[l + 1, a, b]
                _sigmoid(Lm, pb, out)
                for a in range(3):
                    for b in range(3):
                        R4[i, j, k, a, b] = out[a, b]
    return R4


# ======================================================================================= contractions
@nb.njit(cache=True)
def _nue_species(R1, R, Rp, GLd, GRd, ek, swapLR, pb, s_sc, s_ann, M):
    """Accumulate nu-e (scattering + annihilation) gain-loss matrices M_i (C_i = (M_i + M_i^dag)/y_i^2 * pref).
    R1: this species as particle 1; R: this species as partner (scattering); Rp: the opposite species
    (annihilation partner).  R1 = R except in linear-response tests.  swapLR: use transposed annihilation kernels."""
    KgA, KlA, KgB, KlB, PgLL, PgRR, PgLR, PlLL, PlRR, PlLR = ek
    N = R.shape[0]
    SAg = np.zeros((N, 3, 3), np.complex128); SBg = np.zeros((N, 3, 3), np.complex128)
    SAl = np.zeros((N, 3, 3), np.complex128); SBl = np.zeros((N, 3, 3), np.complex128)
    ALLg = np.zeros((N, 3, 3), np.complex128); ARRg = np.zeros((N, 3, 3), np.complex128); ALRg = np.zeros((N, 3, 3), np.complex128)
    ALLl = np.zeros((N, 3, 3), np.complex128); ARRl = np.zeros((N, 3, 3), np.complex128); ALRl = np.zeros((N, 3, 3), np.complex128)
    for k in range(N):
        for a in range(3):
            for b in range(3):
                d = 1.0 if a == b else 0.0
                r = R[k, a, b]; rb = 1.0 * d - pb * r
                SAg[k, a, b] = (GLd[a] * GLd[b] + GRd[a] * GRd[b]) * r
                SBg[k, a, b] = (GLd[a] * GRd[b] + GRd[a] * GLd[b]) * r
                SAl[k, a, b] = (GLd[a] * GLd[b] + GRd[a] * GRd[b]) * rb
                SBl[k, a, b] = (GLd[a] * GRd[b] + GRd[a] * GLd[b]) * rb
                q = Rp[k, a, b]; qb = 1.0 * d - pb * q
                ALLl[k, a, b] = GLd[a] * GLd[b] * q; ARRl[k, a, b] = GRd[a] * GRd[b] * q
                ALRl[k, a, b] = (GLd[a] * GRd[b] + GRd[a] * GLd[b]) * q
                ALLg[k, a, b] = GLd[a] * GLd[b] * qb; ARRg[k, a, b] = GRd[a] * GRd[b] * qb
                ALRg[k, a, b] = (GLd[a] * GRd[b] + GRd[a] * GLd[b]) * qb
    Gn = np.zeros((3, 3), np.complex128); Ls = np.zeros((3, 3), np.complex128)
    Ga = np.zeros((3, 3), np.complex128); La = np.zeros((3, 3), np.complex128)
    one_m = np.zeros((3, 3), np.complex128); t1 = np.zeros((3, 3), np.complex128); t2 = np.zeros((3, 3), np.complex128)
    for i in range(N):
        Gn[:] = 0; Ls[:] = 0; Ga[:] = 0; La[:] = 0
        for k in range(N):
            if s_sc != 0.0:
                cgA = KgA[i, k]; cgB = KgB[i, k]; clA = KlA[i, k]; clB = KlB[i, k]
                for a in range(3):
                    for b in range(3):
                        Gn[a, b] += cgA * SAg[k, a, b] + cgB * SBg[k, a, b]
                        Ls[a, b] += clA * SAl[k, a, b] + clB * SBl[k, a, b]
            if s_ann != 0.0:
                if swapLR:
                    gLL = PgLL[k, i]; gRR = PgRR[k, i]; gLR = PgLR[k, i]; lLL = PlLL[k, i]; lRR = PlRR[k, i]; lLR = PlLR[k, i]
                else:
                    gLL = PgLL[i, k]; gRR = PgRR[i, k]; gLR = PgLR[i, k]; lLL = PlLL[i, k]; lRR = PlRR[i, k]; lLR = PlLR[i, k]
                for a in range(3):
                    for b in range(3):
                        Ga[a, b] += gLL * ALLg[k, a, b] + gRR * ARRg[k, a, b] + gLR * ALRg[k, a, b]
                        La[a, b] += lLL * ALLl[k, a, b] + lRR * ARRl[k, a, b] + lLR * ALRl[k, a, b]
        for a in range(3):
            for b in range(3):
                one_m[a, b] = (1.0 if a == b else 0.0) - pb * R1[i, a, b]
        # scattering: Gain (1 - rho_i) - rho_i Loss ; annihilation: Ga (1 - rho_i) - La rho_i
        _mm(Gn, one_m, t1); _mm(R1[i], Ls, t2)
        for a in range(3):
            for b in range(3):
                M[i, a, b] += s_sc * (t1[a, b] - t2[a, b])
        _mm(Ga, one_m, t1); _mm(La, R1[i], t2)
        for a in range(3):
            for b in range(3):
                M[i, a, b] += s_ann * (t1[a, b] - t2[a, b])


@nb.njit(cache=True)
def _nunu_species(R1, R, Rb, R4, Rb4, ca, cb, ok, pb, s1, s2, s3, M):
    """Accumulate nu-nu gain-loss matrices X for species R (partner antiparticle Rb), Eqs. F7-F9:
       X = ca {[r4(1-r2)+Tr] r3(1-r1) - [(1-r4)r2+Tr](1-r3)r1}
         + cb {[(1-b2)b4+Tr] r3(1-r1) - [b2(1-b4)+Tr](1-r3)r1 + [r3 b4+Tr](1-b2)(1-r1) - [(1-r3)(1-b4)+Tr] b2 r1}."""
    N = R.shape[0]
    P1 = np.zeros((N, N, 3, 3), np.complex128)    # r3 (1-r1)   [i,k]
    P2 = np.zeros((N, N, 3, 3), np.complex128)    # (1-r3) r1
    Q1 = np.zeros((N, N, 3, 3), np.complex128)    # (1-b2)(1-r1) [i,j]
    Q2 = np.zeros((N, N, 3, 3), np.complex128)    # b2 r1
    I3 = np.eye(3).astype(np.complex128)
    om1 = np.zeros((3, 3), np.complex128); om3 = np.zeros((3, 3), np.complex128)
    tmp = np.zeros((3, 3), np.complex128)
    for i in range(N):
        for a in range(3):
            for b in range(3):
                om1[a, b] = I3[a, b] - pb * R1[i, a, b]
        for k in range(N):
            for a in range(3):
                for b in range(3):
                    om3[a, b] = I3[a, b] - pb * R[k, a, b]
            _mm(R[k], om1, tmp); P1[i, k] = tmp
            _mm(om3, R1[i], tmp); P2[i, k] = tmp
            for a in range(3):
                for b in range(3):
                    om3[a, b] = I3[a, b] - pb * Rb[k, a, b]
            _mm(om3, om1, tmp); Q1[i, k] = tmp
            _mm(Rb[k], R1[i], tmp); Q2[i, k] = tmp
    r42 = np.zeros((3, 3), np.complex128); b24 = np.zeros((3, 3), np.complex128); r3b4 = np.zeros((3, 3), np.complex128)
    BA = np.zeros((3, 3), np.complex128); BB = np.zeros((3, 3), np.complex128)
    B5 = np.zeros((3, 3), np.complex128); B6 = np.zeros((3, 3), np.complex128)
    X = np.zeros((3, 3), np.complex128); t1 = np.zeros((3, 3), np.complex128)
    for i in range(N):
        X[:] = 0
        for j in range(N):
            for k in range(N):
                f = ok[i, j, k]
                if f == 0:
                    continue
                wa = ca[i, j, k] * s1; wb3 = cb[i, j, k] * s2; wb4 = cb[i, j, k] * s3
                r4 = R4[i, j, k]; b4 = Rb4[i, j, k]; r2 = R[j]; b2 = Rb[j]; r3 = R[k]
                _mm(r4, r2, r42); _mm(b2, b4, b24); _mm(r3, b4, r3b4)
                # brackets: B1 = r4 - pb r4 r2 ; B2 = r2 - pb r4 r2 ; B3 = b4 - pb b2 b4 ; B4 = b2 - pb b2 b4
                #           B5 = r3 b4 ; B6 = 1 - pb r3 - pb b4 + pb^2 r3 b4
                trB1 = 0j; trB2 = 0j; trB3 = 0j; trB4 = 0j; trB5 = 0j; trB6 = 0j
                for a in range(3):
                    trB1 += r4[a, a] - pb * r42[a, a]; trB2 += r2[a, a] - pb * r42[a, a]
                    trB3 += b4[a, a] - pb * b24[a, a]; trB4 += b2[a, a] - pb * b24[a, a]
                    trB5 += r3b4[a, a]; trB6 += 1.0 - pb * r3[a, a] - pb * b4[a, a] + pb * pb * r3b4[a, a]
                for a in range(3):
                    for b in range(3):
                        d = 1.0 if a == b else 0.0
                        BA[a, b] = wa * (r4[a, b] - pb * r42[a, b] + trB1 * d) + wb3 * (b4[a, b] - pb * b24[a, b] + trB3 * d)
                        BB[a, b] = wa * (r2[a, b] - pb * r42[a, b] + trB2 * d) + wb3 * (b2[a, b] - pb * b24[a, b] + trB4 * d)
                        B5[a, b] = wb4 * (r3b4[a, b] + trB5 * d)
                        B6[a, b] = wb4 * (d - pb * r3[a, b] - pb * b4[a, b] + pb * pb * r3b4[a, b] + trB6 * d)
                _mm(BA, P1[i, k], t1); X += t1
                _mm(BB, P2[i, k], t1); X -= t1
                _mm(B5, Q1[i, j], t1); X += t1
                _mm(B6, Q2[i, j], t1); X -= t1
        M[i] += X


@nb.njit(cache=True)
def _interp_diag(r, y, ll, tt, ok, pb):
    """Diagonal version of _interp_all: r[N,3] real -> r4[N,N,N,3]."""
    N = r.shape[0]
    r4 = np.zeros((N, N, N, 3))
    fpm = False
    for i in range(N):
        for j in range(N):
            for k in range(N):
                if ok[i, j, k] >= 3:
                    fpm = True
    Ld = np.zeros((N, 3))
    for n in range(N):
        for a in range(3):
            lam = min(max(r[n, a], 1e-300), 1 - 1e-15)
            Ld[n, a] = np.log(lam / (1.0 - pb * lam)) if pb > 0 else np.log(lam)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                f = ok[i, j, k]
                if f == 0 or f == 4:
                    continue
                l = ll[i, j, k]; t = tt[i, j, k]
                if fpm:
                    y4 = y[l] + t * (y[l + 1] - y[l])
                    fd0 = 1.0 / (np.exp(y[l]) + 1); fd1 = 1.0 / (np.exp(y[l + 1]) + 1); fdc = 1.0 / (np.exp(y4) + 1)
                    for a in range(3):
                        r4[i, j, k, a] = (r[l, a] / fd0 + t * (r[l + 1, a] / fd1 - r[l, a] / fd0)) * fdc
                elif f == 2:
                    for a in range(3):
                        r4[i, j, k, a] = r[l, a]
                else:
                    for a in range(3):
                        Lv = (1 - t) * Ld[l, a] + t * Ld[l + 1, a]
                        r4[i, j, k, a] = 1.0 / (np.exp(-Lv) + pb) if Lv > -700 else 0.0
    return r4


@nb.njit(cache=True)
def _nunu_species_diag(r1, r, rb, r4, rb4, ca, cb, ok, pb, s1, s2, s3, M):
    """Diagonal (real) version of _nunu_species: identical formulas with all matrices diagonal."""
    N = r.shape[0]
    for i in range(N):
        acc0 = 0.0; acc1 = 0.0; acc2 = 0.0
        for j in range(N):
            for k in range(N):
                if ok[i, j, k] == 0:
                    continue
                wa = ca[i, j, k] * s1; wb3 = cb[i, j, k] * s2; wb4 = cb[i, j, k] * s3
                T1 = 0.0; T2 = 0.0; T3 = 0.0; T4 = 0.0; T5 = 0.0; T6 = 0.0
                for a in range(3):
                    x4 = r4[i, j, k, a]; x2 = r[j, a]; xb2 = rb[j, a]; xb4 = rb4[i, j, k, a]; x3 = r[k, a]
                    T1 += x4 * (1 - pb * x2); T2 += (1 - pb * x4) * x2
                    T3 += (1 - pb * xb2) * xb4; T4 += xb2 * (1 - pb * xb4)
                    T5 += x3 * xb4; T6 += (1 - pb * x3) * (1 - pb * xb4)
                for a in range(3):
                    x1 = r1[i, a]; x4 = r4[i, j, k, a]; x2 = r[j, a]; xb2 = rb[j, a]; xb4 = rb4[i, j, k, a]; x3 = r[k, a]
                    P1 = x3 * (1 - pb * x1); P2 = (1 - pb * x3) * x1
                    Q1 = (1 - pb * xb2) * (1 - pb * x1); Q2 = xb2 * x1
                    v = (wa * ((x4 * (1 - pb * x2) + T1) * P1 - ((1 - pb * x4) * x2 + T2) * P2)
                         + wb3 * (((1 - pb * xb2) * xb4 + T3) * P1 - (xb2 * (1 - pb * xb4) + T4) * P2)
                         + wb4 * ((x3 * xb4 + T5) * Q1 - ((1 - pb * x3) * (1 - pb * xb4) + T6) * Q2))
                    if a == 0:
                        acc0 += v
                    elif a == 1:
                        acc1 += v
                    else:
                        acc2 += v
        M[i, 0, 0] += acc0; M[i, 1, 1] += acc1; M[i, 2, 2] += acc2


@nb.njit(cache=True)
def _is_diag(R):
    for n in range(R.shape[0]):
        for a in range(3):
            for b in range(3):
                if a != b and R[n, a, b] != 0:
                    return False
    return True


@nb.njit(cache=True)
def collisions_core_lin(R1, Rb1, R, Rb, x, z, Tcm, y, ek, nnk, procs, scale, pb, GLd, GRd, gf):
    """As collisions_core, but particle 1 (the bin whose collision term is computed) is taken from R1, Rb1 and all
    partners (2, 3, 4) from R, Rb.  With R1 = R this is the full collision term; with R = equilibrium it gives the
    linear-response (damping) form of 2012.02726 App. B."""
    N = R.shape[0]
    M = np.zeros((N, 3, 3), np.complex128); Mb = np.zeros((N, 3, 3), np.complex128)
    if procs[0] != 0.0 or procs[1] != 0.0:
        _nue_species(R1, R, Rb, GLd, GRd, ek, False, pb, procs[0], procs[1], M)
        _nue_species(Rb1, Rb, R, GRd, GLd, ek, False, pb, procs[0], procs[1], Mb)   # rho<->rhob, g_L<->g_R (F10)
    if procs[2] != 0.0 or procs[3] != 0.0 or procs[4] != 0.0:
        ca, cb, ll, tt, ok = nnk
        isd = _is_diag(R) and _is_diag(Rb)
        if isd and _is_diag(R1) and _is_diag(Rb1):              # fast real path (identical formulas)
            rd = np.zeros((N, 3)); rbd = np.zeros((N, 3)); r1d = np.zeros((N, 3)); rb1d = np.zeros((N, 3))
            for n in range(N):
                for a in range(3):
                    rd[n, a] = R[n, a, a].real; rbd[n, a] = Rb[n, a, a].real
                    r1d[n, a] = R1[n, a, a].real; rb1d[n, a] = Rb1[n, a, a].real
            r4 = _interp_diag(rd, y, ll, tt, ok, pb); rb4 = _interp_diag(rbd, y, ll, tt, ok, pb)
            _nunu_species_diag(r1d, rd, rbd, r4, rb4, ca, cb, ok, pb, procs[2], procs[3], procs[4], M)
            _nunu_species_diag(rb1d, rbd, rd, rb4, r4, ca, cb, ok, pb, procs[2], procs[3], procs[4], Mb)
        else:
            R4 = _interp_all(R, y, ll, tt, ok, pb, isd)
            Rb4 = _interp_all(Rb, y, ll, tt, ok, pb, isd)
            _nunu_species(R1, R, Rb, R4, Rb4, ca, cb, ok, pb, procs[2], procs[3], procs[4], M)
            _nunu_species(Rb1, Rb, R, Rb4, R4, ca, cb, ok, pb, procs[2], procs[3], procs[4], Mb)
    C = np.zeros((N, 3, 3), np.complex128); Cb = np.zeros((N, 3, 3), np.complex128)
    pref0 = scale * gf * gf * Tcm**5 / (8.0 * np.pi**3)
    for i in range(N):
        pref = pref0 / (y[i] * y[i])
        for a in range(3):
            for b in range(3):
                C[i, a, b] = pref * (M[i, a, b] + np.conj(M[i, b, a]))
                Cb[i, a, b] = pref * (Mb[i, a, b] + np.conj(Mb[i, b, a]))
    return C, Cb


@nb.njit(cache=True)
def collisions_core(R, Rb, x, z, Tcm, y, ek, nnk, procs, scale, pb, GLd, GRd, gf):
    """Full collision terms (C, Cb) [N,3,3] in MeV (d/dt).  R, Rb: rho, rhob (conjugate convention), complex.
    x = m_e/T_cm, z = T_gamma/T_cm, Tcm [MeV]; y grid; ek: e+- kernel tuple (ekern_fp / ekern_phys at this x, z);
    nnk = (ca, cb, ll, tt, ok) from nunu_kernels; procs[5]: multipliers of the five process classes; scale: overall
    multiplier; pb = 1 (FD) or 0 (MB); GLd, GRd: diagonal couplings; gf: G_F [MeV^-2]."""
    return collisions_core_lin(R, Rb, R, Rb, x, z, Tcm, y, ek, nnk, procs, scale, pb, GLd, GRd, gf)


# ======================================================================================= user-facing class
class FullCollisions:
    """Precompute momentum-only kernels for a grid and evaluate the full collision terms.

    y : comoving momenta y_i = p/T_cm (any positive increasing grid; mqke/sfqke use Gauss-Laguerre alpha=2 nodes)
    w : quadrature weights for int dy y^2 g(y) ~ sum_i w_i g(y_i)  (mqke convention, w = w_GL e^y).  The plain
        weights for int dy g are om = w / y^2.
    mode   : "phys" (default) or "fp" (FortEPiaNO quadrature for the e+- integrals)
    interp : "logit" (default) or "fp" (FortEPiaNO interpolation of rho(y4))
    extrap : extrapolate rho(y4) beyond the grid (logit mode)
    n_leg, n_lag : Gauss-Legendre points per kink-free e+- sub-interval and Gauss-Laguerre tail points (phys mode)
    sw2, gf, me : sin^2 theta_W, G_F [MeV^-2], m_e [MeV] (defaults from units.py)
    stat : "FD" (Pauli blocking) or "MB" (Maxwell-Boltzmann limit: no blocking, MB e+- distributions)
    """

    def __init__(self, y, w, mode="phys", interp="logit", extrap=True, n_leg=12, n_lag=24, nscan=200,
                 sw2=SW2, gf=GF, me=ME, stat="FD"):
        from scipy.special import roots_legendre, roots_laguerre
        self.y = np.ascontiguousarray(y, float); self.w = np.ascontiguousarray(w, float)
        self.om = self.w / self.y**2
        self.N = self.y.size
        self.mode, self.interp, self.extrap = mode, interp, extrap
        self.gf, self.me, self.sw2 = float(gf), float(me), float(sw2)
        self.pb = 1.0 if stat == "FD" else 0.0
        if mode == "fp" and self.pb != 1.0:
            raise ValueError("fp mode is Fermi-Dirac only")
        gl = sw2 - 0.5
        self.GLd = np.array([gl + 1.0, gl, gl]); self.GRd = np.array([sw2, sw2, sw2])
        u, wu = roots_legendre(n_leg); self.ul = 0.5 * (u + 1); self.wl = 0.5 * wu
        t, wt = roots_laguerre(n_lag); self.tl = t; self.wtl = wt * np.exp(t)
        self.nscan = int(nscan)
        self.nnk = nunu_kernels(self.y, self.om, interp=interp, extrap=extrap)
        self._ek_cache = (None, None)

    def ekernels(self, x, z):
        key = (float(x), float(z))
        if self._ek_cache[0] == key:
            return self._ek_cache[1]
        if self.mode == "fp":
            ek = ekern_fp(self.y, self.om, float(x), float(z))
        else:
            ek = ekern_phys(self.y, self.om, float(x), float(z), self.pb, self.ul, self.wl, self.tl, self.wtl, self.nscan)
        self._ek_cache = (key, ek)
        return ek

    def __call__(self, rho, rhob, Tcm, Tg, procs=(1, 1, 1, 1, 1), scale=1.0):
        """Return (C, Cb), d rho/dt and d rhob/dt from collisions [MeV], shape [N,3,3] complex."""
        x = self.me / Tcm; z = Tg / Tcm
        ek = self.ekernels(x, z)
        return collisions_core(np.ascontiguousarray(rho, np.complex128), np.ascontiguousarray(rhob, np.complex128),
                               x, z, float(Tcm), self.y, ek, self.nnk, np.asarray(procs, float), float(scale),
                               self.pb, self.GLd, self.GRd, self.gf)

    def linear_response(self, rho1, rhob1, rho, rhob, Tcm, Tg, procs=(1, 1, 1, 1, 1)):
        """Collision terms with particle 1 from (rho1, rhob1) and all partners from (rho, rhob) [MeV]."""
        x = self.me / Tcm; z = Tg / Tcm
        ek = self.ekernels(x, z)
        c = lambda A: np.ascontiguousarray(A, np.complex128)
        return collisions_core_lin(c(rho1), c(rhob1), c(rho), c(rhob), x, z, float(Tcm), self.y, ek, self.nnk,
                                   np.asarray(procs, float), 1.0, self.pb, self.GLd, self.GRd, self.gf)

    def dimensionless(self, rho, rhob, x, z, procs=(1, 1, 1, 1, 1)):
        """I_i = C_i (8 pi^3 y_i^2) / (G_F^2 T_cm^5): the dimensionless integral FortEPiaNO computes."""
        ek = self.ekernels(x, z)
        C, Cb = collisions_core(np.ascontiguousarray(rho, np.complex128), np.ascontiguousarray(rhob, np.complex128),
                                x, z, 1.0, self.y, ek, self.nnk, np.asarray(procs, float), 1.0, self.pb,
                                self.GLd, self.GRd, 1.0)
        return C * (8 * np.pi**3) * self.y[:, None, None]**2, Cb * (8 * np.pi**3) * self.y[:, None, None]**2


def fd_matrix(y, T_over_Tcm, xi):
    """Diagonal Fermi-Dirac density matrices [N,3,3], rho_aa = 1/(exp(y/T - xi_a) + 1) with y = p/T_cm."""
    N = len(y); R = np.zeros((N, 3, 3), complex)
    for a in range(3):
        R[:, a, a] = 1.0 / (np.exp(np.asarray(y) / T_over_Tcm - xi[a]) + 1.0)
    return R

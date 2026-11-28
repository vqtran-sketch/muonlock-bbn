"""Momentum-resolved 3-flavor QKE with lepton asymmetries and the approximate collision terms (equations Q1-Q9 below).

Written independently of COFLASY.

State: for each comoving momentum bin y_i = p/T_cm (generalised Gauss-Laguerre nodes, alpha=2), the neutrino and
antineutrino density matrices rho_i, rhob_i (3x3 Hermitian, flavour basis; rhob in the CONJUGATE (Sigl-Raffelt) convention,
rhob = rhob_phys^*, required for V_s ∝ (rho - rhob) to be correct off the diagonal):
    d rho_i /dt = -i [H_i , rho_i ] + C_i ,   H_i  = M/(2p) + Vth(p) + Vasym          (Q1)
    d rhob_i/dt = -i [Hb_i, rhob_i] + Cb_i,   Hb_i = -M/(2p) - Vth(p) + Vasym         (Q2)
    M = U diag(0, dm21, dm31) U^T (delta_CP = 0)
    Vth(p) = -2 sqrt2 G_F p diag((rho+P)_e, (rho+P)_mu, 0) / m_W^2                    (Q3)
    Vasym  = sqrt2 G_F [ (N - Nbar) + lep * diag(Dn_e, Dn_mu, 0) ]                      (Q4)
    Dn_mu from mu-e chemical equilibrium (delta = (xi_mu - xi_e) T_cm/T_g + x_e), Dn_e = -Dn_mu (Q5; muon_asym.py)
Collision terms (MB matrix elements, m_e -> 0, U(2)_{mu tau} covariant; rates reduce to the momentum-averaged
prefactors 32/pi^3 and 8/pi^3 of Domcke et al. 2502.14960 Eqs. (2.22)-(2.24) when p -> <p> = 3T):
    scattering decoherence:  -k_s(p) (GL^2 rho + rho GL^2 - 2 GL rho GL),      k_s = 32/(3 pi^3) G_F^2 T_g^4 p   (Q6)
    annihilation nu nubar <-> e+e-: k_a(p)[(GL^2+GR^2) f_eq(p;T_g) (T_g/T_cm)^4
                             - (rho GL Rb GL + GL Rb GL rho + (GL->GR))/2],  k_a = 8/(3 pi^3) G_F^2 T_cm^4 p  (Q7)
    nu nubar <-> nu nubar pair term: k_n(p)[Tr(rho Rb + Rb rho) 1 - 3 (rho Rb + Rb rho)], k_n = 2/(3 pi^3) G_F^2 T_cm^4 p (Q8)
    kinetic BGK on flavour diagonals (number of each nu_alpha and nubar_alpha conserved), rate
        G_k,alpha = 64/(3 pi^3) (gL_alpha^2 + gR^2) G_F^2 T_g^4 p, target FD at T_g with fitted xi-hat (Q9)
    Rb = sum_k w_k y_k rhob_k / sum_k w_k y_k f_FD(y_k)  (p-weighted partner average; = 1 in equilibrium).
Time variable s = ln(a/a0); T_cm = T0 e^{-s}; d/ds = (1/H) d/dt.  Units: MeV.
"""
import numpy as np
import numba as nb
from scipy.special import roots_genlaguerre, kn
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from units import GF, MW, MMU, ME, MPL, ZETA3, SW2

GL_E, GL_MU, GR = 0.5 + SW2, -0.5 + SW2, SW2
HIER = {"NH": dict(dm31=2.534e-15, th23=0.831), "IH": dict(dm31=-2.46e-15, th23=0.824)}
DM21, TH12, TH13 = 7.53e-17, 0.587, 0.148


def pmns(th12, th13, th23):
    c12, s12, c13, s13, c23, s23 = np.cos(th12), np.sin(th12), np.cos(th13), np.sin(th13), np.cos(th23), np.sin(th23)
    R23 = np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]])
    R13 = np.array([[c13, 0, s13], [0, 1, 0], [-s13, 0, c13]])
    R12 = np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]])
    return R23 @ R13 @ R12


# ---------------------------------------------------------------- thermodynamics of e+- (and mu+-), photon heating
def _rhoP(m, T, g=4):          # rho + P, particle+antiparticle, mu=0, FD exact via series (MeV^4)
    if m / T < 1e-3:
        return g * 7 * np.pi**2 / 180 * T**4
    z = m / T
    return g * m**3 * T * sum((-1) ** (k + 1) * kn(3, k * z) / k for k in range(1, 80)) / (2 * np.pi**2)

def _rho(m, T, g=4):           # energy density, FD, mu=0
    f = lambda y: y * y * np.sqrt(y * y + (m / T) ** 2) / (np.exp(np.sqrt(y * y + (m / T) ** 2)) + 1)
    return g / (2 * np.pi**2) * quad(f, 0, 60)[0] * T**4

def _s(m, T, g=4):             # entropy density = (rho+P)/T
    return _rhoP(m, T, g) / T


class Thermo:
    """Tables vs log T_cm: T_g/T_cm from (gamma+e) entropy conservation (neutrinos decoupled; muons neglected in heating),
    (rho+P)_e, (rho+P)_mu, rho_gamma+e+mu at T_g. Valid 0.3 < T < 30 MeV."""
    def __init__(self, T0=20.0, Tmin=0.3, n=600):
        lT = np.linspace(np.log(Tmin), np.log(T0 * 1.05), n)
        Tg_grid = np.exp(np.linspace(np.log(Tmin * 0.9), np.log(T0 * 1.2), 1500))
        S = np.array([(4 * np.pi**2 / 45) * T**3 + _s(ME, T) for T in Tg_grid])      # s_gamma + s_e
        S_over_T3 = S / Tg_grid**3
        k = 4 * np.pi**2 / 45 + _s(ME, T0) / T0**3                       # normalise z = 1 at T0
        # solve s(T_g) = k T_cm^3
        lS = CubicSpline(np.log(S), np.log(Tg_grid))
        Tcm = np.exp(lT)
        Tg = np.exp(lS(np.log(k * Tcm**3)))
        self.lT = lT
        self.z = CubicSpline(lT, Tg / Tcm)
        rpe = np.array([_rhoP(ME, T) for T in Tg]); rpm = np.array([_rhoP(MMU, T) for T in Tg])
        rho_pl = np.array([np.pi**2 / 15 * T**4 + _rho(ME, T) + _rho(MMU, T) for T in Tg])
        self.rpe = CubicSpline(lT, np.log(rpe)); self.rpm = CubicSpline(lT, np.log(rpm)); self.rpl = CubicSpline(lT, np.log(rho_pl))
        # muon K2 table for the asymmetry series, as function of log T_g
        lTg = np.log(Tg); self._lTg = lTg
        self.k2 = [CubicSpline(lT, np.log(np.maximum(kn(2, k * MMU / Tg), 1e-300))) for k in range(1, 9)]

    def at(self, Tcm):
        l = np.log(Tcm); z = float(self.z(l)); Tg = z * Tcm
        K2 = np.array([np.exp(float(f(l))) for f in self.k2])
        return Tg, float(np.exp(self.rpe(l))), float(np.exp(self.rpm(l))), float(np.exp(self.rpl(l))), K2


# ---------------------------------------------------------------- numba kernels
@nb.njit(cache=True)
def unpack(Y, off, N, R):
    for i in range(N):
        b = off + 9 * i
        R[i, 0, 0] = Y[b]; R[i, 1, 1] = Y[b + 1]; R[i, 2, 2] = Y[b + 2]
        R[i, 0, 1] = Y[b + 3] + 1j * Y[b + 4]; R[i, 1, 0] = Y[b + 3] - 1j * Y[b + 4]
        R[i, 0, 2] = Y[b + 5] + 1j * Y[b + 6]; R[i, 2, 0] = Y[b + 5] - 1j * Y[b + 6]
        R[i, 1, 2] = Y[b + 7] + 1j * Y[b + 8]; R[i, 2, 1] = Y[b + 7] - 1j * Y[b + 8]

@nb.njit(cache=True)
def pack(D, off, N, out):
    for i in range(N):
        b = off + 9 * i
        out[b] = D[i, 0, 0].real; out[b + 1] = D[i, 1, 1].real; out[b + 2] = D[i, 2, 2].real
        out[b + 3] = D[i, 0, 1].real; out[b + 4] = D[i, 0, 1].imag
        out[b + 5] = D[i, 0, 2].real; out[b + 6] = D[i, 0, 2].imag
        out[b + 7] = D[i, 1, 2].real; out[b + 8] = D[i, 1, 2].imag

@nb.njit(cache=True)
def mm(A, B):
    C = np.zeros((3, 3), np.complex128)
    for a in range(3):
        for b in range(3):
            s = 0j
            for c in range(3):
                s += A[a, c] * B[c, b]
            C[a, b] = s
    return C

@nb.njit(cache=True)
def xi_of_dn(dn):                      # (xi + xi^3/pi^2)/6 = dn, Newton
    x = 6 * dn
    for _ in range(50):
        g = x + x**3 / np.pi**2 - 6 * dn
        x -= g / (1 + 3 * x * x / np.pi**2)
    return x

@nb.njit(cache=True)
def fit_xi(y, w, target, r):            # find xh with sum_i w_i y_i^2 FD(y_i r - xh) = target (number conservation)
    xh = 0.0
    for _ in range(40):              # fixed iteration count keeps the RHS smooth (no early exit)
        g = 0.0; d = 0.0
        for i in range(y.size):
            e = y[i] * r - xh
            f = 1.0 / (np.exp(e) + 1.0) if e < 700 else 0.0
            g += w[i] * f; d += w[i] * f * (1 - f)
        if d <= 0:
            break
        step = (g - target) / d          # dg/dxh = +sum w f(1-f) > 0
        if step > 2.0:
            step = 2.0
        elif step < -2.0:
            step = -2.0
        xh -= step
    return xh


@nb.njit(cache=True)
def species_rhs(X, HH, PART, GL, GR2, coll, G2, Tg4, Tc4, p, feq, Tg, Tcm, xh, yr, gk):
    """-i[H,X] + C(X) for one momentum bin of one species (partner average PART). Eqs. Q1/Q2, Q6-Q9."""
    D = -1j * (mm(HH, X) - mm(X, HH))
    ks = coll[0] * 32.0 / (3 * np.pi**3) * G2 * Tg4 * p                       # (Q6)
    GLX = mm(GL, X); XGL = mm(X, GL)
    D += -ks * (mm(GL, GLX) + mm(XGL, GL) - 2 * mm(GLX, GL))
    ka = coll[1] * 8.0 / (3 * np.pi**3) * G2 * Tc4 * p                        # (Q7)
    GPG = mm(mm(GL, PART), GL)
    loss = 0.5 * (mm(X, GPG) + mm(GPG, X)) + 0.5 * GR2 * (mm(X, PART) + mm(PART, X))
    gain = np.zeros((3, 3), np.complex128)
    for a in range(3):
        gain[a, a] = (GL[a, a].real ** 2 + GR2) * feq * (Tg / Tcm) ** 4
    D += ka * (gain - loss)
    kn_ = coll[2] * 2.0 / (3 * np.pi**3) * G2 * Tc4 * p                       # (Q8)
    XP = mm(X, PART) + mm(PART, X)
    tr = XP[0, 0] + XP[1, 1] + XP[2, 2]
    for a in range(3):
        XP[a, a] -= tr / 3.0
    D += -3.0 * kn_ * XP
    if coll[3] != 0.0:                                                       # (Q9)
        for a in range(3):
            e = yr - xh[a]
            ft = 1.0 / (np.exp(e) + 1.0) if e < 700 else 0.0
            Gk = coll[3] * 64.0 / (3 * np.pi**3) * gk[a] * G2 * Tg4 * p
            D[a, a] += -Gk * (X[a, a] - ft)
    return D

@nb.njit(cache=True)
def rhs_kernel(Y, N, y, w, M, Tcm, Tg, rpe, rpm, K2, lep, coll, H, ksc, out):
    """ksc: scale of the nu-nu self-interaction V_s (1 = physical)."""
    """Returns dY/ds. w = Gauss-Laguerre weights * e^{y} (so sum w g(y) ~ int y^2 g dy). coll = (scale_s, scale_a, scale_n, scale_k)."""
    R = np.zeros((N, 3, 3), np.complex128); Rb = np.zeros((N, 3, 3), np.complex128)
    unpack(Y, 0, N, R); unpack(Y, 9 * N, N, Rb)
    sqrt2GF = np.sqrt(2.0) * GF
    # number matrices / T_cm^3  (n = T^3/(2 pi^2) int y^2 rho)
    Nn = np.zeros((3, 3), np.complex128); Nb = np.zeros((3, 3), np.complex128)
    Rp = np.zeros((3, 3), np.complex128); Rbp = np.zeros((3, 3), np.complex128)
    norm_p = 0.0
    for i in range(N):
        Nn += w[i] * R[i]; Nb += w[i] * Rb[i]
        Rp += w[i] * y[i] * R[i]; Rbp += w[i] * y[i] * Rb[i]
        norm_p += w[i] * y[i] / (np.exp(y[i]) + 1.0)
    Nn *= 1.0 / (2 * np.pi**2); Nb *= 1.0 / (2 * np.pi**2)
    Rp *= 1.0 / norm_p; Rbp *= 1.0 / norm_p
    dn = (Nn - Nb)                                        # Delta n / T_cm^3
    # charged-lepton asymmetry potential
    xie = xi_of_dn(dn[0, 0].real); xim = xi_of_dn(dn[1, 1].real)
    Vee = 0.0; Vmm = 0.0
    if lep != 0.0:
        zmu = MMU / Tg
        xe = 0.0
        Dnmu = 0.0
        for it in range(3):
            delta = (xim - xie) * Tcm / Tg + xe
            sser = 0.0
            for k in range(1, 9):
                sser += (-1.0) ** (k + 1) * np.sinh(k * delta) * K2[k - 1] / k
            Dnmu = 2.0 * MMU * MMU * Tg / np.pi**2 * sser
            xe = -3.0 * Dnmu / Tg**3
        Vmm = lep * sqrt2GF * Dnmu; Vee = -Vmm
    Vas = ksc * sqrt2GF * Tcm**3 * dn
    Vas[0, 0] += Vee; Vas[1, 1] += Vmm
    # couplings
    GL = np.zeros((3, 3), np.complex128); GL[0, 0] = GL_E; GL[1, 1] = GL_MU; GL[2, 2] = GL_MU
    GR2 = GR * GR
    Dout = np.zeros((N, 3, 3), np.complex128); Dbout = np.zeros((N, 3, 3), np.complex128)
    Tg4 = Tg**4; Tc4 = Tcm**4; G2 = GF * GF
    r = Tcm / Tg
    # BGK targets: fitted xi-hat per flavour for nu and nubar (number conservation at temperature Tg)
    xh = np.zeros(3); xhb = np.zeros(3)
    if coll[3] != 0.0:                 # BGK rate ∝ p, so conserve the p-weighted sums (=> exact number conservation)
        wy = w * y
        for a in range(3):
            ta = 0.0; tb = 0.0
            for i in range(N):
                ta += wy[i] * R[i, a, a].real; tb += wy[i] * Rb[i, a, a].real
            xh[a] = fit_xi(y, wy, ta, r)
            xhb[a] = fit_xi(y, wy, tb, r)
    gk = np.array([GL_E**2 + GR2, GL_MU**2 + GR2, GL_MU**2 + GR2])
    for i in range(N):
        p = y[i] * Tcm
        feq = 1.0 / (np.exp(y[i] * r) + 1.0)
        Hv = M / (2.0 * p)
        Vth = np.zeros((3, 3), np.complex128)
        Vth[0, 0] = -2 * sqrt2GF * p * rpe / MW**2; Vth[1, 1] = -2 * sqrt2GF * p * rpm / MW**2
        Hn = Hv + Vth + Vas; Hb = -Hv - Vth + Vas          # conjugate convention for rhob (Sigl-Raffelt): CP-even terms flip
        Dout[i] = species_rhs(R[i], Hn, Rbp, GL, GR2, coll, G2, Tg4, Tc4, p, feq, Tg, Tcm, xh, y[i] * r, gk) / H
        Dbout[i] = species_rhs(Rb[i], Hb, Rp, GL, GR2, coll, G2, Tg4, Tc4, p, feq, Tg, Tcm, xhb, y[i] * r, gk) / H
    pack(Dout, 0, N, out); pack(Dbout, 9 * N, N, out)
    return out


class MQKE:
    def __init__(self, hier="NH", N=12, T0=20.0, lep=1.0, coll=(1.0, 1.0, 1.0, 1.0), thermo=None, grid="laguerre", ksc=1.0):
        self.N, self.T0, self.lep, self.ksc = N, T0, float(lep), float(ksc)
        self.coll = np.array(coll, float)
        h = HIER[hier]
        U = pmns(TH12, TH13, h["th23"])
        self.U = U
        self.M = (U @ np.diag([0.0, DM21, h["dm31"]]) @ U.T).astype(np.complex128)
        if grid == "laguerre":
            x, wl = roots_genlaguerre(N, 2.0)
            self.y = x; self.w = wl * np.exp(x)              # sum w g(y) ~ int y^2 g(y) dy
        else:
            raise ValueError("grid")
        self.th = thermo if thermo is not None else Thermo(T0=T0)
        self.out = np.zeros(18 * N)
        self.nrhs = 0
        import time as _t
        self._t0 = _t.time(); self.verbose = True

    def initial(self, xi):
        N = self.N; Y = np.zeros(18 * N)
        for i in range(N):
            for a in range(3):
                Y[9 * i + a] = 1.0 / (np.exp(self.y[i] - xi[a]) + 1.0)
                Y[9 * N + 9 * i + a] = 1.0 / (np.exp(self.y[i] + xi[a]) + 1.0)
        return Y

    def hubble(self, Y, Tcm, rho_pl):
        N = self.N
        e = 0.0
        for i in range(N):
            b = 9 * i
            e += self.w[i] * self.y[i] * (Y[b] + Y[b + 1] + Y[b + 2] + Y[9 * N + b] + Y[9 * N + b + 1] + Y[9 * N + b + 2])
        rho_nu = e * Tcm**4 / (2 * np.pi**2)
        return np.sqrt(8 * np.pi * (rho_pl + rho_nu) / 3.0) / MPL, rho_nu

    def rhs(self, s, Y):
        self.nrhs += 1
        if self.verbose and self.nrhs % 20000 == 0:
            import time as _t
            print(f"  [rhs {self.nrhs}] T={self.T0*np.exp(-s):.3f} MeV  wall={_t.time()-self._t0:.0f}s", flush=True)
        Tcm = self.T0 * np.exp(-s)
        Tg, rpe, rpm, rpl, K2 = self.th.at(Tcm)
        H, _ = self.hubble(Y, Tcm, rpl)
        return rhs_kernel(Y, self.N, self.y, self.w, self.M, Tcm, Tg, rpe, rpm, K2, self.lep, self.coll, H, self.ksc, np.zeros(18 * self.N))

    def observables(self, Y, Tcm):
        """dn_alpha = (n - nbar)/T_cm^3 in the flavour basis; oscillation-averaged (mass-basis projection) dn; rho_nu/T_cm^4."""
        N = self.N
        R = np.zeros((N, 3, 3), np.complex128); Rb = np.zeros((N, 3, 3), np.complex128)
        unpack(Y, 0, N, R); unpack(Y, 9 * N, N, Rb)
        Nn = np.einsum("i,iab->ab", self.w, R) / (2 * np.pi**2); Nb = np.einsum("i,iab->ab", self.w, Rb) / (2 * np.pi**2)
        D = Nn - Nb
        Dm = self.U.T @ D @ self.U                                   # mass basis
        dn_avg = np.array([sum(self.U[a, k] ** 2 * Dm[k, k].real for k in range(3)) for a in range(3)])
        E = np.einsum("i,i,iab->ab", self.w, self.y, R + Rb).real / (2 * np.pi**2)
        return np.real(np.diag(D)), dn_avg, np.trace(E), E

    def solve(self, xi, Tend=1.0, method="BDF", rtol=1e-6, atol=1e-9, max_step=np.inf, n_out=400, first_step=None):
        Y0 = self.initial(xi)
        s_end = np.log(self.T0 / Tend)
        t_eval = np.linspace(0, s_end, n_out)
        sol = solve_ivp(self.rhs, (0, s_end), Y0, method=method, rtol=rtol, atol=atol, t_eval=t_eval, max_step=max_step,
                        first_step=first_step)
        return sol

"""Tests for the full collision integrals (analysis/src/fullcoll.py).

Run: OMP_NUM_THREADS=1 nice -n 15 python -m pytest analysis/tests/test_fullcoll.py -v -s
The FortEPiaNO comparison needs a local FortEPiaNO build with a collision-term driver; set FORTEPIANO_BUILD (skipped if absent).
"""
import os, subprocess
import numpy as np
import pytest
from scipy.special import roots_genlaguerre
from scipy.integrate import quad
from scipy.linalg import expm
import fullcoll as fc
from units import GF, SW2

PROC_NAMES = ["nu e scattering", "nu nubar <-> e+e-", "nu nu -> nu nu", "nu nubar scattering", "nu nubar pair"]


def gl_grid(N):
    y, wl = roots_genlaguerre(N, 2.0)
    return y, wl * np.exp(y)                       # mqke convention: sum w g ~ int y^2 g dy


def uni_grid(N, ymax=30.0):
    dy = ymax / N
    y = dy * np.arange(1, N + 1)
    return y, dy * y**2


def phys_state(y, Tnu, xi, amp, seed):
    """Random physical density matrices (eigenvalues in (0,1)): V(y) diag(distorted FD) V(y)^dag."""
    rng = np.random.default_rng(seed)
    N = len(y); R = np.zeros((N, 3, 3), complex)
    H0 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)); H0 = (H0 + H0.conj().T) / 2
    H1 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)); H1 = (H1 + H1.conj().T) / 2
    eps = 0.05 * rng.standard_normal((3, 3))
    for i in range(N):
        lam = [1 / (np.exp(y[i] / Tnu - xi[a]) + 1) * (1 + eps[a, 0] * np.exp(-y[i] / 3) + eps[a, 1] * np.sin(y[i] / 2))
               for a in range(3)]
        V = expm(1j * amp * (H0 + H1 * y[i] / 5))
        R[i] = V @ np.diag(lam) @ V.conj().T
    return R


def rot(R, U):
    return np.einsum("ab,ibc,dc->iad", U, R, U.conj())


# ------------------------------------------------------------------------------------------- D functions
@pytest.mark.parametrize("ys", [(1.3, 2.1, 0.7, 2.9), (4.0, 1.1, 2.6, 0.45), (0.9, 3.3, 1.7, 2.2)])
def test_D_functions_vs_integral_definitions(ys):
    """Closed forms D1, D2, D3 (FortEPiaNO) equal the integrals of 1606.06986 App. A:
    D1 = 16/pi int dl/l^2 prod sin(l y);  D2(i,j,k,l) = -16/pi int dl/l^4 sin sin (l y cos - sin)(l y cos - sin);
    D3 = 16/pi int dl/l^6 prod (l y cos - sin).  Generic momenta (no combination vanishes)."""
    y1, y2, y3, y4 = ys
    lam = np.linspace(1e-6, 3000.0, 3_000_001)
    s = lambda a: np.sin(lam * a)
    c = lambda a: lam * a * np.cos(lam * a) - np.sin(lam * a)
    I1 = 16 / np.pi * np.trapz(s(y1) * s(y2) * s(y3) * s(y4) / lam**2, lam)
    I2 = -16 / np.pi * np.trapz(s(y3) * s(y4) * c(y1) * c(y2) / lam**4, lam)
    I3 = 16 / np.pi * np.trapz(c(y1) * c(y2) * c(y3) * c(y4) / lam**6, lam)
    d1, d2, d3 = fc.D1f(y1, y2, y3, y4), fc.D2f(y1, y2, y3, y4), fc.D3f(y1, y2, y3, y4)
    print(f"\n  D1 {d1:.6f} vs {I1:.6f};  D2 {d2:.6f} vs {I2:.6f};  D3 {d3:.6f} vs {I3:.6f}")
    for d, I in ((d1, I1), (d2, I2), (d3, I3)):
        assert abs(d - I) < 2e-3 * max(1.0, abs(I))


# ------------------------------------------------------------------------------------------- e+- kernel quadrature
def test_electron_kernel_quadrature_vs_adaptive():
    """phys-mode e+- kernels (kink-adapted Gauss rules) vs scipy adaptive quad of the same integrands."""
    y = np.array([0.3, 1.1, 2.7, 5.2, 9.0]); w = y**2
    x, z = 0.5, 1.1
    F = fc.FullCollisions(y, w)
    KgA, KlA, KgB, KlB, PgLL, PgRR, PgLR, PlLL, PlRR, PlLR = F.ekernels(x, z)
    worst = 0.0
    for (i, k) in ((4, 1), (3, 3), (2, 0), (1, 4), (0, 2)):           # (1,4), (0,2): upward, via detailed balance
        for q, K in ((0, KlA), (1, KlB)):
            ref = quad(lambda E: fc._sc_integrand(E, y[i], y[k], x, z, 1.0)[q], x, 200, limit=500, epsabs=0, epsrel=1e-12)[0]
            worst = max(worst, abs(K[i, k] / ref - 1))
    for (i, j) in ((1, 3), (4, 2), (2, 4)):
        for q, K in ((0, PlLL), (1, PlRR), (2, PlLR)):
            ref = quad(lambda E: fc._ann_integrand(E, y[i], y[j], x, z, 1.0)[q], x, y[i] + y[j] - x, limit=500,
                       epsabs=0, epsrel=1e-12)[0]
            worst = max(worst, abs(K[i, j] / ref - 1))
    print(f"\n  worst relative kernel error {worst:.1e}")
    assert worst < 5e-6


# ------------------------------------------------------------------------------------------- equilibria
@pytest.fixture(scope="module")
def Fgl():
    y, w = gl_grid(12)
    return fc.FullCollisions(y, w)


def _gross(F, Tcm, Tg):
    R = fc.fd_matrix(F.y, 1.1 * Tg / Tcm, [0.1, 0.0, -0.1])
    C, Cb = F(R, R, Tcm, Tg)
    return np.abs(C).max()


def test_equilibrium_all_processes_vanish(Fgl):
    """FD at T_nu = T_gamma, rhob at -xi: every process vanishes, for common xi and flavour-dependent xi, and after a
    U(2)_{mu tau} rotation (G_L, G_R are proportional to 1 in the mu-tau block)."""
    F = Fgl; Tcm, Tg = 1.7, 1.75; z = Tg / Tcm
    gross = _gross(F, Tcm, Tg)
    th = 0.7; U2 = np.array([[1, 0, 0], [0, np.cos(th), np.sin(th) * np.exp(0.4j)], [0, -np.sin(th) * np.exp(-0.4j), np.cos(th)]])
    for xi in ([0.25, 0.25, 0.25], [0.3, -0.2, 0.1], [0.0, 0.5, -0.5]):
        R = fc.fd_matrix(F.y, z, xi); Rb = fc.fd_matrix(F.y, z, -np.array(xi))
        for RR, RRb, tag in ((R, Rb, "diag"), (rot(R, U2), rot(Rb, U2), "U2mutau")):
            for p in range(5):
                pr = [0] * 5; pr[p] = 1
                C, Cb = F(RR, RRb, Tcm, Tg, procs=pr)
                r = max(np.abs(C).max(), np.abs(Cb).max()) / gross
                assert r < 1e-12, (xi, tag, PROC_NAMES[p], r)
    print(f"\n  gross off-equilibrium |C| = {gross:.3e} MeV; all equilibria vanish to < 1e-12 of it")


def test_nunu_equilibria(Fgl):
    """Which processes vanish in which equilibrium (T_nu != T_gamma allowed for nu-nu):
    (a) generic U(3) rotation of FD(xi_a), FD(-xi_a): all nu-nu terms vanish (U(3) invariance), nu-e terms do not;
    (b) independent xibar (not -xi): nu nu and nu nubar scattering vanish; the pair process does not unless
        xi_a + xibar_a is flavour independent;
    (c) T_nu = 1.2 T_gamma: nu-nu terms vanish, nu-e terms do not."""
    F = Fgl; Tcm, Tg = 1.7, 1.75; z = Tg / Tcm
    gross = _gross(F, Tcm, Tg)
    rng = np.random.default_rng(5)
    H = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)); U = expm(1j * (H + H.conj().T) / 2)
    xi = np.array([0.3, -0.2, 0.1])
    R = rot(fc.fd_matrix(F.y, z, xi), U); Rb = rot(fc.fd_matrix(F.y, z, -xi), U)
    C, Cb = F(R, Rb, Tcm, Tg, procs=(0, 0, 1, 1, 1)); ra = np.abs(C).max() / gross
    C, Cb = F(R, Rb, Tcm, Tg, procs=(1, 1, 0, 0, 0)); rae = np.abs(C).max() / gross
    xib = np.array([0.1, 0.4, -0.3])
    R = fc.fd_matrix(F.y, z, xi); Rb = fc.fd_matrix(F.y, z, xib)
    C, Cb = F(R, Rb, Tcm, Tg, procs=(0, 0, 1, 1, 0)); rb = np.abs(C).max() / gross
    C, Cb = F(R, Rb, Tcm, Tg, procs=(0, 0, 0, 0, 1)); rbp = np.abs(C).max() / gross
    Rb2 = fc.fd_matrix(F.y, z, 0.15 - xi)                                    # xi + xibar = 0.15 for all flavours
    C, Cb = F(R, Rb2, Tcm, Tg, procs=(0, 0, 0, 0, 1)); rbp2 = np.abs(C).max() / gross
    R = fc.fd_matrix(F.y, 1.2 * z, xi); Rb = fc.fd_matrix(F.y, 1.2 * z, -xi)
    C, Cb = F(R, Rb, Tcm, Tg, procs=(0, 0, 1, 1, 1)); rc = np.abs(C).max() / gross
    C, Cb = F(R, Rb, Tcm, Tg, procs=(1, 1, 0, 0, 0)); rce = np.abs(C).max() / gross
    print(f"\n  (a) U(3)-rotated: nu-nu {ra:.1e}, nu-e {rae:.1e};  (b) xibar free: scatterings {rb:.1e}, pair {rbp:.1e}, "
          f"pair with xi+xibar const {rbp2:.1e};  (c) T_nu=1.2 T_g: nu-nu {rc:.1e}, nu-e {rce:.1e}")
    assert ra < 1e-12 and rb < 1e-12 and rbp2 < 1e-12 and rc < 1e-12
    assert rae > 1e-3 and rbp > 1e-3 and rce > 1e-3


# ------------------------------------------------------------------------------------------- conservation laws
@pytest.mark.parametrize("kind", ["GL", "uniform"])
def test_conservation_nu_e(kind):
    """nu e scattering conserves each flavour's nu and nubar numbers; nu nubar <-> e+e- conserves L_a = N_aa - Nbar_aa.
    Exact on any grid (phys mode: detailed-balance kernels; annihilation kernels transposed for nubar)."""
    y, w = gl_grid(12) if kind == "GL" else uni_grid(24)
    F = fc.FullCollisions(y, w)
    R = phys_state(y, 1.05, [0.2, -0.1, 0.05], 0.3, 1); Rb = phys_state(y, 0.97, [-0.15, 0.1, 0.0], 0.3, 2)
    C, Cb = F(R, Rb, 2.0, 2.1, procs=(1, 0, 0, 0, 0))
    sc = np.einsum("i,iab->", w, np.abs(C) + np.abs(Cb))
    dN = np.einsum("i,iaa->a", w, C); dNb = np.einsum("i,iaa->a", w, Cb)
    C, Cb = F(R, Rb, 2.0, 2.1, procs=(0, 1, 0, 0, 0))
    sca = np.einsum("i,iab->", w, np.abs(C) + np.abs(Cb))
    dL = np.einsum("i,iaa->a", w, C - Cb)
    print(f"\n  [{kind}] scattering |dN_a|/gross {np.abs(dN).max()/sc:.1e}, |dNbar_a| {np.abs(dNb).max()/sc:.1e}; "
          f"annihilation |dL_a|/gross {np.abs(dL).max()/sca:.1e}")
    assert np.abs(dN).max() / sc < 1e-12 and np.abs(dNb).max() / sc < 1e-12 and np.abs(dL).max() / sca < 1e-12


def _nunu_moments(F, w, y, procs):
    R = phys_state(y, 1.05, [0.2, -0.1, 0.05], 0.3, 1); Rb = phys_state(y, 0.97, [-0.15, 0.1, 0.0], 0.3, 2)
    C, Cb = F(R, Rb, 2.0, 2.1, procs=procs)
    sc = np.einsum("i,iab->", w, np.abs(C) + np.abs(Cb))
    Esc = np.einsum("i,i,iab->", w, y, np.abs(C) + np.abs(Cb))
    N = np.einsum("i,iab->ab", w, C); Nb = np.einsum("i,iab->ab", w, Cb)
    E = np.einsum("i,i,iaa->", w, y, C + Cb).real
    return dict(N=np.abs(N).max() / sc, Nb=np.abs(Nb).max() / sc, L=np.abs(N - Nb).max() / sc,
                trN=abs(np.trace(N)) / sc, trNb=abs(np.trace(Nb)) / sc, E=abs(E) / Esc)


def test_conservation_nunu_uniform_grid():
    """On a uniform grid y_k = k dy (y4 on the grid, tuples beyond y_N dropped) the nu-nu terms conserve exactly:
    all processes: the flavour-charge matrix N - Nbar (all 9 components), Tr N, Tr Nbar, total nu energy;
    nu nu -> nu nu also the full matrix N (no antineutrinos involved)."""
    y, w = uni_grid(24)
    F = fc.FullCollisions(y, w, extrap=False)
    for p in (2, 3, 4):
        pr = [0] * 5; pr[p] = 1
        m = _nunu_moments(F, w, y, pr)
        print(f"\n  {PROC_NAMES[p]:20s} " + " ".join(f"{k} {v:.1e}" for k, v in m.items()))
        for k in ("L", "trN", "trNb", "E"):
            assert m[k] < 1e-12, (p, k, m[k])
        if p == 2:
            assert m["N"] < 1e-12


def test_conservation_nunu_gauss_laguerre_report():
    """On the Gauss-Laguerre grid with interpolated rho(y4) the nu-nu conservation laws hold only to quadrature
    accuracy (documented limitation; use a uniform grid when exact lepton-number conservation matters)."""
    out = {}
    for N in (12, 24):
        y, w = gl_grid(N)
        F = fc.FullCollisions(y, w)
        out[N] = _nunu_moments(F, w, y, (0, 0, 1, 1, 1))
        print(f"\n  GL N={N}: " + " ".join(f"{k} {v:.1e}" for k, v in out[N].items()))
    assert out[24]["L"] < 2e-2 and out[24]["E"] < 2e-2


# ------------------------------------------------------------------------------------------- CP symmetry
def test_cp_symmetry_and_fortepiano_substitution(Fgl):
    """With rhob = rho^T (= rho^*; the CP-symmetric zero-asymmetry state in the conjugate convention, 2008.01074
    App. F) the code gives Cb = C^T for every process.  FortEPiaNO instead uses rhob -> rho inside the nu nubar terms;
    for complex off-diagonals this differs (reported, not asserted)."""
    F = Fgl
    R = phys_state(F.y, 1.05, [0.0, 0.0, 0.0], 0.3, 3)
    for p in range(5):
        pr = [0] * 5; pr[p] = 1
        C, Cb = F(R, R.transpose(0, 2, 1).copy(), 2.0, 2.1, procs=pr)
        assert np.abs(Cb - C.transpose(0, 2, 1)).max() < 1e-12 * np.abs(C).max(), PROC_NAMES[p]
    C1, _ = F(R, R.transpose(0, 2, 1).copy(), 2.0, 2.1)
    C2, _ = F(R, R.copy(), 2.0, 2.1)
    od = np.abs(C1[:, 0, 1]).max()
    print(f"\n  rhob = rho instead of rho^T changes C_emu by {np.abs(C1 - C2)[:, 0, 1].max() / od:.2e} of max|C_emu|, "
          f"C_ee by {np.abs(C1 - C2)[:, 0, 0].max() / np.abs(C1[:, 0, 0]).max():.1e}")


# ------------------------------------------------------------------------------------------- FortEPiaNO comparison
FPDIR = os.path.join(os.environ.get("FORTEPIANO_BUILD", "/nonexistent"), "fp_fullnu")
DRV = os.path.join(os.environ.get("FORTEPIANO_BUILD", "/nonexistent"), "driver", "fpcoll_driver")
INI = os.path.join(os.environ.get("FORTEPIANO_BUILD", "/nonexistent"), "driver", "coll_test.ini")
FP_SW2 = 0.2312099933624268          # FortEPiaNO SINSQTHW=0.23121 is a single-precision literal


def _read_fp(fn, N):
    L = open(fn).read().split("\n")[1:]
    y = np.zeros(N); w = np.zeros(N); Ie = np.zeros((N, 3, 3), complex); In = np.zeros((N, 3, 3), complex)
    for i in range(N):
        b = L[5 * i: 5 * i + 5]
        y[i], w[i] = map(float, b[0].split())
        Ie[i] = np.array(b[1].split(), float).reshape(3, 3) + 1j * np.array(b[2].split(), float).reshape(3, 3)
        In[i] = np.array(b[3].split(), float).reshape(3, 3) + 1j * np.array(b[4].split(), float).reshape(3, 3)
    return y, w, Ie, In


def _run_fp(R, x, z, tmp, tag):
    N = R.shape[0]
    st = os.path.join(tmp, f"{tag}_state.txt"); out = os.path.join(tmp, f"{tag}_out.txt")
    with open(st, "w") as f:
        f.write(f"{x:.17e} {z:.17e}\n")
        for i in range(N):
            f.write(" ".join(f"{v:.17e}" for v in R[i].real.ravel()) + "\n")
            f.write(" ".join(f"{v:.17e}" for v in R[i].imag.ravel()) + "\n")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run(["nice", "-n", "15", DRV, INI, f"pytest_{tag}.log", st, out], cwd=FPDIR, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return _read_fp(out, N)


@pytest.mark.skipif(not os.path.exists(DRV), reason="FortEPiaNO driver not built")
def test_rho_equals_rhob_limit_reproduces_fortepiano(tmp_path):
    """FortEPiaNO v1.4.0 (FULL_F_AB, FULL_F_NU, no QED, G_F corrections off), Ny=15 GL nodes: dimensionless collision
    integrals for a distorted diagonal state and a complex non-diagonal state, x = 0.5, z = 1.07.  Our code in
    'fp' quadrature/interpolation mode with rhob = rho (FortEPiaNO's substitution) must agree to rounding."""
    N = 15
    zero = np.zeros((N, 3, 3), complex)
    y, w2, _, _ = _run_fp(zero, 0.5, 1.0, str(tmp_path), "grid")
    rng = np.random.default_rng(7)
    Ra = np.zeros((N, 3, 3), complex)
    for a in range(3):
        e = 0.05 * rng.standard_normal(3)
        Ra[:, a, a] = 1 / (np.exp(y / 1.03) + 1) * (1 + e[0] * np.exp(-y / 3) + e[1] * y / 10 + e[2] * np.sin(y / 2))
    Rb = phys_state(y, 1.03, [0.0, 0.0, 0.0], 0.25, 11)
    F = fc.FullCollisions(y, w2 * y**2, mode="fp", interp="fp", sw2=FP_SW2)
    Fp = fc.FullCollisions(y, w2 * y**2, sw2=FP_SW2)
    for tag, R in (("diag", Ra), ("offdiag", Rb)):
        _, _, Ie, In = _run_fp(R, 0.5, 1.07, str(tmp_path), tag)
        Ie_m, _ = F.dimensionless(R, R, 0.5, 1.07, procs=(1, 1, 0, 0, 0))
        In_m, _ = F.dimensionless(R, R, 0.5, 1.07, procs=(0, 0, 1, 1, 1))
        de = np.abs(Ie_m - Ie).max() / np.abs(Ie).max(); dn = np.abs(In_m - In).max() / np.abs(In).max()
        Ie_p, _ = Fp.dimensionless(R, R, 0.5, 1.07, procs=(1, 1, 0, 0, 0))
        In_p, _ = Fp.dimensionless(R, R, 0.5, 1.07, procs=(0, 0, 1, 1, 1))
        print(f"\n  [{tag}] fp-mode vs FortEPiaNO: nu-e {de:.1e}, nu-nu {dn:.1e};  phys-mode vs FortEPiaNO (quadrature/"
              f"interpolation differences at Ny=15): nu-e {np.abs(Ie_p-Ie).max()/np.abs(Ie).max():.1e}, "
              f"nu-nu {np.abs(In_p-In).max()/np.abs(In).max():.1e}")
        assert de < 1e-10 and dn < 1e-10


# ------------------------------------------------------------------------------------------- damping coefficients
def _dfit(s):     # 2012.02726 Eq. (B.11)
    d0, dinf, a0, a1, a2, b1, b2 = 129.875, 100.999, 90.7332, -48.4473, 20.1219, -0.529157, 0.20649
    ls = np.log(s); e1 = np.exp(-1.01 * s); e0 = np.exp(-0.01 * s)
    return d0 * e1 + dinf * (1 - e0) + (e0 - e1) * (a0 + a1 * ls + a2 * ls**2) / (1 + b1 * ls + b2 * ls**2)


def _damping(y, w, stat):
    """Linear-response e-mu damping rate D(y)/(G_F^2 T^5) (2012.02726 App. B definition: only particle 1 perturbed)."""
    F = fc.FullCollisions(y, w, me=0.0, stat=stat)
    pb = 1.0 if stat == "FD" else 0.0
    N = len(y); feq = 1 / (np.exp(y) + pb)
    R0 = np.zeros((N, 3, 3), complex)
    for a in range(3):
        R0[:, a, a] = feq
    eps = 1e-6
    R1 = R0.copy(); R1[:, 0, 1] = eps * feq; R1[:, 1, 0] = eps * feq
    out = {}
    for name, pr in (("nunu", (0, 0, 1, 1, 1)), ("nue", (1, 1, 0, 0, 0)), ("sc", (1, 0, 0, 0, 0)), ("ann", (0, 1, 0, 0, 0))):
        C, _ = F.linear_response(R1, R1, R0, R0, 1.0, 1.0, procs=pr)
        out[name] = -C[:, 0, 1].real / (eps * feq) / GF**2
    return out


def test_damping_vs_bennett_and_mqke():
    """FD, m_e = 0, linear response: D_nunu -> 2 y d(y)/(2pi)^3, D_nue -> (2 s_W^4 + 1/4) x that (2012.02726 Eqs.
    (3.2), (3.3), (B.10), (B.11); fit accurate to 0.25%).  The deviation must shrink with resolution (2D quadrature
    of kinked kernels converges ~N^-2).  Ratios to mqke's Q6-Q8 (MB and FD) are printed, not asserted."""
    res = {}
    for N in (60, 120):
        y, w = uni_grid(N, 40.0)
        D = _damping(y, w, "FD")
        sel = (y > 1.5) & (y < 12)
        Dnn = 2 * y * _dfit(y) / (2 * np.pi)**3; Dne = (2 * SW2**2 + 0.25) * Dnn
        res[N] = (np.abs(D["nunu"] / Dnn - 1)[sel].max(), np.abs(D["nue"] / Dne - 1)[sel].max())
        print(f"\n  uniform N={N}: max |D/D_Bennett - 1| (1.5<y<12): nu-nu {res[N][0]:.2e}, nu-e {res[N][1]:.2e}")
    assert res[120][0] < 0.02 and res[120][1] < 0.01
    assert res[120][0] < 0.5 * res[60][0] and res[120][1] < 0.5 * res[60][1]
    # mqke (Q6-Q8) e-mu damping in units G_F^2 T^5 y
    gle, glm, gr = SW2 + 0.5, SW2 - 0.5, SW2
    mq = dict(sc=32 / (3 * np.pi**3) * (gle - glm)**2, ann=8 / (3 * np.pi**3) * ((gle**2 + glm**2) / 2 + gr**2),
              nunu=6 * 2 / (3 * np.pi**3))
    y, w = uni_grid(60, 40.0)
    for stat in ("MB", "FD"):
        D = _damping(y, w, stat)
        sel = (y > 1.5) & (y < 12)
        tot = (D["sc"] + D["ann"] + D["nunu"]) / ((mq["sc"] + mq["ann"] + mq["nunu"]) * y)
        print(f"  {stat}: full/mqke  scattering {np.median((D['sc']/(mq['sc']*y))[sel]):.3f}, annihilation "
              f"{np.median((D['ann']/(mq['ann']*y))[sel]):.3f}, nu-nu {np.median((D['nunu']/(mq['nunu']*y))[sel]):.3f}, "
              f"total {np.median(tot[sel]):.3f} (median over 1.5<y<12)")


# ------------------------------------------------------------------------------------------- diagonal fast path
@pytest.mark.parametrize("interp,mode", [("logit", "phys"), ("fp", "fp")])
def test_diagonal_fast_path_equals_matrix_path(interp, mode):
    """The real-arithmetic path used for diagonal states reproduces the general matrix path (forced by a 1e-300
    off-diagonal), for nu != nubar, distorted spectra and both interpolation modes."""
    y, w = gl_grid(10)
    F = fc.FullCollisions(y, w, mode=mode, interp=interp)
    rng = np.random.default_rng(9)
    R = fc.fd_matrix(y, 1.04, [0.2, -0.1, 0.0]) * (1 + 0.03 * rng.standard_normal((10, 1, 1)))
    Rb = fc.fd_matrix(y, 0.98, [-0.2, 0.1, 0.05])
    for a in range(3):
        R[:, a, a] = R[:, a, a].real
    C1, Cb1 = F(R, Rb, 1.5, 1.6)
    R2 = R.copy(); R2[:, 0, 1] = 1e-300; R2[:, 1, 0] = 1e-300
    C2, Cb2 = F(R2, Rb, 1.5, 1.6)
    assert np.abs(C1 - C2).max() < 1e-12 * np.abs(C2).max() and np.abs(Cb1 - Cb2).max() < 1e-12 * np.abs(Cb2).max()

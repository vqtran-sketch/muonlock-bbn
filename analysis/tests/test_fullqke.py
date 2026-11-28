"""Tests of the full-matrix code (src/fullqke.py)."""
import numpy as np
import pytest
import fullqke as fq
from sfqke_fc import expmh


def test_jacobi3_matches_lapack_exponential():
    rng = np.random.default_rng(3)
    for k in range(500):
        Z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); H = 0.5 * (Z + Z.conj().T)
        if k % 2:
            H = np.diag(rng.normal(size=3) * 1e3) + 1e-2 * H        # nearly diagonal, as in the solver
        Hc = H.copy(); W = np.eye(3, dtype=complex); fq.jacobi3(Hc, W, 1e-15, 20)
        assert np.abs(W.conj().T @ W - np.eye(3)).max() < 1e-13
        E = W @ np.diag(np.exp(-0.7j * np.real(np.diag(Hc)))) @ W.conj().T
        assert np.abs(E - expmh(H, 0.7)).max() < 1e-11


@pytest.fixture(scope="module")
def model():
    return fq.FullQKE(N=8, T0=3.0, procs=(0, 0, 0, 0, 0))


def _state(m, xi=(0.0, -0.065, 0.065), tilt=1e-3, seed=0):
    R, Rb = m.state_fd(xi)
    return m.seed(R, Rb, tilt, np.random.default_rng(seed))


def test_collisionless_unitarity_and_lepton_number(model):
    """Without collisions every rho_i evolves unitarily: spectra of rho_i, rhob_i and Tr A are conserved."""
    m = model
    R, Rb = _state(m)
    ev0 = np.array([np.linalg.eigvalsh(X) for X in np.concatenate([R, Rb])]); trA0 = np.trace(fq.asym(R, Rb, m.w)).real
    R2, Rb2, s, ns, nm, sw, Aav = m.advance(R.copy(), Rb.copy(), 0.0, 2e-6, theta=0.3)
    ev1 = np.array([np.linalg.eigvalsh(X) for X in np.concatenate([R2, Rb2])])
    assert ns > 100
    assert np.abs(ev1 - ev0).max() < 1e-12
    # roundoff: each substep is unitary to ~1e-16; allow a linear accumulation (trace of rho ~ 0.3, |A| ~ 0.01)
    assert abs(np.trace(fq.asym(R2, Rb2, m.w)).real - trA0) < 2e-16 * ns


def test_fast_kernel_equals_reference(model):
    m = model
    R, Rb = _state(m)
    Rf, Rbf, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 1e-6, theta=0.3, jtol=1e-14)
    Rr, Rbr, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 1e-6, theta=0.3, jtol=0)
    assert np.abs(Rf - Rr).max() < 1e-11 and np.abs(Rbf - Rbr).max() < 1e-11


def test_second_order_in_theta(model):
    """Halving theta reduces the error of A by about 4 (reference theta/8)."""
    m = model
    R, Rb = _state(m)
    A = {}
    for th in (0.4, 0.2, 0.05):
        R2, Rb2, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 2e-6, theta=th)
        A[th] = fq.asym(R2, Rb2, m.w)
    e1 = np.linalg.norm(A[0.4] - A[0.05]); e2 = np.linalg.norm(A[0.2] - A[0.05])
    assert 2.5 < e1 / e2 < 6.0


def test_synchronized_fd_state_is_stationary_without_mixing():
    """With no vacuum mixing (diagonal M), no H_lep and flavour-diagonal FD spectra, everything commutes: the state is exact."""
    m = fq.FullQKE(N=8, T0=3.0, procs=(0, 0, 0, 0, 0), lep=0.0, bary=0.0)
    m.M = np.diag([0.0, 7.4e-17, 2.5e-15]).astype(np.complex128)
    R, Rb = m.state_fd((0.01, -0.065, 0.065))
    R2, Rb2, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 1e-6)
    assert np.abs(R2 - R).max() < 1e-12 and np.abs(Rb2 - Rb).max() < 1e-12


def test_collisions_conserve_flavour_lepton_numbers_and_relax():
    """Collisions only, frozen oscillations (M = 0, mu = 0, no matter): each flavour's lepton number is conserved."""
    m = fq.FullQKE(N=8, T0=3.0, lep=0.0, bary=0.0, musc=0.0)
    m.M = np.zeros((3, 3), np.complex128)
    R, Rb = m.state_fd((0.0, -0.065, 0.065))
    R = R * 1.02                                 # out of equilibrium
    L0 = np.real(np.diag(fq.asym(R, Rb, m.w)))
    R2, Rb2, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 0.01)
    L1 = np.real(np.diag(fq.asym(R2, Rb2, m.w)))
    assert np.abs(L1 - L0).max() < 1e-3 * np.abs(L0).max()


def _offdiag_norm(m, R, Rb):
    """Norm of the components of rho_i off-diagonal in each mode's own eigenbasis (the fast components)."""
    import atao as at
    from sfqke_fc import interp
    row = interp(m.lT, m.tab, np.log(m.T0))
    Om = at.omegas(m.T0, row, m.y, m.M); A = fq.asym(R, Rb, m.w); Hl = at.hlep_of(m.T0, row, A, m.lep, m.bary)
    U, Ub = at.bases(Om, A, Hl, m.musc * np.sqrt(2) * fq.GF * m.T0**3, True)
    s = 0.0
    for i in range(m.N):
        for V, X in ((U[i], R[i]), (Ub[i], Rb[i])):
            Y = V.conj().T @ X @ V
            s += np.sum(np.abs(Y - np.diag(np.diag(Y))) ** 2)
    return np.sqrt(s)


def test_damping_split_equals_full_term_without_fast_rotation():
    """No vacuum mixing, no nu-nu term, no H_lep: nothing rotates fast, so the split collision term (source + damping) must
    reproduce the full frozen collision term (to the order of the macro step)."""
    m = fq.FullQKE(N=8, T0=3.0, lep=0.0, bary=0.0, musc=0.0)
    m.M = np.zeros((3, 3), np.complex128)
    R, Rb = _state(m, tilt=3e-2)
    R0, Rb0 = R.copy(), Rb.copy()
    Ra, Rba, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 4e-3, damp=0)
    Rd, Rbd, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 4e-3, damp=1)
    dA = np.concatenate([Ra - R0, Rba - Rb0]); dD = np.concatenate([Rd - R0, Rbd - Rb0])
    assert np.linalg.norm(dD - dA) < 0.05 * np.linalg.norm(dA)


def test_damping_split_damps_fast_components():
    """With the nu-nu term on, the off-diagonal components (in each mode's eigenbasis) rotate fast.  The split scheme must damp
    them at about the rate the full collision term gives without fast rotation; the plain frozen source (damp = 0) must not."""
    ds = 4e-3
    m0 = fq.FullQKE(N=8, T0=3.0, lep=0.0, bary=0.0, musc=0.0)            # reference: no fast rotation
    m0.M = np.zeros((3, 3), np.complex128)
    R, Rb = _state(m0, tilt=3e-2)
    n0 = _offdiag_norm(m0, R, Rb)
    Rr, Rbr, *_ = m0.advance(R.copy(), Rb.copy(), 0.0, ds, damp=0)
    rate_ref = -np.log(_offdiag_norm(m0, Rr, Rbr) / n0) / ds
    m1 = fq.FullQKE(N=8, T0=3.0, lep=0.0, bary=0.0, musc=1e-3, table=(m0.lT, m0.tab), ektab=m0.ektab)
    m1.M = np.zeros((3, 3), np.complex128)
    # fast components in the eigenbasis of mu A (A from the FD asymmetries is diagonal): the tilt seeds them
    n1 = _offdiag_norm(m1, R, Rb)
    R1, Rb1, *_ = m1.advance(R.copy(), Rb.copy(), 0.0, ds, damp=1)
    R2, Rb2, *_ = m1.advance(R.copy(), Rb.copy(), 0.0, ds, damp=0)
    rate_d = -np.log(_offdiag_norm(m1, R1, Rb1) / n1) / ds
    rate_0 = -np.log(_offdiag_norm(m1, R2, Rb2) / n1) / ds
    assert rate_ref > 1.0                                   # collisions damp coherence at T = 3 MeV (rate per e-fold)
    assert abs(rate_d / rate_ref - 1) < 0.3
    assert rate_0 < 0.3 * rate_ref


def _coll_model(musc=1e-3):
    """Collisional benchmark with reduced stiffness (lambda ~ 1e6 per e-fold, still >> collision rates) for convergence tests."""
    return fq.FullQKE(N=8, T0=3.0, musc=musc)


def test_second_order_in_theta_with_collisions():
    m = _coll_model()
    R, Rb = _state(m, tilt=1e-2)
    A = {}
    for th in (0.4, 0.2, 0.05):
        R2, Rb2, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 1e-3, theta=th, hcmax=2.5e-4)
        A[th] = fq.asym(R2, Rb2, m.w)
    e1 = np.linalg.norm(A[0.4] - A[0.05]); e2 = np.linalg.norm(A[0.2] - A[0.05])
    assert 2.5 < e1 / e2 < 6.0


def test_macro_step_error_below_substep_floor():
    """Collision macro step (set by c_cr) on a state with small fast components (1e-4, as in production): refining it from c_cr = 0.1
    or 0.05 (default) to 0.0125 changes A by less than 5e-3 of its increment.  The variation is not monotonic: changing the macro
    boundaries changes the substep partition, so what remains is the theta-level substep error (about 1e-3 here at theta = 0.1;
    measured 5e-4 to 3e-3 with numpy 1.26 and 2.2.6).  Pointwise order tests on strongly tilted states are not meaningful for the
    same reason."""
    m = _coll_model()
    R, Rb = _state(m, tilt=1e-4)
    A0 = fq.asym(R, Rb, m.w)
    A = {}
    for cc in (0.1, 0.05, 0.0125):
        R2, Rb2, *_ = m.advance(R.copy(), Rb.copy(), 0.0, 8e-3, theta=0.1, hcmax=4e-3, c_cr=cc, c_coll=10.0)
        A[cc] = fq.asym(R2, Rb2, m.w)
    d = np.linalg.norm(A[0.0125] - A0)
    for cc in (0.1, 0.05):
        assert np.linalg.norm(A[cc] - A[0.0125]) < 5e-3 * d


def test_collision_schemes_against_direct_collisions():
    """Both frozen-collision schemes against collisions re-evaluated every half fast rotation ("direct"), on a strongly tilted state
    with reduced stiffness (direct-collision benchmark): A agrees to 5e-3 of its increment for both; the fast components decay as in the direct run
    within 1% for damp = 1 (production), while damp = 0 under-damps them (about 9-12% over 4e-3 e-folds).
    The A difference sits at the substep error floor, which moves between platforms: damp 1 / damp 0 give 6.7e-4 / 1.8e-4
    on macOS arm64 and 2.3e-4 / 2.18e-3 on the cluster (Linux x86_64, numpy 2.2.6); the direct reference fd agrees to 6 digits and the
    fast-component checks to 1e-3 on both.  Hence the 5e-3 bound (was 2e-3, set from macOS alone)."""
    m = _coll_model()
    R, Rb = _state(m, tilt=1e-2)
    A0 = fq.asym(R, Rb, m.w); f0 = _offdiag_norm(m, R, Rb)
    _, _, _, ns, _, _, _ = m.advance(R.copy(), Rb.copy(), 0.0, 1e-6, theta=0.1)
    lam = 0.1 * ns / 1e-6
    ds = 2e-3
    Rd, Rbd, *_ = m.advance(R.copy(), Rb.copy(), 0.0, ds, theta=0.1, hcmax=0.5 * 0.1 / lam, c_cr=1e9, damp=0)
    Ad = fq.asym(Rd, Rbd, m.w); fd = _offdiag_norm(m, Rd, Rbd) / f0
    f = {}
    for damp in (1, 0):
        R2, Rb2, *_ = m.advance(R.copy(), Rb.copy(), 0.0, ds, theta=0.1, damp=damp)
        assert np.linalg.norm(fq.asym(R2, Rb2, m.w) - Ad) < 5e-3 * np.linalg.norm(Ad - A0)
        f[damp] = _offdiag_norm(m, R2, Rb2) / f0
    assert abs(f[1] / fd - 1) < 0.01
    assert abs(f[1] - fd) < 0.5 * abs(f[0] - fd)


def test_collision_source_conserves_flavour_lepton_numbers_on_tilted_states():
    """The frozen source of damp = 0 is the full collision term, which conserves L_e, L_mu, L_tau separately for any state; so does
    the extrapolated midpoint (a linear combination).  The damp = 1 split does not; recorded, not required."""
    import atao as at
    from sfqke_fc import interp
    m = _coll_model(musc=1.0)
    R, Rb = _state(m, tilt=3e-2, seed=5)
    row = interp(m.lT, m.tab, np.log(3.0)); lTk, KA, KB, PLL, PRR, PLR = m.ektab
    C, Cb = at.coll_full(3.0, row[0] * 3.0, R, Rb, m.y, m.om, lTk, KA, KB, PLL, PRR, PLR, m.nnk, m.procs, m.scale, m.GLd, m.GRd)
    R2, Rb2 = _state(m, tilt=3e-2, seed=6)
    C2, Cb2 = at.coll_full(3.0, row[0] * 3.0, R2, Rb2, m.y, m.om, lTk, KA, KB, PLL, PRR, PLR, m.nnk, m.procs, m.scale, m.GLd, m.GRd)
    scale = np.linalg.norm(np.concatenate([C, Cb]))
    for X, Xb in ((C, Cb), (C + 0.7 * (C - C2), Cb + 0.7 * (Cb - Cb2))):
        dL = np.real(np.diag(fq.asym(X, Xb, m.w)))
        assert np.abs(dL).max() < 1e-12 * scale

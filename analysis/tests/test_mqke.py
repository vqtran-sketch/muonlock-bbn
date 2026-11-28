"""Tests for the independent momentum-resolved QKE (analysis/src/mqke.py)."""
import numpy as np, pytest
import mqke

TH = mqke.Thermo()

def _mats(m, Y):
    N = m.N
    R = np.zeros((N, 3, 3), complex); Rb = np.zeros((N, 3, 3), complex)
    mqke.unpack(Y, 0, N, R); mqke.unpack(Y, 9 * N, N, Rb)
    return R, Rb

def _random_state(m, xi, seed=1, amp=0.02):
    rng = np.random.default_rng(seed)
    Y = m.initial(xi); N = m.N
    for i in range(2 * N):                       # small coherent off-diagonals
        Y[9 * i + 3: 9 * i + 9] += amp * rng.standard_normal(6)
    return Y

@pytest.mark.parametrize("lep", [0.0, 1.0])
def test_hamiltonian_conserves_lepton_number_and_purity(lep):
    """No collisions: Tr(N - Nbar) and Tr(rho_i), Tr(rho_i^2) per bin conserved by the commutator."""
    m = mqke.MQKE("NH", N=6, lep=lep, coll=(0, 0, 0, 0), thermo=TH); m.verbose = False
    Y = _random_state(m, [0.1, 0.5, -0.6])
    dY = m.rhs(0.7, Y)
    R, Rb = _mats(m, Y); dR, dRb = _mats(m, dY)
    for i in range(m.N):
        assert abs(np.trace(dR[i])) < 1e-12 * np.abs(dR).max()
        assert abs(np.trace(R[i] @ dR[i] + dR[i] @ R[i])) < 1e-10 * np.abs(dR).max()
        assert abs(np.trace(dRb[i])) < 1e-12 * np.abs(dRb).max()

def test_collisions_conserve_flavour_asymmetries():
    """Collisions alone conserve each flavour's sum_i w_i (rho_i - rhob_i)_aa (lepton flavour numbers)."""
    m = mqke.MQKE("NH", N=8, lep=0.0, coll=(1, 1, 1, 1), thermo=TH); m.verbose = False
    m.M[:] = 0.0                                  # switch off vacuum
    Y = _random_state(m, [0.3, -0.2, 0.05], amp=0.0)
    Y[: 9 * m.N] *= 1.02                          # off-equilibrium pair numbers
    dY = m.rhs(1.0, Y)
    R, Rb = _mats(m, dY)
    dL = np.einsum("i,iaa->a", m.w, R - Rb).real
    scale = np.einsum("i,iaa->a", m.w, np.abs(R) + np.abs(Rb)).real
    assert np.all(np.abs(dL) < 1e-9 * scale.max())

def test_equilibrium_is_fixed_point_without_asymmetry():
    """xi = 0, T_g ~ T_cm (early): equilibrium is stationary up to the small heating term."""
    m = mqke.MQKE("NH", N=8, lep=1.0, coll=(1, 1, 1, 1), thermo=TH); m.verbose = False
    Y = m.initial([0, 0, 0]); dY = m.rhs(0.0, Y)
    assert np.abs(dY).max() < 1e-6

def test_mu_tau_U2_symmetry_of_collisions():
    """GL_mu = GL_tau: collision terms do not damp a mu-tau coherence that is a pure rotation of equal populations."""
    m = mqke.MQKE("NH", N=4, lep=0.0, coll=(1, 0, 0, 0), thermo=TH); m.verbose = False
    m.M[:] = 0.0
    Y = m.initial([0, 0, 0]); N = m.N
    for i in range(N):
        Y[9 * i + 7] = 0.1                          # Re rho_mu-tau, scattering only
    dY = m.rhs(0.5, Y)
    for i in range(N):
        assert abs(dY[9 * i + 7]) < 1e-12

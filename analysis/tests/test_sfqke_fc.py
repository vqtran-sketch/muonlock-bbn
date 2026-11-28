"""Tests for the synchronised-frame QKE with full collisions (analysis/src/sfqke_fc.py).
Run: OMP_NUM_THREADS=1 nice -n 15 python -m pytest analysis/tests/test_sfqke_fc.py -v -s   (a few minutes)"""
import numpy as np
import pytest
from scipy.linalg import expm
import sfqke
import sfqke_fc as sf
import fullcoll as fc

XI_B = [0.0, 0.0706749100041349, -0.07067491000413488]     # L_mu - L_tau benchmark, A = 0.1, phi = 90


@pytest.fixture(scope="module")
def tab():
    return sf.thermo_table(T0=20.0, Tmin=0.5)


def _rand_unitary(seed):
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    return expm(1j * (H + H.conj().T) / 2)


def test_nunu_terms_are_frame_covariant():
    """C_nunu[Q diag(n) Q^dag] = Q C_nunu[diag(n)] Q^dag (uniform grid, logit interpolation unused): justifies evaluating the
    nu-nu terms on the frame populations."""
    y, w = sf.uniform_grid(12, 20.0); om = w / y**2
    F = fc.FullCollisions(y, w, extrap=False)
    rng = np.random.default_rng(1)
    n = 1 / (np.exp(y[:, None] / np.array([1.0, 1.05, 0.97]) - np.array([0.2, -0.1, 0.05])) + 1) * (1 + 0.03 * rng.standard_normal((12, 3)))
    nb = 1 / (np.exp(y[:, None] / np.array([1.02, 0.99, 1.0]) + np.array([0.15, 0.1, -0.2])) + 1)
    Q = _rand_unitary(4)
    D = np.zeros((12, 3, 3), complex); Db = np.zeros((12, 3, 3), complex)
    for a in range(3):
        D[:, a, a] = n[:, a]; Db[:, a, a] = nb[:, a]
    C1, Cb1 = F(np.einsum("ab,ibc,dc->iad", Q, D, Q.conj()), np.einsum("ab,ibc,dc->iad", Q, Db, Q.conj()), 3.0, 3.0,
                procs=(0, 0, 1, 1, 1))
    C0, Cb0 = F(D, Db, 3.0, 3.0, procs=(0, 0, 1, 1, 1))
    C2 = np.einsum("ab,ibc,dc->iad", Q, C0, Q.conj()); Cb2 = np.einsum("ab,ibc,dc->iad", Q, Cb0, Q.conj())
    assert np.abs(C1 - C2).max() < 1e-12 * np.abs(C2).max() and np.abs(Cb1 - Cb2).max() < 1e-12 * np.abs(Cb2).max()


def test_collisions_off_reproduces_sfqke(tab):
    """With all collision terms off, sfqke_fc (multirate stepping) reproduces sfqke (same uniform grid, H_lep and baryon
    terms on), 20 -> 2 MeV.  Tolerance 1% of the largest |dn| (different step sequences)."""
    N = 12
    y, w = sf.uniform_grid(N, 20.0)
    old = sfqke.SFQKE("NH", N=N, lep=1.0, coll=(0, 0, 0, 0), table=tab, bary=1.0)
    old.y, old.w = y, w
    ro = old.run(XI_B, Tend=2.0, n_out=120, c_osc=0.0025)
    new = sf.SFQKE_FC("NH", N=N, lep=1.0, bary=1.0, procs=(0, 0, 0, 0, 0), table=tab)
    rn = new.run(XI_B, Tend=2.0, n_out=120)
    d = np.abs(ro["dnavg"] - rn["dnavg"]).max() / np.abs(ro["dn"]).max()
    print(f"\n  max |dnavg_new - dnavg_old| / max|dn| = {d:.2e}; final dnavg_e old {ro['dnavg'][-1,0]:+.6f} new {rn['dnavg'][-1,0]:+.6f}")
    assert d < 1e-2


def test_equilibrium_stays_without_oscillations(tab):
    """No vacuum term, no H_lep, no baryons, T_gamma = T_cm: FD states with flavour-dependent xi (nubar at -xi) are fixed
    points of all collision terms; populations must not move (20 -> 5 MeV)."""
    lT, t = tab
    t1 = t.copy(); t1[:, 0] = 1.0
    m = sf.SFQKE_FC("NH", N=12, lep=0.0, bary=0.0, table=(lT, t1), M=np.zeros((3, 3), complex))
    xi = np.array([0.1, -0.05, 0.02])
    n0 = 1 / (np.exp(m.y[:, None] - xi) + 1); nb0 = 1 / (np.exp(m.y[:, None] + xi) + 1)
    r = m.run(xi, Tend=5.0, n_out=20)
    dev = max(np.abs(r["n"] - n0).max(), np.abs(r["nb"] - nb0).max())
    print(f"\n  max population change {dev:.1e} (macro steps {r['nmacro']})")
    assert dev < 1e-10


@pytest.mark.parametrize("rotated", [False, True])
def test_lepton_number_conservation(tab, rotated):
    """Collisions only (no vacuum, no H_lep, no baryons), real T_gamma(T_cm), 20 -> 1 MeV.
    Invariants: Tr D (all processes) and the flavour-basis L_alpha = D_aa (nu e processes conserve L_alpha; nu-nu terms
    conserve the whole D).  Frame eigenvalues d_a are NOT collision invariants when Q is not the flavour basis
    (decoherence); with Q = 1 they coincide with D_aa.  Required: |Delta D_aa| < 1e-4 max|D| over the run."""
    Q0 = _rand_unitary(7) if rotated else None
    m = sf.SFQKE_FC("NH", N=16, lep=0.0, bary=0.0, table=tab, M=np.zeros((3, 3), complex))
    r = m.run(XI_B, Tend=1.0, n_out=60, Q0=Q0)
    D = r["D"]
    dd = np.abs(np.real(np.einsum("taa->ta", D)) - np.real(np.einsum("aa->a", D[0]))).max() / np.abs(D[0]).max()
    dtr = np.abs(np.real(np.einsum("taa->t", D))).max() / np.abs(D[0]).max()
    ev0 = np.linalg.eigvalsh(D[0]); ev1 = np.linalg.eigvalsh(D[-1])
    print(f"\n  rotated={rotated}: max |Delta D_aa|/max|D| = {dd:.1e}, max |Tr D|/max|D| = {dtr:.1e}, "
          f"eigenvalues {np.round(ev0, 6)} -> {np.round(ev1, 6)}  [{r['nmacro']} macro steps]")
    assert dd < 1e-4 and dtr < 1e-10

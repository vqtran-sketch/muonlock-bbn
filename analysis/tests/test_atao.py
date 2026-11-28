"""Tests of src/atao.py (ATAO-(J+-V) with V_lep)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import atao
from sfqke_fc import HIER, DM21, TH12, TH13, pmns, uniform_grid, thermo_table, interp
from units import GF

_TAB = thermo_table(T0=20.0, Tmin=0.5)


def _setup(N=12, T=5.0):
    h = HIER["NH"]; U = pmns(TH12, TH13, h["th23"])
    M = (U @ np.diag([0.0, DM21, h["dm31"]]) @ U.T).astype(complex)
    y, w = uniform_grid(N, 20.0)
    row = interp(_TAB[0], _TAB[1], np.log(T))
    return M, y, w, row


def _random_unitary(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q, r = np.linalg.qr(X)
    return q * (np.diag(r) / abs(np.diag(r)))


def test_bases_follow_A_when_J_dominates():
    # mu |A| >> |Omega|: every rho_i commutes with A up to O(|Omega| / (mu gap))
    M, y, w, row = _setup(T=5.0)
    Q = _random_unitary(1); A = Q @ np.diag([0.01, 0.03, -0.04]) @ Q.conj().T
    n = np.tile([0.5, 0.3, 0.2], (y.size, 1)); nb = np.tile([0.4, 0.3, 0.25], (y.size, 1))
    R, Rb, U, Ub = atao.state_rho(5.0, row, A, n, nb, y, M, 0.0, 0.0, True)
    Om = atao.omegas(5.0, row, y, M); mu = np.sqrt(2) * GF * 5.0**3
    eps = max(np.abs(Om[i]).max() for i in range(y.size)) / (mu * 0.01)
    for i in range(y.size):
        c = R[i] @ A - A @ R[i]
        assert np.abs(c).max() < 20 * eps * np.abs(A).max()


def test_residual_is_order_one_over_R():
    # the non-rotational part of the precession term is O(1/R) relative to the synchronized rotation
    M, y, w, row = _setup(T=5.0)
    Q = _random_unitary(2); A = Q @ np.diag([0.01, 0.03, -0.04]) @ Q.conj().T
    n = np.array([[1 / (np.exp(yy - x) + 1) for x in (0.1, 0.3, -0.2)] for yy in y])
    nb = np.array([[1 / (np.exp(yy + x) + 1) for x in (0.1, 0.3, -0.2)] for yy in y])
    Z = np.zeros((y.size, 3, 3), complex)
    G, F, dn, dnb, H, knorm, R, Rb, Hl, resid = atao.rhs(5.0, row, A, n, nb, y, w, M, 0.0, 0.0, True, Z, Z, 1e-3)
    Om = atao.omegas(5.0, row, y, M); mu = np.sqrt(2) * GF * 5.0**3
    invR = max(np.abs(Om[i]).max() for i in range(y.size)) / (mu * 0.01)
    assert resid < 50 * invR + 1e-12
    assert np.allclose(G, G.conj().T) and np.allclose(F, F.conj().T)


def test_static_without_mixing_and_collisions():
    # flavour-diagonal A, Omega diagonal (no vacuum mixing), no H_lep, no collisions: nothing evolves
    M0 = np.diag([0.0, DM21, HIER["NH"]["dm31"]]).astype(complex)
    _, y, w, row = _setup(T=5.0)
    A = np.diag([0.01, 0.03, -0.04]).astype(complex)
    n = np.tile([0.5, 0.3, 0.2], (y.size, 1)); nb = np.tile([0.4, 0.3, 0.25], (y.size, 1))
    Z = np.zeros((y.size, 3, 3), complex)
    G, F, dn, dnb, H, knorm, R, Rb, Hl, resid = atao.rhs(5.0, row, A, n, nb, y, w, M0, 0.0, 0.0, True, Z, Z, 1e-3)
    assert np.abs(F).max() < 1e-12 * np.abs(A).max() and np.abs(dn).max() == 0.0


def test_rotation_split_is_exact():
    # -i[G H, A] + F H must equal the full precession term -i sum wt [Omega, rho + rhob] - i[H_lep, A] for any K_fl
    M, y, w, row = _setup(T=5.0)
    Q = _random_unitary(3); A = Q @ np.diag([0.02, 0.0201, -0.04]) @ Q.conj().T     # nearly degenerate pair
    n = np.array([[1 / (np.exp(yy - x) + 1) for x in (0.1, 0.3, -0.2)] for yy in y])
    nb = np.array([[1 / (np.exp(yy + x) + 1) for x in (0.1, 0.3, -0.2)] for yy in y])
    Z = np.zeros((y.size, 3, 3), complex)
    for gf in (1e-3, 0.3):
        G, F, dn, dnb, H, knorm, R, Rb, Hl, resid = atao.rhs(5.0, row, A, n, nb, y, w, M, 1.0, 1.0, True, Z, Z, gf)
        Om = atao.omegas(5.0, row, y, M); wt = w / (2 * np.pi**2)
        full = sum(wt[i] * (-1j) * (Om[i] @ (R[i] + Rb[i]) - (R[i] + Rb[i]) @ Om[i]) for i in range(y.size)) - 1j * (Hl @ A - A @ Hl)
        lhs = (-1j * (G @ A - A @ G) + F) * H
        assert np.abs(lhs - full).max() < 1e-9 * np.abs(full).max()


def test_frame_collisions_equal_full_for_common_frame():
    # all rho_i, rhob_i diagonal in the eigenframe of A: the frame evaluation of the nu-nu terms is exact (U(3) covariance)
    import fullcoll as fc
    from sfqke_fc import ekern_table
    N = 8; y, w = uniform_grid(N, 20.0); om = w / y**2
    ektab = ekern_table(y, om, _TAB[0], _TAB[1], nT=40, T0=20.0)
    nnk = fc.nunu_kernels(y, om, interp="logit", extrap=False)
    Q = _random_unitary(5); A = Q @ np.diag([0.01, 0.03, -0.04]) @ Q.conj().T
    n = np.array([[1 / (np.exp(yy - x) + 1) for x in (0.1, 0.3, -0.2)] for yy in y])
    nb = np.array([[1 / (np.exp(yy + x) + 1) for x in (0.1, 0.3, -0.2)] for yy in y])
    R = np.einsum("ab,ib,cb->iac", Q, n.astype(complex), Q.conj()); Rb = np.einsum("ab,ib,cb->iac", Q, nb.astype(complex), Q.conj())
    from units import SW2
    gl = SW2 - 0.5; GLd = np.array([gl + 1.0, gl, gl]); GRd = np.array([SW2, SW2, SW2]); procs = np.ones(5)
    T = 5.0; row = interp(_TAB[0], _TAB[1], np.log(T)); Tg = row[0] * T
    C1, Cb1 = atao.coll_full(T, Tg, R, Rb, y, om, *ektab, nnk, procs, 1.0, GLd, GRd)
    C2, Cb2 = atao.coll_frame(T, Tg, A, R, Rb, y, om, *ektab, nnk, procs, 1.0, GLd, GRd)
    sc = np.abs(C1).max()
    assert np.abs(C1 - C2).max() < 1e-8 * sc and np.abs(Cb1 - Cb2).max() < 1e-8 * sc

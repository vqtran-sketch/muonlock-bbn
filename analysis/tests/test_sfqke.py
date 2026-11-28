"""Tests of the synchronised-frame QKE (analysis/src/sfqke.py): the frame update must reproduce the exact
dD/dt identity (S2) computed directly in the flavour basis with the full mqke.py right-hand side."""
import numpy as np, pytest
import sfqke, mqke

TAB = sfqke.thermo_table(T0=20.0, Tmin=0.5, n=800)

def _setup(lep, coll, tilt=0.05, seed=3):
    m = sfqke.SFQKE("NH", N=6, lep=lep, coll=coll, table=TAB)
    xi = np.array([0.05, 0.6, -0.5])
    n = np.array([[1 / (np.exp(yy - xa) + 1) for xa in xi] for yy in m.y]) * (1 + 0.01 * np.arange(6)[:, None] / 6)
    nb = np.array([[1 / (np.exp(yy + xa) + 1) for xa in xi] for yy in m.y])
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)); A = tilt * (A + A.conj().T) / 2
    w_, V = np.linalg.eigh(A); Q = V @ np.diag(np.exp(-1j * w_)) @ V.conj().T
    return m, n, nb, Q

@pytest.mark.parametrize("lep,coll", [(0.0, (0, 0, 0, 0)), (1.0, (0, 0, 0, 0)), (0.0, (1, 1, 1, 1)), (1.0, (1, 1, 1, 1))])
def test_frame_reproduces_dDdt(lep, coll):
    m, n, nb, Q = _setup(lep, coll)
    Tcm = 6.0; s = np.log(20 / Tcm)
    row = sfqke.interp(m.lT, m.tab, np.log(Tcm))
    Heff, dn, dnb, H, kn, G, ndeg, Dfl = sfqke.derivs(Tcm, row, Q, n, nb, m.y, m.w, m.M, lep, m.coll, 1e-12, 0.0)
    # frame prediction: dD/ds = sum_a ddot_a |a><a| - i [Heff, D]
    wt = m.w / (2 * np.pi**2)
    dd = (wt[:, None] * (dn - dnb)).sum(0)
    pred = Q @ np.diag(dd) @ Q.conj().T - 1j * (Heff @ Dfl - Dfl @ Heff)
    # direct: full mqke RHS (with V_s; it drops out of dD/dt) in the flavour basis
    mm_ = mqke.MQKE("NH", N=6, lep=lep, coll=coll, thermo=mqke.Thermo()); mm_.verbose = False
    mm_.y, mm_.w = m.y, m.w
    Y = np.zeros(18 * 6)
    for i in range(6):
        for (off, pops) in ((0, n), (54, nb)):
            Rm = Q @ np.diag(pops[i]) @ Q.conj().T
            b = off + 9 * i
            Y[b:b + 3] = np.real(np.diag(Rm)); Y[b + 3] = Rm[0, 1].real; Y[b + 4] = Rm[0, 1].imag
            Y[b + 5] = Rm[0, 2].real; Y[b + 6] = Rm[0, 2].imag; Y[b + 7] = Rm[1, 2].real; Y[b + 8] = Rm[1, 2].imag
    dY = mm_.rhs(s, Y)
    R = np.zeros((6, 3, 3), complex); Rb = np.zeros((6, 3, 3), complex)
    mqke.unpack(dY, 0, 6, R); mqke.unpack(dY, 54, 6, Rb)
    direct = np.einsum("i,iab->ab", wt, R - Rb)
    assert np.abs(pred - direct).max() < 1e-3 * np.abs(direct).max() + 1e-14, (pred, direct)

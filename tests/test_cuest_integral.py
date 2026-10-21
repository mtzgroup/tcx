from tc.scf import SCF
from tc.scf.hf import rhf, uhf
from tc.scf.converger import DIIS
from terachem_util.integral import IntOptions, use_integral, use_df_for, chained
from terachem_util.system import System

from attrs import evolve
import numpy as np
import pytest

from contextlib import contextmanager

pytest.importorskip("cuest")
cp = pytest.importorskip("cupy")

from tcx import cuest

from fd import assert_gradient_matches_fd


WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
SH = System.from_str("S 0 0 0\nH 0 0 1.34").with_(spinmult=2)
OPTS = IntOptions(thre_all=1e-14).double()
BASIS = ("cc-pvdz", "cc-pvdz-rifit")
ECP_BASIS = ("lanl2dz_ecp", "cc-pvdz-rifit")
# Converges the ECP quadrature below the SCF tolerances
TIGHT_ECP = cuest.CuestOptions(ecp_radial_points=200, ecp_spherical_points=590)
# (scale_full_range, scale_long_range, omega) for K
RANGES = (0.2, -0.7, 0.3)


@contextmanager
def use_df_spherical(system, basis, opts=None):
    from terachem_box import intbox

    use_int = chained(use_integral, use_df_for(metric_thre=1e-12))
    with use_int(system, basis, opts) as w:
        # Match cuEST's spherical auxiliary basis
        intbox.set_spherical_auxiliary(True)
        yield w


def test_one_electron_matches_intbox():
    xyzq = np.array([[0.2, -0.3, 2.0, 0.7], [1.0, 0.5, -1.0, -0.2]])
    results = []
    for factory in (cuest.use_integral, use_integral):
        with factory(WATER, ("def2-svp", "cc-pvdz-rifit"), opts=OPTS) as w:
            rng = np.random.default_rng(3)
            a = rng.normal(size=(5, w.bi.nao_cart)) * 0.3
            d, e = a.T @ a, a.T @ np.diag(rng.normal(size=5)) @ a
            s, x = w.compute_overlap()
            np.testing.assert_allclose(x.T @ s @ x, np.eye(x.shape[1]), atol=1e-12)
            h = w.build_hcore()
            v = np.ones_like(h)
            w.onee_v(xyzq, v, scale_full_range=-0.4)
            g_nn, g_s, g_h, pg_h, g_v, pg_v = (
                np.ones((n, 3)) for n in (3, 3, 3, 3, 3, 2)
            )
            w.nn_repulsion_grad(g_nn)
            w.overlap_grad(e, g_s)
            w.hcore_grad(d, g_h, pg_h)
            w.onee_v_grad(xyzq, d, g_v, pg_v, scale_full_range=-0.4)
            results.append((s, h, v, w.nn_repulsion(), g_nn, g_s, g_h, pg_h, g_v, pg_v))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def test_ecp_one_electron_matches_intbox():
    # ECP on atoms 0 and 2 only
    mol = System.from_str("Cl 0 0 0\nH 0 0 2.4\nBr 2.1 0.3 -3.6", unit="Bohr")
    results = []
    for factory in (cuest.use_integral, use_integral):
        with factory(mol, ECP_BASIS, opts=OPTS) as w:
            assert w.bi.has_ecp
            a = np.random.default_rng(3).normal(size=(5, w.bi.nao_cart)) * 0.3
            g, pg = np.zeros((2, 3, 3))
            w.hcore_grad(a.T @ a, g, pg)
            # IntBox puts the ECP-center term in ptgrad, cuEST in grad
            results.append((w.build_hcore(), g + pg))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


# NOTE: cuEST fits with the full-range Coulomb metric, then applies the LR
# operator in auxiliary space; TeraChem refits with the LR metric. Thus the
# two LR-K results are not comparable.
# See also https://docs.nvidia.com/cuda/cuest/0.2.0/density_fitting.html
def test_jk_matches_spherical_intbox_df():
    results = []
    for factory in (cuest.use_integral, use_df_spherical):
        with factory(WATER, BASIS, opts=OPTS) as w:
            rng = np.random.default_rng(5)
            a, b = rng.normal(size=(2, 4, w.bi.nao_cart)) * 0.2
            indefinite = a.T @ a - b.T @ b
            asym = rng.normal(size=indefinite.shape) * 0.1
            j, k, ka = (np.ones_like(indefinite) for _ in range(3))
            w.j_fock(indefinite, j, scale_full_range=0.7)
            w.k_fock(indefinite, k, scale_full_range=-0.3)
            w.k_fock(asym, ka, scale_full_range=-0.3, symmetric_density=False)
            results.append((j, k, ka))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


def test_long_range_k_converges_to_full_range():
    # The short-range remainder erfc(ωr)/r integrates to π/ω².
    w1, w2 = 1e3, 1e4
    with cuest.use_integral(WATER, BASIS, opts=evolve(OPTS, omega=w1)) as w:
        a = np.random.default_rng(10).normal(size=(4, w.bi.nao_cart)) * 0.2
        d = a.T @ a
        k_fr, k1, k2 = (np.zeros_like(d) for _ in range(3))
        w.k_fock(d, k_fr)
        w.k_fock(d, k1, 0.0, -1.0)
        w.k_fock(d, k2, 0.0, -1.0, w2)
    err1, err2 = np.linalg.norm(k1 + k_fr), np.linalg.norm(k2 + k_fr)
    np.testing.assert_allclose(err1 / err2, (w2 / w1) ** 2, rtol=1e-3)


@pytest.mark.parametrize(
    "mol,basis,method",
    [(WATER, BASIS, rhf), (SH, ECP_BASIS, uhf)],
)
def test_hf_matches_spherical_intbox_df(mol, basis, method):
    results = []
    for factory in (cuest.use_integral_for(TIGHT_ECP), use_df_spherical):
        with SCF(
            mol,
            basis,
            method(),
            integral_base=factory,
            incremental=False,
            intopts=OPTS,
            converger=DIIS(conv_thre=1e-9),
        ).session() as s:
            assert s.result.converged
            results.append((s.energy(), s.gradient()))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


@pytest.mark.parametrize("symmetric", [True, False])
def test_k_mo_matches_density(symmetric):
    with cuest.use_integral(WATER, BASIS, opts=OPTS) as w:
        assert w.k_fock_mo is not None and w.k_grad_mo is not None
        n = w.bi.nao_cart
        rng = np.random.default_rng(7)
        if symmetric:
            # Indefinite D = g hᵀ with g ≠ h
            u = np.linalg.qr(rng.normal(size=(n, 5)))[0]
            s = np.array([1.5, 0.8, 0.3, -0.2, -0.5])
            g, h = u * np.sign(s) * np.sqrt(abs(s)), u * np.sqrt(abs(s))
        else:
            g, h = rng.normal(size=(2, n, 5)) * 0.3
        f0 = rng.normal(size=(n, n))
        f_mo, f_den, f_ref = f0.copy(), f0.copy(), f0.copy()
        w.k_fock_mo(g, h, f_mo, *RANGES)
        w.k_fock(g @ h.T, f_den, *RANGES, symmetric_density=symmetric)
        np.testing.assert_allclose(f_mo, f_den, atol=1e-9, rtol=0)
        w.k_fock_mo(g[:, :0], h[:, :0], f0, *RANGES)
        np.testing.assert_array_equal(f0, f_ref)
        if symmetric:
            g_mo, g_den = np.zeros((2, 3, 3))
            w.k_grad_mo(g, h, g_mo, *RANGES)
            w.k_grad(g @ h.T, g @ h.T, g_den, True, *RANGES)
            np.testing.assert_allclose(g_mo, g_den, atol=1e-9, rtol=0)


def test_jk_gradients_finite_difference():
    rng = np.random.default_rng(5)
    with cuest.use_integral(WATER, BASIS) as w:
        a, b = rng.normal(size=(2, 4, w.bi.nao_cart)) * 0.2
        # Indefinite, with distinct left/right densities
        dl, dr = a.T @ a, a.T @ a - b.T @ b
        analytic = np.zeros((4, 3, 3))
        w.j_grad(dl, dl, analytic[0], 0.7)
        w.j_grad(dl, dr, analytic[1], 0.7)
        w.k_grad(dr, dr, analytic[2], True, *RANGES)
        w.k_grad(dl, dr, analytic[3], True, *RANGES)

    def energies(mol):
        with cuest.use_integral(mol, BASIS) as w:
            out = []
            for left, right, fn, args in [
                (dl, dl, w.j_fock, (0.7,)),
                (dl, dr, w.j_fock, (0.7,)),
                (dr, dr, w.k_fock, RANGES),
                (dl, dr, w.k_fock, RANGES),
            ]:
                f = np.zeros_like(right)
                fn(right, f, *args)
                out.append(0.5 * np.sum(left * f))
            return np.array(out)

    assert_gradient_matches_fd(WATER, energies, analytic)


def test_unsupported_raise():
    with cuest.use_integral(WATER, BASIS) as w:
        d = np.eye(w.bi.nao_cart)
        with pytest.raises(NotImplementedError, match="long-range potential"):
            w.build_hcore(scale_long_range=1)
        with pytest.raises(NotImplementedError, match="long-range J"):
            w.j_fock(d, d.copy(), scale_long_range=1)
        with pytest.raises(NotImplementedError, match="nonsymmetric K gradient"):
            w.k_grad(d, d.copy(), np.zeros((3, 3)), symmetric=False)
        g, h = d[:, :2], d[:, 1:3]
        assert w.k_grad_mo is not None
        with pytest.raises(NotImplementedError, match="nonsymmetric K gradient"):
            w.k_grad_mo(g, h, np.zeros((3, 3)))

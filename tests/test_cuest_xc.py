from tc.scf import SCF
from tc.scf.converger import DIIS
from tc.scf.dft import rks, uks, functional, functional_libxc
from terachem_util.integral import IntOptions, use_integral
from terachem_util.system import System

from attrs import evolve
import numpy as np
import pytest

from contextlib import contextmanager

pytest.importorskip("cuest")
pytest.importorskip("cupy")

from tcx import cuest

from fd import assert_gradient_matches_fd


WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
O2 = System.from_str("O 0 0 0\nO 0 0 2.26767", unit="Bohr").with_(spinmult=3)
OPTS = IntOptions(thre_all=1e-14).double()
BASIS = ("cc-pvdz", "cc-pvdz-rifit")


@contextmanager
def _no_xc(intw, *, polarized):
    def zero(*_):
        return 0.0, 0.0

    yield evolve(intw, xc_fock=zero, uxc_fock=zero)


@pytest.mark.parametrize(
    "xc", [cuest.functional("pbe0"), cuest.vv10(_no_xc, "wb97x-v")]
)
@pytest.mark.parametrize("polarized", [False, True])
def test_potential_is_energy_derivative(xc, polarized):
    with (
        cuest.use_integral(WATER, BASIS) as w,
        xc(w, polarized=polarized) as w,
    ):
        rng = np.random.default_rng(11)
        nspin = 2 if polarized else 1
        c = rng.normal(size=(nspin, 5, w.bi.nao_cart)) * 0.3
        dc = rng.normal(size=c.shape)

        def fock(t):
            ds = [(a + t * b).T @ (a + t * b) for a, b in zip(c, dc)]
            fs = [np.zeros_like(d) for d in ds]
            fn = w.uxc_fock if polarized else w.xc_fock
            e, _ = fn(*ds, *fs)
            return e, fs

        h = 1e-4
        _, fs = fock(0.0)
        numeric = (fock(h)[0] - fock(-h)[0]) / (2 * h)
        # RKS: E depends on the alpha density; the potential is dE/d(D_total).
        scale = 1 if polarized else 2
        analytic = scale * sum(
            np.sum(f * (b.T @ a + a.T @ b)) for f, a, b in zip(fs, c, dc)
        )
        np.testing.assert_allclose(numeric, analytic, rtol=1e-7)


@pytest.mark.parametrize(
    "mol,method,f_libxc,f_cuest",
    [
        (WATER, rks, "camb3lyp", "cam-b3lyp"),
        (O2, uks, "pbe", "pbe"),
    ],
)
def test_energy_matches_dftbox(mol, method, f_libxc, f_cuest):
    opts = evolve(OPTS, grid_type=3)
    energies = []
    for xc in (functional_libxc(f_libxc), cuest.functional(f_cuest)):
        scf = SCF(mol, "cc-pvdz", method(xc), intopts=opts)
        with scf.session() as s:
            assert s.result.converged
            energies.append(s.energy())
    np.testing.assert_allclose(*energies, atol=1e-5, rtol=0)


def test_vv10_parameters():
    energies = []
    # wB97X-V: b = 6.0, C = 0.01
    for vv10 in (
        cuest.vv10(_no_xc, "wb97x-v"),
        cuest.vv10(_no_xc, b=6.0, c=0.01, scale=0.5),
    ):
        with (
            cuest.use_integral(WATER, BASIS) as w,
            vv10(w, polarized=False) as w,
        ):
            c = np.random.default_rng(5).normal(size=(5, w.bi.nao_cart)) * 0.3
            e, _ = w.xc_fock(c.T @ c, np.zeros((w.bi.nao_cart,) * 2))
        energies.append(e)
    np.testing.assert_allclose(energies[0], 2 * energies[1], rtol=1e-12)


# fmt: off
CASES_DFT_GRAD_FD = [
    (WATER, rks, cuest.vv10_functional("wb97x-v"), cuest.use_integral),
    (O2,    uks, cuest.vv10_functional("wb97x-v"), cuest.use_integral),
    (WATER, rks, cuest.vv10(functional("wb97xvd3"), "wb97x-v"), use_integral),
]
# fmt: on


@pytest.mark.parametrize("mol,method,xc,base", CASES_DFT_GRAD_FD)
def test_dft_gradient_finite_difference(mol, method, xc, base):
    def scf(mol):
        return SCF(
            mol,
            BASIS,
            method(xc),
            integral_base=base,
            incremental=False,
            intopts=OPTS,
            converger=DIIS(conv_thre=1e-8),
        ).session()

    def energy(mol):
        with scf(mol) as s:
            assert s.result.converged
            return s.energy()

    with scf(mol) as s:
        grad = s.gradient()
    assert_gradient_matches_fd(mol, energy, grad)


def test_invalid_functional_raises():
    with pytest.raises(ValueError, match="Unknown"):
        cuest.functional("b3lyp")
    with pytest.raises(ValueError, match="either"):
        cuest.vv10(_no_xc)
    with pytest.raises(ValueError, match="both"):
        cuest.vv10(_no_xc, b=6.0)
    with (
        pytest.raises(ValueError, match="no VV10"),
        cuest.use_integral(WATER, BASIS) as w,
        cuest.vv10(_no_xc, "pbe")(w, polarized=False),
    ):
        pass

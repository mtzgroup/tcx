import pytest

pytest.importorskip("pymbd")

from tcx.mbd import MBD
from tc.scf import SCF
from tc.scf.dft import rks, functional_libxc
from tc.scf.converger import DIIS
from terachem_util.system import System, PeriodicSystem
from terachem_util.integral import IntOptions

import numpy as np

WATER = """
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
"""
BASIS = "def2-svp"


def _run(mol, mbd: MBD) -> MBD:
    scf = SCF(
        mol,
        basis=BASIS,
        method=rks(functional_libxc("pbe")),
        intopts=IntOptions(grid_type=1, thre_all=1e-12),
        converger=DIIS(conv_thre=1e-8),
        external_methods=[mbd],
    )
    with scf.session() as s:
        assert s.result.converged
        s.gradient()
    return mbd


def _water_periodic(a: float) -> PeriodicSystem:
    body = "\n".join(WATER.strip().splitlines())
    return PeriodicSystem.from_str(f"3D {a} {a} {a} 90 90 90\n{body}")


def test_beta_resolution():
    assert MBD("pbe").beta == 0.83
    assert MBD("PBE0").beta == 0.85
    assert MBD("wb97x", beta=1.2).beta == 1.2

    with pytest.raises(ValueError, match="No tabulated MBD"):
        MBD("wb97x")


def test_separated_atoms_unit_ratio():
    """Well-separated atoms recover their free-atom reference, ratio -> 1."""
    mol = System(["Ne", "Ne"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]]))
    mbd = _run(mol, MBD("pbe"))
    assert np.allclose(mbd.ratios, 1.0, atol=2e-3), mbd.ratios


def test_molecular_matches_pyscf():
    # Reference from pyscf + pymbd.pyscf
    PYSCF_RATIOS = np.array([0.95199, 0.54979, 0.54979])
    PYSCF_MBD_ENERGY = -2.40352e-4

    mbd = _run(System.from_str(WATER), MBD("pbe"))
    assert np.max(np.abs(PYSCF_RATIOS - mbd.ratios)) < 5e-2, mbd.ratios
    assert abs(PYSCF_MBD_ENERGY - mbd.energy) / abs(PYSCF_MBD_ENERGY) < 0.05
    # translational invariance of the dispersion gradient
    assert np.allclose(mbd.gradient.sum(axis=0), 0.0, atol=1e-10)


def test_periodic_large_cell_is_molecular():
    mol = _run(System.from_str(WATER), MBD("pbe"))
    pbc = _run(_water_periodic(30.0), MBD("pbe", k_grid=(2, 2, 2)))
    np.testing.assert_allclose(pbc.ratios, mol.ratios, atol=1e-4)
    np.testing.assert_allclose(pbc.energy, mol.energy, atol=1e-8, rtol=0)
    np.testing.assert_allclose(pbc.gradient, mol.gradient, atol=1e-7, rtol=0)


def test_periodic_small_cell_reference():
    # Regression values
    REF_RATIOS = np.array([0.9672004429924, 0.5777379957668, 0.5777379957668])
    REF_ENERGY = -2.844326928505e-4
    REF_GRAD = np.array(
        [
            [0.0, 0.0, 7.653344761649e-05],
            [0.0, 1.430720465337e-05, -3.826672380824e-05],
            [0.0, -1.430720465337e-05, -3.826672380824e-05],
        ]
    )
    mbd = _run(_water_periodic(6.0), MBD("pbe", k_grid=(2, 2, 2)))
    np.testing.assert_allclose(mbd.ratios, REF_RATIOS, atol=1e-5, rtol=0)
    np.testing.assert_allclose(mbd.energy, REF_ENERGY, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mbd.gradient, REF_GRAD, atol=1e-6, rtol=0)

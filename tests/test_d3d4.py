from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System, PeriodicSystem

import pytest
import numpy as np


def _d3(method):
    pytest.importorskip("dftd3")
    from tcx.d3 import D3

    return D3(method)


def _d4(method):
    pytest.importorskip("dftd4")
    from tcx.d4 import D4

    return D4(method)


DISPERSION = [
    pytest.param(lambda: _d3("pbe0"), id="d3"),
    pytest.param(lambda: _d4("wb97x"), id="d4"),
]
WATER = System.from_str("O 0 0 0\nH 0 -1.4 1.1\nH 0 1.4 1.1", unit="Bohr")
AR4 = System(
    ["Ar"] * 4,
    np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]),
)


def _cubic(mol: System, a: float) -> PeriodicSystem:
    return PeriodicSystem(mol.atm_names, mol.geometry, cell=[a] * 3 + [np.pi / 2] * 3)


@pytest.mark.parametrize("disp_factory", DISPERSION)
def test_shifts_scf_energy_and_gradient(disp_factory):
    def run(external_methods):
        scf = SCF(WATER, "sto-3g", rhf(), external_methods=external_methods)
        with scf.session() as s:
            return s.energy(), s.gradient()

    disp = disp_factory()
    e0, g0 = run([])
    e, g = run([disp])
    assert disp.energy < 0
    np.testing.assert_allclose(e - e0, disp.energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(g - g0, disp.gradient, atol=1e-12, rtol=0)


@pytest.mark.parametrize("disp_factory", DISPERSION)
def test_periodic_images(disp_factory):
    # One instance throughout: results must follow the system, not the geometry array.
    disp = disp_factory()
    e_mol = disp._evaluate(AR4)[0]
    e_small, g_small = disp._evaluate(_cubic(AR4, 12.0))
    e_large = disp._evaluate(_cubic(AR4, 200.0))[0]
    assert e_small < e_mol - 1e-3
    np.testing.assert_allclose(g_small.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(e_large, e_mol, atol=1e-10, rtol=0)


def test_d3_resolve():
    pytest.importorskip("dftd3")
    from tcx.d3 import _resolve_param
    from dftd3.interface import RationalDampingParam, ZeroDampingParam

    # TeraChem names
    assert isinstance(_resolve_param("wb97xd3", False), ZeroDampingParam)
    assert isinstance(_resolve_param("wb97xvd3", False), RationalDampingParam)
    # from database
    assert isinstance(_resolve_param("pbe0", False), RationalDampingParam)


@pytest.mark.parametrize("disp_factory", [_d3, _d4])
def test_unknown_functional_raises(disp_factory):
    with pytest.raises(ValueError, match="No tabulated"):
        disp_factory("not_a_functional")

import pytest

pytest.importorskip("pylibxc")

from tcx import libxc
from tc.scf import SCF
from tc.scf.dft import rks, uks, functional_libxc
from terachem_util.system import System, PeriodicSystem

import numpy as np

WATER = """
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
"""
BASIS = "def2-svp"

CASES = {
    "pbe": ("gga_x_pbe", "gga_c_pbe"),
    "pbe0": ("hyb_gga_xc_pbeh",),
    "camb3lyp": ("hyb_gga_xc_cam_b3lyp",),
    "scan": ("mgga_x_scan", "mgga_c_scan"),
}


def _dftbox(mol, method_factory, name):
    scf = SCF(mol, basis=BASIS, method=method_factory(functional_libxc(name)))
    with scf.session() as s:
        return s.energy(), s.gradient()


def _pylibxc(mol, method_factory, names):
    scf = SCF(mol, basis=BASIS, method=method_factory(libxc.functional(*names)))
    with scf.session() as s:
        return s.energy(), s.gradient()


@pytest.mark.parametrize("name,libxc_names", CASES.items())
def test_rks_matches_dftbox(name, libxc_names):
    mol = System.from_str(WATER)
    ea, ga = _dftbox(mol, rks, name)
    eb, gb = _pylibxc(mol, rks, libxc_names)
    assert abs(ea - eb) < 1e-7, (name, ea, eb)
    assert np.max(np.abs(ga - gb)) < 1e-6, (name, np.max(np.abs(ga - gb)))


# The polarized mGGA path also covers polarized GGA fields
def test_uks_matches_dftbox():
    mol = System.from_str(WATER).with_(charge=1, spinmult=2)
    ea, ga = _dftbox(mol, uks, "scan")
    eb, gb = _pylibxc(mol, uks, CASES["scan"])
    assert abs(ea - eb) < 1e-7, (ea, eb)
    assert np.max(np.abs(ga - gb)) < 1e-6, np.max(np.abs(ga - gb))


def test_periodic_matches_dftbox():
    mol = PeriodicSystem.from_str("3D 8 8 8 90 90 90\n H 0 0 0\n H 0 0 0.74")
    ea, ga = _dftbox(mol, rks, "pbe")
    eb, gb = _pylibxc(mol, rks, ("gga_x_pbe", "gga_c_pbe"))
    assert abs(ea - eb) < 1e-7, (ea, eb)
    assert np.max(np.abs(ga - gb)) < 1e-6, np.max(np.abs(ga - gb))

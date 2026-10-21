import pytest

pytest.importorskip("ase")

from tcx.calculator import from_ase_atoms, into_ase_atoms
from terachem_util.system import PeriodicSystem, System
from terachem_util.units import Bohr

from ase import Atoms
import numpy as np


def test_molecular_roundtrip():
    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
    mol = from_ase_atoms(atoms)
    assert mol.net_charge == 0 and mol.multiplicity == 1
    assert mol.atm_names == ["O", "H"]
    assert np.allclose(mol.geometry, atoms.get_positions() / Bohr)

    mol = System(["O", "H"], mol.geometry, net_charge=-1, multiplicity=2)
    back = from_ase_atoms(into_ase_atoms(mol))
    assert back.net_charge == -1 and back.multiplicity == 2
    assert np.allclose(back.geometry, mol.geometry)


def test_periodic_roundtrip():
    atoms = Atoms(
        "ArAr",
        positions=[[0.0, 0.0, 0.0], [1.6, 0.8, 0.0]],
        cell=[4.0, 5.0, 6.0],
        pbc=True,
    )
    mol = from_ase_atoms(atoms)
    assert isinstance(mol, PeriodicSystem)
    assert np.allclose(mol.cell, [4.0 / Bohr, 5.0 / Bohr, 6.0 / Bohr, *[np.pi / 2] * 3])
    assert np.allclose(mol.geometry, atoms.get_positions() / Bohr)

    back = from_ase_atoms(into_ase_atoms(mol))
    assert isinstance(back, PeriodicSystem)
    assert back.atm_names == mol.atm_names
    assert np.allclose(back.geometry, mol.geometry)
    assert np.allclose(back.lattice, mol.lattice)


def test_rotated_cell_uses_canonical_lattice():
    # Cell with a along y, not the PeriodicSystem convention (a along x).
    atoms = Atoms(
        "He",
        positions=[[0.0, 1.0, 0.0]],
        cell=[[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
        pbc=True,
    )
    mol = from_ase_atoms(atoms)
    assert isinstance(mol, PeriodicSystem)
    assert np.allclose(mol.geometry, [[1.0 / Bohr, 0.0, 0.0]])
    assert np.allclose(mol.lattice[0], [5.0 / Bohr, 0.0, 0.0])

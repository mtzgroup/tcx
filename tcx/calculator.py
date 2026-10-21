from .scf import StatefulSCF
from .adapter import infer_adapter

from ase.calculators.calculator import Calculator, all_changes
from ase.atoms import Atoms
from ase.units import Hartree
from tc.scf import SCF
from terachem_util.system import PeriodicSystem, System
from terachem_util.units import Bohr
import numpy as np

from attrs import evolve
from collections import deque


class TCCalculator(Calculator):
    """ASE calculator for tcpy."""

    implemented_properties = ["energy", "forces"]  # noqa

    def __init__(self, scf: SCF, **kwargs):
        super().__init__(**kwargs)
        self.stateful = StatefulSCF(scf, infer_adapter(scf), deque(maxlen=2))
        self._hash: tuple | None = None

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None
        h = self._system_hash(self.atoms, self.stateful.scf.mol)
        if self._hash != h:
            self._hash = h
            self.stateful.reset()

        geometry = np.asarray(self.atoms.get_positions(), dtype=float)
        energy, gradient = self.stateful.compute(geometry / Bohr)
        self.results |= dict(
            energy=energy * Hartree,  # Hartree -> eV
            forces=-gradient * Hartree / Bohr,  # Hartree/Bohr -> eV/Å
        )

    @staticmethod
    def _system_hash(atoms: Atoms, mol: System) -> tuple:
        return (
            tuple(int(z) for z in atoms.numbers),
            tuple(bool(x) for x in atoms.get_pbc()),
            tuple(np.asarray(atoms.get_cell()).ravel().round(12)),
            mol.net_charge,
            mol.multiplicity,
        )


def into_ase_atoms(mol: System) -> Atoms:
    # Bohr -> Å
    atoms = Atoms(symbols=mol.atm_names, positions=mol.geometry * Bohr)
    if isinstance(mol, PeriodicSystem):
        atoms.set_pbc(True)
        atoms.set_cell(mol.lattice * Bohr)
    atoms.info["charge"] = mol.net_charge
    atoms.info["multiplicity"] = mol.multiplicity
    return atoms


def setup_ase_atoms(scf: SCF) -> Atoms:
    atoms = into_ase_atoms(scf.mol)
    atoms.calc = TCCalculator(scf)
    return atoms


def from_ase_atoms(atoms: Atoms) -> System:
    atm_names = list(atoms.get_chemical_symbols())
    # Å -> Bohr
    geometry = np.asarray(atoms.get_positions(), dtype=float) / Bohr
    net_charge = int(atoms.info.get("charge", 0))
    multiplicity = int(atoms.info.get("multiplicity", 1))
    if not atoms.pbc.any():
        return System(atm_names, geometry, net_charge, multiplicity)
    a, b, c, *angles = atoms.cell.cellpar()
    cell = [a / Bohr, b / Bohr, c / Bohr, *np.deg2rad(angles)]
    mol = PeriodicSystem(atm_names, geometry, net_charge, multiplicity, cell=cell)
    # PeriodicSystem's lattice is canonical (a along x); rotate coords into that frame.
    return evolve(mol, geometry=atoms.get_scaled_positions(wrap=False) @ mol.lattice)

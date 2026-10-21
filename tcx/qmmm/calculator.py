from .qmmm import OpenMMQMMM
from .adapter import get_external_method
from ..calculator import TCCalculator

from tc.scf import SCF
from terachem_util.system import System
from terachem_util.units import Bohr

from ase.atoms import Atoms
from ase.units import fs
from openmm import app, unit
import numpy as np

from pathlib import Path


def into_ase_atoms(qm: System, qmmm: OpenMMQMMM) -> Atoms:
    """Full real system as ASE ``Atoms``.
    Masses are the standard atomic weights for the QM region and the force-field
    masses for the MM region.
    """
    pos = np.empty((qmmm.n_atoms, 3))
    pos[qmmm.qm_indices] = qm.geometry[: qmmm.n_qm_atoms]
    pos[qmmm.mm_indices] = qmmm.pc.geometry
    # Bohr -> Å
    atoms = Atoms(symbols=qmmm.atm_symbols, positions=pos * Bohr)

    system = qmmm.context.getSystem()
    mm_masses = np.array(
        [
            system.getParticleMass(int(i)).value_in_unit(unit.dalton)
            for i in qmmm.mm_indices
        ]
    )
    if np.any(mm_masses <= 0.0):
        raise NotImplementedError(
            "zero-mass MM particles (virtual sites) are not supported"
        )
    masses = atoms.get_masses()
    masses[qmmm.mm_indices] = mm_masses
    atoms.set_masses(masses)  # type: ignore
    return atoms


def setup_ase_atoms(scf: SCF) -> Atoms:
    qmmm = get_external_method(scf)
    if qmmm is None:
        raise ValueError("no OpenMMQMMM external method found")
    atoms = into_ase_atoms(scf.mol, qmmm)
    atoms.calc = TCCalculator(scf)
    return atoms


def read_rst7_velocities(rst7_path: Path | str) -> np.ndarray:
    """Velocities from an Amber restart, in ASE units and original atom order."""
    inpcrd = app.AmberInpcrdFile(str(rst7_path))
    if inpcrd.velocities is None:
        raise ValueError(f"{rst7_path} has no velocities")
    v = inpcrd.getVelocities(asNumpy=True)
    return np.asarray(v.value_in_unit(unit.angstrom / unit.femtosecond)) / fs  # type: ignore

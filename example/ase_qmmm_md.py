from tcx.qmmm import prepare_qmmm, setup_ase_atoms
from tc.scf import SCF
from tc.scf.hf import rhf
from tc.scf.converger import DIIS
from terachem_util.integral import IntOptions
from terachem_util.units import Bohr

from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import thermalize_momenta, Stationary, ZeroRotation
from ase.units import fs, Hartree
import numpy as np

from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

DATA = Path(__file__).resolve().parent / "data"
mol, qmmm = prepare_qmmm(
    DATA / "benzene-w.prmtop",
    DATA / "benzene-w.rst7",
    qm_indices=range(12),
    net_charge=0,
    multiplicity=1,
    platform="CUDA",
)
scf = SCF(
    mol,
    basis="3-21g",
    method=rhf(),
    external_methods=[qmmm],
    converger=DIIS(conv_thre=1e-7),
    intopts=IntOptions(),
)

atoms = setup_ase_atoms(scf)
thermalize_momenta(atoms, temperature_K=300.0)
# Alternatively, read velocities from rst7:
#   from tcx.qmmm import read_rst7_velocities
#   atoms.set_velocities(read_rst7_velocities(DATA / "benzene-w.rst7"))
Stationary(atoms, preserve_temperature=True)
ZeroRotation(atoms, preserve_temperature=True)
dyn = VelocityVerlet(atoms, timestep=0.5 * fs)


def print_status():
    energy = atoms.get_potential_energy() / Hartree
    forces = atoms.get_forces() / Hartree * Bohr
    fmax = np.max(np.linalg.norm(forces, axis=1))
    print(f"Step={dyn.nsteps:4d}  E={energy: .8f}  fmax={fmax: .6f}")


dyn.attach(print_status, interval=1)
dyn.run(5)

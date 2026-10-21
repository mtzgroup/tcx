from tcx.calculator import setup_ase_atoms
from tc.scf import SCF
from tc.scf.hf import rhf
from tc.scf.converger import DIIS
from terachem_util.integral import IntOptions
from terachem_util.system import System
from terachem_util.units import Bohr

from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import thermalize_momenta, Stationary, ZeroRotation
from ase.units import fs, Hartree
import numpy as np

import logging

logging.basicConfig(level=logging.INFO)

mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")
scf = SCF(
    mol,
    basis="def2-svp",
    method=rhf(),
    converger=DIIS(conv_thre=1e-7),
    intopts=IntOptions(thre_spdp=1e-8),
)

atoms = setup_ase_atoms(scf)
thermalize_momenta(atoms, temperature_K=300.0)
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

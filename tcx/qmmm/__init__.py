"""OpenMM QM/MM as an SCF external method.

Runs an SCF on a fixed QM subsystem embedded electrostatically in the MM point
charges, while OpenMM evaluates the masked classical MM energy and forces.

Example usage::

    from tcx.qmmm import prepare_qmmm

    qm, qmmm = prepare_qmmm("2water.prmtop", "2water.rst7", [0, 1, 2], platform="CUDA")
    scf = SCF(qm, basis="3-21g", method=rhf(), external_methods=[qmmm])
    with scf.session() as s:
        energy, g_qm, g_mm = s.energy(), s.gradient(), qmmm.mm_gradient()

Ownership of the classical terms (matching TeraChem's ``qmmm.cpp`` design):
OpenMM computes MM bonded + nonbonded terms and QM--MM Lennard-Jones (QM charges
zeroed, QM--QM interactions removed, so nothing is double-counted), while
``tc.qmmm.PointCharge`` (``self_interaction=False``) supplies the QM
nucleus/electron -- MM-charge electrostatics and MM--MM electrostatics stay in
OpenMM.

Periodic electrostatics/PME, constraints, and adaptive QM regions are not supported yet.
"""

__all__ = [
    "into_ase_atoms",
    "prepare_qmmm",
    "OpenMMQMMM",
    "setup_ase_atoms",
    "read_rst7_velocities",
]

try:  # optional ASE support
    from .calculator import into_ase_atoms, setup_ase_atoms, read_rst7_velocities
except ImportError:
    __all__.remove("into_ase_atoms")
    __all__.remove("setup_ase_atoms")
    __all__.remove("read_rst7_velocities")
from .prepare import prepare_qmmm
from .qmmm import OpenMMQMMM

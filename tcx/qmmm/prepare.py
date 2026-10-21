"""Load an Amber QM/MM system and assemble the SCF-side objects."""

from .units import NM_PER_BOHR
from .context import make_context
from .qmmm import OpenMMQMMM
from .masking import partition_system, mask_system
from .link import place_link_atom

from terachem_util.system import System
from tc.qmmm import PointCharge

import openmm
from openmm import app, unit
import numpy as np

from pathlib import Path
from collections.abc import Sequence


def prepare_qmmm(
    prmtop_path: Path | str,
    rst7_path: Path | str,
    qm_indices: Sequence[int],
    *,
    net_charge: int = 0,
    multiplicity: int = 1,
    forces: Sequence[openmm.Force] = (),
    platform: str = "Reference",
    platform_properties: dict[str, str] | None = None,
) -> tuple[System, OpenMMQMMM]:
    """Load a non-periodic Amber system and build the QM + QM/MM embedding.

    Parameters
    ----------
    prmtop_path, rst7_path:
        Amber topology and coordinate files (``NoCutoff``, non-periodic).
    qm_indices:
        Original-system indices of the QM atoms.
    net_charge, multiplicity:
        Formal charge and spin multiplicity of the QM subsystem.
    forces:
        Extra OpenMM forces (e.g. restraints, boundary potentials), added after
        QM masking and applied as-is to both QM and MM atoms. OpenMM takes
        ownership, so pass fresh objects on each call.
    platform:
        OpenMM platform name. (e.g. ``"Reference"``, ``"CPU"``, ``"CUDA"``)
    platform_properties:
        Optional OpenMM platform properties (e.g. ``{"DeviceIndex": "0"}``).

    Returns
    -------
    (qm_system, qmmm):
        A ``System`` for the QM region and the :class:`OpenMMQMMM` SCF external method.
    """
    prmtop = app.AmberPrmtopFile(str(prmtop_path))
    inpcrd = app.AmberInpcrdFile(str(rst7_path))

    if inpcrd.boxVectors is not None:
        raise NotImplementedError(
            "Periodic systems are not supported (no PME/periodic embedding)."
        )

    system = prmtop.createSystem(
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    part = partition_system(system, qm_indices)
    links = part.links()
    mm_charges = mask_system(system, part, net_charge)
    for force in forces:
        system.addForce(force)

    # Build the QM+cap System.
    atoms = list(prmtop.topology.atoms())
    qm_names = [atoms[i].element.symbol for i in part.qm_indices]
    pos = inpcrd.getPositions(asNumpy=True).value_in_unit(unit.nanometer)  # type: ignore
    pos_bohr = np.asarray(pos) / NM_PER_BOHR
    qm_real_geom = pos_bohr[part.qm_indices]
    mm_geom = pos_bohr[part.mm_indices]

    cap_geom = np.array(
        [place_link_atom(qm_real_geom[lk.qm_host], mm_geom[lk.mm_host]) for lk in links]
    ).reshape(-1, 3)
    qm = System(
        atm_names=qm_names + ["H"] * len(links),
        geometry=np.vstack([qm_real_geom, cap_geom]),
        net_charge=net_charge,
        multiplicity=multiplicity,
    )
    pc = PointCharge(geometry=mm_geom, charges=mm_charges, self_interaction=False)

    context = make_context(system, platform, platform_properties)
    qmmm = OpenMMQMMM(
        context=context,
        pc=pc,
        qm_indices=np.asarray(part.qm_indices, dtype=int),
        mm_indices=np.asarray(part.mm_indices, dtype=int),
        n_atoms=part.n_atoms,
        n_qm_atoms=len(part.qm_indices),
        links=links,
        atm_symbols=[a.element.symbol for a in atoms],
    )
    return qm, qmmm

"""QM/MM partitioning and OpenMM ``System`` masking (the ``amberparm.cpp`` analog).

Given fixed QM atom indices, :func:`partition_system` classifies atoms and detects
bonds crossing the QM/MM boundary, and :func:`mask_system` transforms the OpenMM
``System`` so it double-counts nothing: QM atoms keep their Lennard-Jones (so
QM--MM LJ survives) but carry no charge and no QM--QM interaction, and bonded terms
wholly inside the QM region are removed. The QM-side electrostatics are supplied
separately by ``tc.qmmm.PointCharge``.

Covalent QM--MM boundaries (``Partition.link_bonds``) are capped by hydrogen link
atoms; :mod:`tcx.qmmm.link` holds the geometry, and this module implements the
matching classical-charge treatment (``amberparm.cpp:846-884``).
"""

from .link import LinkAtom

import openmm
from openmm import unit
from attrs import define

from collections.abc import Sequence


@define
class Partition:
    """QM/MM atom partition of an OpenMM ``System`` (original-system indices).

    ``link_bonds`` holds ``(qm_atom, mm_atom)`` pairs for bonds crossing the QM/MM
    boundary; each becomes a hydrogen link atom.
    """

    qm_indices: list[int]
    mm_indices: list[int]
    link_bonds: list[tuple[int, int]]
    n_atoms: int

    @property
    def qm_set(self) -> set[int]:
        return set(self.qm_indices)

    @property
    def mm_host_set(self) -> set[int]:
        """MM-side atoms of the boundary bonds (charge-zeroed link hosts)."""
        return {mm for _qm, mm in self.link_bonds}

    def links(self) -> list[LinkAtom]:
        """The boundary bonds as :class:`LinkAtom`s, re-indexed into the QM/MM frames."""
        qm_row = {orig: row for row, orig in enumerate(self.qm_indices)}
        mm_row = {orig: row for row, orig in enumerate(self.mm_indices)}
        return [
            LinkAtom(qm_host=qm_row[qm_atom], mm_host=mm_row[mm_atom])
            for qm_atom, mm_atom in self.link_bonds
        ]


def partition_system(system: openmm.System, qm_indices: Sequence[int]) -> Partition:
    """Classify atoms into QM/MM and detect QM--MM boundary bonds."""
    n_atoms = system.getNumParticles()
    qm = [int(i) for i in qm_indices]
    qm_set = set(qm)
    if not qm_set or any(i < 0 or i >= n_atoms for i in qm_set):
        raise ValueError(f"qm_indices {qm} out of range for {n_atoms} atoms.")
    mm = [i for i in range(n_atoms) if i not in qm_set]
    return Partition(
        qm_indices=qm,
        mm_indices=mm,
        link_bonds=_find_link_bonds(system, qm_set),
        n_atoms=n_atoms,
    )


def mask_system(system: openmm.System, part: Partition, net_charge: int) -> list[float]:
    """Mask QM classical terms in place; return the effective MM charges (in e).

    QM and MM-host charges are zeroed and the imbalance is redistributed over the
    remaining MM atoms (``respcor``; see :func:`_compute_respcor`). The returned
    charges feed both OpenMM's MM--MM electrostatics and ``tc.qmmm.PointCharge``'s
    QM--MM embedding.
    """
    nbf = _require_force(system, openmm.NonbondedForce)
    respcor = _compute_respcor(nbf, part, net_charge)
    q_new = _new_charges(nbf, part, respcor)

    _mask_nonbonded(nbf, part, q_new)
    _mask_bonded(system, part.qm_set)
    return [q_new[i] for i in part.mm_indices]


def _find_link_bonds(system: openmm.System, qm_set: set[int]) -> list[tuple[int, int]]:
    links: list[tuple[int, int]] = []
    for f in system.getForces():
        if isinstance(f, openmm.HarmonicBondForce):
            for i in range(f.getNumBonds()):
                p1, p2, *_ = f.getBondParameters(i)
                if (p1 in qm_set) != (p2 in qm_set):
                    links.append((p1, p2) if p1 in qm_set else (p2, p1))
    return links


def _particle_charges(nbf: openmm.NonbondedForce) -> list[float]:
    return [
        float(nbf.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge))  # type: ignore
        for i in range(nbf.getNumParticles())
    ]


def _compute_respcor(
    nbf: openmm.NonbondedForce, part: Partition, net_charge: int
) -> float:
    """Uniform charge added to each non-host MM atom to conserve total charge.

    ``respcor = (sum of QM + MM-host charges - net_charge) / n_nonhost_mm``. For a
    charge-balanced whole-molecule QM region (no links) this is ~0, leaving the MM
    charges unchanged.
    """
    q = _particle_charges(nbf)
    protected = part.qm_set | part.mm_host_set
    n_nonhost_mm = len(part.mm_indices) - len(part.mm_host_set)
    if n_nonhost_mm == 0:
        return 0.0
    return (sum(q[i] for i in protected) - net_charge) / n_nonhost_mm


def _new_charges(
    nbf: openmm.NonbondedForce, part: Partition, respcor: float
) -> list[float]:
    """Effective per-particle charge: 0 for QM and MM hosts, ``q + respcor`` else."""
    q = _particle_charges(nbf)
    protected = part.qm_set | part.mm_host_set
    return [0.0 if i in protected else q[i] + respcor for i in range(len(q))]


def _mask_nonbonded(
    nbf: openmm.NonbondedForce, part: Partition, q_new: list[float]
) -> None:
    qm_set = part.qm_set
    q_orig = _particle_charges(nbf)

    # Apply the effective charges, preserving each particle's LJ (QM--MM LJ survives).
    for i in range(nbf.getNumParticles()):
        _q, sigma, epsilon = nbf.getParticleParameters(i)
        charge = q_new[i] * unit.elementary_charge  # type: ignore
        nbf.setParticleParameters(i, charge, sigma, epsilon)

    # Rebuild exceptions consistently with the new charges.
    existing_pairs: set[frozenset[int]] = set()
    for e in range(nbf.getNumExceptions()):
        p1, p2, cp, sigma, epsilon = nbf.getExceptionParameters(e)
        existing_pairs.add(frozenset((p1, p2)))
        if p1 in qm_set and p2 in qm_set:
            # QM--QM: remove electrostatics and LJ entirely; the SCF owns QM--QM.
            nbf.setExceptionParameters(e, p1, p2, 0.0, 1.0, 0.0)
        else:
            cp_e = float(cp.value_in_unit(unit.elementary_charge**2))  # type: ignore
            cp_new = _rescale_chargeprod(cp_e, q_orig, q_new, p1, p2)
            charge_prod = cp_new * unit.elementary_charge**2  # type: ignore
            nbf.setExceptionParameters(e, p1, p2, charge_prod, sigma, epsilon)

    # Exclude every remaining QM--QM pair (no existing exception) from nonbonded.
    qm = part.qm_indices
    for a in range(len(qm)):
        for b in range(a + 1, len(qm)):
            if frozenset((qm[a], qm[b])) not in existing_pairs:
                nbf.addException(qm[a], qm[b], 0.0, 1.0, 0.0)


def _rescale_chargeprod(
    cp_e: float, q_orig: list[float], q_new: list[float], p1: int, p2: int
) -> float:
    """Scale an exception's chargeProd from original to effective charges.

    The Amber 1-4 electrostatic scale is ``cp / (q_i q_j)``; reapplying it to the
    new charges keeps that scale while respecting zeroed/redistributed charges. A
    full exclusion (``cp == 0``) stays excluded.
    """
    denom = q_orig[p1] * q_orig[p2]
    if denom == 0.0:
        return 0.0
    return cp_e * (q_new[p1] * q_new[p2]) / denom


def _mask_bonded(system: openmm.System, qm_set: set[int]) -> None:
    # Zero force constants of bonded terms wholly inside the QM region. Terms that
    # cross the boundary (including the cut bond) stay with OpenMM.
    for f in system.getForces():
        if isinstance(f, openmm.HarmonicBondForce):
            for i in range(f.getNumBonds()):
                p1, p2, length, k = f.getBondParameters(i)
                if p1 in qm_set and p2 in qm_set:
                    f.setBondParameters(i, p1, p2, length, 0.0 * k)
        elif isinstance(f, openmm.HarmonicAngleForce):
            for i in range(f.getNumAngles()):
                p1, p2, p3, angle, k = f.getAngleParameters(i)
                if p1 in qm_set and p2 in qm_set and p3 in qm_set:
                    f.setAngleParameters(i, p1, p2, p3, angle, 0.0 * k)
        elif isinstance(f, openmm.PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = f.getTorsionParameters(i)
                if p1 in qm_set and p2 in qm_set and p3 in qm_set and p4 in qm_set:
                    f.setTorsionParameters(i, p1, p2, p3, p4, per, phase, 0.0 * k)


def _require_force[F: openmm.Force](system: openmm.System, cls: type[F]) -> F:
    for f in system.getForces():
        if isinstance(f, cls):
            return f
    raise ValueError(f"System has no {cls.__name__}.")

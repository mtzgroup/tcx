"""The SCF external method that combines OpenMM and QM/MM electrostatic embedding."""

from .units import NM_PER_BOHR, HARTREE_PER_KJMOL
from .link import LinkAtom, place_link_atom, redistribute_link_force

import openmm
from openmm import unit
from terachem_util.typing import NDArrayf64, NDArrayInt, FockLike
from terachem_util.integral import IntWrapper
from tc.scf.protocol import SCFMethod, PreSCFData
from tc.qmmm import PointCharge

from attrs import define, field
import numpy as np

from typing import Any


@define(slots=False)
class OpenMMQMMM:
    """SCF external method: OpenMM-evaluated MM + QM/MM electrostatic embedding.

    The QM ``System`` the SCF solves is ordered ``[QM atoms | cap H atoms]``.
    """

    context: openmm.Context
    pc: PointCharge
    qm_indices: NDArrayInt  # original-system indices of QM atoms
    mm_indices: NDArrayInt  # original-system indices of MM atoms
    n_atoms: int
    n_qm_atoms: int  # count of real QM atoms; cap H atoms are the trailing rows
    links: list[LinkAtom] = field(factory=list)
    atm_symbols: list[str] = field(factory=list)  # full real system, original order
    _mmgrad: NDArrayf64 | None = field(init=False, default=None)

    def place_caps(self, qm_real_geom: NDArrayf64) -> NDArrayf64:
        """Return ``[QM | cap H]`` geometry (Bohr) for the current MM hosts.
        Caps are placed along each QM host -> MM host vector.
        """
        qm_real_geom = np.asarray(qm_real_geom, dtype=float)
        if not self.links:
            return qm_real_geom
        caps = np.array(
            [
                place_link_atom(qm_real_geom[lk.qm_host], self.pc.geometry[lk.mm_host])
                for lk in self.links
            ]
        ).reshape(-1, 3)
        return np.vstack([qm_real_geom, caps])

    def _hook_scf_postcore(self, intw: IntWrapper, pre: PreSCFData) -> None:
        self._sync_positions(intw)
        state = self.context.getState(getEnergy=True)
        e_omm = (
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            * HARTREE_PER_KJMOL
        )
        # QM/MM electrostatic embedding into pre.e_nuc/hcore.
        self.pc._hook_scf_postcore(intw, pre)
        pre.e_nuc += e_omm

    def _hook_gradient_postrun[FockT: FockLike](
        self,
        method: SCFMethod[FockT, Any],
        intw: IntWrapper,
        den: FockT,
        grad: NDArrayf64,
    ) -> None:
        # Adds the embedding QM gradient (w/ cap rows) into `grad`, caches pc._mmgrad.
        self.pc._hook_gradient_postrun(method, intw, den, grad)

        self._sync_positions(intw)
        state = self.context.getState(getForces=True)
        forces = state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer  # type: ignore
        )
        # kJ/mol/nm force -> Hartree/Bohr gradient
        g_omm = np.asarray(forces) * -(HARTREE_PER_KJMOL * NM_PER_BOHR)

        grad[: self.n_qm_atoms] += g_omm[self.qm_indices]
        self._mmgrad = self.pc.mm_gradient() + g_omm[self.mm_indices]
        self._redistribute_link_forces(intw, grad)

    def _sync_positions(self, intw: IntWrapper) -> None:
        """Push current QM (except caps) and MM coords into OpenMM."""
        full = np.empty((self.n_atoms, 3), dtype=float)
        full[self.qm_indices] = intw.system.geometry[: self.n_qm_atoms]  # Bohr
        full[self.mm_indices] = self.pc.geometry  # Bohr
        self.context.setPositions((full * NM_PER_BOHR) * unit.nanometer)  # type: ignore

    def _redistribute_link_forces(self, intw: IntWrapper, grad: NDArrayf64) -> None:
        """Chain-rule each cap's gradient onto its QM host (grad) and MM host (_mmgrad)."""
        assert self._mmgrad is not None
        for i, lk in enumerate(self.links):
            cap_row = self.n_qm_atoms + i
            f_cap = np.array(grad[cap_row])
            q = intw.system.geometry[lk.qm_host]
            m = self.pc.geometry[lk.mm_host]
            f_q, f_m = redistribute_link_force(f_cap, q, m)
            grad[lk.qm_host] += f_q
            self._mmgrad[lk.mm_host] += f_m
            grad[cap_row] = 0.0

    def mm_gradient(self) -> NDArrayf64:
        if self._mmgrad is None:
            raise ValueError("Run `.gradient()` from SCFSession first.")
        return self._mmgrad

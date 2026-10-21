from .qmmm import OpenMMQMMM

from tc.scf import SCF
from tc.scf.session import SCFSession
from terachem_util.typing import NDArrayf64
from attrs import define, evolve
import numpy as np


@define
class QMMMAdapter:
    """Split the full geometry into MM charges + capped QM, and regather gradients."""

    qmmm: OpenMMQMMM

    def push_geometry(self, scf: SCF, geom: NDArrayf64) -> None:
        q = self.qmmm
        geom = np.asarray(geom, dtype=float)
        q.pc.geometry = geom[q.mm_indices]
        # Link-atom caps are not propagated; they are rebuilt each step from their QM/MM hosts.
        scf.mol = evolve(scf.mol, geometry=q.place_caps(geom[q.qm_indices]))

    def pull_gradient(self, s: SCFSession) -> NDArrayf64:
        q = self.qmmm
        g_full = s.gradient()
        grad = np.empty((q.n_atoms, 3))
        grad[q.qm_indices] = g_full[: q.n_qm_atoms]
        grad[q.mm_indices] = q.mm_gradient()
        return grad


def get_external_method(scf: SCF) -> OpenMMQMMM | None:
    embeddings = [em for em in scf.external_methods if isinstance(em, OpenMMQMMM)]
    if not embeddings:
        return None
    if len(embeddings) != 1:
        raise ValueError(
            f"expected exactly one OpenMMQMMM external method, found {len(embeddings)}."
        )
    return embeddings[0]

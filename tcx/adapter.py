from tc.scf import SCF
from tc.scf.session import SCFSession
from terachem_util.typing import NDArrayf64

from attrs import define, evolve

from typing import Protocol


class SystemAdapter(Protocol):
    """Maps the driver's full geometry onto the SCF (QM) and its gradient back out."""

    def push_geometry(self, scf: SCF, geom: NDArrayf64) -> None: ...
    def pull_gradient(self, s: SCFSession) -> NDArrayf64: ...


def infer_adapter(scf: SCF) -> SystemAdapter:
    try:
        from .qmmm.adapter import get_external_method, QMMMAdapter
    except ModuleNotFoundError:
        return QMAdapter()
    if (qmmm := get_external_method(scf)) is not None:
        return QMMMAdapter(qmmm)
    return QMAdapter()


@define
class QMAdapter:
    def push_geometry(self, scf: SCF, geom: NDArrayf64) -> None:
        scf.mol = evolve(scf.mol, geometry=geom)

    def pull_gradient(self, s: SCFSession) -> NDArrayf64:
        return s.gradient()

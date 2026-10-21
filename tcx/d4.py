"""DFT-D4 dispersion as an SCF external method."""

from tc.scf.protocol import SCFMethod, PreSCFData
from terachem_util.integral import IntWrapper
from terachem_util.system import System, PeriodicSystem
from terachem_util.typing import NDArrayf64, FockLike

from dftd4.interface import DampingParam, DispersionModel
from attrs import define, field
import numpy as np

from typing import Any


@define
class D4:
    method: str
    atm: bool = True
    _param: DampingParam = field(init=False)
    _system: System | None = field(init=False, default=None)
    _result: tuple[float, NDArrayf64] | None = field(init=False, default=None)

    def __attrs_post_init__(self) -> None:
        self._param = _resolve_param(self.method, self.atm)

    @property
    def energy(self) -> float:
        assert self._result is not None, "run an SCF session first"
        return self._result[0]

    @property
    def gradient(self) -> NDArrayf64:
        assert self._result is not None, "run an SCF session first"
        return self._result[1]

    def _hook_scf_postcore(self, intw: IntWrapper, pre: PreSCFData) -> None:
        pre.e_nuc += self._evaluate(intw.system)[0]

    def _hook_gradient_postrun[FockT: FockLike](
        self,
        method: SCFMethod[FockT, Any],
        intw: IntWrapper,
        den: FockT,
        grad: NDArrayf64,
    ) -> None:
        grad[...] += self._evaluate(intw.system)[1]

    def _evaluate(self, system: System) -> tuple[float, NDArrayf64]:
        if self._result is not None and self._system is system:
            return self._result
        geom = system.geometry
        numbers = np.array(system.charges)
        charge = float(system.net_charge)
        lattice, periodic = None, None
        if isinstance(system, PeriodicSystem):
            lattice, periodic = system.lattice, np.array([True, True, True])
        model = DispersionModel(numbers, geom, charge, lattice, periodic)
        r = model.get_dispersion(self._param, grad=True)
        result = (float(r["energy"]), r["gradient"])
        self._result, self._system = result, system
        return result


def _resolve_param(method: str, atm: bool) -> DampingParam:
    try:
        return DampingParam(method=method, atm=atm)
    except RuntimeError:
        raise ValueError(
            f"No tabulated D4 parameters for functional {method!r}"
        ) from None

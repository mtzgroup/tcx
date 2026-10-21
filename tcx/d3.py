"""DFT-D3 dispersion as an SCF external method."""

from tc.scf.protocol import SCFMethod, PreSCFData
from terachem_util.integral import IntWrapper
from terachem_util.system import System, PeriodicSystem
from terachem_util.typing import NDArrayf64, FockLike

from dftd3.interface import (
    DampingParam,
    RationalDampingParam,
    ZeroDampingParam,
    DispersionModel,
)
from dftd3.parameters import get_damping_param
from attrs import define, field
import numpy as np

from typing import Any


_TC_METHOD_OVERRIDES: dict[str, tuple[type[DampingParam], str]] = {
    "wb97xd3": (ZeroDampingParam, "wb97x"),
    "wb97xvd3": (RationalDampingParam, "wb97x"),
}


@define
class D3:
    method: str
    atm: bool = False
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
        lattice, periodic = None, None
        if isinstance(system, PeriodicSystem):
            lattice, periodic = system.lattice, np.array([True, True, True])
        model = DispersionModel(numbers, geom, lattice, periodic)
        r = model.get_dispersion(self._param, grad=True)
        result = (float(r["energy"]), r["gradient"])
        self._result, self._system = result, system
        return result


def _resolve_param(method: str, atm: bool) -> DampingParam:
    if method in _TC_METHOD_OVERRIDES:
        cls, name = _TC_METHOD_OVERRIDES[method]
        return cls(method=name, atm=atm)
    try:
        scheme = get_damping_param(method, keep_meta=True)["damping"]
    except KeyError:
        raise ValueError(
            f"No tabulated D3 parameters for functional {method!r}"
        ) from None
    cls = RationalDampingParam if scheme == "rational" else ZeroDampingParam
    return cls(method=method, atm=atm)

from .adapter import SystemAdapter

from tc.scf import SCF
from tc.scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.basis import BasisSpec
from terachem_util.integral import IntegralBase
from terachem_util.typing import NDArrayf64, FockLike
from attrs import define
import numpy as np

from collections import deque
from typing import Any


@define
class StatefulSCF[FT: FockLike]:
    """Reusing the densities from the previous iterations when propagating the nuclear positions."""

    scf: SCF[FT, Any]
    adapter: SystemAdapter
    den_prev: deque[FT]

    def reset(self):
        self.den_prev.clear()

    def compute(self, geometry: NDArrayf64) -> tuple[float, NDArrayf64]:
        self.adapter.push_geometry(self.scf, geometry)
        den = self._density_guess()
        if den is not None:
            self.scf.guess_fn = DensityGuessFn(den)
        with self.scf.session() as s:
            energy = s.energy()
            gradient = self.adapter.pull_gradient(s)
            self.den_prev.append(s.result.den)
            return energy, gradient

    def _density_guess(self) -> FT | None:
        match len(self.den_prev):
            case 0:
                return None
            case 1:
                return self.den_prev[0]
            case _:  # Always Stable Predictor-Corrector
                d1, d2 = self.den_prev[-1], self.den_prev[-2]
                if isinstance(d1, np.ndarray):
                    return 2 * d1 - d2  # type: ignore
                return (2 * d1[0] - d2[0], 2 * d1[1] - d2[1])  # type: ignore


@define
class DensityGuessFn[FT: FockLike]:
    den: FT

    def guess(
        self,
        mol: System,
        basis: BasisSpec,
        method: SCFMethod[FT, Any],
        base: IntegralBase,
    ) -> FT:
        return self.den

from .rung import LDA, GGA, MGGA, Rung
from .spin import SpinConvention
from terachem_util.integral import GridIntegrator
from terachem_util.integral import KParams
from terachem_util.typing import NDArrayf64

from pylibxc import LibXCFunctional
from pylibxc.flags import (
    XC_FAMILY_LDA,
    XC_FAMILY_HYB_LDA,
    XC_FAMILY_GGA,
    XC_FAMILY_HYB_GGA,
    XC_FAMILY_MGGA,
    XC_FAMILY_HYB_MGGA,
    XC_FLAGS_HYB_CAM,
    XC_FLAGS_HYB_CAMY,
    XC_FLAGS_HYB_LC,
    XC_FLAGS_HYB_LCY,
)
from attrs import define, evolve

from collections.abc import Iterable
from typing import Any, Self

_LDA_FAMILIES = frozenset({XC_FAMILY_LDA, XC_FAMILY_HYB_LDA})
_GGA_FAMILIES = frozenset({XC_FAMILY_GGA, XC_FAMILY_HYB_GGA})
_MGGA_FAMILIES = frozenset({XC_FAMILY_MGGA, XC_FAMILY_HYB_MGGA})
_HYB_FAMILIES = frozenset({XC_FAMILY_HYB_LDA, XC_FAMILY_HYB_GGA, XC_FAMILY_HYB_MGGA})
_SUPPORTED_FAMILIES = _LDA_FAMILIES | _GGA_FAMILIES | _MGGA_FAMILIES
_CAM_FLAGS = XC_FLAGS_HYB_CAM | XC_FLAGS_HYB_CAMY | XC_FLAGS_HYB_LC | XC_FLAGS_HYB_LCY


@define
class Functional:
    fxnls: list[LibXCFunctional]
    rung: Rung[Any]

    @classmethod
    def create(cls, names: tuple[str, ...], polarized: bool) -> Self:
        spin = "polarized" if polarized else "unpolarized"
        fxnls = [LibXCFunctional(n, spin) for n in names]
        families = [f.get_family() for f in fxnls]
        _reject_unsupported(names, families)
        return cls(fxnls=fxnls, rung=_select_rung(families))

    def k_params(self) -> KParams:
        k = KParams(0.0)
        for fxnl in self.fxnls:
            if fxnl.get_flags() & _CAM_FLAGS:
                omega, alpha, beta = fxnl.get_cam_coef()
                k = KParams(alpha + beta, -beta, omega)
            elif fxnl.get_family() in _HYB_FAMILIES:
                k = evolve(k, fr=fxnl.get_hyb_exx_coef())
        return k

    def eval(self, inp: dict[str, NDArrayf64]) -> dict[str, NDArrayf64]:
        total = {}
        for fxnl in self.fxnls:
            for k, v in fxnl.compute(inp).items():
                total[k] = total[k] + v if k in total else v
        return total


def evaluate_fock[F](
    grid: GridIntegrator,
    functional: Functional,
    spin: SpinConvention,
    densities: list[NDArrayf64],
    focks: list[NDArrayf64],
) -> tuple[float, float]:
    rung: Rung[F] = functional.rung
    fields = [rung.collocate(grid, d) for d in densities]
    inp = rung.pack_inputs(spin, fields)
    out = functional.eval(inp)
    potentials = rung.unpack_potential(spin, out, fields)
    for pot, fock in zip(potentials, focks):
        rung.scatter_fock(grid, pot, fock)
    rho_tot = inp["rho"].sum(axis=1)
    return grid.integrate(out["zk"][:, 0] * rho_tot), grid.integrate(rho_tot)


def evaluate_grad[F](
    grid: GridIntegrator,
    functional: Functional,
    spin: SpinConvention,
    densities: list[NDArrayf64],
    grad: NDArrayf64,
) -> None:
    rung: Rung[F] = functional.rung
    grid.reorder_points_pregradient()
    fields = [rung.collocate(grid, d) for d in densities]
    inp = rung.pack_inputs(spin, fields)
    out = functional.eval(inp)
    potentials = rung.unpack_potential(spin, out, fields)
    for den, pot in zip(densities, potentials):
        rung.scatter_grad(grid, spin.density_scale, den, pot, grad)
    rho_tot = inp["rho"].sum(axis=1)
    grid.becke_grad(out["zk"][:, 0] * rho_tot, grad)


def _select_rung(families: Iterable[int]) -> Rung[Any]:
    fams = set(families)
    if fams & _MGGA_FAMILIES:
        return MGGA()
    if fams & _GGA_FAMILIES:
        return GGA()
    return LDA()


def _reject_unsupported(names: tuple[str, ...], fams: list[int]) -> None:
    for name, fam in zip(names, fams):
        if fam not in _SUPPORTED_FAMILIES:
            raise NotImplementedError(
                f"libxc functional {name!r} (family {fam}) is not yet supported"
            )

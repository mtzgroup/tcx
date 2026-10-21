from .functional import Functional, evaluate_fock, evaluate_grad
from .spin import Restricted, Unrestricted

from terachem_util.integral import GridIntegrator, Integrals, XCFunctional, use_xc_grid
from terachem_util.typing import NDArrayf64

from attrs import define, evolve

from contextlib import contextmanager
from collections.abc import Iterator


def functional(*names: str) -> XCFunctional:
    """Exchange--correlation through ``pylibxc`` on TeraChem's DFT grid.

    Example usage::

        scf = SCF(mol, basis, method=rks(libxc.functional("gga_x_pbe", "gga_c_pbe")))
    """
    if not names:
        raise ValueError("at least one libxc functional name is required")

    @contextmanager
    def _use_xc(intw: Integrals, *, polarized: bool) -> Iterator[Integrals]:
        fxnl = Functional.create(names, polarized)
        with use_xc_grid(intw) as intw_g:
            assert intw_g.grid is not None
            w = LibXCIntegralWrapper(intw_g.grid, fxnl)
            yield evolve(
                intw_g,
                xc_fock=w.xc_fock,
                uxc_fock=w.uxc_fock,
                xc_grad=w.xc_grad,
                uxc_grad=w.uxc_grad,
                k_params=fxnl.k_params(),
            )

    return _use_xc


@define
class LibXCIntegralWrapper:
    grid: GridIntegrator
    functional: Functional

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]:
        return evaluate_fock(
            self.grid, self.functional, Restricted(), [density], [fock]
        )

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]:
        return evaluate_fock(
            self.grid,
            self.functional,
            Unrestricted(),
            [density_a, density_b],
            [fock_a, fock_b],
        )

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None:
        evaluate_grad(self.grid, self.functional, Restricted(), [density], grad)

    def uxc_grad(
        self, density_a: NDArrayf64, density_b: NDArrayf64, grad: NDArrayf64
    ) -> None:
        evaluate_grad(
            self.grid, self.functional, Unrestricted(), [density_a, density_b], grad
        )

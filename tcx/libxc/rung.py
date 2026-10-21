from .fields import LDAFields, GGAFields, MGGAFields
from .spin import SpinConvention, unpack
from terachem_util.integral import GridIntegrator
from terachem_util.typing import NDArrayf64

import numpy as np

from typing import Protocol


class Rung[F](Protocol):
    @staticmethod
    def collocate(grid: GridIntegrator, den: NDArrayf64) -> F: ...

    @staticmethod
    def pack_inputs(spin: SpinConvention, fields: list[F]) -> dict[str, NDArrayf64]: ...

    @staticmethod
    def unpack_potential(
        spin: SpinConvention, out: dict[str, NDArrayf64], fields: list[F]
    ) -> list[F]: ...

    @staticmethod
    def scatter_fock(grid: GridIntegrator, pot: F, fock: NDArrayf64) -> None: ...

    @staticmethod
    def scatter_grad(
        grid: GridIntegrator,
        scale: float,
        den: NDArrayf64,
        pot: F,
        grad: NDArrayf64,
    ) -> None: ...


class LDA:
    @staticmethod
    def collocate(grid: GridIntegrator, den: NDArrayf64) -> LDAFields:
        rho = np.zeros(grid.num_grids)
        grid.collocate_o0(den, rho)
        return LDAFields(rho)

    @staticmethod
    def pack_inputs(
        spin: SpinConvention, fields: list[LDAFields]
    ) -> dict[str, NDArrayf64]:
        return {"rho": spin.pack([f.rho for f in fields])}

    @staticmethod
    def unpack_potential(
        spin: SpinConvention, out: dict[str, NDArrayf64], fields: list[LDAFields]
    ) -> list[LDAFields]:
        return [LDAFields(v) for v in unpack(out["vrho"])]

    @staticmethod
    def scatter_fock(grid: GridIntegrator, pot: LDAFields, fock: NDArrayf64) -> None:
        grid.vxc_fock_o0(pot.rho, fock)

    @staticmethod
    def scatter_grad(
        grid: GridIntegrator,
        scale: float,
        den: NDArrayf64,
        pot: LDAFields,
        grad: NDArrayf64,
    ) -> None:
        grid.vxc_grad_o0(scale, den, pot.rho, grad)


class GGA:
    @staticmethod
    def collocate(grid: GridIntegrator, den: NDArrayf64) -> GGAFields:
        rho, gx, gy, gz = (np.zeros(grid.num_grids) for _ in range(4))
        grid.collocate_o1(den, rho, gx, gy, gz)
        return GGAFields(rho, (gx, gy, gz))

    @staticmethod
    def pack_inputs(
        spin: SpinConvention, fields: list[GGAFields]
    ) -> dict[str, NDArrayf64]:
        return {
            "rho": spin.pack([f.rho for f in fields]),
            "sigma": spin.pack_sigma([f.grad for f in fields]),
        }

    @staticmethod
    def unpack_potential(
        spin: SpinConvention, out: dict[str, NDArrayf64], fields: list[GGAFields]
    ) -> list[GGAFields]:
        vgrad = spin.unpack_grad(out["vsigma"], [f.grad for f in fields])
        return [GGAFields(v, g) for v, g in zip(unpack(out["vrho"]), vgrad)]

    @staticmethod
    def scatter_fock(grid: GridIntegrator, pot: GGAFields, fock: NDArrayf64) -> None:
        grid.vxc_fock_o1(pot.rho, *pot.grad, fock)

    @staticmethod
    def scatter_grad(
        grid: GridIntegrator,
        scale: float,
        den: NDArrayf64,
        pot: GGAFields,
        grad: NDArrayf64,
    ) -> None:
        grid.vxc_grad_o1(scale, den, pot.rho, *pot.grad, grad)


class MGGA:
    @staticmethod
    def collocate(grid: GridIntegrator, den: NDArrayf64) -> MGGAFields:
        rho, gx, gy, gz, lapl, tau = (np.zeros(grid.num_grids) for _ in range(6))
        grid.collocate_o2(den, rho, gx, gy, gz, lapl, tau)
        return MGGAFields(rho, (gx, gy, gz), lapl, tau)

    @staticmethod
    def pack_inputs(
        spin: SpinConvention, fields: list[MGGAFields]
    ) -> dict[str, NDArrayf64]:
        return {
            "rho": spin.pack([f.rho for f in fields]),
            "sigma": spin.pack_sigma([f.grad for f in fields]),
            "lapl": spin.pack([f.lapl for f in fields]),
            "tau": spin.pack([f.tau for f in fields]),
        }

    @staticmethod
    def unpack_potential(
        spin: SpinConvention, out: dict[str, NDArrayf64], fields: list[MGGAFields]
    ) -> list[MGGAFields]:
        vgrad = spin.unpack_grad(out["vsigma"], [f.grad for f in fields])
        # Laplacian-free meta-GGAs leave ``vlapl`` out of libxc's output.
        vlapl = out["vlapl"] if "vlapl" in out else np.zeros_like(out["vtau"])
        return [
            MGGAFields(v, g, l, t)
            for v, g, l, t in zip(
                unpack(out["vrho"]), vgrad, unpack(vlapl), unpack(out["vtau"])
            )
        ]

    @staticmethod
    def scatter_fock(grid: GridIntegrator, pot: MGGAFields, fock: NDArrayf64) -> None:
        grid.vxc_fock_o2(pot.rho, *pot.grad, pot.lapl, pot.tau, fock)

    @staticmethod
    def scatter_grad(
        grid: GridIntegrator,
        scale: float,
        den: NDArrayf64,
        pot: MGGAFields,
        grad: NDArrayf64,
    ) -> None:
        grid.vxc_grad_o2(scale, den, pot.rho, *pot.grad, pot.lapl, pot.tau, grad)

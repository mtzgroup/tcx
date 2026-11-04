from . import api
from .aomap import AOMap

from terachem_util.basis import BasisInfo
from terachem_util.system import System
from terachem_util.typing import NDArrayf64

import cuest.bindings as ce
from attrs import define, frozen
import cupy as cp
import numpy as np

from contextlib import ExitStack
from functools import wraps
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Self


PT = ce.CuestParametersType


@define(frozen=True)
class CuestOptions:
    fitting_cutoff: float = 1e-12
    "(DFINTPLAN) Value below which metric eigenvalues are discarded during fitting."
    int8_slice_count: int | None = None
    "(DF exchange) Number of slices used in cuBLAS emulated GEMMs. Mantissa bit count = 8 * slices - 1."
    int8_modulus_count: int | None = None
    "(DF exchange) Number of moduli used in custom Ozaki-II emulated GEMMs."
    ecp_radial_points: int | None = None
    "(ECPINTPLAN) Radial quadrature points per ECP atom."
    ecp_spherical_points: int | None = None
    "(ECPINTPLAN) Lebedev quadrature points per ECP atom."
    variable_buffer_bytes: int = 2 << 30  # 2 GiB
    "Device buffer for DF exchange, ECP and XC; cuEST batches work to fit it."
    density_rank_tol: float = 1e-10
    aux_max_angmom: int = 5

    def __attrs_post_init__(self) -> None:
        assert 0 <= self.aux_max_angmom <= 5


@frozen
class CuestSession:
    """A cuEST handle with the primary basis, in TeraChem's AO convention."""

    cuest: CuestOptions
    stack: ExitStack
    device: cp.cuda.Device
    handle: ce.cuestHandle
    basis: ce.cuestAOBasisHandle
    aomap: AOMap
    natoms: int
    buffer: np.ndarray

    @classmethod
    def open(
        cls, stack: ExitStack, system: System, bi: BasisInfo, cuest: CuestOptions
    ) -> Self:
        natoms = len(system.atm_names)
        device = cp.cuda.Device()
        handle = make_handle(stack)
        basis = make_basis(handle, stack, natoms, bi, False)
        aomap = AOMap.from_basis(bi)
        buffer = api.variable_buffer(cuest.variable_buffer_bytes)
        return cls(cuest, stack, device, handle, basis, aomap, natoms, buffer)

    def on_device[F: Callable](self, fn: F) -> F:
        """Run fn on the session device.

        cuEST routines only support single-GPU by design. Session-wide allocations
        and per-call allocations need to stay on the same device.
        """

        @wraps(fn)
        def wrapped(*args, **kw):
            with self.device:
                return fn(*args, **kw)

        return wrapped  # type: ignore

    def compute(
        self,
        ptype: ce.CuestParametersType,
        query: Callable[..., ce.CuestStatus],
        run: Callable[..., ce.CuestStatus],
        plan: Any,
        attrs: Iterable[api.Attribute] = (),
        **kw: Any,
    ) -> None:
        with api.parameters(ptype, attrs) as p:
            api.compute(query, run, handle=self.handle, plan=plan, parameters=p, **kw)

    def operator(self) -> cp.ndarray:
        return cp.empty((self.aomap.perm.size,) * 2, dtype=cp.float64)

    def gradient(self, n: int | None = None) -> cp.ndarray:
        return cp.empty((self.natoms if n is None else n, 3), dtype=cp.float64)

    def from_cuest(self, operator: cp.ndarray) -> NDArrayf64:
        return self.aomap.from_cuest(cp.asnumpy(operator))

    def to_cuest(self, density: NDArrayf64) -> cp.ndarray:
        return cp.asarray(self.aomap.to_cuest(density))

    def orbitals_to_cuest(self, orbitals: NDArrayf64) -> cp.ndarray:
        return cp.asarray(self.aomap.orbitals_to_cuest(orbitals))


def make_handle(stack: ExitStack) -> ce.cuestHandle:
    handle = ce.cuestHandle()
    with api.parameters(PT.CUEST_HANDLE_PARAMETERS) as p:
        api.call(ce.cuestCreate, parameters=p, handle=handle)
    stack.callback(lambda: api.call(ce.cuestDestroy, handle=handle))
    return handle


def make_basis(
    handle: ce.cuestHandle,
    stack: ExitStack,
    natoms: int,
    bi: BasisInfo,
    pure: bool,
) -> ce.cuestAOBasisHandle:
    per_atom: list[list[ce.cuestAOShellHandle]] = [[] for _ in range(natoms)]
    with api.parameters(PT.CUEST_AOSHELL_PARAMETERS) as p:
        for l, group in enumerate(bi.shells_by_angmom):
            for i, alpha, coeff in group:
                shell = ce.cuestAOShellHandle()
                api.call(
                    ce.cuestAOShellCreate,
                    handle=handle,
                    isPure=int(pure),
                    L=l,
                    numPrimitive=len(alpha),
                    exponents=alpha.tolist(),
                    coefficients=coeff.tolist(),
                    parameters=p,
                    outShell=shell,
                )
                stack.callback(
                    lambda s=shell: api.call(ce.cuestAOShellDestroy, handle=s)
                )
                per_atom[i].append(shell)
    out = ce.cuestAOBasisHandle()
    with api.parameters(PT.CUEST_AOBASIS_PARAMETERS) as p:
        return api.create(
            stack,
            ce.cuestAOBasisCreateWorkspaceQuery,
            ce.cuestAOBasisCreate,
            ce.cuestAOBasisDestroy,
            out,
            handle=handle,
            numAtoms=natoms,
            numShellsPerAtom=[len(s) for s in per_atom],
            shells=[shell for atom in per_atom for shell in atom],
            parameters=p,
            outBasis=out,
        )


def factorize(density: NDArrayf64, tol: float) -> Iterator[tuple[int, NDArrayf64]]:
    """Yield signed orbital factors; indefinite incremental densities may be full rank."""
    values, vectors = np.linalg.eigh(density)
    for sign in (1, -1):
        keep = sign * values > tol
        if np.any(keep):
            yield sign, (vectors[:, keep] * np.sqrt(sign * values[keep])).T

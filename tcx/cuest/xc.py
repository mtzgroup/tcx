from . import api
from .core import PT, CuestOptions, CuestSession, factorize

from terachem_util.basis import BasisInfo
from terachem_util.grid import atom_quadratures
from terachem_util.integral import Integrals, KParams, XCFunctional
from terachem_util.system import System
from terachem_util.typing import NDArrayf64

from attrs import evolve, frozen, Factory
import cuest.bindings as ce
import cupy as cp
import numpy as np

from contextlib import contextmanager, ExitStack
from collections.abc import Callable, Iterator, Sequence
from typing import Any

type Functional = ce.CuestXCIntPlanParametersFunctional
XCA = ce.CuestXCIntPlanAttributes


def vv10_functional(name: str, cuest: CuestOptions | None = None) -> XCFunctional:
    """Convient wrapper for `cuest.vv10(cuest.functional(name), name)`."""
    return vv10(functional(name, cuest=cuest), name, cuest=cuest)


def functional(name: str, cuest: CuestOptions | None = None) -> XCFunctional:
    """Exchange--correlation through cuEST on TeraChem's grid quadratures.

    Example usage::

        scf = SCF(
            mol, ("cc-pvdz", "cc-pvdz-rifit"),
            method=rks(cuest.vv10(cuest.functional("wb97x-v"), "wb97x-v")),
            integral_base=cuest.use_integral,
        )
    """
    fxnl = _get_functional(name)
    cuest = cuest or CuestOptions()

    @contextmanager
    def _use_xc(intw: Integrals, *, polarized: bool) -> Iterator[Integrals]:
        with ExitStack() as stack, cp.cuda.Stream.null:
            sess = CuestSession.open(stack, intw.system, intw.bi, cuest)
            plan = _open_plan(sess, intw, intw.opts.grid_type, fxnl)
            w = CuestXCIntegralWrapper(sess, plan)
            yield evolve(
                intw,
                xc_fock=sess.on_device(w.xc_fock),
                uxc_fock=sess.on_device(w.uxc_fock),
                xc_grad=sess.on_device(w.xc_grad),
                uxc_grad=sess.on_device(w.uxc_grad),
                k_params=w.k_params(),
            )

    return _use_xc


def vv10(
    inner: XCFunctional,
    name: str | None = None,
    *,
    b: float | None = None,
    c: float | None = None,
    scale: float = 1.0,
    grid_type: int = 0,
    cuest: CuestOptions | None = None,
) -> XCFunctional:
    """Add cuEST VV10 nonlocal correlation to any functional.

    Parameters come from a cuEST VV10 functional, ``vv10(f, "wb97x-v")``,
    or are given explicitly, ``vv10(f, b=6.0, c=0.01)``.
    """
    explicit = (b, c) != (None, None)
    if (name is None) == (not explicit):
        raise ValueError("VV10 takes either a functional name or b and c")
    if explicit and None in (b, c):
        raise ValueError("VV10 needs both b and c")
    # use PBE plan for explicit b, c
    fxnl = _get_functional(name or "pbe")
    cuest = cuest or CuestOptions()

    def _params(sess: CuestSession, plan: ce.cuestXCIntPlanHandle) -> dict[str, float]:
        if name is None:
            assert b is not None and c is not None
            return {"VV10_B": b, "VV10_C": c, "VV10_SCALE": scale}
        if not _query(
            sess.handle, plan, XCA.CUEST_XCINTPLAN_IS_VV10, ce.data_int32_t()
        ):
            raise ValueError(f"cuEST: {name} has no VV10 term")
        b_plan, c_plan, scale_plan = (
            _query(sess.handle, plan, attribute, ce.data_double())
            for attribute in (
                XCA.CUEST_XCINTPLAN_VV10_B,
                XCA.CUEST_XCINTPLAN_VV10_C,
                XCA.CUEST_XCINTPLAN_VV10_SCALE,
            )
        )
        return {"VV10_B": b_plan, "VV10_C": c_plan, "VV10_SCALE": scale_plan * scale}

    @contextmanager
    def _use_xc(intw: Integrals, *, polarized: bool) -> Iterator[Integrals]:
        with (
            inner(intw, polarized=polarized) as intw_xc,
            ExitStack() as stack,
            cp.cuda.Stream.null,
        ):
            sess = CuestSession.open(stack, intw_xc.system, intw_xc.bi, cuest)
            plan = _open_plan(sess, intw_xc, grid_type, fxnl)
            w = CuestXCIntegralWrapper(sess, plan, _NONLOCAL, _params(sess, plan))
            yield evolve(
                intw_xc,
                xc_fock=_add_fock(intw_xc.xc_fock, sess.on_device(w.xc_fock)),
                uxc_fock=_add_fock(intw_xc.uxc_fock, sess.on_device(w.uxc_fock)),
                xc_grad=_add_grad(intw_xc.xc_grad, sess.on_device(w.xc_grad)),
                uxc_grad=_add_grad(intw_xc.uxc_grad, sess.on_device(w.uxc_grad)),
            )

    return _use_xc


def _add_fock[F: Callable](f: F, g: F) -> F:
    def fock(*args) -> tuple[float, float]:
        e, nelec = f(*args)
        e_g, _ = g(*args)
        return e + e_g, nelec

    return fock  # type: ignore


def _add_grad[G: Callable](f: G, g: G) -> G:
    def grad(*args) -> None:
        f(*args)
        g(*args)

    return grad  # type: ignore


@frozen
class _Spin:
    name: str
    channels: tuple[str, ...]

    def named(self, prefix: str, values: Sequence[Any]) -> dict[str, Any]:
        return {prefix + s: v for s, v in zip(self.channels, values, strict=True)}


_RKS = _Spin("RKS", ("",))
_UKS = _Spin("UKS", ("Alpha", "Beta"))


@frozen
class _Term:
    prefix: str
    "cuEST compute family, e.g. cuest{prefix}XCPotentialRKSCompute."
    shared_potential: bool
    "Whether UKS returns one potential matrix for both spins."


_SEMILOCAL = _Term("", False)
_NONLOCAL = _Term("Nonlocal", True)


@frozen
class CuestXCIntegralWrapper:
    session: CuestSession
    plan: ce.cuestXCIntPlanHandle
    term: _Term = _SEMILOCAL
    params: dict[str, float] = Factory(dict)

    def k_params(self) -> KParams:
        fr, lr, omega = (
            _query(self.session.handle, self.plan, attribute, ce.data_double())
            for attribute in (
                XCA.CUEST_XCINTPLAN_EXCHANGE_SCALE,
                XCA.CUEST_XCINTPLAN_LRC_EXCHANGE_SCALE,
                XCA.CUEST_XCINTPLAN_LRC_OMEGA,
            )
        )
        return KParams(fr, lr, omega if lr else 0.0)

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]:
        e, (v,) = self.potential(_RKS, [density])
        fock += v
        return e, np.nan

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]:
        e, (va, vb) = self.potential(_UKS, [density_a, density_b])
        fock_a += va
        fock_b += vb
        return e, np.nan

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None:
        grad += self.gradient(_RKS, [density])

    def uxc_grad(
        self, density_a: NDArrayf64, density_b: NDArrayf64, grad: NDArrayf64
    ) -> None:
        grad += self.gradient(_UKS, [density_a, density_b])

    def potential(
        self, spin: _Spin, densities: Sequence[NDArrayf64]
    ) -> tuple[float, list[NDArrayf64]]:
        shared = self.term.shared_potential and len(densities) > 1
        v = [self.session.operator() for _ in densities[: 1 if shared else None]]
        out = (
            {"outXCPotentialMatrix": v[0]}
            if shared
            else spin.named("outXCPotentialMatrix", v)
        )
        e = ce.data_double()
        self._compute("Potential", spin, densities, outXCEnergy=e, **out)
        v = [self.session.from_cuest(x) for x in v]
        return e.value, v * (len(densities) if shared else 1)

    def gradient(self, spin: _Spin, densities: Sequence[NDArrayf64]) -> NDArrayf64:
        g = self.session.gradient()
        self._compute("Derivative", spin, densities, outGradient=g)
        return cp.asnumpy(g)

    def _compute(
        self, kind: str, spin: _Spin, densities: Sequence[NDArrayf64], **out: Any
    ) -> None:
        stem = f"{self.term.prefix}XC{kind}{spin.name}Compute"
        attributes = getattr(ce, f"Cuest{stem}ParametersAttributes")
        attrs = [
            (
                getattr(attributes, f"CUEST_{stem.upper()}_PARAMETERS_{k}"),
                ce.data_double,
                v,
            )
            for k, v in self.params.items()
        ]
        c = [self._occupied(d) for d in densities]
        self.session.compute(
            getattr(PT, f"CUEST_{stem.upper()}_PARAMETERS"),
            getattr(ce, f"cuest{stem}WorkspaceQuery"),
            getattr(ce, f"cuest{stem}"),
            self.plan,
            attrs,
            variableBufferSize=self.session.buffer.ctypes.data,
            **spin.named("numOccupied", [len(x) for x in c]),
            **spin.named("coefficientMatrix", c),
            **out,
        )

    def _occupied(self, density: NDArrayf64) -> cp.ndarray:
        """Spin density D = Cᵀ C as cuEST orbitals C."""
        factors = dict(factorize(density, self.session.cuest.density_rank_tol))
        if -1 in factors:
            raise ValueError("cuEST: XC density must be positive semidefinite")
        # cuEST rejects empty orbital sets; a zero orbital is the same density.
        c = factors.get(1, np.zeros((1, self.session.aomap.perm.size)))
        return self.session.orbitals_to_cuest(c)


def _get_functional(name: str) -> Functional:
    key = name.replace("-", "").upper()
    fxnl = getattr(
        ce.CuestXCIntPlanParametersFunctional,
        f"CUEST_XCINTPLAN_PARAMETERS_FUNCTIONAL_{key}",
        None,
    )
    if fxnl is None:
        raise ValueError(f"Unknown cuEST functional: {name}")
    return fxnl


def _open_plan(
    sess: CuestSession, intw: Integrals, grid_type: int, functional: Functional
) -> ce.cuestXCIntPlanHandle:
    grid = _make_grid(sess.handle, sess.stack, intw.system, intw.bi, grid_type)
    out = ce.cuestXCIntPlanHandle()
    with api.parameters(PT.CUEST_XCINTPLAN_PARAMETERS) as p:
        return api.create(
            sess.stack,
            ce.cuestXCIntPlanCreateWorkspaceQuery,
            ce.cuestXCIntPlanCreate,
            ce.cuestXCIntPlanDestroy,
            out,
            handle=sess.handle,
            basis=sess.basis,
            grid=grid,
            functional=functional,
            parameters=p,
            outPlan=out,
        )


def _make_grid(
    handle: ce.cuestHandle,
    stack: ExitStack,
    system: System,
    bi: BasisInfo,
    grid_type: int,
) -> ce.cuestMolecularGridHandle:
    atom_grids = []
    with ExitStack() as atoms:
        with api.parameters(PT.CUEST_ATOMGRID_PARAMETERS) as p:
            for r, w, n in atom_quadratures(system, bi.shells_by_angmom, grid_type):
                g = ce.cuestAtomGridHandle()
                api.call(
                    ce.cuestAtomGridCreate,
                    handle=handle,
                    numRadialPoints=len(r),
                    radialNodes=r.tolist(),
                    radialWeights=w.tolist(),
                    numAngularPoints=n.tolist(),
                    parameters=p,
                    outAtomGrid=g,
                )
                atoms.callback(
                    lambda g=g: api.call(ce.cuestAtomGridDestroy, atomGrid=g)
                )
                atom_grids.append(g)
        out = ce.cuestMolecularGridHandle()
        with api.parameters(PT.CUEST_MOLECULARGRID_PARAMETERS) as p:
            return api.create(
                stack,
                ce.cuestMolecularGridCreateWorkspaceQuery,
                ce.cuestMolecularGridCreate,
                ce.cuestMolecularGridDestroy,
                out,
                destroy_as="grid",
                handle=handle,
                numAtoms=len(atom_grids),
                atomGrid=atom_grids,
                xyz=system.geometry.ravel(),
                parameters=p,
                outGrid=out,
            )


def _query(
    handle: ce.cuestHandle, plan: ce.cuestXCIntPlanHandle, attribute: Any, value: Any
) -> Any:
    api.call(
        ce.cuestQuery,
        handle=handle,
        type=ce.CuestType.CUEST_XCINTPLAN,
        object=plan,
        attribute=attribute,
        attributeValue=value,
    )
    return value.value

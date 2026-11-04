from . import api
from .core import PT, CuestOptions, CuestSession, factorize, make_basis
from .ecp import use_ecp_for

from terachem_util.basis import BasisInfo, BasisSpec, BasisSpecLike
from terachem_util.classical import nn_repulsion, nn_repulsion_grad
from terachem_util.integral import Integrals, IntOptions, IntegralBase, stack_layers
from terachem_util.integral.intbox import _xyz_q, _resolve_omega
from terachem_util.linalg import canonical_orthogonalize
from terachem_util.system import PeriodicSystem, System
from terachem_util.typing import NDArrayf64

from attrs import define, evolve, field
import cuest.bindings as ce
import cupy as cp
import numpy as np

from contextlib import contextmanager, ExitStack
from collections.abc import Iterator, Sequence
from functools import cached_property
from itertools import product
from typing import Any, Self


DF = ce.CuestDFIntPlanParametersAttributes
EX = ce.CuestDFSymmetricExchangeComputeParametersAttributes
NX = ce.CuestDFNonsymmetricExchangeComputeParametersAttributes


def use_integral_for(cuest: CuestOptions | None = None) -> IntegralBase:
    cuest = cuest or CuestOptions()

    @contextmanager
    def _use_integral(
        system: System, basis: BasisSpecLike, opts: IntOptions | None = None
    ) -> Iterator[Integrals]:
        if isinstance(system, PeriodicSystem):
            raise NotImplementedError("cuEST: periodic systems not implemented")
        basis = BasisSpec.of(basis)
        assert basis.aux is not None, "cuEST requires an auxiliary basis"
        bi = BasisInfo.from_basis_file(basis.name, system.atm_names)
        aux_bi = BasisInfo.from_basis_file(
            basis.aux, system.atm_names, cuest.aux_max_angmom
        )
        assert len(bi.shells_by_angmom) <= 4, "cuEST AO mapping supports s through f"
        intw = Integrals(opts or IntOptions(), system, bi, aux_bi)
        with ExitStack() as stack, cp.cuda.Stream.null:
            session = CuestSession.open(stack, system, bi, cuest)
            w = CuestIntegralWrapper.create(session, intw)
            intw = evolve(
                intw,
                nn_repulsion=session.on_device(w.nn_repulsion),
                nn_repulsion_grad=session.on_device(w.nn_repulsion_grad),
                compute_overlap=session.on_device(w.compute_overlap),
                overlap_grad=session.on_device(w.overlap_grad),
                build_hcore=session.on_device(w.build_hcore),
                hcore_grad=session.on_device(w.hcore_grad),
                onee_v=session.on_device(w.onee_v),
                onee_v_grad=session.on_device(w.onee_v_grad),
                j_fock=session.on_device(w.j_fock),
                j_grad=session.on_device(w.j_grad),
                k_fock=session.on_device(w.k_fock),
                k_fock_mo=session.on_device(w.k_fock_mo),
                k_grad=session.on_device(w.k_grad),
                k_grad_mo=session.on_device(w.k_grad_mo),
            )
            layers = [use_ecp_for(session)] if bi.has_ecp else []
            with stack_layers(intw, *layers) as intw:
                yield intw

    return _use_integral


use_integral = use_integral_for()


@define
class CuestIntegralWrapper:
    session: CuestSession
    system: System
    bi: BasisInfo
    opts: IntOptions
    aux_basis: ce.cuestAOBasisHandle
    pairlist: ce.cuestAOPairListHandle
    _df_plans: dict[float, ce.cuestDFIntPlanHandle] = field(factory=dict)

    @classmethod
    def create(cls, session: CuestSession, intw: Integrals) -> Self:
        assert intw.aux_bi is not None, "auxiliary basis is required"
        s = session
        aux_basis = make_basis(s.handle, s.stack, s.natoms, intw.aux_bi, True)
        out = ce.cuestAOPairListHandle()
        with api.parameters(PT.CUEST_AOPAIRLIST_PARAMETERS) as p:
            pairlist = api.create(
                s.stack,
                ce.cuestAOPairListCreateWorkspaceQuery,
                ce.cuestAOPairListCreate,
                ce.cuestAOPairListDestroy,
                out,
                handle=s.handle,
                basis=s.basis,
                numAtoms=s.natoms,
                xyz=intw.system.geometry.ravel(),
                thresholdPQ=intw.opts.pq_thre,
                parameters=p,
                outPairList=out,
            )
        return cls(s, intw.system, intw.bi, intw.opts, aux_basis, pairlist)

    @cached_property
    def oe_plan(self) -> ce.cuestOEIntPlanHandle:
        out = ce.cuestOEIntPlanHandle()
        with api.parameters(PT.CUEST_OEINTPLAN_PARAMETERS) as p:
            return api.create(
                self.session.stack,
                ce.cuestOEIntPlanCreateWorkspaceQuery,
                ce.cuestOEIntPlanCreate,
                ce.cuestOEIntPlanDestroy,
                out,
                handle=self.session.handle,
                basis=self.session.basis,
                pairList=self.pairlist,
                parameters=p,
                outPlan=out,
            )

    def _get_df_plan(self, omega: float) -> ce.cuestDFIntPlanHandle:
        if omega in self._df_plans:
            return self._df_plans[omega]
        # fmt: off
        attrs = [
            (DF.CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, ce.data_double, self.session.cuest.fitting_cutoff),
            (DF.CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION, ce.data_double, float(omega == 0)),
            (DF.CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, ce.data_double, float(omega != 0)),
            (DF.CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, ce.data_double, omega),
        ]
        # fmt: on
        out = ce.cuestDFIntPlanHandle()
        with api.parameters(PT.CUEST_DFINTPLAN_PARAMETERS, attrs) as p:
            self._df_plans[omega] = api.create(
                self.session.stack,
                ce.cuestDFIntPlanCreateWorkspaceQuery,
                ce.cuestDFIntPlanCreate,
                ce.cuestDFIntPlanDestroy,
                out,
                handle=self.session.handle,
                primaryBasis=self.session.basis,
                auxiliaryBasis=self.aux_basis,
                pairList=self.pairlist,
                parameters=p,
                outPlan=out,
            )
        return self._df_plans[omega]

    def nn_repulsion(
        self, scale_full_range: float = 1.0, scale_long_range: float = 0.0
    ) -> float:
        return nn_repulsion(*_xyz_q(self.system, self.bi))

    def nn_repulsion_grad(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None:
        nn_repulsion_grad(*_xyz_q(self.system, self.bi), grad)

    def compute_overlap(self) -> tuple[NDArrayf64, NDArrayf64]:
        s = self.session.operator()
        self.session.compute(
            PT.CUEST_OVERLAPCOMPUTE_PARAMETERS,
            ce.cuestOverlapComputeWorkspaceQuery,
            ce.cuestOverlapCompute,
            self.oe_plan,
            outSMatrix=s,
        )
        s = self.session.from_cuest(s)
        return s, canonical_orthogonalize(s, self.opts.xtol)

    def overlap_grad(self, w: NDArrayf64, grad: NDArrayf64) -> None:
        g = self.session.gradient()
        self.session.compute(
            PT.CUEST_OVERLAPDERIVATIVECOMPUTE_PARAMETERS,
            ce.cuestOverlapDerivativeComputeWorkspaceQuery,
            ce.cuestOverlapDerivativeCompute,
            self.oe_plan,
            densityMatrix=self.session.to_cuest(w),
            outGradient=g,
        )
        grad += cp.asnumpy(g)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> NDArrayf64:
        t = self.session.operator()
        self.session.compute(
            PT.CUEST_KINETICCOMPUTE_PARAMETERS,
            ce.cuestKineticComputeWorkspaceQuery,
            ce.cuestKineticCompute,
            self.oe_plan,
            outTMatrix=t,
        )
        h = self.session.from_cuest(t)
        xyzq = np.c_[*_xyz_q(self.system, self.bi)]
        self.onee_v(xyzq, h, scale_full_range, scale_long_range, omega)
        return h

    def hcore_grad(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        g = self.session.gradient()
        self.session.compute(
            PT.CUEST_KINETICDERIVATIVECOMPUTE_PARAMETERS,
            ce.cuestKineticDerivativeComputeWorkspaceQuery,
            ce.cuestKineticDerivativeCompute,
            self.oe_plan,
            densityMatrix=self.session.to_cuest(density),
            outGradient=g,
        )
        grad += cp.asnumpy(g)
        xyzq = np.c_[*_xyz_q(self.system, self.bi)]
        self.onee_v_grad(
            xyzq, density, grad, ptgrad, scale_full_range, scale_long_range, omega
        )

    def onee_v(
        self,
        xyzq: NDArrayf64,
        hcore: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        if scale_long_range:
            raise NotImplementedError("cuEST: long-range potential not implemented")
        assert xyzq.ndim == 2 and xyzq.shape[1] == 4
        if not scale_full_range or len(xyzq) == 0:
            return
        v = self.session.operator()
        self.session.compute(
            PT.CUEST_POTENTIALCOMPUTE_PARAMETERS,
            ce.cuestPotentialComputeWorkspaceQuery,
            ce.cuestPotentialCompute,
            self.oe_plan,
            **_charges(xyzq),
            outVMatrix=v,
        )
        hcore += scale_full_range * self.session.from_cuest(v)

    def onee_v_grad(
        self,
        xyzq: NDArrayf64,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        if scale_long_range:
            raise NotImplementedError("cuEST: long-range potential not implemented")
        assert xyzq.ndim == 2 and xyzq.shape[1] == 4
        if not scale_full_range or len(xyzq) == 0:
            return
        g, pg = self.session.gradient(), self.session.gradient(len(xyzq))
        self.session.compute(
            PT.CUEST_POTENTIALDERIVATIVECOMPUTE_PARAMETERS,
            ce.cuestPotentialDerivativeComputeWorkspaceQuery,
            ce.cuestPotentialDerivativeCompute,
            self.oe_plan,
            **_charges(xyzq),
            densityMatrix=self.session.to_cuest(density),
            outBasisGradient=g,
            outChargeGradient=pg,
        )
        grad += scale_full_range * cp.asnumpy(g)
        ptgrad += scale_full_range * cp.asnumpy(pg)

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        if scale_long_range:
            raise NotImplementedError("cuEST: long-range J not implemented")
        assert density.shape == fock.shape == (self.bi.nao_cart,) * 2
        if not scale_full_range:
            return
        j = self.session.operator()
        self.session.compute(
            PT.CUEST_DFCOULOMBCOMPUTE_PARAMETERS,
            ce.cuestDFCoulombComputeWorkspaceQuery,
            ce.cuestDFCoulombCompute,
            self._get_df_plan(0.0),
            densityMatrix=self.session.to_cuest(density),
            outCoulombMatrix=j,
        )
        fock += scale_full_range * self.session.from_cuest(j)

    def j_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        if scale_long_range:
            raise NotImplementedError("cuEST: long-range J not implemented")
        for sign, d in _polarize(density_left, density_right):
            self._df_grad(0.0, grad, j_scale=0.5 * sign * scale_full_range, density=d)

    def k_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
        *,
        symmetric_density: bool = True,
    ) -> None:
        fr, lr, tol = (
            scale_full_range,
            scale_long_range,
            self.session.cuest.density_rank_tol,
        )
        if symmetric_density:
            for sign, c in factorize(density, tol):
                g = c.T
                self.k_fock_mo(g, g, fock, sign * fr, sign * lr, omega)
        else:
            u, s, vt = np.linalg.svd(density)
            keep = s > tol
            root = np.sqrt(s[keep])
            self.k_fock_mo(u[:, keep] * root, vt[keep].T * root, fock, fr, lr, omega)

    def k_fock_mo(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        if orbitals_left.shape[1] == 0:
            return
        c1 = self.session.orbitals_to_cuest(orbitals_left.T)
        if orbitals_right is orbitals_left:
            c2 = c1
        else:
            c2 = self.session.orbitals_to_cuest(orbitals_right.T)
        k = cp.zeros((self.bi.nao_cart,) * 2, dtype=cp.float64)
        for w, scale in self._k_terms(scale_full_range, scale_long_range, omega):
            k += scale * self._df_k_fock(w, c1, c2)
        fock += self.session.from_cuest(k)

    def _df_k_fock(
        self, omega: float, left: cp.ndarray, right: cp.ndarray
    ) -> cp.ndarray:
        out = self.session.operator()
        if left is right:
            ptype = PT.CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS
            query = ce.cuestDFSymmetricExchangeComputeWorkspaceQuery
            run = ce.cuestDFSymmetricExchangeCompute
            slices = EX.CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT
            moduli = EX.CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT
            io = dict(coefficientMatrix=left, outExchangeMatrix=out)
        else:
            ptype = PT.CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS
            query = ce.cuestDFNonsymmetricExchangeComputeWorkspaceQuery
            run = ce.cuestDFNonsymmetricExchangeCompute
            slices = NX.CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT
            moduli = (
                NX.CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT
            )
            io = dict(
                numCoefficientMatrices=1,
                leftCoefficientMatrix=left,
                rightCoefficientMatrices=right,
                outExchangeMatrices=out,
            )
        attrs = [
            (slices, ce.data_uint64_t, self.session.cuest.int8_slice_count),
            (moduli, ce.data_uint64_t, self.session.cuest.int8_modulus_count),
        ]
        self.session.compute(
            ptype,
            query,
            run,
            self._get_df_plan(omega),
            attrs,
            variableBufferSize=self.session.buffer.ctypes.data,
            numOccupied=len(left),
            **io,
        )
        return out

    def k_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        symmetric: bool,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        if not symmetric:
            raise NotImplementedError("cuEST: nonsymmetric K gradient not implemented")
        fr, lr, tol = (
            scale_full_range,
            scale_long_range,
            self.session.cuest.density_rank_tol,
        )
        for sign, d in _polarize(density_left, density_right):
            factors = [c for _, c in factorize(d, tol)]
            self._k_grad_factors(factors, grad, sign * fr, sign * lr, omega)

    def k_grad_mo(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        c1, c2 = orbitals_left, orbitals_right
        if c1.shape[1] == 0:
            return
        if c1 is c2:
            factors = [c1.T]
        else:
            # D = c1 c2ᵀ = Q m Qᵀ over an orthonormal basis Q of [c1 c2].
            q = np.linalg.qr(np.hstack([c1, c2]))[0]
            m = (q.T @ c1) @ (q.T @ c2).T
            if not np.allclose(m, m.T):
                raise NotImplementedError(
                    "cuEST: nonsymmetric K gradient not implemented"
                )
            tol = self.session.cuest.density_rank_tol
            factors = [c @ q.T for _, c in factorize(0.5 * (m + m.T), tol)]
        self._k_grad_factors(factors, grad, scale_full_range, scale_long_range, omega)

    def _k_grad_factors(
        self,
        factors: list[NDArrayf64],
        grad: NDArrayf64,
        scale_full_range: float,
        scale_long_range: float,
        omega: float,
    ) -> None:
        """grad += d/dR D K(D) for D = P - M, given the nonempty factors of P, M."""
        if not factors:
            return
        # For D = P - M: D K D = 2 (P K P + M K M) - (P + M) K (P + M).
        terms = [(1.0, factors)]
        if len(factors) == 2:
            terms = [(2.0, factors), (-1.0, [np.concatenate(factors)])]
        ranges = self._k_terms(scale_full_range, scale_long_range, omega)
        for (w, s), (scale, fs) in product(ranges, terms):
            self._df_grad(w, grad, k_scale=0.5 * s * scale, factors=fs)

    def _df_grad(
        self,
        omega: float,
        grad: NDArrayf64,
        *,
        j_scale: float = 0.0,
        density: NDArrayf64 | None = None,
        k_scale: float = 0.0,
        factors: Sequence[NDArrayf64] = (),
    ) -> None:
        """grad += d/dR [j_scale · D J(D) + k_scale · Σ_N D_N K(D_N)], D_N = F_Nᵀ F_N."""
        if not j_scale and not k_scale:
            return
        n = self.bi.nao_cart
        d = cp.zeros((n, n)) if density is None else self.session.to_cuest(density)
        c = [self.session.aomap.orbitals_to_cuest(f) for f in factors]
        g = self.session.gradient()
        self.session.compute(
            PT.CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS,
            ce.cuestDFSymmetricDerivativeComputeWorkspaceQuery,
            ce.cuestDFSymmetricDerivativeCompute,
            self._get_df_plan(omega),
            variableBufferSize=self.session.buffer.ctypes.data,
            densityScale=j_scale,
            densityMatrix=d,
            coefficientScale=k_scale,
            numCoefficientMatrices=len(c),
            numOccupied=[len(f) for f in c],
            coefficientMatrices=cp.asarray(np.concatenate(c)) if c else ce.Pointer(0),
            outGradient=g,
        )
        grad += cp.asnumpy(g)

    def _k_terms(
        self, scale_full_range: float, scale_long_range: float, omega: float
    ) -> list[tuple[float, float]]:
        """(omega, scale) pairs over the unit full-range and long-range DF plans."""
        omega = _resolve_omega(self.opts, omega)
        terms = [(0.0, scale_full_range)]
        if omega:
            terms.append((omega, scale_long_range))
        return [(w, scale) for w, scale in terms if scale]


def _charges(xyzq: NDArrayf64) -> dict[str, Any]:
    """cuEST point charges."""
    return dict(
        numCharges=len(xyzq),
        xyz=cp.asarray(xyzq[:, :3], dtype=cp.float64, order="C"),
        # opposite sign convention
        q=cp.asarray(-xyzq[:, 3], dtype=cp.float64),
    )


def _polarize(left: NDArrayf64, right: NDArrayf64) -> list[tuple[float, NDArrayf64]]:
    """Signed symmetric densities whose quadratic forms sum to the bilinear form."""
    if left is right:
        return [(1.0, 0.5 * (left + left.T))]
    s, d = left + right, left - right
    return [(0.25, 0.5 * (s + s.T)), (-0.25, 0.5 * (d + d.T))]

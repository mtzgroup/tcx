from . import api
from .core import PT, CuestSession

from terachem_util.basis import BasisInfo
from terachem_util.integral import Integrals, IntegralLayer
from terachem_util.integral.protocol import BuildHCore, HCoreGrad
from terachem_util.system import System
from terachem_util.typing import NDArrayf64

from attrs import evolve, frozen
import cupy as cp
import cuest.bindings as ce

from contextlib import contextmanager, ExitStack
from collections.abc import Iterator


EP = ce.CuestECPIntPlanParametersAttributes


def use_ecp_for(session: CuestSession) -> IntegralLayer:

    @contextmanager
    def _use_ecp(intw: Integrals) -> Iterator[Integrals]:
        with ExitStack() as stack:
            plan = make_ecp_plan(session, stack, intw.system, intw.bi)
            w = CuestECPWrapper(session, plan, intw.build_hcore, intw.hcore_grad)
            yield evolve(intw, build_hcore=w.build_hcore, hcore_grad=w.hcore_grad)

    return _use_ecp


@frozen
class CuestECPWrapper:
    session: CuestSession
    plan: ce.cuestECPIntPlanHandle
    _build_hcore: BuildHCore
    _hcore_grad: HCoreGrad

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> NDArrayf64:
        h = self._build_hcore(scale_full_range, scale_long_range, omega)
        if not scale_full_range:
            return h
        h += self.session.on_device(self.ecp_core)(scale_full_range)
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
        self._hcore_grad(
            density, grad, ptgrad, scale_full_range, scale_long_range, omega
        )
        if not scale_full_range:
            return
        grad += self.session.on_device(self.ecp_grad)(density, scale_full_range)

    def ecp_core(self, scale: float = 1.0) -> NDArrayf64:
        s = self.session
        v = s.operator()
        s.compute(
            PT.CUEST_ECPCOMPUTE_PARAMETERS,
            ce.cuestECPComputeWorkspaceQuery,
            ce.cuestECPCompute,
            self.plan,
            variableBufferSize=s.buffer.ctypes.data,
            outECPMatrix=v,
        )
        return scale * s.from_cuest(v)

    def ecp_grad(self, density: NDArrayf64, scale: float = 1.0) -> NDArrayf64:
        s = self.session
        g = s.gradient()
        s.compute(
            PT.CUEST_ECPDERIVATIVECOMPUTE_PARAMETERS,
            ce.cuestECPDerivativeComputeWorkspaceQuery,
            ce.cuestECPDerivativeCompute,
            self.plan,
            variableBufferSize=s.buffer.ctypes.data,
            densityMatrix=s.to_cuest(density),
            outGradient=g,
        )
        return scale * cp.asnumpy(g)


def make_ecp_plan(
    session: CuestSession, stack: ExitStack, system: System, bi: BasisInfo
) -> ce.cuestECPIntPlanHandle:
    handle, cuest = session.handle, session.cuest
    present = [(i, e) for i, e in enumerate(bi.ecp) if e is not None]
    assert present, "no ECP atoms in basis"
    atoms: list[ce.cuestECPAtomHandle] = []
    with (
        api.parameters(PT.CUEST_ECPSHELL_PARAMETERS) as ps,
        api.parameters(PT.CUEST_ECPATOM_PARAMETERS) as pa,
    ):
        for _, atom_ecp in present:
            # Indexed by angular momentum; the local channel is the top shell.
            shells = [ce.cuestECPShellHandle() for _ in atom_ecp.blocks]
            for blk in atom_ecp.blocks:
                shell = shells[blk.angl]
                api.call(
                    ce.cuestECPShellCreate,
                    handle=handle,
                    L=blk.angl,
                    numPrimitive=len(blk.powers),
                    radialPowers=blk.powers.tolist(),
                    coefficients=blk.coeffs.tolist(),
                    exponents=blk.exps.tolist(),
                    parameters=ps,
                    outECPShell=shell,
                )
                stack.callback(
                    lambda s=shell: api.call(ce.cuestECPShellDestroy, handle=s)
                )
            atom = ce.cuestECPAtomHandle()
            api.call(
                ce.cuestECPAtomCreate,
                handle=handle,
                numElectrons=atom_ecp.n_core,
                numShells=atom_ecp.max_l,
                shells=shells[:-1],
                topShell=shells[-1],
                parameters=pa,
                outECPAtom=atom,
            )
            stack.callback(lambda a=atom: api.call(ce.cuestECPAtomDestroy, handle=a))
            atoms.append(atom)
    # fmt: off
    attrs = [
        (EP.CUEST_ECPINTPLAN_PARAMETERS_RADIAL_NUM_POINT, ce.data_uint64_t, cuest.ecp_radial_points),
        (EP.CUEST_ECPINTPLAN_PARAMETERS_SPHERICAL_NUM_POINT, ce.data_uint64_t, cuest.ecp_spherical_points),
    ]
    # fmt: on
    out = ce.cuestECPIntPlanHandle()
    with api.parameters(PT.CUEST_ECPINTPLAN_PARAMETERS, attrs) as p:
        return api.create(
            stack,
            ce.cuestECPIntPlanCreateWorkspaceQuery,
            ce.cuestECPIntPlanCreate,
            ce.cuestECPIntPlanDestroy,
            out,
            handle=handle,
            basis=session.basis,
            xyz=system.geometry.ravel(),
            numECPAtoms=len(present),
            activeIndices=[i for i, _ in present],
            activeAtoms=atoms,
            parameters=p,
            outPlan=out,
        )

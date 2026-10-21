"""Many-body dispersion as an SCF external method."""

from tc.scf.hook import Ref
from tc.scf.protocol import SCFMethod, PreSCFData, SCFResult, DFTLike, is_dft
from tc.scf.dft import uks
from tc.scf.converger import SOSCF
from tc.guess.sad import atomic_density
from terachem_util.system import System, PeriodicSystem
from terachem_util.basis import BasisSpec
from terachem_util.integral import IntWrapper, IntegralBase
from terachem_util.typing import NDArrayf64, FockLike

from pymbd.fortran import MBDGeom
from pymbd.pymbd import from_volumes
from attrs import define, field, evolve
import numpy as np

from typing import Any

# MBD@rsSCS range-separation parameter beta
# https://doi.org/10.1063/1.4865104
_BETA_RSSCS: dict[str, float] = {
    "b97": 0.50,
    "revpbe": 0.54,
    "tpss": 0.56,
    "bp86": 0.64,
    "pbe": 0.83,
    "pbe0": 0.85,
    "hse": 0.85,
    "svwn": 1.19,
}


@define
class MBD:
    """Many-body dispersion (MBD@rsSCS) with Hirshfeld volume rescaling.

    MBD is an SCF external method::

        mbd = MBD("pbe")
        scf = SCF(..., external_methods=[mbd])
        with scf.session() as s:
            energy = s.energy()
            gradient = s.gradient()

    Unlike DFT-D3/D4 it depends on the converged density (through the Hirshfeld
    volume ratios). The volume ratios are evaluated on the SCF's own DFT grid. The
    reference is a spherically averaged Kohn--Sham atom in the molecular basis with
    the same functional.

    Periodic input uses the reciprocal-space MBD of libMBD and requires an explicit
    ``k_grid``. The promolecule density is the lattice sum from the periodic
    collocation, and Hirshfeld volumes use minimum-image distances.

    The gradient is libMBD's analytic derivative at fixed vdW parameters; it omits
    the geometry response of the Hirshfeld volumes, so forces are not exactly
    conservative. The periodic lattice (stress) gradient is discarded.
    """

    method: str
    beta: float | None = None
    k_grid: tuple[int, int, int] | None = None
    _free: dict[str, NDArrayf64] = field(init=False, factory=dict)
    _intw: IntWrapper | None = field(init=False, default=None)
    _result: tuple[float, NDArrayf64, NDArrayf64] | None = field(
        init=False, default=None
    )

    def __attrs_post_init__(self) -> None:
        if self.beta is None:
            try:
                self.beta = _BETA_RSSCS[self.method.lower()]
            except KeyError:
                raise ValueError(
                    f"No tabulated MBD@rsSCS beta for functional {self.method!r}; "
                    "pass beta=... explicitly"
                ) from None

    @property
    def energy(self) -> float:
        assert self._result is not None, "run an SCF session first"
        return self._result[0]

    @property
    def gradient(self) -> NDArrayf64:
        assert self._result is not None, "run an SCF session first"
        return self._result[1]

    @property
    def ratios(self) -> NDArrayf64:
        """Hirshfeld volume ratios V_eff / V_free per atom."""
        assert self._result is not None, "run an SCF session first"
        return self._result[2]

    def _hook_scf_prepare(
        self,
        mol: System,
        basis: BasisSpec,
        method: SCFMethod[Any, Any],
        integral_base: IntegralBase,
    ) -> None:
        if isinstance(mol, PeriodicSystem) and self.k_grid is None:
            raise ValueError("periodic MBD requires an explicit k_grid=(n1, n2, n3)")
        assert is_dft(method)
        self._free = {
            a: _free_atom_density(a, basis, method, self.method, integral_base)
            for a in set(mol.atm_names)
        }

    def _hook_scf_postcore(self, intw: IntWrapper, pre: PreSCFData) -> None:
        self._intw = intw

    def _hook_scf_postrun(self, r_ref: Ref[SCFResult]) -> None:
        r = r_ref.value
        self._result = self._evaluate(r.den)
        r_ref.value = evolve(r, energy=r.energy + self._result[0])

    def _hook_gradient_postrun[FockT: FockLike](
        self,
        method: SCFMethod[FockT, Any],
        intw: IntWrapper,
        den: FockT,
        grad: NDArrayf64,
    ) -> None:
        assert self._result is not None
        grad[...] += self._result[1]

    def _evaluate(self, den: FockLike) -> tuple[float, NDArrayf64, NDArrayf64]:
        assert self._intw is not None and self.beta is not None
        mol = self._intw.system
        den_tot = den if isinstance(den, np.ndarray) else den[0] + den[1]
        ratios = _volume_ratios(self._intw, den_tot, self._free)
        alpha_0, c6, r_vdw = from_volumes(list(mol.atm_names), ratios)
        if isinstance(mol, PeriodicSystem):
            mbd = MBDGeom(mol.geometry, lattice=mol.lattice, k_grid=self.k_grid)
        else:
            mbd = MBDGeom(mol.geometry)
        e, g, *_ = mbd.mbd_energy(alpha_0, c6, r_vdw, beta=self.beta, force=True)  # type: ignore
        return float(e), np.asarray(g), ratios  # type: ignore


def _volume_ratios(
    intw: IntWrapper, den_tot: NDArrayf64, den_free: dict[str, NDArrayf64]
) -> NDArrayf64:
    mol, bi = intw.system, intw.bi
    if bi.has_ecp:
        raise ValueError("ECP basis is not supported by MBD Hirshfeld volume")
    grid = intw.grid
    assert grid is not None, "MBD Hirshfeld volume requires an XC grid"
    lattice = mol.lattice if isinstance(mol, PeriodicSystem) else None

    ngrid = grid.num_grids
    point_xyz = np.empty((ngrid, 3))
    grid.get_grid(point_xyz, np.empty(ngrid))

    rho = np.zeros(ngrid)
    grid.collocate_o0(den_tot, rho)
    natoms, nao = len(mol.atm_names), bi.nao_cart
    rho_free = np.zeros((natoms, ngrid))
    for a, name in enumerate(mol.atm_names):
        cols = np.concatenate(bi.ranges_atom_cart[a])
        d_a = np.zeros((nao, nao))
        d_a[np.ix_(cols, cols)] = den_free[name]
        grid.collocate_o0(d_a, rho_free[a])
    np.clip(rho_free, 0.0, None, out=rho_free)
    rho_promol = np.maximum(rho_free.sum(axis=0), 1e-30)

    ratios = np.empty(natoms)
    for a in range(natoms):
        r3 = _min_image_norm(point_xyz - mol.geometry[a], lattice) ** 3
        w = rho_free[a] / rho_promol  # Hirshfeld weight
        v_eff = grid.integrate(w * r3 * rho)
        v_free = grid.integrate(r3 * rho_free[a])
        ratios[a] = v_eff / v_free
    return ratios


_FREE_ATOM_DENSITY_CACHE: dict[
    tuple[str, BasisSpec, str, IntegralBase], NDArrayf64
] = {}


def _free_atom_density(
    element: str,
    basis: BasisSpec,
    method: DFTLike,
    method_name: str,
    integral_base: IntegralBase,
) -> NDArrayf64:
    cache_key = (element, basis, method_name, integral_base)
    if cache_key in _FREE_ATOM_DENSITY_CACHE:
        return _FREE_ATOM_DENSITY_CACHE[cache_key]
    da, db = atomic_density(
        element,
        basis,
        uks(method.functional),
        integral_base,
        converger=SOSCF(),
    )
    dm = da + db
    _FREE_ATOM_DENSITY_CACHE[cache_key] = dm
    return dm


def _min_image_norm(d: NDArrayf64, lattice: NDArrayf64 | None) -> NDArrayf64:
    if lattice is not None:
        frac = d @ np.linalg.inv(lattice)
        d = (frac - np.round(frac)) @ lattice
    return np.linalg.norm(d, axis=1)

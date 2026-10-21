"""Hydrogen link atoms for QM/MM covalent boundaries."""

from terachem_util.units import Bohr
from terachem_util.typing import NDArrayf64

from attrs import define
import numpy as np

# Link-atom bond length: a fixed 1.09 Angstrom (a typical C--H distance).
DL_QM_ANG: float = 1.09
DL_QM_BOHR: float = DL_QM_ANG / Bohr


@define
class LinkAtom:
    """One QM/MM covalent boundary, capped by a hydrogen.

    ``qm_host`` indexes the QM host into the real-QM block of the QM ``System``
    (the anchor atom the cap is bonded to); ``mm_host`` indexes the MM host into
    the MM frame (``PointCharge.geometry`` / ``mm_indices``, which sets the cap's
    direction only).
    """

    qm_host: int
    mm_host: int


def place_link_atom(q: NDArrayf64, m: NDArrayf64, d: float = DL_QM_BOHR) -> NDArrayf64:
    """Cap position ``L = q + d*(m - q)/|m - q|``: distance ``d`` from ``q`` toward ``m``."""
    diff = m - q
    return q + d * diff / np.linalg.norm(diff)


def redistribute_link_force(
    f_cap: NDArrayf64, q: NDArrayf64, m: NDArrayf64, d: float = DL_QM_BOHR
) -> tuple[NDArrayf64, NDArrayf64]:
    """Project a cap-atom gradient onto its QM host and MM host.

    With ``D = m - q``, ``r = |D|`` and the cap gradient ``f_cap``, this applies the
    transpose of the placement Jacobian::

        f_q = (1 - d/r) * f_cap + (d/r**3) * D * (f_cap . D)
        f_m =     (d/r) * f_cap - (d/r**3) * D * (f_cap . D)

    so ``f_q + f_m == f_cap`` (total gradient is conserved).
    """
    diff = m - q
    r = np.linalg.norm(diff)
    proj = (d / r**3) * diff * float(f_cap @ diff)
    f_q = (1.0 - d / r) * f_cap + proj
    f_m = (d / r) * f_cap - proj
    return f_q, f_m

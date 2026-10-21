"""Dual transformations of operators and densities between AO conventions."""

from terachem_util.basis import BasisInfo, CARTESIAN_POWERS
from terachem_util.typing import NDArrayf64, NDArrayInt

from attrs import frozen
import numpy as np

from math import prod, sqrt
from typing import Self


def _tc_to_cuest(angmom: int) -> tuple[NDArrayInt, NDArrayf64]:
    cu = [
        (x, y, angmom - x - y)
        for x in range(angmom, -1, -1)
        for y in range(angmom - x, -1, -1)
    ]
    tc = CARTESIAN_POWERS[angmom]
    perm = np.array([cu.index(p) for p in tc], dtype=np.intp)
    scale = np.array([1 / sqrt(prod(prod(range(1, 2 * n, 2)) for n in p)) for p in tc])
    return perm, scale


_CART_REMAP = {len(powers): _tc_to_cuest(l) for l, powers in CARTESIAN_POWERS.items()}


@frozen
class AOMap:
    perm: NDArrayInt
    scale: NDArrayf64

    @classmethod
    def from_basis(cls, bi: BasisInfo) -> Self:
        perm = np.empty(bi.nao_cart, dtype=np.intp)
        scale = np.empty(bi.nao_cart)
        offset = 0
        for ranges in bi.ranges_atom_cart:
            for indices in ranges:
                shell_perm, shell_scale = _CART_REMAP[len(indices)]
                perm[indices] = offset + shell_perm
                scale[indices] = shell_scale
                offset += len(indices)
        return cls(perm, scale)

    def from_cuest(self, operator: NDArrayf64) -> NDArrayf64:
        return self.scale[:, None] * operator[np.ix_(self.perm, self.perm)] * self.scale

    def to_cuest(self, density: NDArrayf64) -> NDArrayf64:
        out = np.empty(density.shape)
        out[np.ix_(self.perm, self.perm)] = self.scale[:, None] * density * self.scale
        return out

    def orbitals_to_cuest(self, orbitals: NDArrayf64) -> NDArrayf64:
        out = np.empty(orbitals.shape)
        out[:, self.perm] = orbitals * self.scale
        return out

from .fields import Vec3
from terachem_util.typing import NDArrayf64

import numpy as np

from typing import ClassVar, Protocol


class SpinConvention(Protocol):
    density_scale: ClassVar[float]

    @staticmethod
    def pack(channels: list[NDArrayf64]) -> NDArrayf64: ...
    @staticmethod
    def pack_sigma(grads: list[Vec3]) -> NDArrayf64: ...
    @staticmethod
    def unpack_grad(vsigma: NDArrayf64, grads: list[Vec3]) -> list[Vec3]: ...


def unpack(stacked: NDArrayf64) -> list[NDArrayf64]:
    return list(np.unstack(stacked, axis=1))


class Restricted:
    """Restricted (spin-unpolarized) convention.

    The engine passes the one-spin density ``den * 0.5``, so collocation yields
    ``rho_s``. LibXC is fed the total ``rho = 2 rho_s`` and ``sigma = 4 |grad rho_s|^2``;
    the gradient potential carries the matching ``4 vsigma`` chain-rule factor.
    The meta-GGA fields scale like ``rho`` (``lapl = 2 lapl_s``, ``tau = 2 tau_s``) and
    ``vlapl``/``vtau`` pass through with no chain-rule factor, matching ``vrho``.
    """

    density_scale: ClassVar[float] = 2.0

    @staticmethod
    def pack(channels: list[NDArrayf64]) -> NDArrayf64:
        return 2.0 * channels[0][:, None]

    @staticmethod
    def pack_sigma(grads: list[Vec3]) -> NDArrayf64:
        gx, gy, gz = grads[0]
        return 4.0 * (gx**2 + gy**2 + gz**2)[:, None]

    @staticmethod
    def unpack_grad(vsigma: NDArrayf64, grads: list[Vec3]) -> list[Vec3]:
        vs = 4.0 * vsigma[:, 0]
        gx, gy, gz = grads[0]
        return [(vs * gx, vs * gy, vs * gz)]


class Unrestricted:
    """Unrestricted convention: real per-spin densities.

    LibXC is fed ``rho = (n, 2)`` and ``sigma = (n, 3) = [saa, sab, sbb]``, and each
    spin's gradient potential mixes both channels through the cross term ``sab``.
    The meta-GGA fields ``lapl`` and ``tau`` are likewise real per-spin ``(n, 2)`` arrays,
    and ``vlapl``/``vtau`` are per-spin with no cross-channel mixing.
    """

    density_scale: ClassVar[float] = 1.0

    @staticmethod
    def pack(channels: list[NDArrayf64]) -> NDArrayf64:
        return np.stack(channels, axis=1)

    @staticmethod
    def pack_sigma(grads: list[Vec3]) -> NDArrayf64:
        (gax, gay, gaz), (gbx, gby, gbz) = grads
        saa = gax**2 + gay**2 + gaz**2
        sab = gax * gbx + gay * gby + gaz * gbz
        sbb = gbx**2 + gby**2 + gbz**2
        return np.stack([saa, sab, sbb], axis=1)

    @staticmethod
    def unpack_grad(vsigma: NDArrayf64, grads: list[Vec3]) -> list[Vec3]:
        saa, sab, sbb = unpack(vsigma)
        (gax, gay, gaz), (gbx, gby, gbz) = grads
        va = (
            2 * saa * gax + sab * gbx,
            2 * saa * gay + sab * gby,
            2 * saa * gaz + sab * gbz,
        )
        vb = (
            2 * sbb * gbx + sab * gax,
            2 * sbb * gby + sab * gay,
            2 * sbb * gbz + sab * gaz,
        )
        return [va, vb]

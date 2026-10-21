from terachem_util.typing import NDArrayf64

from attrs import define

type Vec3 = tuple[NDArrayf64, NDArrayf64, NDArrayf64]


@define
class LDAFields:
    rho: NDArrayf64


@define
class GGAFields(LDAFields):
    grad: Vec3


@define
class MGGAFields(GGAFields):
    lapl: NDArrayf64
    tau: NDArrayf64

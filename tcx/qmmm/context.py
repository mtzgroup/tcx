"""OpenMM evaluator-context construction."""

import openmm

_GPU_PLATFORMS = ("CUDA", "OpenCL")


def make_context(
    system: openmm.System,
    platform: str = "Reference",
    properties: dict[str, str] | None = None,
) -> openmm.Context:
    """Build an OpenMM evaluator ``Context`` on the named platform.

    Parameters
    ----------
    system:
        The (already-masked) OpenMM ``System``.
    platform:
        Platform name: ``"Reference"`` (default, double precision, deterministic),
        ``"CPU"``, ``"CUDA"``, or ``"OpenCL"``.
    properties:
        Optional platform properties (e.g. ``{"DeviceIndex": "0"}``). On GPU
        platforms ``"Precision"`` defaults to ``"double"`` unless overridden.
    """
    plat = openmm.Platform.getPlatformByName(platform)
    props = {k: str(v) for k, v in (properties or {}).items()}
    # GPU platforms whose "Precision" defaults to "double" for reference-quality forces.
    if platform in _GPU_PLATFORMS and "Precision" not in props:
        props["Precision"] = "double"

    integrator = openmm.VerletIntegrator(0.001)  # required by Context; never stepped
    if props:
        return openmm.Context(system, integrator, plat, props)
    return openmm.Context(system, integrator, plat)

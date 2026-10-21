import pytest

pytest.importorskip("openmm")

from tcx.qmmm import prepare_qmmm
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.integral import IntOptions
from terachem_util.units import Bohr

import numpy as np

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
PRMTOP = FIXTURES / "2water.prmtop"
RST7 = FIXTURES / "2water.rst7"
QM_INDICES = [0, 1, 2]

# TeraChem reference, QMMM/waters_openmm_gradient
REF_ENERGY = -75.5924554468
REF_QM_GRAD = np.array(
    [
        [0.0105290186, 0.0078614217, -0.0009958696],
        [-0.0134416626, -0.0017175758, 0.0014283230],
        [-0.0015014117, -0.0054753035, 0.0002839717],
    ]
)
REF_MM_GRAD = np.array(
    [
        [0.0060334984, -0.0020277486, -0.0003713761],
        [0.0120386007, 0.0078254618, -0.0494778177],
        [-0.0136580434, -0.0064662556, 0.0491327686],
    ]
)


def _make_scf(platform: str = "Reference"):
    qm, qmmm = prepare_qmmm(PRMTOP, RST7, QM_INDICES, platform=platform)
    scf = SCF(
        qm,
        basis="3-21g",
        method=rhf(),
        external_methods=[qmmm],
        intopts=IntOptions().double(),
    )
    return scf, qmmm


def test_two_water_gradient():
    """Energy + QM/MM gradients match the TeraChem reference to 5e-7."""
    scf, qmmm = _make_scf()
    with scf.session() as s:
        assert s.result.converged
        energy = s.energy()
        g_qm = s.gradient()
        g_mm = qmmm.mm_gradient()

    assert np.isclose(energy, REF_ENERGY, atol=5e-7), energy
    assert np.allclose(g_qm, REF_QM_GRAD, atol=5e-7), g_qm
    assert np.allclose(g_mm, REF_MM_GRAD, atol=5e-7), g_mm

    # Total force must vanish: catches missing/double-counted forces.
    total = np.vstack([g_qm, g_mm]).sum(axis=0)
    assert np.allclose(total, 0.0, atol=1e-6), total


def test_two_water_gradient_cuda():
    """Same result on the CUDA (GPU, double-precision) platform, if available."""
    import openmm

    try:
        scf, qmmm = _make_scf(platform="CUDA")
    except openmm.OpenMMException as ex:  # GPU / plugin unavailable
        pytest.skip(f"CUDA platform unavailable: {ex}")

    with scf.session() as s:
        assert s.result.converged
        energy = s.energy()
        g_qm = s.gradient()
        g_mm = qmmm.mm_gradient()

    assert np.isclose(energy, REF_ENERGY, atol=1e-6), energy
    assert np.allclose(g_qm, REF_QM_GRAD, atol=1e-6), g_qm
    assert np.allclose(g_mm, REF_MM_GRAD, atol=1e-6), g_mm


def test_ase_matches_single_point():
    pytest.importorskip("ase")
    from tcx.qmmm.calculator import setup_ase_atoms
    from ase.units import Hartree

    atoms = setup_ase_atoms(_make_scf()[0])
    assert np.isclose(atoms.get_potential_energy() / Hartree, REF_ENERGY, atol=5e-7)
    # QM_INDICES lead the full system, so the reference gradients stack in order.
    g = -atoms.get_forces() / Hartree * Bohr
    np.testing.assert_allclose(g, np.vstack([REF_QM_GRAD, REF_MM_GRAD]), atol=5e-7)


def test_ase_md_conserves_energy():
    """Velocity Verlet energy fluctuation scales as dt^2 over a fixed time span."""
    pytest.importorskip("ase")
    from tcx.qmmm.calculator import setup_ase_atoms
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import thermalize_momenta
    from ase.units import fs

    def fluctuation(dt, nsteps):
        atoms = setup_ase_atoms(_make_scf()[0])
        thermalize_momenta(atoms, temperature_K=300.0, rng=np.random.default_rng(0))
        md = VelocityVerlet(atoms, timestep=dt * fs)
        energies = []
        md.attach(lambda: energies.append(atoms.get_total_energy()))
        md.run(nsteps)
        return np.ptp(energies)

    np.testing.assert_allclose(
        fluctuation(0.25, 20), fluctuation(0.5, 10) / 4, rtol=0.25
    )

"""QM/MM hydrogen link atoms (covalent QM--MM boundary).

Fixture: propene (C=C-CH3), QM = the vinyl group [0, 1, 3, 4, 5]; the C1-C2 bond
crosses the boundary, so one H cap is placed on C1 toward the methyl carbon C2.
Geometry/topology are from TeraChem's ``QMMM/propene_openmm_linked`` test.
"""

import pytest

pytest.importorskip("openmm")

from tcx.qmmm import prepare_qmmm
from tcx.qmmm.adapter import QMMMAdapter
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.integral import IntOptions

import numpy as np

from pathlib import Path


FIXTURES = Path(__file__).parent / "fixtures"
PRMTOP = FIXTURES / "propene.parm7"
RST7 = FIXTURES / "propene.rst7"
QM_INDICES = [0, 1, 3, 4, 5]

REF_ENERGY = -77.7483435501
REF_QM_GRAD = np.array(
    [
        [0.1375312515, -0.0629626290, -0.0711669891],
        [0.0403894578, -0.0367212851, 0.0058476819],
        [-0.2034355262, -0.0155326391, 0.1888556977],
        [-0.0039227989, 0.1325083903, -0.1322179306],
        [0.0194987629, -0.0035584836, 0.0565217182],
    ]
)
REF_MM_GRAD = np.array(
    [
        [-0.0032913953, -0.0188883857, -0.0476127719],
        [0.0049963385, -0.0002182414, 0.0000235310],
        [0.0041408838, 0.0027845402, -0.0030905031],
        [0.0040930258, 0.0025887334, 0.0028395659],
    ]
)


def _make_scf():
    qm, qmmm = prepare_qmmm(PRMTOP, RST7, QM_INDICES)
    scf = SCF(
        qm,
        basis="6-31g",
        method=rhf(),
        external_methods=[qmmm],
        intopts=IntOptions().double(),
    )
    return scf, qmmm


def test_propene_link_detection():
    qm, qmmm = prepare_qmmm(PRMTOP, RST7, QM_INDICES)
    # One cap H appended after the 5 real QM atoms.
    assert qmmm.n_qm_atoms == 5
    assert qm.atm_names == ["C", "C", "H", "H", "H", "H"]
    assert len(qmmm.links) == 1
    link = qmmm.links[0]
    assert link.qm_host == 1  # C1 is QM index 1
    assert link.mm_host == 0  # C2 is the first MM atom


def test_charge_conservation():
    """Effective MM charges sum to (total system charge - QM net charge)."""
    import openmm
    from openmm import app, unit

    prm = app.AmberPrmtopFile(str(PRMTOP))
    system = prm.createSystem(nonbondedMethod=app.NoCutoff)
    nbf = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    total = sum(
        float(nbf.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge))
        for i in range(nbf.getNumParticles())
    )
    _, qmmm = prepare_qmmm(PRMTOP, RST7, QM_INDICES, net_charge=0)
    assert np.isclose(sum(qmmm.pc.charges), total, atol=1e-9)


def test_propene_gradient_matches_terachem():
    """Energy + QM/MM gradients match the TeraChem HF/6-31g reference to 5e-7."""
    scf, qmmm = _make_scf()
    with scf.session() as s:
        assert s.result.converged
        energy = s.energy()
        g_full = s.gradient()
        g_mm = qmmm.mm_gradient()

    g_qm = g_full[: qmmm.n_qm_atoms]
    g_cap = g_full[qmmm.n_qm_atoms :]

    assert np.isclose(energy, REF_ENERGY, atol=5e-7), energy
    assert np.allclose(g_qm, REF_QM_GRAD, atol=5e-7), g_qm
    assert np.allclose(g_mm, REF_MM_GRAD, atol=5e-7), g_mm
    # Cap-atom gradient is redistributed onto the hosts, leaving its row zero.
    assert np.allclose(g_cap, 0.0), g_cap
    # Total force on the real system vanishes.
    total = g_qm.sum(axis=0) + g_mm.sum(axis=0)
    assert np.allclose(total, 0.0, atol=1e-6), total


def test_propene_gradient_finite_difference():
    """Analytic gradient over all real atoms equals a finite difference of the energy.

    Moving the QM and MM hosts moves the cap H, so this validates the cap placement
    and force redistribution independently of any external reference.
    """
    scf, qmmm = _make_scf()
    adapter = QMMMAdapter(qmmm)
    x0 = np.empty((qmmm.n_atoms, 3))
    x0[qmmm.qm_indices] = scf.mol.geometry[: qmmm.n_qm_atoms]
    x0[qmmm.mm_indices] = qmmm.pc.geometry

    def run(x):
        adapter.push_geometry(scf, x)
        with scf.session() as s:
            return s.energy(), adapter.pull_gradient(s)

    _, grad = run(x0)
    u = np.random.default_rng(42).normal(size=x0.shape)
    u /= np.linalg.norm(u)
    h = 1e-4
    numeric = (run(x0 + h * u)[0] - run(x0 - h * u)[0]) / (2 * h)
    np.testing.assert_allclose(np.sum(grad * u), numeric, atol=1e-6, rtol=0)

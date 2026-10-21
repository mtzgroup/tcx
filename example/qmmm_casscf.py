from tcx.qmmm import prepare_qmmm
from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.ci import DirectCI
from tc.casscf.converger import TwoStep
from tc.scf import SCF
from tc.scf.converger import DIIS
from tc.scf.hf import rhf
from terachem_util.integral import IntOptions

import numpy as np

from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)


DATA = Path(__file__).resolve().parent / "data"
mol, qmmm = prepare_qmmm(
    DATA / "benzene-w.prmtop",
    DATA / "benzene-w.rst7",
    qm_indices=range(12),
    net_charge=0,
    multiplicity=1,
    platform="CUDA",
)
scf = SCF(
    mol,
    basis="6-31gs",
    method=rhf(),
    external_methods=[qmmm],
    intopts=IntOptions(thre_spdp=1e-8, thre_all=1e-14),
    converger=DIIS(conv_thre=1.0e-8),
)
# SA-CASSCF(6,6)
casscf = CASSCF(
    active_space=ActiveSpace(
        num_active_orbitals=6,
        num_closed_orbitals=18,
        # NOTE: active orbital indices are 1-based
        active_orbitals=(17, 20, 21, 22, 23, 30),
    ),
    # equal weights, 7 singlets
    method=DirectCI(root_spaces={1: 7}),
    converger=TwoStep(conv_thre=1.0e-5),
)
with scf.session() as s:
    e_rhf = s.energy()
    assert s.result.converged, "RHF did not converge"
    print(f"QM/MM RHF energy: {e_rhf:.10f}")
    r = casscf.run(s)
    assert r.converged, "CASSCF did not converge"
    print(f"State energies: {r.ci_result.state_energies}")
    print(f"QM/MM SA-CASSCF energy: {r.energy:.10f}")

assert np.isclose(e_rhf, -230.7047080160, rtol=0, atol=1e-7)
# fmt: off
ref = [-230.77394952, -230.59597316, -230.47913097, -230.47895068, -230.47438858, -230.42488692, -230.42467472]
# fmt: on
assert np.allclose(r.ci_result.state_energies, ref, rtol=0, atol=1e-6)

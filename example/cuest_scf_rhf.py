from tcx import cuest
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)

mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")

scf = SCF(
    mol,
    basis=("cc-pvdz", "cc-pvdz-rifit"),
    method=rhf(),
    integral_base=cuest.use_integral,
    incremental=False,
)

r = scf.run()
print(f"DF-RHF (cuEST) energy: {r.energy:.10f}")
assert np.isclose(r.energy, -76.0273720094, rtol=0, atol=1e-7)

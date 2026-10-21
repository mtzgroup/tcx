from tcx import libxc, cuest
from tc.scf import SCF
from tc.scf.dft import rks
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
    basis="def2-svp",
    # basis="def2-tzvpd",  # need f orbitals
    method=rks(cuest.vv10(libxc.functional("hyb_mgga_xc_wb97m_v"), "wb97m-v")),
)

r = scf.run()
print(f"wB97M-V (libXC + cuEST VV10) energy: {r.energy:.10f}")
assert np.isclose(r.energy, -76.3260044897, rtol=0, atol=1e-7)

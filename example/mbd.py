from tcx import mbd
from tc.scf import SCF
from tc.scf.dft import rks, functional_libxc
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)

mol = System.from_str("""
Ar 0 0 0
Ar 0 0 4.0
""")

disp = mbd.MBD("pbe0")
scf = SCF(
    mol,
    basis="def2-svp",
    method=rks(functional_libxc("pbe0")),
    external_methods=[disp],
)

with scf.session() as s:
    energy = s.energy()
    gradient = s.gradient()
    print(f"PBE0+MBD energy: {energy:.10f}")
    print(f"MBD dispersion energy: {disp.energy:.10f}")
    print(f"Gradient along the bond: {gradient[:, 2]}")

assert np.isclose(energy, -1054.3897860417, rtol=0, atol=1e-7)
assert np.isclose(disp.energy, -0.0002318231043, rtol=0, atol=1e-7)
assert np.allclose(gradient[:, 2], [-0.0004085718, 0.0004085718], rtol=0, atol=1e-7)

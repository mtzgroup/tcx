"""Unit conversions between OpenMM (kJ/mol, nm) and atomic units (Hartree, Bohr)."""

from terachem_util.units import Bohr

# ``Bohr``: Angstrom-per-Bohr; a nanometre is 10 Angstrom.
NM_PER_BOHR: float = Bohr / 10.0
# from terachem/qmmm.cpp's "AU_PER_JOULE"
HARTREE_PER_KJMOL: float = 0.0003808798033989866

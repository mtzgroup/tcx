# Examples

Drivers:

- [ase_md.py](ase_md.py): velocity-Verlet MD through ASE calculator.
- [ase_qmmm_md.py](ase_qmmm_md.py): QM/MM velocity-Verlet MD through ASE calculator.

External methods:

- [mbd.py](mbd.py): PBE0 + MBD dispersion energy and gradient.
- [qmmm_casscf.py](qmmm_casscf.py): SA-CASSCF with QM/MM embedding.

Integral wrappers:

- [cuest_scf_rhf.py](cuest_scf_rhf.py): density-fitted RHF with cuEST integrals.
- [libxc_scf_rks.py](libxc_scf_rks.py): RKS with pyLibXC functionals.
- [libxc_cuest_scf_rks.py](libxc_cuest_scf_rks.py): RKS (ωB97M-V) with pyLibXC functionals plus cuEST VV10 nonlocal correlation.

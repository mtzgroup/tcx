
# External library integration for libterachem.py

### Get started

0. Install [libterachem.py](https://github.com/mtzgroup/libterachem-py)
1. `uv add --index mtzgroup=https://mtzgroup.github.io/whl libterachem-py-x` or\
   `pip install --extra-index-url https://mtzgroup.github.io/whl libterachem-py-x`
2. Install the packages you need according to their documentation.

See [usage examples](example/README.md).

### Currently supported packages

As drivers:

- [**ASE**](https://docs.ase-lib.org/index.html): `.calculator.setup_ase_atoms`, `.qmmm.setup_ase_atoms`, calculator for MD and QM/MM MD
- [**geomeTRIC**](https://geometric.readthedocs.io), via ASE calculator

As external methods (corrections):

- [**DFT-D3**](https://dftd3.readthedocs.io): `.d3.D3`
- [**DFT-D4**](https://dftd4.readthedocs.io): `.d4.D4`
- [**MBD**](https://libmbd.nablapsi.science/pymbd): `.mbd.MBD`
- [**OpenMM**](https://openmm.org): `.qmmm.prepare_qmmm`

As integral wrappers:

- [**cuEST**](https://docs.nvidia.com/cuda/cuest): `.cuest.use_integral`, `.cuest.functional`, `.cuest.vv10`
- [**pyLibXC**](https://libxc.gitlab.io): `.libxc.functional`

### Development

See [`DEVELOPMENT.md`](DEVELOPMENT.md).

#!/usr/bin/env bash
set -euo pipefail

# pyMBD
# NOTE: poetry-core 2.5 renders pymbd's `mpi4py = "^3 || ^4"` as invalid metadata.
pixi run python -m ensurepip
build_constraint=$(mktemp)
echo 'poetry-core<2.5' > "$build_constraint"
pixi run python -m pip install --build-constraint "$build_constraint" 'pymbd>=0.15.0,<0.16'
rm "$build_constraint"

# cuEST stubgen
pixi run python -m nanobind.stubgen \
	-m cuest.bindings.cuest \
	-o typings/cuest/bindings/cuest.pyi \
	-D
touch typings/cuest/__init__.pyi
echo "from .cuest import *" > typings/cuest/bindings/__init__.pyi


#!/usr/bin/env bash

# pyMBD
pixi run python -m ensurepip
pixi run python -m pip install 'pymbd>=0.15.0'

# cuEST stubgen
pixi run python -m nanobind.stubgen \
	-m cuest.bindings.cuest \
	-o typings/cuest/bindings/cuest.pyi \
	-D
touch typings/cuest/__init__.pyi
echo "from .cuest import *" > typings/cuest/bindings/__init__.pyi


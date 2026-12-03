
## Development

We use `pixi` ([installation](https://pixi.prefix.dev/latest/installation/)) to manage the environment.

```bash
cp .env.example .env
# edit .env to point ${TeraChem} at your TeraChem build

# put a manylinux libterachem-py wheel in wheels/, e.g. the latest release:
#   pip download --no-deps -d wheels --extra-index-url https://mtzgroup.github.io/whl libterachem-py

pixi install
pixi run setup
```

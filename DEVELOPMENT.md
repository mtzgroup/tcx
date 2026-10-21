
## Development

We use `pixi` ([installation](https://pixi.prefix.dev/latest/installation/)) to manage the environment.

```bash
cp .env.example .env
# edit .env to point ${TeraChem} at your TeraChem build

# put a manylinux libterachem-py wheel in wheels/, e.g. the latest main build:
#   gh release download nightly -R mtzgroup/libterachem-py -D wheels

pixi install
pixi run setup
```

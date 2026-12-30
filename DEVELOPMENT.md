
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

### Releasing

Set the version in `pyproject.toml`, then tag and push:

```bash
git tag v2026.9.0
git push origin main v2026.9.0
```

CI then tests, pushes the tagged commit to the public mirror's `main`, attaches the wheel to the release on the mirror, and refreshes the [package index](https://github.com/mtzgroup/whl).

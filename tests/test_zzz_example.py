import pytest
import subprocess
import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).parent.parent / "example"
# fmt: off
REQUIRES = {
    "ase_md.py":              ["ase"],
    "ase_qmmm_md.py":         ["ase", "openmm"],
    "cuest_scf_rhf.py":       ["cuest", "cupy"],
    "libxc_cuest_scf_rks.py": ["pylibxc", "cuest", "cupy"],
    "libxc_scf_rks.py":       ["pylibxc"],
    "mbd.py":                 ["pymbd"],
    "qmmm_casscf.py":         ["openmm"],
}
# fmt: on


def get_example_files():
    tids = [
        f.relative_to(EXAMPLE_DIR).as_posix() for f in sorted(EXAMPLE_DIR.rglob("*.py"))
    ]
    return [
        pytest.param(EXAMPLE_DIR / tid, REQUIRES.get(tid, []), id=tid) for tid in tids
    ]


@pytest.fixture(scope="module", autouse=True)
def release_gpu_cache():
    # Free up GPU memory for child processes.
    if (cupy := sys.modules.get("cupy")) is not None:
        cupy.get_default_memory_pool().free_all_blocks()


@pytest.mark.parametrize("example_file, requires", get_example_files())
def test_example(example_file, requires):
    for module in requires:
        pytest.importorskip(module)
    result = subprocess.run(
        [sys.executable, str(example_file)],
        cwd=example_file.parent,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode == 0:
        return
    assert False, (
        f"Example file {example_file.name} failed to execute:\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

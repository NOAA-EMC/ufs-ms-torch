"""The compile store (``ufs_mpas_ccpp.compile.store``): a later process compiles only what the store lacks."""
import json
import os
import subprocess
import sys

import pytest

# Only operations with one correct rounding: compiled and eager values are equal with every math library.
PHYSICS = """
import torch

def flux(x):
    return x / (x + 1.0) * 3.0

def step(x, y):
    return flux(x) + y * y

def drag(x):
    return torch.sqrt(x) - x
"""
RUN = """
import json, sys
import torch
import ufs_mpas_ccpp
from mpas_pytorch import region_compile
from ufs_mpas_ccpp.compile import store
import physics

x = torch.linspace(0.0, 2.0, 40, dtype=torch.float64).reshape(8, 5)
with torch.no_grad(), store.compiled_regions(sys.argv[1], {"dtype": "float64"}, device=torch.device("cpu")) as regions:
    step, drag = (region_compile.compile_region(f, key=region_compile.region_key(f.__name__, f), fullgraph=True,
                                                dynamic=False) for f in (physics.step, physics.drag))
    values = [step(x, x + 1.0), drag(x), step(x[:3], x[:3])]
same = torch.equal(values[0], physics.step(x, x + 1.0)) and torch.equal(values[1], physics.drag(x))
report = regions.report()
print(json.dumps({"from_store": report["from_store"], "compiled": report["compiled"], "equals_eager": same,
                  "values": [v.numpy().tobytes().hex() for v in values]}))
"""


@pytest.fixture
def run(tmp_path):
    """Run the two regions in a new process with one store, and return its report."""
    (tmp_path / "run.py").write_text(RUN)
    environ = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *filter(None, sys.path)]),
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "TMPDIR": str(tmp_path / "tmp")}
    (tmp_path / "tmp").mkdir()

    def call(physics):
        (tmp_path / "physics.py").write_text(physics)
        done = subprocess.run([sys.executable, str(tmp_path / "run.py"), str(tmp_path / "store")], env=environ,
                              cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout.splitlines()[-1])

    return call


def test_a_second_process_compiles_nothing(run):
    first, second = run(PHYSICS), run(PHYSICS)
    assert (first["from_store"], first["compiled"]) == (0, 3)
    assert (second["from_store"], second["compiled"]) == (3, 0)
    assert first["equals_eager"] and second["equals_eager"]
    assert second["values"] == first["values"]


def test_an_edited_region_compiles_again(run):
    first = run(PHYSICS)
    edited = run(PHYSICS.replace("* 3.0", "* 5.0"))  # step runs flux, drag does not
    assert (edited["from_store"], edited["compiled"]) == (1, 2)
    assert edited["equals_eager"]
    assert edited["values"][1] == first["values"][1] and edited["values"][0] != first["values"][0]

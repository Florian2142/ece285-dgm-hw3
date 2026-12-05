"""Run both HW3 notebooks top to bottom on tiny synthetic histopathology data (fewer steps).

While a TODO is open, its cells print "TODO: ..." instead of failing; afterwards they run
your code. Either way no cell may raise.
"""

import json
from pathlib import Path

import matplotlib
import pytest
from IPython.core.interactiveshell import InteractiveShell

from dgm.data.histopathology import prepare, raw_dir
from dgm.data.synthetic import make_fake_histopathology

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
FEWER_STEPS = {
    "STEPS = 2500": "STEPS = 20",
    "OVERFIT_STEPS = 400": "OVERFIT_STEPS = 4",
    "QUICK = False": "QUICK = True",
    "TENSORBOARD = True": "TENSORBOARD = False",  # never start a TensorBoard from a test
}


def run_notebook(path: Path) -> list[str]:
    """Execute every code cell in one IPython shell; return the ids of the cells that failed."""
    shell = InteractiveShell.instance()
    failed = []
    try:
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            for old, new in FEWER_STEPS.items():
                source = source.replace(old, new)
            if not shell.run_cell(source, silent=True).success:
                failed.append(cell["id"])
    finally:
        InteractiveShell.clear_instance()
    return failed


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.setenv("DGM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DGM_RUNS_DIR", str(tmp_path / "runs"))
    make_fake_histopathology(raw_dir(), count=48)
    prepare(64, val_fraction=0.20, test_fraction=0.25, seed=0)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["01_explore_data.ipynb", "02_diffusion_step_by_step.ipynb"])
def test_notebook_runs_top_to_bottom(fake_data, name):
    assert run_notebook(NOTEBOOKS / name) == []

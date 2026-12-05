"""The experiment driver (run_grid.py) and the CLAUDE SOLUTION remover, without training."""

import re
import shutil
import sys
from pathlib import Path

from hw3 import run_grid
from hw3 import strip_claude_solutions as strip

GRID = ("g-lin-simple", "g-cos-simple", "g-lin-minsnr", "g-cos-minsnr")


def test_default_plan_is_main_with_eval_then_grid(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("DGM_RUNS_DIR", str(tmp_path))
    run_grid.main([])  # no --go: prints the plan only
    out = capsys.readouterr().out
    names = re.findall(r"name=(\S+)", out)
    assert names == ["main-cos-simple", *GRID]
    assert out.count("hw3.evaluate") == len(run_grid.SAMPLERS)
    assert "train.epochs=400" in out and out.count("train.epochs=150") == 4
    assert not list(tmp_path.rglob("*-*")), "the plan must not create run folders"


def test_finished_runs_are_skipped_and_cut_runs_start_again(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("DGM_RUNS_DIR", str(tmp_path))
    done = tmp_path / "hw3" / "20261204-000000-g-lin-simple"
    done.mkdir(parents=True)
    (done / "summary.json").write_text(
        '{"best_val_fid_2048": 50.0, "best_epoch": 150, "epochs_completed": 150}'
    )
    (tmp_path / "hw3" / "20261204-000001-g-cos-simple").mkdir()  # cut off: no summary.json
    run_grid.main(["--plans", "grid", "--extra", "data.batch_size=8"])
    out = capsys.readouterr().out
    assert "[skip] g-lin-simple" in out
    assert "name=g-lin-simple" not in out
    assert "name=g-cos-simple" in out and "data.batch_size=8" in out
    table = (tmp_path / "hw3" / "grid.csv").read_text()
    assert "g-lin-simple" in table and "g-cos-simple" not in table


def test_strip_puts_the_todo_raises_back(tmp_path, monkeypatch):
    files = ("models/diffusion.py", "models/unet.py", "losses.py", "train.py")
    live_raise = re.compile(r"^\s*raise NotImplementedError", re.MULTILINE)
    before_raises, blocks = 0, 0
    for rel in files:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(strip.HW3 / rel, tmp_path / rel)
        text = (tmp_path / rel).read_text(encoding="utf-8")
        before_raises += len(live_raise.findall(text))
        blocks += len(strip.BLOCK.findall(text))
    monkeypatch.setattr(strip, "HW3", tmp_path)
    monkeypatch.setattr(sys, "argv", ["strip_claude_solutions.py", "--apply"])
    strip.main()
    after_raises = 0
    for rel in files:
        text = Path(tmp_path / rel).read_text(encoding="utf-8")
        assert "CLAUDE SOLUTION" not in text, rel
        compile(text, rel, "exec")
        after_raises += len(live_raise.findall(text))
    assert after_raises == before_raises + blocks

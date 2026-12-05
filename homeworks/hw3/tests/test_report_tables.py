"""The report's sampler and grid tables (hw3.report_assets.write_tables).

They are built from runs/hw3: grid.csv and <run>/eval_<tag>/metrics.json. A wrong column
would put an unclipped score under "clipped", so the tests check where each number lands.
"""

import csv
import json

from hw3 import report_assets

GRID_FIELDS = [
    "plan",
    "name",
    "run",
    "best_val_fid_2048",
    "best_epoch",
    "train_time_min",
    "overrides",
]


def eval_dir(run_dir, tag, sampler, steps, fid, inception, repeats=1):
    folder = run_dir / f"eval_{tag}"
    folder.mkdir(parents=True)
    samples = {
        "fid_2048": {"mean": fid, "std": 0.0},
        "inception_score": {"mean": inception, "std": 0.0},
    }
    metrics = {"sampler": sampler, "sample_steps": steps, "repeats": repeats, "samples": samples}
    (folder / "metrics.json").write_text(json.dumps(metrics))


def finished_run(exp, folder):
    run_dir = exp / folder
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text("{}")
    return run_dir


def make_runs(exp):
    main = finished_run(exp, "20260101-000000-main-cos-simple")
    eval_dir(main, "ddpm1000", "ddpm", 1000, 50.8, 2.16)
    eval_dir(main, "ddpm1000-noclip", "ddpm", 1000, 256.2, 1.23)
    eval_dir(main, "ddim50", "ddim", 50, 51.7, 2.34, repeats=3)
    eval_dir(main, "sde1000", "sde", 1000, 208.6, 1.11)
    lin = finished_run(exp, "20260101-000001-g-lin-simple")
    eval_dir(lin, "ddpm1000", "ddpm", 1000, 53.9, 2.07)
    eval_dir(lin, "sde1000", "sde", 1000, 68.5, 1.96)
    rows = [
        ("main", "main-cos-simple", main.name, 66.5, 375, 21.7),
        ("grid", "g-lin-simple", lin.name, 89.7, 150, 8.2),
        ("grid", "g-cos-simple", "20260101-000002-g-cos-simple", 83.1, 150, 8.2),
        ("extras", "x-cos-wide128", "20260101-000003-x-cos-wide128", 73.9, 150, 15.3),
    ]
    with (exp / "grid.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(GRID_FIELDS)
        writer.writerows([*row, ""] for row in rows)


def row(text, start):
    return next(line for line in text.splitlines() if line.startswith(start))


def test_tables_put_each_score_in_its_column(tmp_path, monkeypatch):
    monkeypatch.setattr(report_assets, "GENERATED", tmp_path / "generated")
    (tmp_path / "generated").mkdir()
    exp = tmp_path / "runs"
    make_runs(exp)

    assert report_assets.write_tables(exp) == ["samplers_table.tex", "grid_table.tex"]
    samplers = (tmp_path / "generated" / "samplers_table.tex").read_text()
    # columns: cosine clipped | cosine unclipped | linear (as evaluated)
    assert (
        row(samplers, "DDPM 1,000") == r"DDPM 1,000 & 50.8 / 2.16 & 256.2 / 1.23 & 53.9 / 2.07 \\"
    )
    assert row(samplers, "DDIM 50") == r"DDIM 50 & 51.7 / 2.34 & -- & -- \\"  # missing -> --
    assert row(samplers, "SDE 1,000") == r"SDE 1,000 & n/a & 208.6 / 1.11 & 68.5 / 1.96 \\"

    grid = (tmp_path / "generated" / "grid_table.tex").read_text()
    assert "main-cos-simple" not in grid  # 400 epochs: not a grid row
    assert row(grid, r"\texttt{g-cos-simple}").split(" & ")[2] == "--"  # the reference
    assert (
        row(grid, r"\texttt{g-lin-simple}") == r"\texttt{g-lin-simple} & 89.7 (150) & $+8\%$ & 8 \\"
    )
    assert r"$-11\%$ & 15" in row(grid, r"\texttt{x-cos-wide128}")


def test_tables_are_removed_when_there_are_no_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(report_assets, "GENERATED", tmp_path / "generated")
    (tmp_path / "generated").mkdir()
    stale = tmp_path / "generated" / "grid_table.tex"
    stale.write_text("old")
    assert report_assets.write_tables(tmp_path / "empty") == []
    assert not stale.exists()

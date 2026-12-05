"""HW3 experiments: a long main run, then a hyperparameter grid, one run after another.

    python -m hw3.run_grid                               # show the plan only
    python -m hw3.run_grid --go                          # main -> grid (Colab notebook 03)
    python -m hw3.run_grid --go --plans main grid extras # also the extra runs

Plans (in this order)
- ``main``: cosine schedule + simple loss, 400 epochs (``--main-epochs``), then evaluated with
  all four samplers (PF-ODE 100, reverse SDE 1000, DDPM 1000, DDIM 50 steps). This is the
  model for the report; it runs FIRST so a short GPU session still gives you one.
- ``grid``: 2 x 2 grid, noise schedule (linear / cosine) x loss (simple / min_snr),
  150 epochs each (``--epochs``): the ablation table.
- ``extras``: learning rate 1e-4 / 5e-4, dropout 0.1, a wider U-Net (base 128), each with
  cosine + simple and 150 epochs, so they compare with ``g-cos-simple``.

Every run uses the same FID-2048 on 500 validation images every 25 epochs. Every run is a
normal ``python -m hw3.train`` call with ``key=value`` overrides, in its own process.
Runs that finished before (summary.json present) are skipped, so after a crash or a Colab
disconnect just start the same command again. Each evaluation is copied from <run>/eval to
<run>/eval_<sampler>; DDIM 50 runs last, so <run>/eval is DDIM 50 (used by report_assets).
Results table: runs/hw3/grid.csv.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dgm.training.runs import experiment_dir, read_json
from hw3.train import EXPERIMENT

# Settings shared by every run (comparable FID-2048 on 500 val images every 25 epochs).
COMMON = [
    "train.ema_decay=0.999",
    "train.fid_every=25",
    "train.fid_samples=500",
    "train.sample_every=25",
]
GRID_EPOCHS = 150
MAIN_EPOCHS = 400
COSINE_SIMPLE = ["diffusion.schedule=cosine", "train.loss=simple"]

PLANS: dict[str, list[tuple[str, list[str]]]] = {
    "main": [("main-cos-simple", COSINE_SIMPLE)],
    "grid": [
        ("g-lin-simple", ["diffusion.schedule=linear", "train.loss=simple"]),
        ("g-cos-simple", COSINE_SIMPLE),
        ("g-lin-minsnr", ["diffusion.schedule=linear", "train.loss=min_snr"]),
        ("g-cos-minsnr", ["diffusion.schedule=cosine", "train.loss=min_snr"]),
    ],
    "extras": [
        ("x-cos-lr1e-4", [*COSINE_SIMPLE, "train.lr=1.0e-4"]),
        ("x-cos-lr5e-4", [*COSINE_SIMPLE, "train.lr=5.0e-4"]),
        ("x-cos-drop0.1", [*COSINE_SIMPLE, "model.dropout=0.1"]),
        (
            "x-cos-wide128",
            [*COSINE_SIMPLE, "model.base_channels=128", "model.channel_mults=[1,2,2,2]"],
        ),
    ],
}

# (tag, overrides) for evaluate.py; the last one stays in <run>/eval for the report.
SAMPLERS = [
    ("ode100", ["eval.sampler=ode", "eval.sample_steps=100", "eval.repeats=1"]),
    ("sde1000", ["eval.sampler=sde", "eval.sample_steps=1000", "eval.repeats=1"]),
    ("ddpm1000", ["eval.sampler=ddpm", "eval.sample_steps=1000", "eval.repeats=1"]),
    ("ddim50", ["eval.sampler=ddim", "eval.sample_steps=50", "eval.repeats=3"]),
]


def finished_run(name: str) -> Path | None:
    """Newest run folder ``*-<name>`` that has a summary.json (= training finished)."""
    done = [
        p for p in experiment_dir(EXPERIMENT).glob(f"*-{name}") if (p / "summary.json").exists()
    ]
    return max(done, key=lambda p: p.name) if done else None


def log_path(name: str) -> Path:
    folder = experiment_dir(EXPERIMENT) / "grid_logs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}.log"


def run(args: list[str], log: Path) -> int:
    print(f"$ python -m {' '.join(args)}\n  log: {log}", flush=True)
    start = time.perf_counter()
    with log.open("a", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, "-m", *args], stdout=f, stderr=subprocess.STDOUT)
    print(f"  exit {code} after {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    return code


def train_run(name: str, overrides: list[str], epochs: int, go: bool, extra: list[str]) -> None:
    done = finished_run(name)
    if done is not None:
        print(f"[skip] {name}: finished before -> {done.name}", flush=True)
        return
    args = ["hw3.train", f"name={name}", f"train.epochs={epochs}", *COMMON, *overrides, *extra]
    if not go:
        print(f"[plan] python -m {' '.join(args)}", flush=True)
        return
    run(args, log_path(name))


def evaluate_run(name: str, go: bool, extra: list[str]) -> None:
    run_dir = finished_run(name)
    for tag, overrides in SAMPLERS:
        if run_dir is None:
            print(f"[plan] python -m hw3.evaluate --run <{name}> {' '.join(overrides)}")
            continue
        target = run_dir / f"eval_{tag}"
        if (target / "metrics.json").exists():
            print(f"[skip] eval {name} {tag}: done before", flush=True)
            continue
        args = ["hw3.evaluate", "--run", str(run_dir), *overrides, *extra]
        if not go:
            print(f"[plan] python -m {' '.join(args)}", flush=True)
            continue
        if run(args, log_path(f"{name}-eval-{tag}")) == 0:
            shutil.copytree(run_dir / "eval", target, dirs_exist_ok=True)


def write_table() -> None:
    """runs/hw3/grid.csv: every finished run of every plan."""
    rows = []
    for plan, runs in PLANS.items():
        for name, overrides in runs:
            run_dir = finished_run(name)
            if run_dir is None:
                continue
            s = read_json(run_dir / "summary.json")
            rows.append(
                {
                    "plan": plan,
                    "name": name,
                    "run": run_dir.name,
                    "epochs": s.get("epochs_completed"),
                    "best_val_fid_2048": s.get("best_val_fid_2048"),
                    "best_epoch": s.get("best_epoch"),
                    "best_val_loss": s.get("best_val_loss"),
                    "final_train_loss": s.get("final_train", {}).get("loss"),
                    "train_time_min": round(s.get("train_time_s", 0) / 60, 1),
                    "overrides": " ".join(overrides),
                }
            )
    if not rows:
        return
    path = experiment_dir(EXPERIMENT) / "grid.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nresults table: {path}", flush=True)
    for r in sorted(rows, key=lambda r: r["best_val_fid_2048"] or float("inf")):
        fid = r["best_val_fid_2048"]
        fid_text = f"{fid:6.1f}" if fid is not None else "   n/a"
        print(f"  {r['name']:<16} val FID-2048 {fid_text}  (epoch {r['best_epoch']}/{r['epochs']})")


def keep_awake() -> None:
    """Windows: ask the OS not to sleep while this process runs (released when it exits)."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--plans", nargs="+", choices=list(PLANS), default=["main", "grid"], help="in this order"
    )
    parser.add_argument("--go", action="store_true", help="really run (else: print the plan)")
    parser.add_argument("--only", nargs="*", default=None, help="run only these run names")
    parser.add_argument("--epochs", type=int, default=GRID_EPOCHS, help="epochs per grid run")
    parser.add_argument("--main-epochs", type=int, default=MAIN_EPOCHS, help="epochs, main run")
    parser.add_argument("--no-eval", action="store_true", help="skip the main-run evaluation")
    parser.add_argument(
        "--extra", nargs="*", default=[], metavar="KEY=VALUE", help="added to every train run"
    )
    parser.add_argument(
        "--eval-extra", nargs="*", default=[], metavar="KEY=VALUE", help="added to every eval"
    )
    args = parser.parse_args(argv)
    if args.go:
        keep_awake()

    for plan in args.plans:
        for name, overrides in PLANS[plan]:
            if args.only is not None and name not in args.only:
                continue
            epochs = args.main_epochs if plan == "main" else args.epochs
            train_run(name, overrides, epochs, args.go, args.extra)
            if plan == "main" and not args.no_eval:
                evaluate_run(name, args.go, args.eval_extra)
            write_table()


if __name__ == "__main__":
    main()

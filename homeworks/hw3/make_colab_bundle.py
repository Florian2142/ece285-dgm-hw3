"""Pack what Colab needs into one zip: the code (src/dgm, homeworks/hw3) + the 64 px arrays.

    uv run python -m hw3.make_colab_bundle    # -> homeworks/hw3/colab/hw3_colab_bundle.zip

Upload the zip to Google Drive (My Drive, top level), then open
homeworks/hw3/notebooks/03_colab_grid.ipynb in Colab (File -> Upload notebook) and run all.
Make the zip again after you change code, so Colab trains YOUR current code.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from dgm.data.histopathology import processed_dir
from dgm.utils.paths import REPO_ROOT

HW3 = Path(__file__).parent
OUT = HW3 / "colab" / "hw3_colab_bundle.zip"
HW3_SKIP = {"tests", "notebooks", "report", "colab", "__pycache__"}


def files() -> list[tuple[Path, str]]:
    """(file on disk, path inside the zip) pairs; the zip unpacks to dgm/..."""
    out = [(REPO_ROOT / "pyproject.toml", "dgm/pyproject.toml")]
    for path in sorted((REPO_ROOT / "src" / "dgm").rglob("*.py")):
        out.append((path, f"dgm/{path.relative_to(REPO_ROOT).as_posix()}"))
    for path in sorted(HW3.rglob("*")):
        rel = path.relative_to(HW3)
        if path.is_file() and path.suffix in (".py", ".yaml") and not HW3_SKIP & set(rel.parts):
            out.append((path, f"dgm/homeworks/hw3/{rel.as_posix()}"))
    data = processed_dir(64)
    for name in ("train.npz", "val.npz", "test.npz", "meta.json"):
        path = data / name
        if not path.exists():
            raise SystemExit(
                f"missing {path}: run `uv run python -m dgm.data.histopathology` first"
            )
        out.append((path, f"dgm/data/processed/histopathology/64px/{name}"))
    return out


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    (OUT.parent / ".gitignore").write_text("*.zip\n", encoding="utf-8")
    pairs = files()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, arcname in pairs:
            zf.write(path, arcname)
    print(f"{len(pairs)} files, {OUT.stat().st_size / 2**20:.0f} MB -> {OUT}")


if __name__ == "__main__":
    main()

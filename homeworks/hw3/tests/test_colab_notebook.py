"""The Colab notebook's copy to Drive must survive files that vanish while it copies.

On Colab (4 Dec) the copy crashed on checkpoints/last.pt.tmp: training renames that file
while it saves. The copy must skip last.pt / *.tmp, skip a file that vanishes, and copy a
file again when it changes.
"""

import json
import os
import re
import shutil
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks" / "03_colab_grid.ipynb"


def load_sync(local: Path, drive: Path):
    cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
    cell = next("".join(c["source"]) for c in cells if "def sync_to_drive" in "".join(c["source"]))
    src = re.search(r"^def sync_to_drive\(\):\n(?:(?:    .*)?\n)+", cell, re.MULTILINE).group(0)
    ns = {"local_hw3": local, "drive_hw3": drive, "shutil": shutil, "os": os}
    exec(src, ns)
    return ns["sync_to_drive"]


def test_sync_skips_tmp_and_vanished_files_and_copies_changes(tmp_path, monkeypatch):
    local, drive = tmp_path / "local", tmp_path / "drive"
    ckpt = local / "run" / "checkpoints"
    ckpt.mkdir(parents=True)
    for name in ("best.pt", "last.pt", "last.pt.tmp", "gone.json"):
        (ckpt / name).write_text(name)
    real_copyfile = shutil.copyfile

    def vanish_then_copy(a, b, **kw):
        if Path(a).name == "gone.json":
            Path(a).unlink()  # renamed by training between the listing and the copy
        return real_copyfile(a, b, **kw)

    monkeypatch.setattr(shutil, "copyfile", vanish_then_copy)
    sync = load_sync(local, drive)
    sync()  # must not raise
    assert sorted(p.name for p in (drive / "run" / "checkpoints").iterdir()) == ["best.pt"]

    (ckpt / "best.pt").write_text("best.pt, a better model")
    sync()
    assert (drive / "run" / "checkpoints" / "best.pt").read_text() == "best.pt, a better model"

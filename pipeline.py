"""Measurements of one or more runs: select 3 checkpoints, measure each, replay the epochs at half gain and max.

    python pipeline.py runs/<run1> runs/<run2> ...

Steps already done are skipped, so the command can be repeated after an interruption (if a step stopped halfway,\ndelete its incomplete folder first).
"""
import subprocess
import sys
from pathlib import Path

from ckpts import read_ckpts, select


def run(*cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


for run_dir in map(Path, sys.argv[1:]):
    chosen = select(read_ckpts(run_dir))
    print(f"{run_dir.name}: {chosen}")
    for stage, name in chosen.items():
        ckpt = str(run_dir / "ckpt" / name)
        meas = Path("data", run_dir.name, Path(name).stem)
        if not (meas / "meta.json").exists():
            run("measure.py", ckpt)
        if stage != "init" and not (meas / "replay" / "log.json").exists():
            run("replay.py", ckpt)

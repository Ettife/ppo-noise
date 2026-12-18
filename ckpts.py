"""Inspect the checkpoints of a run, and check that a checkpoint reproduces its training return.

    python ckpts.py list runs/<run_name>          # table + selected init / half-gain / max checkpoints
    python ckpts.py eval runs/<run_name>/ckpt/iter_0241.pt --episodes 10
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from ppo_utils import collect, load_checkpoint


def read_ckpts(run_dir):
    """(file, iteration, global step, learning rate, training return of the last 10 episodes) per checkpoint."""
    rows = []
    for f in sorted(Path(run_dir, "ckpt").glob("iter_*.pt")):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        rows.append((f.name, ck["iteration"], ck["global_step"], ck["optimizer"]["param_groups"][0]["lr"],
                     ck["mean_return_last10"]))
    assert rows, f"no checkpoints in {run_dir}/ckpt"
    return rows


def select(rows):
    """Initialisation, first checkpoint with half of the return gain, best return (as in Garg et al. 2021)."""
    ret = np.array([r[-1] for r in rows], dtype=float)
    i_max = int(np.nanargmax(ret))
    r0 = ret[np.isfinite(ret)][0]
    i_half = int(np.argmax(ret >= r0 + 0.5 * (ret[i_max] - r0)))
    return {"init": rows[0][0], "half": rows[i_half][0], "max": rows[i_max][0]}


def list_ckpts(run_dir):
    rows = read_ckpts(run_dir)
    print(f"{'file':<16}{'iter':>6}{'step':>10}{'lr':>11}{'return(last10)':>16}")
    for name, it, step, lr, ret in rows:
        print(f"{name:<16}{it:>6}{step:>10}{lr:>11.2e}{ret:>16.1f}")
    print("\nselected:", select(rows))


def eval_ckpt(path, episodes, seed):
    agent, norm, ck = load_checkpoint(path)
    _, ep_returns = collect(agent, norm, ck["args"]["env_id"], num_envs=episodes, num_steps=1000, seed=seed)
    print(f"{Path(path).name}: return = {ep_returns.mean():.1f} +- {ep_returns.std():.1f} over {episodes} episodes "
          f"(training, last 10 episodes: {ck['mean_return_last10']:.1f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("run_dir")
    e = sub.add_parser("eval")
    e.add_argument("ckpt")
    e.add_argument("--episodes", type=int, default=10)
    e.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    list_ckpts(a.run_dir) if a.cmd == "list" else eval_ckpt(a.ckpt, a.episodes, a.seed)

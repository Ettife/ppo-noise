"""Frames of the trained agents at their best checkpoint, for the figure of the two tasks in the report.

    python render_envs.py runs/<run_name> [runs/<run_name> ...] --out DIR     -> DIR/env_<task>.png

The policy acts with its mean action and frozen normalisation; FRAMES frames, stride steps apart after a warmup
(VIEW), are put side by side.
"""
import argparse
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; Windows and macOS use their default

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from ckpts import read_ckpts, select
from ppo_utils import load_checkpoint

FRAMES, WIDTH, HEIGHT = 4, 360, 300
VIEW = {"HalfCheetah-v4": (200, 4, 115), "Hopper-v4": (200, 12, 70)}  # warmup, stride (steps), rows of sky cut


@torch.no_grad()
def frames(ckpt_path, seed=0):
    agent, norm, ck = load_checkpoint(ckpt_path)
    env_id = ck["args"]["env_id"]
    warmup, stride, top = VIEW[env_id]
    env = gym.make(env_id, render_mode="rgb_array", width=WIDTH, height=HEIGHT)
    o, _ = env.reset(seed=seed)
    out = []
    for t in range(warmup + FRAMES * stride):
        s = torch.as_tensor(norm.obs(o), dtype=torch.float32)[None]
        o, _, term, trunc, _ = env.step(np.clip(agent.actor_mean(s)[0].numpy(), -1, 1))
        if t >= warmup and (t - warmup) % stride == stride - 1:
            out.append(env.render()[top:])
        assert not (term or trunc), f"episode ended at step {t}"
    env.close()
    return env_id, out


def strip(images, gap=6):
    h = images[0].shape[0]
    white = np.full((h, gap, 3), 255, np.uint8)
    return np.concatenate(sum(([im, white] for im in images), [])[:-1], axis=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        env_id, ims = frames(Path(run, "ckpt", select(read_ckpts(run))["max"]))
        f = Path(a.out, f"env_{env_id.split('-')[0].lower()}.png")
        plt.imsave(f, strip(ims))
        print(f"{f} written")

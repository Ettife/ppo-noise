"""Snapshot k = 0: per-sample actor scores on a large batch collected with the policy of one checkpoint.

    python measure.py runs/<run_name>/ckpt/iter_0241.pt

Writes data/<run_name>/<iter_XXXX>/ (see README.md for the content of each file):
    meta.json       settings, shapes, names of the stored coordinates, collection return
    dataset.npz     the collected batch (T, N, ...): obs, act, logp, rew_raw, rew, value, done, adv, ret, ...
    directions.npz  U (D, J): fixed random unit directions in the actor-parameter space
    snap_k00.npz    logp (T, N) and scores at the current actor: score_u = score @ U (T, N, J),
                    score_coord (T, N, C) = selected coordinates of the score
The per-sample PPO gradient is not stored: it is w_b * A_b * score_b, assembled offline (any advantage
normalisation, lambda or clipping can then be chosen in the analysis).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ppo_utils import actor_params, collect, gae, load_checkpoint, random_directions, scores

COORDS = ["actor_logstd", "actor_mean.4.bias"]  # interpretable coordinates stored in full (6 + 6)


def main(a):
    agent, norm, ck = load_checkpoint(a.ckpt)
    args = ck["args"]
    out = Path(a.out, Path(a.ckpt).parent.parent.name, Path(a.ckpt).stem)
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a measurement

    d, ep_returns = collect(agent, norm, args["env_id"], a.num_envs, a.num_steps, a.seed)
    d["adv"], d["ret"] = gae(d["rew"], d["value"], d["done"], d["last_value"], args["gamma"], args["gae_lambda"])

    T, N = a.num_steps, a.num_envs
    obs = torch.as_tensor(d["obs"].reshape(T * N, -1))
    act = torch.as_tensor(d["act"].reshape(T * N, -1))
    params = actor_params(agent)
    sizes = {k: p.numel() for k, p in params.items()}
    U = random_directions(sum(sizes.values()), a.num_dirs, a.dir_seed)
    starts = np.cumsum([0] + list(sizes.values()))
    idx = np.concatenate([np.arange(starts[i], starts[i + 1]) for i, k in enumerate(sizes) if k in COORDS])
    logp, score_u, score_coord = [], [], []
    for i in range(0, T * N, a.chunk):
        lp, sc = scores(agent, obs[i : i + a.chunk], act[i : i + a.chunk])
        logp.append(lp)
        score_u.append(sc @ torch.as_tensor(U))
        score_coord.append(sc[:, idx])
    logp = torch.cat(logp).numpy().reshape(T, N)
    score_u = torch.cat(score_u).numpy().reshape(T, N, -1)
    score_coord = torch.cat(score_coord).numpy().reshape(T, N, -1)

    assert np.allclose(logp, d["logp"], atol=1e-4), "log pi recomputed from the parameters != log pi of the rollout"
    for k, v in {**d, "score_u": score_u, "score_coord": score_coord}.items():
        assert np.all(np.isfinite(v)), f"non-finite values in {k}"
    print(f"k=0: max |w - 1| = {np.abs(np.exp(logp - d['logp']) - 1).max():.1e}  (must be ~0)")

    np.savez_compressed(out / "dataset.npz", **d)
    np.savez_compressed(out / "directions.npz", U=U)
    np.savez_compressed(out / "snap_k00.npz", logp=logp, score_u=score_u, score_coord=score_coord)
    meta = {
        "ckpt": str(a.ckpt), "iteration": ck["iteration"], "global_step": ck["global_step"],
        "env_id": args["env_id"], "gamma": args["gamma"], "gae_lambda": args["gae_lambda"],
        "clip_coef": args["clip_coef"], "num_envs": N, "num_steps": T, "seed": a.seed, "dir_seed": a.dir_seed,
        "param_sizes": sizes, "coords": {k: sizes[k] for k in COORDS},
        "collection_return_mean": float(ep_returns.mean()), "collection_episodes": len(ep_returns),
        "training_return_last10": ck["mean_return_last10"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}  ({T * N} samples, {len(ep_returns)} episodes, return {ep_returns.mean():.1f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--out", default="data")
    p.add_argument("--num-envs", type=int, default=25)
    p.add_argument("--num-steps", type=int, default=2000)
    p.add_argument("--num-dirs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="seed of the collection (environment and actions)")
    p.add_argument("--dir-seed", type=int, default=0, help="seed of the random directions U")
    p.add_argument("--chunk", type=int, default=4096)
    main(p.parse_args())

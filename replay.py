"""Q3: replay the 10 PPO epochs of one checkpoint on one batch, with and without clipping.

    python replay.py runs/<run>/ckpt/iter_XXXX.pt         (after measure.py on the same checkpoint)

Both branches start from the same parameters, Adam state and batch D_upd (2048 fresh transitions, as in one
training iteration) and use the same step size (--lr, default 3e-4, the initial one of training).
    clip    the CleanRL update, unchanged
    noclip  no ratio clipping, no value clipping, no gradient-norm bound (PPO-NoClip of Garg et al. 2021)
After every epoch k, log pi and the projected scores are recomputed on the measurement batch D_meas of
data/<run>/iter_XXXX/ (new samples for the updated policy) and on D_upd (the reused samples).
Writes data/<run>/iter_XXXX/replay/:
    dataset_upd.npz    the batch D_upd (same keys as dataset.npz, shape (2048, 1, ...))
    <branch>_kXX.npz   logp (T, N), score_u (T, N, J) on D_meas;  logp_upd, score_u_upd on D_upd
    log.json           per epoch: loss diagnostics on D_upd, KL and ratio statistics on D_meas
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from ppo_utils import collect, gae, load_checkpoint, scores

EPOCHS = 10


def snapshot(agent, obs, act, U, chunk=4096):
    lp, su = [], []
    for i in range(0, len(obs), chunk):
        a, s = scores(agent, obs[i : i + chunk], act[i : i + chunk])
        lp.append(a), su.append(s @ U)
    return torch.cat(lp).numpy(), torch.cat(su).numpy()


def update(agent, optimizer, batch, args, clip, rng):
    """One epoch of minibatch updates, as in ppo_ckpt.py (clip=True) or without any clipping (clip=False)."""
    b_obs, b_act, b_logp, b_adv, b_ret, b_val = batch
    n = len(b_obs)
    mb = n // args["num_minibatches"]
    eps = args["clip_coef"]
    inds = rng.permutation(n)
    kls, fracs = [], []
    for start in range(0, n, mb):
        i = inds[start : start + mb]
        _, newlogp, entropy, newv = agent.get_action_and_value(b_obs[i], b_act[i])
        logratio = newlogp - b_logp[i]
        ratio = logratio.exp()
        with torch.no_grad():
            kls.append(((ratio - 1) - logratio).mean().item())
            fracs.append(((ratio - 1).abs() > eps).float().mean().item())
        adv = (b_adv[i] - b_adv[i].mean()) / (b_adv[i].std() + 1e-8)
        newv = newv.view(-1)
        if clip:
            pg = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - eps, 1 + eps)).mean()
            v_clipped = b_val[i] + torch.clamp(newv - b_val[i], -eps, eps)
            v_loss = 0.5 * torch.max((newv - b_ret[i]) ** 2, (v_clipped - b_ret[i]) ** 2).mean()
        else:
            pg = (-adv * ratio).mean()
            v_loss = 0.5 * ((newv - b_ret[i]) ** 2).mean()
        loss = pg - args["ent_coef"] * entropy.mean() + args["vf_coef"] * v_loss
        optimizer.zero_grad()
        loss.backward()
        if clip:
            nn.utils.clip_grad_norm_(agent.parameters(), args["max_grad_norm"])
        optimizer.step()
    return {"approx_kl": float(np.mean(kls)), "clipfrac": float(np.mean(fracs))}


def main(a):
    agent0, norm, ck = load_checkpoint(a.ckpt)
    args = ck["args"]
    meas = Path(a.data, Path(a.ckpt).parent.parent.name, Path(a.ckpt).stem)
    out = meas / "replay"
    out.mkdir(exist_ok=False)  # never overwrite

    # D_upd: one training iteration of fresh data, advantages from the critic of the checkpoint
    du, _ = collect(agent0, norm, args["env_id"], args["num_envs"], args["num_steps"], a.seed)
    du["adv"], du["ret"] = gae(du["rew"], du["value"], du["done"], du["last_value"], args["gamma"], args["gae_lambda"])
    n = du["logp"].size
    batch = [torch.as_tensor(du["obs"].reshape(n, -1)), torch.as_tensor(du["act"].reshape(n, -1))] + \
            [torch.as_tensor(du[k].reshape(n)) for k in ("logp", "adv", "ret", "value")]

    # D_meas: the measurement batch
    dm = np.load(meas / "dataset.npz")
    T, N = dm["logp"].shape
    obs, act = torch.as_tensor(dm["obs"].reshape(T * N, -1)), torch.as_tensor(dm["act"].reshape(T * N, -1))
    U = torch.as_tensor(np.load(meas / "directions.npz")["U"])
    logp0 = dm["logp"].ravel()
    assert np.allclose(snapshot(agent0, obs[:4096], act[:4096], U)[0], logp0[:4096], atol=1e-4), \
        "the checkpoint does not reproduce log pi of the measurement"

    np.savez_compressed(out / "dataset_upd.npz", **du)
    sets = {"": (obs, act, (T, N)), "_upd": (batch[0], batch[1], du["logp"].shape)}
    log = {"ckpt": str(a.ckpt), "lr": a.lr, "seed": a.seed, "epochs": EPOCHS, "branches": {}}
    for branch in ("clip", "noclip"):
        agent = copy.deepcopy(agent0)
        optimizer = optim.Adam(agent.parameters(), lr=args["learning_rate"], eps=1e-5)
        optimizer.load_state_dict(ck["optimizer"])
        for g in optimizer.param_groups:
            g["lr"] = a.lr
        rng = np.random.default_rng(a.seed)
        rows = []
        for k in range(1, EPOCHS + 1):
            row = {"epoch": k, **update(agent, optimizer, batch, args, branch == "clip", rng)}
            snap = {}
            for suffix, (o, ac, shape) in sets.items():
                lp, su = snapshot(agent, o, ac, U)
                assert np.all(np.isfinite(lp)) and np.all(np.isfinite(su)), f"non-finite values, {branch} k={k}"
                snap.update({f"logp{suffix}": lp.reshape(shape), f"score_u{suffix}": su.reshape(*shape, -1)})
            np.savez_compressed(out / f"{branch}_k{k:02d}.npz", **snap)
            w = np.exp(snap["logp"].ravel() - logp0)
            row.update({"kl_meas": float(np.mean((w - 1) - np.log(w))), "w_q01": float(np.quantile(w, 0.01)),
                        "w_q99": float(np.quantile(w, 0.99)), "w_max": float(w.max())})
            rows.append(row)
            print(f"{branch} k={k:2d} " + " ".join(f"{c}={v:.4g}" for c, v in row.items() if c != "epoch"), flush=True)
        log["branches"][branch] = rows
    (out / "log.json").write_text(json.dumps(log, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--data", default="data")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1000, help="seed of D_upd and of the minibatch order")
    main(p.parse_args())

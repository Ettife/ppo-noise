"""Shared tools: load a PPO checkpoint, run its policy with frozen normalisation, GAE, per-sample scores.

Conventions (time-major arrays, as in CleanRL):
    shape (T, N, ...) with T = steps per environment, N = parallel environments;
    done[t] = 1 if the episode ended with the transition at step t (terminated or truncated).
"""
import math

import gymnasium as gym
import numpy as np
import torch
from torch.func import functional_call, grad, vmap

from ppo_ckpt import Agent

EPS = 1e-8  # epsilon of gymnasium NormalizeObservation / NormalizeReward (v0.29.1)
CLIP = 10.0  # clipping of normalised observations and rewards in ppo_ckpt.make_env


class FrozenNorm:
    """Observation and reward normalisation of a checkpoint, with the running statistics fixed."""

    def __init__(self, norm: dict):
        self.obs_mean = norm["obs_mean"]
        self.obs_std = np.sqrt(norm["obs_var"] + EPS)
        self.rew_std = math.sqrt(norm["ret_var"] + EPS)

    def obs(self, o):
        return np.clip((o - self.obs_mean) / self.obs_std, -CLIP, CLIP)

    def rew(self, r):
        return np.clip(r / self.rew_std, -CLIP, CLIP)


def make_envs(env_id, num_envs):
    """Same wrappers as ppo_ckpt.make_env, without the (updating) normalisation wrappers."""

    def thunk():
        env = gym.make(env_id)
        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return gym.wrappers.ClipAction(env)

    return gym.vector.SyncVectorEnv([thunk for _ in range(num_envs)])


def load_checkpoint(path):
    """Return (agent, frozen normalisation, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert len(ck["norm"]) == 1, "expected a run with num_envs=1 (one set of normalisation statistics)"
    agent = Agent(make_envs(ck["args"]["env_id"], 1))
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent, FrozenNorm(ck["norm"][0]), ck


@torch.no_grad()
def collect(agent, norm, env_id, num_envs, num_steps, seed):
    """Run the policy for num_steps in num_envs environments; statistics stay frozen."""
    torch.manual_seed(seed)
    envs = make_envs(env_id, num_envs)
    o, _ = envs.reset(seed=seed)
    T, N = num_steps, num_envs
    d = {k: np.zeros((T, N), np.float32) for k in ("logp", "value", "rew_raw", "rew", "terminated", "truncated")}
    d["obs"] = np.zeros((T, N, envs.single_observation_space.shape[0]), np.float32)
    d["act"] = np.zeros((T, N, envs.single_action_space.shape[0]), np.float32)
    ep_returns = []
    for t in range(T):
        s = torch.as_tensor(norm.obs(o), dtype=torch.float32)
        a, logp, _, v = agent.get_action_and_value(s)
        o, r, term, trunc, info = envs.step(a.numpy())
        d["obs"][t], d["act"][t], d["logp"][t], d["value"][t] = s, a, logp, v.flatten()
        d["rew_raw"][t], d["rew"][t], d["terminated"][t], d["truncated"][t] = r, norm.rew(r), term, trunc
        for i in info.get("final_info", []):
            if i is not None and "episode" in i:
                ep_returns.append(float(i["episode"]["r"][0]))
    d["last_value"] = agent.get_value(torch.as_tensor(norm.obs(o), dtype=torch.float32)).flatten().numpy()
    d["done"] = np.maximum(d["terminated"], d["truncated"])  # as in CleanRL: truncation treated as termination
    envs.close()
    return d, np.array(ep_returns)


def gae(rew, value, done, last_value, gamma, lam):
    """GAE of CleanRL, with done[t] referring to the transition at step t. Returns (advantages, lambda-returns)."""
    adv = np.zeros_like(rew)
    last = 0.0
    for t in reversed(range(len(rew))):
        next_value = last_value if t == len(rew) - 1 else value[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * next_value * nonterminal - value[t]
        adv[t] = last = delta + gamma * lam * nonterminal * last
    return adv, adv + value


def actor_params(agent):
    """Actor parameters (mean MLP + log std), detached, in a fixed order."""
    return {k: p.detach() for k, p in agent.named_parameters() if k.startswith("actor")}


def log_prob(agent, params, s, a):
    """log pi(a|s) for ONE sample, as a function of the actor parameters (diagonal Gaussian)."""
    mlp = {k.removeprefix("actor_mean."): v for k, v in params.items() if k.startswith("actor_mean.")}
    mean = functional_call(agent.actor_mean, mlp, (s,))
    log_std = params["actor_logstd"][0]
    return (-0.5 * ((a - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum()


def scores(agent, obs, act):
    """Per-sample log pi(a_b|s_b) (B,) and score grad_theta log pi(a_b|s_b) (B, D), D in the order of actor_params.
    Memory grows as B * D: call it on chunks of a large batch."""
    params = actor_params(agent)
    logp = vmap(lambda s, a: log_prob(agent, params, s, a))(obs, act)
    g = vmap(grad(lambda p, s, a: log_prob(agent, p, s, a)), in_dims=(None, 0, 0))(params, obs, act)
    return logp, torch.cat([g[k].reshape(len(obs), -1) for k in params], dim=1)


def random_directions(dim, n, seed):
    """n fixed unit vectors in R^dim, as columns of a (dim, n) matrix."""
    u = np.random.default_rng(seed).standard_normal((dim, n))
    return (u / np.linalg.norm(u, axis=0)).astype(np.float32)

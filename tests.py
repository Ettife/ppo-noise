"""Correctness checks of ppo_utils (against gymnasium, CleanRL, autograd) and of the stable fit of stats.py.

    python tests.py
"""
import gymnasium as gym
import numpy as np
import torch

from ppo_ckpt import Agent
from ppo_utils import FrozenNorm, actor_params, gae, make_envs, scores

ENV = "HalfCheetah-v4"
rng = np.random.default_rng(0)


def test_frozen_norm_matches_gymnasium():
    """FrozenNorm == gymnasium wrappers + clipping of ppo_ckpt.make_env, when the statistics do not move."""
    env = gym.wrappers.NormalizeReward(gym.wrappers.NormalizeObservation(gym.make(ENV)), gamma=0.99)
    obs_w, ret_w = env.env, env
    obs_w.obs_rms.mean, obs_w.obs_rms.var = rng.normal(size=17), rng.uniform(0.1, 5, size=17)
    ret_w.return_rms.var = 37.0
    obs_w.obs_rms.update = ret_w.return_rms.update = lambda x: None  # freeze
    norm = FrozenNorm({"obs_mean": obs_w.obs_rms.mean, "obs_var": obs_w.obs_rms.var, "ret_var": 37.0})
    o_raw = rng.normal(scale=3, size=17)
    assert np.allclose(np.clip(obs_w.normalize(o_raw), -10, 10), norm.obs(o_raw))
    r_raw = rng.normal(scale=20, size=1)
    assert np.allclose(np.clip(ret_w.normalize(r_raw), -10, 10), norm.rew(r_raw))


def test_gae_matches_cleanrl():
    """gae() == CleanRL loop (CleanRL stores dones shifted by one step: dones[t] = done[t-1])."""
    T, N, gamma, lam = 50, 3, 0.99, 0.95
    rew, value = rng.normal(size=(T, N)), rng.normal(size=(T, N))
    done = (rng.uniform(size=(T, N)) < 0.1).astype(float)
    last_value = rng.normal(size=N)
    adv, ret = gae(rew, value, done, last_value, gamma, lam)

    dones = np.concatenate([np.zeros((1, N)), done[:-1]])  # CleanRL buffer
    next_done, ref, lastgaelam = done[-1], np.zeros_like(rew), 0
    for t in reversed(range(T)):  # copied from ppo_continuous_action.py, lines 237-245
        if t == T - 1:
            nextnonterminal, nextvalues = 1.0 - next_done, last_value
        else:
            nextnonterminal, nextvalues = 1.0 - dones[t + 1], value[t + 1]
        delta = rew[t] + gamma * nextvalues * nextnonterminal - value[t]
        ref[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    assert np.allclose(adv, ref) and np.allclose(ret, ref + value)


def test_scores_match_agent_and_autograd():
    """Per-sample log pi == Agent.get_action_and_value; mean of A_b * score_b == autograd gradient."""
    torch.manual_seed(0)
    agent = Agent(make_envs(ENV, 1))
    with torch.no_grad():  # non-trivial log std
        agent.actor_logstd.copy_(torch.randn_like(agent.actor_logstd) * 0.3)
    obs, act, adv = torch.randn(64, 17), torch.randn(64, 6), torch.randn(64)
    logp, score = scores(agent, obs, act)
    _, logp_ref, _, _ = agent.get_action_and_value(obs, act)
    assert torch.allclose(logp, logp_ref, atol=1e-5)

    params = [p for k, p in agent.named_parameters() if k.startswith("actor")]
    assert [k for k, _ in agent.named_parameters() if k.startswith("actor")] == list(actor_params(agent))
    g_ref = torch.autograd.grad((adv * logp_ref).mean(), params)
    g_ref = torch.cat([g.flatten() for g in g_ref])
    assert score.shape == (64, g_ref.numel())
    assert torch.allclose((adv[:, None] * score).mean(0), g_ref, atol=1e-5)


def test_stable_ml_recovers_known_parameters():
    """fit_stable (Nolan's density, tabulated) on samples of known stable laws, same size as xi_64 (5000)."""
    from scipy.stats import levy_stable

    import stats
    levy_stable.parameterization = "S0"
    for a, b in ((1.5, 0.0), (1.8, 0.5), (2.0, 0.0)):
        x = levy_stable.rvs(a, b, loc=0.3, scale=2.0, size=5000, random_state=1)
        f = stats.fit_stable(x)
        assert abs(f["alpha"] - a) < 0.08 and abs(f["beta"] - b) < 0.3 * (a < 2) + 1.0 * (a == 2), (a, b, f)
        assert abs(f["gamma"] / 2.0 - 1) < 0.08, (a, b, f)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"ok  {name}")

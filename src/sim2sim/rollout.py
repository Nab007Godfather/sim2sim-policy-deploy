"""Run exported policies in the Python environment (what gets evaluated is what gets deployed)."""

from __future__ import annotations

import numpy as np

from sim2sim.env import ReachEnv
from sim2sim.params import PlantParams
from sim2sim.plant import N_JOINTS, forward_kinematics
from sim2sim.policy_io import NumpyPolicy


def run_episode(
    policy: NumpyPolicy,
    env: ReachEnv,
    q0: np.ndarray,
    target: np.ndarray,
    params: PlantParams,
) -> float:
    """Roll out one full episode and return the final tip-to-target distance in metres."""
    obs, _ = env.reset(options={"q0": q0, "target": target, "params": params})
    info: dict = {}
    truncated = False
    while not truncated:
        obs, _, _, truncated, info = env.step(policy.act(obs))
    return float(info["dist"])


def sample_episodes(n: int, seed: int, q_range: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Fixed initial joint angles and reachable targets, shared by every policy and level."""
    rng = np.random.default_rng(seed)
    q0 = rng.uniform(-q_range, q_range, (n, N_JOINTS))
    goals = rng.uniform(-q_range, q_range, (n, N_JOINTS))
    targets = np.stack([forward_kinematics(g) for g in goals])
    return q0, targets

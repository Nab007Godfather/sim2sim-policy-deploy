"""Gymnasium reaching task: drive the arm tip to a target in the x-z plane."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim2sim.params import NOMINAL, PlantParams, sample_dr
from sim2sim.plant import N_JOINTS, ArmPlant, forward_kinematics

MAX_STEPS = 150  # 3 s at 50 Hz
SUCCESS_RADIUS = 0.03  # metres, checked on the final step
Q_INIT_RANGE = 2.0  # initial and target joint angles are drawn from U(-2, 2) rad
OBS_DIM = 8


def build_obs(q: np.ndarray, qd: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Observation: [cos q1, sin q1, cos q2, sin q2, 0.1*qd1, 0.1*qd2, target - tip (x, z)].

    The C++ deployment (deploy_loop.cpp, policy_node.cpp) re-implements exactly this.
    """
    rel = target - forward_kinematics(q)
    return np.array(
        [
            np.cos(q[0]),
            np.sin(q[0]),
            np.cos(q[1]),
            np.sin(q[1]),
            0.1 * qd[0],
            0.1 * qd[1],
            rel[0],
            rel[1],
        ],
        dtype=np.float32,
    )


class ReachEnv(gym.Env):
    """Reach a random target. Reward: -distance - 0.01*|a|^2 + 1 when within 3 cm."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        params: PlantParams | None = None,
        randomize: bool = False,
        max_steps: int = MAX_STEPS,
    ):
        super().__init__()
        self.plant = ArmPlant()
        self.base_params = params or NOMINAL
        self.randomize = randomize
        self.max_steps = max_steps
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (N_JOINTS,), np.float32)
        self.params = self.base_params
        self.target = np.zeros(2)
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        params = options.get("params")
        if params is None:
            params = sample_dr(self.np_random) if self.randomize else self.base_params
        q0 = np.asarray(
            options.get("q0", self.np_random.uniform(-Q_INIT_RANGE, Q_INIT_RANGE, N_JOINTS))
        )
        q_goal = self.np_random.uniform(-Q_INIT_RANGE, Q_INIT_RANGE, N_JOINTS)
        self.target = np.asarray(options.get("target", forward_kinematics(q_goal)))
        self.params = params
        self.plant.set_params(params)
        self.plant.reset(q0)
        self._steps = 0
        return self._observe(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.plant.step(action)
        self._steps += 1
        dist = float(np.linalg.norm(self.target - forward_kinematics(self.plant.q)))
        reward = -dist - 0.01 * float(action @ action) + (1.0 if dist < SUCCESS_RADIUS else 0.0)
        truncated = self._steps >= self.max_steps
        info = {"dist": dist}
        if truncated:
            info["is_success"] = dist < SUCCESS_RADIUS
        return self._observe(), reward, False, truncated, info

    def _observe(self) -> np.ndarray:
        q, qd = self.plant.q, self.plant.qd
        std = self.params.obs_noise_std
        if std > 0:
            q = q + self.np_random.normal(0.0, std, N_JOINTS)
            qd = qd + self.np_random.normal(0.0, 10.0 * std, N_JOINTS)
        return build_obs(q, qd, self.target)

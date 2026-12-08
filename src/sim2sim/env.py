"""Gymnasium reaching task: drive the arm tip to a target in the x-z plane.

Observation history (``history`` = H):
    H == 1  the 8-d observation of ``build_obs`` (no history; the original policy input)
    H >= 2  H frames, newest first; frame = build_obs (8) + the clipped command sent on the
            previous control step (2), so the policy input is 10*H floats. On reset every slot
            holds the first frame with a zero command. With past commands in its input the policy
            can infer how late its commands take effect (actuation delay).
The C++ deployment (cpp/include/sim2sim/observation.hpp) re-implements exactly this.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim2sim.params import NOMINAL, PlantParams, sample_dr
from sim2sim.plant import N_JOINTS, ArmPlant, forward_kinematics

MAX_STEPS = 150  # 3 s at 50 Hz
SUCCESS_RADIUS = 0.03  # metres, checked on the final step
Q_INIT_RANGE = 2.0  # initial and target joint angles are drawn from U(-2, 2) rad
OBS_DIM = 8  # one observation without history
FRAME_DIM = OBS_DIM + N_JOINTS  # one history frame: observation + previous command
MAX_HISTORY = 32


def obs_dim_for_history(history: int) -> int:
    """Policy input size for a history length."""
    if not 1 <= history <= MAX_HISTORY:
        raise ValueError(f"history must be in [1, {MAX_HISTORY}], got {history}")
    return OBS_DIM if history == 1 else history * FRAME_DIM


def history_for_obs_dim(dim: int) -> int:
    """Inverse of obs_dim_for_history: recover H from an exported policy's input size."""
    if dim == OBS_DIM:
        return 1
    if dim % FRAME_DIM == 0 and 2 <= dim // FRAME_DIM <= MAX_HISTORY:
        return dim // FRAME_DIM
    raise ValueError(f"policy input size {dim} matches no observation history")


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
        history: int = 1,
    ):
        super().__init__()
        self.plant = ArmPlant()
        self.base_params = params or NOMINAL
        self.randomize = randomize
        self.max_steps = max_steps
        self.history = history
        self._frames: deque[np.ndarray] = deque(maxlen=history)
        dim = obs_dim_for_history(history)
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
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
        first = self._frame(self._observe(), np.zeros(N_JOINTS))
        self._frames.clear()
        self._frames.extend(first for _ in range(self.history))
        return self._stack(), {}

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
        self._frames.appendleft(self._frame(self._observe(), action))
        return self._stack(), reward, False, truncated, info

    def _frame(self, obs: np.ndarray, command: np.ndarray) -> np.ndarray:
        if self.history == 1:
            return obs
        return np.concatenate([obs, np.asarray(command, dtype=np.float32)])

    def _stack(self) -> np.ndarray:
        """Policy input: the frames, newest first (just the observation when history == 1)."""
        return np.concatenate(self._frames)

    def _observe(self) -> np.ndarray:
        q, qd = self.plant.q, self.plant.qd
        std = self.params.obs_noise_std
        if std > 0:
            q = q + self.np_random.normal(0.0, std, N_JOINTS)
            qd = qd + self.np_random.normal(0.0, 10.0 * std, N_JOINTS)
        return build_obs(q, qd, self.target)

"""MuJoCo planar two-link arm whose dynamics can be perturbed (the 'plant')."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from sim2sim.params import PlantParams

ASSET_PATH = Path(__file__).parent / "assets" / "arm.xml"
LINK_LENGTHS = (0.3, 0.3)  # keep in sync with arm.xml and deploy_loop.cpp
FRAME_SKIP = 4  # 4 x 5 ms physics steps = one 20 ms (50 Hz) control step
N_JOINTS = 2


def forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Tip position (x, z) in metres for joint angles q = (shoulder, elbow)."""
    l1, l2 = LINK_LENGTHS
    return np.array(
        [
            l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1]),
            l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1]),
        ]
    )


class ArmPlant:
    """The simulated robot. `set_params` perturbs it; `step` advances one control period."""

    def __init__(self, xml_path: str | Path = ASSET_PATH):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        body = mujoco.mjtObj.mjOBJ_BODY
        self._links = [mujoco.mj_name2id(m, body, name) for name in ("link1", "link2")]
        self._base_mass = m.body_mass.copy()
        self._base_inertia = m.body_inertia.copy()
        self._base_damping = m.dof_damping.copy()
        self._base_gear = m.actuator_gear[:, 0].copy()
        self._queue: deque[np.ndarray] = deque()
        self.params = PlantParams()
        self.set_params(self.params)

    def set_params(self, p: PlantParams) -> None:
        m = self.model
        for i in self._links:
            m.body_mass[i] = self._base_mass[i] * p.mass_scale
            m.body_inertia[i] = self._base_inertia[i] * p.mass_scale
        m.dof_damping[:] = self._base_damping * p.damping_scale
        m.dof_frictionloss[:] = p.frictionloss
        m.actuator_gear[:, 0] = self._base_gear * p.gear_scale
        mujoco.mj_setConst(m, self.data)
        self.params = p

    def reset(self, q0: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = q0
        mujoco.mj_forward(self.model, self.data)
        self._queue = deque(np.zeros(N_JOINTS) for _ in range(self.params.delay_steps))

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply a normalised torque command in [-1, 1]^2 (after the actuation delay).

        Returns the command that was actually applied.
        """
        self._queue.append(np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0))
        applied = self._queue.popleft()
        self.data.ctrl[:] = applied
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        return applied

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos.copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel.copy()

    def tip_from_simulator(self) -> np.ndarray:
        """Tip (x, z) read from MuJoCo itself; used only to test forward_kinematics."""
        site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        pos = self.data.site_xpos[site]
        return np.array([pos[0], pos[2]])

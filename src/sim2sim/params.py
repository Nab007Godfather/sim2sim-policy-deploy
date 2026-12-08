"""Plant parameters: the training distribution and the held-out 'real' plant.

Training never sees HELD_OUT. Every field of HELD_OUT lies outside the randomisation
range used by the domain-randomised policy, so evaluating on it measures extrapolation,
not interpolation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PlantParams:
    """Dynamics and sensing parameters of the arm.

    mass_scale     multiplies link masses and inertias
    damping_scale  multiplies joint viscous damping
    frictionloss   Coulomb friction (N*m) on both joints
    gear_scale     multiplies motor gear ratios (torque authority)
    delay_steps    actuation delay in control steps (1 step = 20 ms)
    obs_noise_std  std (rad) of Gaussian noise on measured joint angles
                   (joint velocities get 10x this, in rad/s)
    """

    mass_scale: float = 1.0
    damping_scale: float = 1.0
    frictionloss: float = 0.0
    gear_scale: float = 1.0
    delay_steps: int = 0
    obs_noise_std: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_text(self) -> str:
        """key value lines consumed by cpp/apps/deploy_loop.cpp (noise is not modelled there)."""
        return (
            f"mass_scale {self.mass_scale!r}\n"
            f"damping_scale {self.damping_scale!r}\n"
            f"frictionloss {self.frictionloss!r}\n"
            f"gear_scale {self.gear_scale!r}\n"
            f"delay_steps {self.delay_steps}\n"
        )


NOMINAL = PlantParams()

# The stand-in for the "real" robot: outside the training distribution on every axis.
HELD_OUT = PlantParams(
    mass_scale=1.6,
    damping_scale=3.0,
    frictionloss=0.04,
    gear_scale=0.7,
    delay_steps=2,
    obs_noise_std=0.02,
)

# Domain-randomisation ranges used while training (inclusive of the endpoints).
DR_RANGES = {
    "mass_scale": (0.7, 1.3),
    "damping_scale": (0.5, 2.0),
    "frictionloss": (0.0, 0.02),
    "gear_scale": (0.8, 1.2),
    "obs_noise_std": (0.0, 0.01),
}
DR_DELAY_CHOICES = (0, 1)


def sample_dr(rng: np.random.Generator) -> PlantParams:
    """Draw one randomised plant from the training distribution."""
    drawn = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in DR_RANGES.items()}
    drawn["delay_steps"] = int(rng.choice(DR_DELAY_CHOICES))
    return PlantParams(**drawn)


def at_level(level: float) -> PlantParams:
    """Linear path from NOMINAL (level 0) to HELD_OUT (level 1); level > 1 extrapolates."""
    fields = ("mass_scale", "damping_scale", "frictionloss", "gear_scale", "obs_noise_std")
    values = {
        f: getattr(NOMINAL, f) + level * (getattr(HELD_OUT, f) - getattr(NOMINAL, f))
        for f in fields
    }
    values["delay_steps"] = int(round(level * HELD_OUT.delay_steps))
    return PlantParams(**values)

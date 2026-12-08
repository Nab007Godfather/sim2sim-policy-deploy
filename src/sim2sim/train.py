"""Train a PPO reaching policy, with or without domain randomisation, then export it."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium
import mujoco
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from sim2sim.env import ReachEnv
from sim2sim.export import export_run

N_ENVS = 8


def make_env(randomize: bool, seed: int, rank: int, history: int = 1):
    def _init():
        env = ReachEnv(randomize=randomize, history=history)
        env.reset(seed=seed * 1000 + rank)
        return Monitor(env)

    return _init


def train(mode: str, seed: int, steps: int, out_dir: str | Path, history: int = 1) -> dict:
    """mode is 'nominal' (fixed plant) or 'dr' (domain-randomised plant).

    history > 1 gives the policy its last `history` observations and commands (see env.py).
    """
    if mode not in {"nominal", "dr"}:
        raise ValueError("mode must be 'nominal' or 'dr'")
    torch.set_num_threads(1)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    venv = DummyVecEnv([make_env(mode == "dr", seed, i, history) for i in range(N_ENVS)])
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=256,
        batch_size=512,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.98,
        gae_lambda=0.95,
        seed=seed,
        device="cpu",
        policy_kwargs={
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
            "activation_fn": nn.Tanh,
        },
        verbose=0,
    )
    start = time.perf_counter()
    model.learn(total_timesteps=steps)
    wall = time.perf_counter() - start
    model.save(out / "model.zip")
    export_meta = export_run(out / "model.zip", out)
    meta = {
        "mode": mode,
        "seed": seed,
        "history": history,
        "total_timesteps": steps,
        "wall_seconds": round(wall, 1),
        "env_steps_per_second": round(steps / wall, 1),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "gymnasium": gymnasium.__version__,
            "mujoco": mujoco.__version__,
        },
        "export": export_meta,
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["nominal", "dr"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--history", type=int, default=1, help="observation frames (1 = none)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    meta = train(args.mode, args.seed, args.steps, args.out, args.history)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

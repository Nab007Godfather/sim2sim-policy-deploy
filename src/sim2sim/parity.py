"""Closed-loop parity: the C++ deploy_loop must reproduce the Python rollout.

generate: write episodes.txt, params.txt and expected_final.txt (Python reference results)
compare:  check the final distances printed by deploy_loop against the reference
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np

from sim2sim.env import ReachEnv, history_for_obs_dim
from sim2sim.params import HELD_OUT, PlantParams
from sim2sim.policy_io import NumpyPolicy
from sim2sim.rollout import run_episode, sample_episodes


def parity_params() -> PlantParams:
    """Held-out plant without observation noise (the C++ plant has no noise model)."""
    return dataclasses.replace(HELD_OUT, obs_noise_std=0.0)


def generate(policy_path: Path, out_dir: Path, n: int = 20, seed: int = 4242) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = NumpyPolicy.load(policy_path)
    q0s, targets = sample_episodes(n, seed)
    params = parity_params()
    env = ReachEnv(history=history_for_obs_dim(policy.in_dim))
    expected = [run_episode(policy, env, q0s[i], targets[i], params) for i in range(n)]
    with open(out_dir / "episodes.txt", "w") as f:
        for q0, tgt in zip(q0s, targets, strict=True):
            f.write(" ".join(repr(float(v)) for v in (*q0, *tgt)) + "\n")
    (out_dir / "params.txt").write_text(params.to_text())
    (out_dir / "expected_final.txt").write_text("\n".join(f"{d!r}" for d in expected) + "\n")


def compare(expected_path: Path, actual_path: Path, tol: float) -> float:
    expected = np.loadtxt(expected_path)
    actual = np.loadtxt(actual_path)
    if expected.shape != actual.shape:
        raise AssertionError(f"episode count mismatch: {expected.shape} vs {actual.shape}")
    worst = float(np.abs(expected - actual).max())
    if worst > tol:
        raise AssertionError(f"C++ vs Python final-distance mismatch {worst:.2e} > {tol:.0e}")
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--policy", required=True)
    gen.add_argument("--out", required=True)
    gen.add_argument("--episodes", type=int, default=20)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--expected", required=True)
    cmp_.add_argument("--actual", required=True)
    cmp_.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()
    if args.cmd == "generate":
        generate(Path(args.policy), Path(args.out), args.episodes)
    else:
        worst = compare(Path(args.expected), Path(args.actual), args.tol)
        print(f"parity OK: max |C++ - Python| final distance = {worst:.2e} m")


if __name__ == "__main__":
    main()

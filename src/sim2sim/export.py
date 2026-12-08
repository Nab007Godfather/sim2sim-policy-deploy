"""Export a trained Stable-Baselines3 PPO actor to policy.bin (+ golden.bin) for C++."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from sim2sim.policy_io import NumpyPolicy, write_golden, write_policy


def extract_layers(model: PPO) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the deterministic actor as [(W, b), ...]: tanh MLP + linear output layer."""
    policy = model.policy
    hidden = list(policy.mlp_extractor.policy_net)
    for module in hidden:
        if not isinstance(module, (nn.Linear, nn.Tanh)):
            raise ValueError(f"unsupported module in actor: {type(module).__name__}")
    linears = [m for m in hidden if isinstance(m, nn.Linear)] + [policy.action_net]
    return [
        (
            m.weight.detach().cpu().numpy().astype(np.float32),
            m.bias.detach().cpu().numpy().astype(np.float32),
        )
        for m in linears
    ]


def verify_against_torch(model: PPO, policy: NumpyPolicy, n: int = 64, tol: float = 1e-5) -> float:
    """Max |torch actor mean - numpy forward| over random observations; raises above tol."""
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((n, policy.in_dim)).astype(np.float32)
    with torch.no_grad():
        mean = model.policy.get_distribution(torch.as_tensor(obs)).distribution.mean.numpy()
    ours = np.stack([policy.raw(x) for x in obs])
    err = float(np.abs(mean - ours).max())
    if err > tol:
        raise AssertionError(f"export mismatch: max abs error {err:.2e} > {tol:.0e}")
    return err


def export_run(model_zip: str | Path, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(model_zip), device="cpu")
    layers = extract_layers(model)
    policy = NumpyPolicy(layers)
    err = verify_against_torch(model, policy)
    write_policy(out / "policy.bin", layers)
    write_golden(out / "golden.bin", policy)
    meta = {
        "layer_sizes": [layers[0][0].shape[1]] + [w.shape[0] for w, _ in layers],
        "torch_vs_numpy_max_abs_error": err,
        "policy_sha256": hashlib.sha256((out / "policy.bin").read_bytes()).hexdigest(),
    }
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_zip")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(export_run(args.model_zip, args.out), indent=2))


if __name__ == "__main__":
    main()

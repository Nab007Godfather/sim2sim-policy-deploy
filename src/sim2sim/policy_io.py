"""Binary policy format shared by Python and C++, plus a NumPy reference forward pass.

policy.bin (little-endian)
    "MLP1"                         4 bytes magic
    int32  n_layers
    per layer:
        int32 in_dim, int32 out_dim
        float32 W[out_dim][in_dim]   row-major
        float32 b[out_dim]
Hidden layers use tanh; the last layer is linear. Clipping to [-1, 1] happens outside.

golden.bin (little-endian), used by the C++ parity test
    int32 n, int32 in_dim, int32 out_dim
    float32 inputs[n][in_dim]
    float32 outputs[n][out_dim]      raw network outputs from the Python reference
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

MAGIC = b"MLP1"
Layer = tuple[np.ndarray, np.ndarray]  # (W[out, in], b[out]), float32


def write_policy(path: str | Path, layers: list[Layer]) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<i", len(layers)))
        for w, b in layers:
            out_dim, in_dim = w.shape
            assert b.shape == (out_dim,)
            f.write(struct.pack("<ii", in_dim, out_dim))
            f.write(np.ascontiguousarray(w, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())


def read_policy(path: str | Path) -> list[Layer]:
    raw = Path(path).read_bytes()
    if raw[:4] != MAGIC:
        raise ValueError("bad magic: not a sim2sim policy file")
    (n_layers,) = struct.unpack_from("<i", raw, 4)
    if not 1 <= n_layers <= 16:
        raise ValueError(f"implausible layer count {n_layers}")
    offset, layers, prev_out = 8, [], None
    for _ in range(n_layers):
        in_dim, out_dim = struct.unpack_from("<ii", raw, offset)
        offset += 8
        if prev_out is not None and in_dim != prev_out:
            raise ValueError("layer dimensions do not chain")
        n_w, n_b = in_dim * out_dim, out_dim
        if offset + 4 * (n_w + n_b) > len(raw):
            raise ValueError("file is truncated")
        w = np.frombuffer(raw, dtype="<f4", count=n_w, offset=offset).reshape(out_dim, in_dim)
        offset += 4 * n_w
        b = np.frombuffer(raw, dtype="<f4", count=n_b, offset=offset)
        offset += 4 * n_b
        layers.append((w.astype(np.float32), b.astype(np.float32)))
        prev_out = out_dim
    if offset != len(raw):
        raise ValueError("trailing bytes after last layer")
    return layers


class NumpyPolicy:
    """Reference implementation of exactly what the C++ code computes."""

    def __init__(self, layers: list[Layer]):
        # Force float32 so NumPy 2 never promotes the forward pass to float64.
        self.layers = [
            (np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32))
            for w, b in layers
        ]
        layers = self.layers
        self.in_dim = layers[0][0].shape[1]
        self.out_dim = layers[-1][0].shape[0]

    @classmethod
    def load(cls, path: str | Path) -> NumpyPolicy:
        return cls(read_policy(path))

    def raw(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return x

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(self.raw(obs), -1.0, 1.0)


def write_golden(path: str | Path, policy: NumpyPolicy, n: int = 256, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    inputs = rng.standard_normal((n, policy.in_dim)).astype(np.float32)
    outputs = np.stack([policy.raw(x) for x in inputs]).astype(np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("<iii", n, policy.in_dim, policy.out_dim))
        f.write(inputs.astype("<f4").tobytes())
        f.write(outputs.astype("<f4").tobytes())


def make_random_policy(seed: int = 0, sizes: tuple[int, ...] = (8, 64, 64, 2)) -> NumpyPolicy:
    """Deterministic random weights, used for CI fixtures (implementation tests, not control)."""
    rng = np.random.default_rng(seed)
    layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
        w = (rng.standard_normal((fan_out, fan_in)) / np.sqrt(fan_in)).astype(np.float32)
        b = (0.1 * rng.standard_normal(fan_out)).astype(np.float32)
        layers.append((w, b))
    return NumpyPolicy(layers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a random-weight policy and golden file.")
    parser.add_argument("fixture", help="the only sub-command")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = make_random_policy(args.seed)
    write_policy(out / "policy.bin", policy.layers)
    write_golden(out / "golden.bin", policy)
    print(f"wrote {out / 'policy.bin'} and {out / 'golden.bin'}")


if __name__ == "__main__":
    main()

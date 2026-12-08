import struct

import numpy as np
import pytest
from stable_baselines3 import PPO

from sim2sim.env import ReachEnv, obs_dim_for_history
from sim2sim.export import export_run
from sim2sim.policy_io import (
    NumpyPolicy,
    make_random_policy,
    read_policy,
    write_golden,
    write_policy,
)


def test_policy_roundtrip(tmp_path):
    policy = make_random_policy(seed=3)
    write_policy(tmp_path / "p.bin", policy.layers)
    loaded = NumpyPolicy.load(tmp_path / "p.bin")
    assert [w.shape for w, _ in loaded.layers] == [(64, 8), (64, 64), (2, 64)]
    obs = np.random.default_rng(0).standard_normal(8).astype(np.float32)
    assert policy.raw(obs).dtype == np.float32
    np.testing.assert_array_equal(policy.raw(obs), loaded.raw(obs))


def test_forward_matches_a_manual_two_layer_computation():
    w1, b1 = np.array([[1.0, -1.0]], np.float32), np.array([0.5], np.float32)
    w2, b2 = np.array([[2.0]], np.float32), np.array([-1.0], np.float32)
    policy = NumpyPolicy([(w1, b1), (w2, b2)])
    expected = 2.0 * np.tanh(1.0 * 0.3 - 1.0 * 0.1 + 0.5) - 1.0
    np.testing.assert_allclose(policy.raw(np.array([0.3, 0.1])), [expected], rtol=1e-6)


def test_act_clips_to_unit_range():
    big = NumpyPolicy([(np.array([[100.0]], np.float32), np.array([0.0], np.float32))])
    assert big.act(np.array([1.0]))[0] == 1.0
    assert big.act(np.array([-1.0]))[0] == -1.0


@pytest.mark.parametrize("damage", ["magic", "truncate", "trailing", "dims"])
def test_reader_rejects_corrupt_files(tmp_path, damage):
    good = make_random_policy().layers
    write_policy(tmp_path / "p.bin", good)
    raw = bytearray((tmp_path / "p.bin").read_bytes())
    if damage == "magic":
        raw[:4] = b"XXXX"
    elif damage == "truncate":
        raw = raw[:-3]
    elif damage == "trailing":
        raw += b"\x00\x00\x00\x00"
    else:  # make the second layer's input dim not match the first layer's output
        first_layer_bytes = 8 + 8 + 4 * (64 * 8 + 64)  # header + dims + W1 + b1
        raw[first_layer_bytes : first_layer_bytes + 4] = struct.pack("<i", 63)
    (tmp_path / "bad.bin").write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        read_policy(tmp_path / "bad.bin")


def test_golden_file_layout(tmp_path):
    policy = make_random_policy()
    write_golden(tmp_path / "g.bin", policy, n=10)
    raw = (tmp_path / "g.bin").read_bytes()
    n, in_dim, out_dim = struct.unpack_from("<iii", raw, 0)
    assert (n, in_dim, out_dim) == (10, 8, 2)
    assert len(raw) == 12 + 4 * n * (in_dim + out_dim)


@pytest.mark.parametrize("history", [1, 4])
def test_exported_ppo_actor_matches_torch(tmp_path, history):
    """Train for a handful of steps, export, and check numpy == torch on the actor mean."""
    env = ReachEnv(history=history)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=64,
        batch_size=64,
        seed=0,
        device="cpu",
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
    )
    model.learn(total_timesteps=128)
    model.save(tmp_path / "model.zip")
    meta = export_run(tmp_path / "model.zip", tmp_path)  # raises if torch != numpy
    assert meta["layer_sizes"] == [obs_dim_for_history(history), 64, 64, 2]
    assert meta["torch_vs_numpy_max_abs_error"] < 1e-5
    assert (tmp_path / "policy.bin").exists() and (tmp_path / "golden.bin").exists()

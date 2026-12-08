"""Closed-loop C++ vs Python parity. Skipped unless the C++ app has been built (`make cpp`)."""

import subprocess
from pathlib import Path

import pytest

from sim2sim.parity import compare, generate
from sim2sim.policy_io import make_random_policy, write_policy

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "build" / "cpp" / "deploy_loop"
MODEL = ROOT / "src" / "sim2sim" / "assets" / "arm.xml"

pytestmark = pytest.mark.skipif(not DEPLOY.exists(), reason="run `make cpp` first")


def run_cpp(policy, parity_dir, params_name="params.txt", out_name="actual_final.txt"):
    out = parity_dir / out_name
    subprocess.run(
        [
            str(DEPLOY),
            "--policy",
            str(policy),
            "--model",
            str(MODEL),
            "--params",
            str(parity_dir / params_name),
            "--episodes",
            str(parity_dir / "episodes.txt"),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def test_cpp_closed_loop_reproduces_python_on_the_held_out_plant(tmp_path):
    policy = tmp_path / "policy.bin"
    write_policy(policy, make_random_policy(seed=11).layers)
    generate(policy, tmp_path, n=10)
    actual = run_cpp(policy, tmp_path)
    assert compare(tmp_path / "expected_final.txt", actual, tol=1e-3) < 1e-3


def test_cpp_closed_loop_reproduces_python_with_observation_history(tmp_path):
    """A 4-frame history policy (40 inputs): the C++ history buffer must match ReachEnv's."""
    policy = tmp_path / "policy.bin"
    write_policy(policy, make_random_policy(seed=12, sizes=(40, 64, 64, 2)).layers)
    generate(policy, tmp_path, n=10)
    actual = run_cpp(policy, tmp_path)
    assert compare(tmp_path / "expected_final.txt", actual, tol=1e-3) < 1e-3


def test_the_parity_check_can_fail(tmp_path):
    """Negative control: a wrong actuation delay in the C++ plant must be detected."""
    policy = tmp_path / "policy.bin"
    write_policy(policy, make_random_policy(seed=11).layers)
    generate(policy, tmp_path, n=10)
    (tmp_path / "wrong.txt").write_text(
        (tmp_path / "params.txt").read_text().replace("delay_steps 2", "delay_steps 0")
    )
    actual = run_cpp(policy, tmp_path, params_name="wrong.txt", out_name="wrong_final.txt")
    with pytest.raises(AssertionError):
        compare(tmp_path / "expected_final.txt", actual, tol=1e-3)

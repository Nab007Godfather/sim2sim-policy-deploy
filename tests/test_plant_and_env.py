import dataclasses

import mujoco
import numpy as np
import pytest

from sim2sim.env import (
    FRAME_DIM,
    MAX_STEPS,
    OBS_DIM,
    ReachEnv,
    build_obs,
    history_for_obs_dim,
    obs_dim_for_history,
)
from sim2sim.params import DR_DELAY_CHOICES, DR_RANGES, HELD_OUT, NOMINAL, at_level, sample_dr
from sim2sim.plant import ArmPlant, forward_kinematics


def test_forward_kinematics_matches_mujoco():
    plant = ArmPlant()
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(-2.5, 2.5, 2)
        plant.reset(q)
        np.testing.assert_allclose(forward_kinematics(q), plant.tip_from_simulator(), atol=1e-9)


def test_params_are_applied_to_the_model():
    plant = ArmPlant()
    base_mass = plant.model.body_mass.copy()
    base_gear = plant.model.actuator_gear[:, 0].copy()
    base_damping = plant.model.dof_damping.copy()
    plant.set_params(HELD_OUT)
    np.testing.assert_allclose(plant.model.body_mass[1:], base_mass[1:] * HELD_OUT.mass_scale)
    np.testing.assert_allclose(plant.model.actuator_gear[:, 0], base_gear * HELD_OUT.gear_scale)
    np.testing.assert_allclose(plant.model.dof_damping, base_damping * HELD_OUT.damping_scale)
    np.testing.assert_allclose(plant.model.dof_frictionloss, HELD_OUT.frictionloss)
    plant.set_params(NOMINAL)  # and they must be reversible
    np.testing.assert_allclose(plant.model.body_mass, base_mass)


def test_actuation_delay_shifts_the_applied_command():
    plant = ArmPlant()
    plant.set_params(at_level(0.0).__class__(delay_steps=2))
    plant.reset(np.zeros(2))
    commands = [np.array([0.1 * (k + 1), 0.0]) for k in range(5)]
    applied = [plant.step(c)[0] for c in commands]
    np.testing.assert_allclose(applied, [0.0, 0.0, 0.1, 0.2, 0.3])


def test_gravity_pulls_an_unpowered_arm_down():
    plant = ArmPlant()
    plant.reset(np.array([0.0, 0.0]))  # horizontal
    for _ in range(10):
        plant.step(np.zeros(2))
    assert plant.tip_from_simulator()[1] < -0.01


def test_env_shapes_and_truncation():
    env = ReachEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    for step in range(MAX_STEPS):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and not terminated
        assert truncated == (step == MAX_STEPS - 1)
    assert "is_success" in info


def test_env_is_reproducible_for_a_seed():
    def rollout(seed):
        env = ReachEnv(randomize=True)
        obs, _ = env.reset(seed=seed)
        trace = [obs]
        for _ in range(20):
            obs, *_ = env.step(np.array([0.3, -0.2]))
            trace.append(obs)
        return np.stack(trace)

    np.testing.assert_array_equal(rollout(5), rollout(5))
    assert not np.array_equal(rollout(5), rollout(6))


def test_reset_options_are_honoured():
    env = ReachEnv()
    q0, target = np.array([0.5, -0.5]), np.array([0.2, 0.3])
    quiet = dataclasses.replace(HELD_OUT, obs_noise_std=0.0)
    obs, _ = env.reset(options={"q0": q0, "target": target, "params": quiet})
    np.testing.assert_allclose(env.target, target)
    assert env.params == quiet
    np.testing.assert_allclose(obs, build_obs(q0, np.zeros(2), target), atol=1e-6)


def test_dr_samples_stay_inside_ranges_and_held_out_stays_outside():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = sample_dr(rng)
        for name, (lo, hi) in DR_RANGES.items():
            assert lo <= getattr(p, name) <= hi
        assert p.delay_steps in DR_DELAY_CHOICES
    for name in ("mass_scale", "damping_scale", "frictionloss", "gear_scale", "obs_noise_std"):
        lo, hi = DR_RANGES[name]
        assert not lo <= getattr(HELD_OUT, name) <= hi, name
    assert HELD_OUT.delay_steps not in DR_DELAY_CHOICES


def test_at_level_endpoints():
    assert at_level(0.0) == NOMINAL
    assert at_level(1.0) == HELD_OUT


def test_a_hand_written_controller_can_reach_the_target_on_the_nominal_plant():
    """The task is solvable: gravity-compensated PD towards a known joint-space goal.

    The elbow is light (about 0.012 kg*m^2), so its damping gain must stay small or the 50 Hz
    loop chatters; this is also why the learned policy has to cope with fast dynamics.
    """
    env = ReachEnv()
    q_goal = np.array([0.8, -0.6])
    env.reset(options={"q0": np.zeros(2), "target": forward_kinematics(q_goal)})
    model = env.plant.model
    scratch = mujoco.MjData(model)
    gear = model.actuator_gear[:, 0]

    def gravity_feedforward(q):
        scratch.qpos[:], scratch.qvel[:] = q, 0.0
        mujoco.mj_forward(model, scratch)
        return scratch.qfrc_bias / gear

    info = {}
    for _ in range(MAX_STEPS):
        q, qd = env.plant.q, env.plant.qd
        action = gravity_feedforward(q) + 1.0 * (q_goal - q) - np.array([0.15, 0.05]) * qd
        _, _, _, _, info = env.step(action)
    assert info["dist"] < 0.01


def test_env_rejects_nothing_silently_for_bad_actions_by_clipping():
    env = ReachEnv()
    env.reset(seed=1)
    obs, *_ = env.step(np.array([50.0, -50.0]))  # clipped to [-1, 1], must not blow up
    assert np.all(np.isfinite(obs))


@pytest.mark.parametrize("level", [0.0, 0.5, 1.0, 1.5])
def test_simulation_stays_finite_under_every_perturbation_level(level):
    env = ReachEnv(params=at_level(level))
    env.reset(seed=0)
    for _ in range(MAX_STEPS):
        obs, *_ = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs))


def test_history_one_is_the_original_observation():
    env = ReachEnv(history=1)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) == env.observation_space.shape


def test_history_frames_are_newest_first_with_the_previous_command():
    history = 3
    env = ReachEnv(history=history)
    q0, target = np.array([0.5, -0.5]), np.array([0.2, 0.3])
    obs0, _ = env.reset(options={"q0": q0, "target": target, "params": NOMINAL})
    assert obs0.shape == (history * FRAME_DIM,) == env.observation_space.shape
    assert obs0.dtype == np.float32
    first = np.concatenate([build_obs(q0, np.zeros(2), target), np.zeros(2, np.float32)])
    for h in range(history):  # every slot starts as the first frame with a zero command
        np.testing.assert_allclose(obs0[h * FRAME_DIM : (h + 1) * FRAME_DIM], first, atol=1e-6)

    obs1, *_ = env.step(np.array([0.5, -2.0]))  # the second command is clipped to -1
    now = build_obs(env.plant.q, env.plant.qd, target)
    np.testing.assert_allclose(obs1[:OBS_DIM], now, atol=1e-6)
    np.testing.assert_array_equal(obs1[OBS_DIM:FRAME_DIM], [0.5, -1.0])
    np.testing.assert_array_equal(obs1[FRAME_DIM:], obs0[: (history - 1) * FRAME_DIM])

    obs2, *_ = env.step(np.array([0.1, 0.2]))
    np.testing.assert_array_equal(obs2[OBS_DIM:FRAME_DIM], np.float32([0.1, 0.2]))
    np.testing.assert_array_equal(obs2[FRAME_DIM:], obs1[: (history - 1) * FRAME_DIM])


def test_reset_clears_the_history():
    env = ReachEnv(history=2)
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([1.0, 1.0]))
    obs, _ = env.reset(seed=1)
    np.testing.assert_array_equal(obs[:FRAME_DIM], obs[FRAME_DIM:])
    np.testing.assert_array_equal(obs[OBS_DIM:FRAME_DIM], [0.0, 0.0])


@pytest.mark.parametrize("history", [1, 2, 4, 32])
def test_history_round_trips_through_the_policy_input_size(history):
    assert history_for_obs_dim(obs_dim_for_history(history)) == history


@pytest.mark.parametrize("dim", [0, 7, 10, 41, 330])
def test_policy_input_sizes_without_a_history_are_rejected(dim):
    with pytest.raises(ValueError):
        history_for_obs_dim(dim)

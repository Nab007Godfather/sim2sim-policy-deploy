# sim2sim-policy-deploy

[![ci](https://github.com/Nab007Godfather/sim2sim-policy-deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/Nab007Godfather/sim2sim-policy-deploy/actions/workflows/ci.yml)

A reinforcement-learning policy trained in MuJoCo with **domain randomisation**, exported to a plain binary file,
and **deployed through a C++ control loop and a C++ ROS2 node** that is checked against the Python reference.
The "real robot" is a held-out MuJoCo plant whose dynamics lie outside the training distribution
(this is **sim-to-sim transfer**; no physical hardware is involved).

> **Scope, stated plainly.** The task is a planar 2-link arm reaching random targets. It is deliberately small so that the
> whole pipeline (train, export, deploy, verify, measure) is reproducible on a laptop CPU in minutes. The point of the
> project is the engineering around the policy: robustness evaluation, a verified train-to-deploy path, and timing,
> not the difficulty of the task.

## What it demonstrates

| Claim | Evidence in this repository |
|---|---|
| Whether a domain-randomised policy transfers better to an unseen plant than a nominal one (a hypothesis the sweep tests; it can come out either way) | `make eval` writes `results/RESULTS.md` and `results/robustness.png` (held-out plant = perturbation level 1) |
| The deployed C++ policy is the trained policy | MLP parity test vs PyTorch (`cpp/tests/parity_test.cpp`) and closed-loop parity of `deploy_loop` vs the Python rollout (`make parity`, `tests/test_cpp_parity.py`, with a negative control that must fail) |
| Inference is real-time safe | `Mlp::forward` does no allocation; per-cycle compute time and 50 Hz period error are measured by `deploy_loop` |
| Observation history is deployed exactly as trained | `cpp/include/sim2sim/observation.hpp` (shared by `deploy_loop` and `policy_node`) is checked closed-loop against `ReachEnv` with a 4-frame policy (`tests/test_cpp_parity.py`) |
| The policy runs inside ROS2 | `ros2/sim2sim_ros`: C++ `policy_node` plus a MuJoCo `plant_node` |

## Architecture

```mermaid
flowchart LR
    subgraph Python["Python (training and evaluation)"]
        E[ReachEnv + ArmPlant<br/>MuJoCo, randomised dynamics] --> T[PPO<br/>Stable-Baselines3]
        T --> X[export.py<br/>policy.bin + golden.bin]
        X --> V[evaluate.py<br/>robustness sweep]
    end
    X -->|policy.bin| M[mlp.hpp<br/>header-only C++ MLP]
    subgraph Cpp["C++ (deployment)"]
        M --> D[deploy_loop<br/>MuJoCo C API, timing]
        M --> N[policy_node<br/>ROS2 rclcpp, 50 Hz]
    end
    D -->|final distances| P[parity.py<br/>C++ == Python]
    N <-->|/joint_states, /joint_commands| R[plant_node.py<br/>held-out plant]
```

## Task, observation and randomisation

* **Plant.** Planar 2-link arm in the x-z plane with gravity, 5 ms physics step, 50 Hz control (`src/sim2sim/assets/arm.xml`).
* **Observation (8-d).** `cos/sin` of both joint angles, joint velocities × 0.1, and the target position relative to the tip.
* **Observation history (optional, `--history H`).** The last H frames, newest first; each frame is the 8-d observation
  plus the clipped command sent on the previous step (10·H inputs). Seeing its own past commands lets the policy infer
  an actuation delay it cannot observe directly. The history length is read from the exported policy's input size, so
  the C++ loop and the ROS2 node need no extra configuration.
* **Action (2-d).** Normalised joint torques in [-1, 1].
* **Reward.** `-distance - 0.01·|a|² + 1` when within 3 cm. Success = final tip within 3 cm of the target after 3 s.
* **Domain randomisation (training).** Link mass ×[0.7, 1.3], damping ×[0.5, 2.0], Coulomb friction [0, 0.02] N·m,
  motor gain ×[0.8, 1.2], actuation delay {0, 1} steps, joint-angle noise up to 0.01 rad.
* **Held-out plant (the "real" robot).** Mass ×1.6, damping ×3.0, friction 0.04 N·m, gain ×0.7, delay 2 steps (40 ms),
  noise 0.02 rad. Every value is **outside** the training range (asserted in `tests/test_plant_and_env.py`).
* **Perturbation level.** A linear path from nominal (0) to held-out (1); levels above 1 extrapolate further.

## Quickstart

```bash
git clone https://github.com/Nab007Godfather/sim2sim-policy-deploy && cd sim2sim-policy-deploy
python -m venv .venv && source .venv/bin/activate
make setup          # pip install -e ".[dev]"
make test           # Python tests
make cpp            # build C++, run the MLP parity test (uses the pip-installed MuJoCo headers)
make parity         # closed-loop C++ vs Python check
make reproduce      # train 3 seeds x 3 policies (nominal, dr, drh4), evaluate, run parity (about 30-45 min on a laptop CPU)
```

Fewer steps for a quick smoke test: `make train eval STEPS=200000 SEEDS="0"`.
After training, `make factors` applies each held-out change on its own to show which one a policy fails on
(writes `results/FACTORS.md`; evaluation only, no retraining).

## Results

The table is copied from `results/RESULTS.md`, which `make eval` generates. Run: commit `9f92323`, `STEPS=1000000`,
seeds 0, 1, 2, 200 episodes per cell, Kaggle CPU notebook (about 5–6 min per training run). `dr` = domain-randomised,
`drh4` = domain-randomised with a 4-frame observation history, `nominal` = trained on the nominal plant only.

Success = final tip within 3 cm of the target; mean ± std over 3 seeds.

| Level | dr success | drh4 success | nominal success | dr mean dist (cm) | drh4 mean dist (cm) | nominal mean dist (cm) |
|---|---|---|---|---|---|---|
| 0 (nominal) | 0.72 ± 0.08 | 0.81 ± 0.03 | 0.31 ± 0.03 | 8.9 | 6.7 | 15.6 |
| 0.5 | 0.64 ± 0.14 | 0.61 ± 0.05 | 0.17 ± 0.03 | 11.1 | 8.9 | 16.9 |
| 1 (held-out) | 0.31 ± 0.06 | 0.05 ± 0.01 | 0.05 ± 0.04 | 15.0 | 14.5 | 20.7 |
| 1.5 | 0.07 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 25.2 | 24.7 | 35.1 |

![robustness](results/robustness.png)

**What this shows.**

* **Domain randomisation transfers.** On the held-out plant, `dr` succeeds 6× as often as `nominal` (0.31 vs 0.05) with
  28% lower mean final distance, and the seed spreads do not overlap.
* **Observation history does not transfer here.** `drh4` is the best policy inside the training range (0.81 on the
  nominal plant, lowest mean distance at every level) but drops to `nominal`'s success rate on the held-out plant. It
  still ends close to the target (median 6.6–7.3 cm per seed, against 3.7–5.7 cm for `dr`) but does not settle within
  3 cm. At level 0.5 the delay is 1 step (inside the training range) and `drh4` matches `dr`; at level 1 the delay is
  2 steps, which it never saw. A per-factor evaluation (`make factors`) tests whether the delay is the cause.
* **Randomisation also helped training.** `nominal` reaches only 0.31 even on its own plant, against 0.72 for `dr`.
  This is an observation from 3 seeds, not an explained effect.

### Timing of the C++ loop

`make parity` prints the compute time of observation + policy inference per control cycle. `make paced` runs the loop
at a fixed 50 Hz with `sleep_until` on a steady clock and reports the period error. Add `--rt-priority` (Linux, needs
privileges) to request `SCHED_FIFO` and `mlockall`.

Measured by `make parity` on a GitHub Codespaces 2-core Linux VM, unpaced, without `--rt-priority`
(fixture policy 8→64→64→2, 20 episodes, 3000 cycles):

```json
{"history": 1, "episodes": 20, "cycles": 3000, "compute_us": {"p50": 7.99, "p99": 23.54, "max": 13079.27}}
```

The p99 compute time is 0.12% of the 20 ms control period. The single 13 ms maximum is a scheduling outlier on a shared
VM, which is what `--rt-priority` on a dedicated machine is meant to address. In the same run, closed-loop parity was
6.2e-08 m (C++ vs Python final distance).

## Design decisions

* **Own binary format instead of ONNX.** The policy is a 3-layer tanh MLP, so a ~100-line header with no dependencies
  keeps the hot path allocation-free and the ROS2 node trivial to build. The cost: it only supports this architecture.
  The exporter refuses anything else (`export.py`).
* **Evaluation runs the exported policy, not the PyTorch model**, so what is measured is what is deployed.
* **Same episodes for every policy and level** (fixed seeds), so differences come from the policy, not the draw.
* **Parity at two levels.** Unit level (outputs of the network) and closed-loop level (final distances after 150 steps on a
  perturbed plant with delay). A deliberately wrong delay in the C++ plant is shown to break the check.
* **Perturbations are applied identically in Python and C++** (`plant.py`, `deploy_loop.cpp`); the shared parameter
  file format is `PlantParams.to_text()`.

## Limitations

* Sim-to-sim only. The held-out plant shares the simulator, integrator, and model structure with the training plant,
  so this does not establish transfer to a physical robot.
* Planar 2-DoF reaching: no contacts, no vision, no manipulation.
* Not hard real-time. The loop runs on a general-purpose OS; reported jitter reflects that machine, not an RTOS.
* The C++ plant node in ROS2 uses wall timers; ROS message latency adds an effective actuation delay that is not
  controlled.
* The ROS2 package is built in CI in a separate job (marked non-blocking until verified); see `docker/Dockerfile.ros2`.

## ROS2

```bash
docker build -f docker/Dockerfile.ros2 -t sim2sim-ros .
docker run --rm -v "$PWD/runs/dr_s0:/policy" sim2sim-ros bash -c \
  "source install/setup.bash && ros2 launch sim2sim_ros sim2sim.launch.py policy_path:=/policy/policy.bin"
```

Or natively on a machine with ROS2 Humble: `pip install -e . && colcon build --base-paths ros2/sim2sim_ros`
from the repository root (the C++ header is found through a relative path), then `source install/setup.bash`.
The plant node logs the final distance of every episode; the policy node logs its compute time every 500 cycles.

## Repository layout

```
src/sim2sim/      env, plant, params, training, export, evaluation, parity (Python)
cpp/              mlp.hpp, observation.hpp, parity_test, deploy_loop (CMake)
ros2/sim2sim_ros/ policy_node (C++), plant_node (Python), launch file
tests/            37 Python tests + 3 closed-loop C++ parity tests
docs/             ARCHITECTURE.md
```

## License

MIT

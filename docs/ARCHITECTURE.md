# Architecture notes

## Data flow

1. `train.py` trains PPO (`mode=nominal` or `mode=dr`, optionally `--history H`) and saves `model.zip`.
2. `export.py` reads the actor network, checks that it is a plain tanh MLP, verifies the NumPy forward pass against
   PyTorch to 1e-5, and writes `policy.bin` and `golden.bin`.
3. `evaluate.py` loads `policy.bin` (never the PyTorch model) and rolls it out in `ReachEnv` at several perturbation levels.
4. `deploy_loop` (C++) loads the same `policy.bin` and runs episodes on a MuJoCo plant configured from `params.txt`.
5. `parity.py` compares the C++ final distances with the Python ones.
6. `factors.py` evaluates the same policies on plants that differ from nominal in one held-out factor each, plus the
   held-out plant with its delay reduced to the training maximum, to attribute failures to a cause.

## Policy file format

See the module docstring of `src/sim2sim/policy_io.py`. Little-endian; `MLP1` magic; per layer `in`, `out`, `W[out][in]`, `b[out]`.
The C++ loader rejects bad magic, truncated files, trailing bytes, and layer dimensions that do not chain
(covered by `cpp/tests/parity_test.cpp` and `tests/test_policy_io_and_export.py`).

## Keeping Python and C++ in sync

Five things are duplicated on purpose and must change together. On the C++ side the observation code lives in
one header, `cpp/include/sim2sim/observation.hpp`, used by both `deploy_loop` and `policy_node`.

| Item | Python | C++ |
|---|---|---|
| Link lengths (0.3 m) | `plant.py` | `observation.hpp` |
| Observation layout | `env.build_obs` | `sim2sim::build_obs` in `observation.hpp` |
| Observation history (frame layout, order, reset) | `ReachEnv._frame`, `_stack`, `reset` | `sim2sim::ObsHistory` in `observation.hpp` |
| Perturbation application | `ArmPlant.set_params` | `Plant::set_params` |
| Actuation delay queue | `ArmPlant.step` | `Plant::step` |

The closed-loop parity test catches drift in any of them.

## Observation history

With `--history H` (H ≥ 2) the policy input is H frames, newest first, each frame being the 8-d observation plus the
clipped command sent on the previous control step. At the start of an episode every slot holds the first frame with a
zero command. H is not stored anywhere: it is recovered from the policy's input size (8 → 1, 10·H → H), in Python
(`history_for_obs_dim`) and in C++ (`sim2sim::history_for_obs_dim`). The ROS2 node has no episodes, so it restarts the
history whenever `/target` changes.

Why: the held-out plant has a 2-step actuation delay, outside the {0, 1} training range, and a memoryless policy cannot
tell how late its commands take effect. With its recent commands and their observed effect in view, it can.

## What the timing numbers do and do not mean

`deploy_loop` measures the time from the start of observation construction to the end of the network forward pass, per
control cycle, with `std::chrono::steady_clock`. That is the cost the policy adds to a control cycle. The paced mode
adds the period error of a `sleep_until` loop on the machine it runs on. Neither is a hard real-time guarantee.

## Possible extensions

* Add the held-out plant's parameters as a hyperparameter sweep: how wide must the randomisation range be?
* Replace the held-out plant by a different simulator (or recorded data) to get a less optimistic transfer test.
* Learn the policy with a different algorithm (SAC) and compare sample efficiency and robustness.
* Compare history lengths (H = 2, 4, 8) and a recurrent policy (`RecurrentPPO`) on the held-out plant.

# Architecture notes

## Data flow

1. `train.py` trains PPO (`mode=nominal` or `mode=dr`) and saves `model.zip`.
2. `export.py` reads the actor network, checks that it is a plain tanh MLP, verifies the NumPy forward pass against
   PyTorch to 1e-5, and writes `policy.bin` and `golden.bin`.
3. `evaluate.py` loads `policy.bin` (never the PyTorch model) and rolls it out in `ReachEnv` at several perturbation levels.
4. `deploy_loop` (C++) loads the same `policy.bin` and runs episodes on a MuJoCo plant configured from `params.txt`.
5. `parity.py` compares the C++ final distances with the Python ones.

## Policy file format

See the module docstring of `src/sim2sim/policy_io.py`. Little-endian; `MLP1` magic; per layer `in`, `out`, `W[out][in]`, `b[out]`.
The C++ loader rejects bad magic, truncated files, trailing bytes, and layer dimensions that do not chain
(covered by `cpp/tests/parity_test.cpp` and `tests/test_policy_io_and_export.py`).

## Keeping Python and C++ in sync

Four things are duplicated on purpose and must change together:

| Item | Python | C++ |
|---|---|---|
| Link lengths (0.3 m) | `plant.py` | `deploy_loop.cpp`, `policy_node.cpp` |
| Observation layout | `env.build_obs` | `build_obs` in `deploy_loop.cpp`, `tick()` in `policy_node.cpp` |
| Perturbation application | `ArmPlant.set_params` | `Plant::set_params` |
| Actuation delay queue | `ArmPlant.step` | `Plant::step` |

The closed-loop parity test catches drift in any of them.

## What the timing numbers do and do not mean

`deploy_loop` measures the time from the start of observation construction to the end of the network forward pass, per
control cycle, with `std::chrono::steady_clock`. That is the cost the policy adds to a control cycle. The paced mode
adds the period error of a `sleep_until` loop on the machine it runs on. Neither is a hard real-time guarantee.

## Possible extensions

* Add the held-out plant's parameters as a hyperparameter sweep: how wide must the randomisation range be?
* Replace the held-out plant by a different simulator (or recorded data) to get a less optimistic transfer test.
* Learn the policy with a different algorithm (SAC) and compare sample efficiency and robustness.
* Add observation history to the policy so it can infer the delay.

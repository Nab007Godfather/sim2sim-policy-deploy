"""Robustness evaluation: success vs. distance from the nominal plant.

Level 0 is the nominal plant, level 1 is the held-out 'real' plant, levels above 1
extrapolate further. Every policy sees the same initial states and targets at every level.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sim2sim.env import SUCCESS_RADIUS, ReachEnv, history_for_obs_dim  # noqa: E402
from sim2sim.params import PlantParams, at_level  # noqa: E402
from sim2sim.policy_io import NumpyPolicy  # noqa: E402
from sim2sim.rollout import run_episode, sample_episodes  # noqa: E402


def mode_of(run_dir: Path) -> str:
    """Run directories are named '<mode>_s<seed>', e.g. 'dr_s0' or 'drh4_s0'."""
    return run_dir.name.split("_")[0]


def evaluate_conditions(
    run_dir: Path, conditions: dict[str, PlantParams], n_episodes: int
) -> dict[str, dict]:
    """Success and final distances of one exported policy on each named plant."""
    policy = NumpyPolicy.load(run_dir / "policy.bin")
    q0s, targets = sample_episodes(n_episodes, seed=12345)
    env = ReachEnv(history=history_for_obs_dim(policy.in_dim))
    out = {}
    for name, params in conditions.items():
        env.reset(seed=777)  # noise stream, identical for every policy on this plant
        dists = np.array(
            [run_episode(policy, env, q0s[i], targets[i], params) for i in range(n_episodes)]
        )
        out[name] = {
            "success_rate": float((dists < SUCCESS_RADIUS).mean()),
            "mean_final_dist_m": float(dists.mean()),
            "median_final_dist_m": float(np.median(dists)),
        }
    return out


def evaluate_run(run_dir: Path, levels: list[float], n_episodes: int) -> dict[str, dict]:
    """The robustness sweep: one plant per perturbation level, keyed by str(level)."""
    return evaluate_conditions(run_dir, {str(lv): at_level(lv) for lv in levels}, n_episodes)


def aggregate(per_run: dict[str, dict], levels: list[float]) -> dict:
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for name, res in per_run.items():
        by_mode[name.split("_")[0]].append(res)
    agg: dict = {}
    for mode, runs in by_mode.items():
        agg[mode] = {"n_seeds": len(runs)}
        for level in levels:
            succ = np.array([r[str(level)]["success_rate"] for r in runs])
            dist = np.array([r[str(level)]["mean_final_dist_m"] for r in runs])
            agg[mode][str(level)] = {
                "success_mean": float(succ.mean()),
                "success_std": float(succ.std(ddof=1)) if len(runs) > 1 else 0.0,
                "dist_mean_m": float(dist.mean()),
            }
    return agg


def write_markdown(path: Path, agg: dict, levels: list[float], n_episodes: int) -> None:
    modes = sorted(agg)
    lines = [
        f"Success = final tip within {SUCCESS_RADIUS * 100:.0f} cm of the target; "
        f"{n_episodes} episodes per cell; mean ± std over seeds.",
        "",
        "| Level | "
        + " | ".join(f"{m} success" for m in modes)
        + " | "
        + " | ".join(f"{m} mean dist (cm)" for m in modes)
        + " |",
        "|---|" + "---|" * (2 * len(modes)),
    ]
    for level in levels:
        cells = [
            f"{agg[m][str(level)]['success_mean']:.2f} ± {agg[m][str(level)]['success_std']:.2f}"
            for m in modes
        ]
        cells += [f"{100 * agg[m][str(level)]['dist_mean_m']:.1f}" for m in modes]
        label = f"{level:g}" + (" (held-out)" if level == 1 else " (nominal)" if level == 0 else "")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def plot(path: Path, agg: dict, levels: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for mode in sorted(agg):
        mean = [agg[mode][str(lv)]["success_mean"] for lv in levels]
        std = [agg[mode][str(lv)]["success_std"] for lv in levels]
        label = f"{mode} ({agg[mode]['n_seeds']} seeds)"
        ax.errorbar(levels, mean, yerr=std, marker="o", capsize=3, label=label)
    ax.axvline(1.0, color="grey", ls="--", lw=1)
    ax.set_xlabel("perturbation level (0 = nominal, 1 = held-out plant)")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories with policy.bin")
    parser.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.5, 1.0, 1.5])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_run = {}
    for run in map(Path, args.runs):
        per_run[run.name] = evaluate_run(run, args.levels, args.episodes)
        print(f"evaluated {run.name}")
    agg = aggregate(per_run, args.levels)
    (out / "eval.json").write_text(
        json.dumps(
            {
                "levels": args.levels,
                "episodes": args.episodes,
                "per_run": per_run,
                "aggregate": agg,
            },
            indent=2,
        )
    )
    write_markdown(out / "RESULTS.md", agg, args.levels, args.episodes)
    plot(out / "robustness.png", agg, args.levels)
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()

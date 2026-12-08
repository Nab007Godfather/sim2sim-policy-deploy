"""Per-factor robustness: which held-out change breaks a policy?

The level sweep in evaluate.py moves every parameter at once, so it cannot say which one a policy
fails on. Each condition starts from the nominal plant and applies some of the held-out values:

    only_<factor>     that one factor at its held-out value
    <a>+<b>           two factors at their held-out values (see PAIRS), to test interactions
    held_out          all factors at once (= level 1 of the sweep)
    held_out_delay1   the held-out plant with the delay reduced to the largest one seen in training

If a policy fails on only_delay_steps and recovers on held_out_delay1, the unseen actuation delay is
what breaks it. Episodes and the noise stream are those of evaluate.py, so numbers are comparable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sim2sim.env import SUCCESS_RADIUS
from sim2sim.evaluate import evaluate_conditions, mode_of
from sim2sim.params import DR_DELAY_CHOICES, HELD_OUT, NOMINAL, PlantParams

FACTORS = (
    "mass_scale",
    "damping_scale",
    "frictionloss",
    "gear_scale",
    "delay_steps",
    "obs_noise_std",
)

# Two-factor interactions suggested by the single-factor results:
#   mass + gear      more inertia and less torque: a slower arm than any seen in training
#   delay + damping  does the held-out plant's extra damping offset its unseen delay?
PAIRS = (
    ("mass_scale", "gear_scale"),
    ("delay_steps", "damping_scale"),
)


def conditions() -> dict[str, PlantParams]:
    """The plants to evaluate on, in table order."""
    out = {"nominal": NOMINAL}
    for factor in FACTORS:
        out[f"only_{factor}"] = dataclasses.replace(NOMINAL, **{factor: getattr(HELD_OUT, factor)})
    for pair in PAIRS:
        out["+".join(pair)] = dataclasses.replace(
            NOMINAL, **{f: getattr(HELD_OUT, f) for f in pair}
        )
    out["held_out"] = HELD_OUT
    out["held_out_delay1"] = dataclasses.replace(HELD_OUT, delay_steps=max(DR_DELAY_CHOICES))
    return out


def describe(name: str, params: PlantParams) -> str:
    """Short human-readable label for a condition, e.g. 'delay_steps = 2'."""
    if name.startswith("only_"):
        factor = name[len("only_") :]
        return f"{factor} = {getattr(params, factor):g}"
    if "+" in name:
        return ", ".join(f"{f} = {getattr(params, f):g}" for f in name.split("+"))
    if name == "held_out_delay1":
        return f"held-out, delay_steps = {params.delay_steps}"
    return name.replace("_", "-")


def aggregate(per_run: dict[str, dict], names: list[str]) -> dict:
    """Mean and std over seeds of success, and mean over seeds of the median final distance."""
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for run, res in per_run.items():
        by_mode[mode_of(Path(run))].append(res)
    agg: dict = {}
    for mode, runs in by_mode.items():
        agg[mode] = {"n_seeds": len(runs)}
        for name in names:
            succ = np.array([r[name]["success_rate"] for r in runs])
            median = np.array([r[name]["median_final_dist_m"] for r in runs])
            agg[mode][name] = {
                "success_mean": float(succ.mean()),
                "success_std": float(succ.std(ddof=1)) if len(runs) > 1 else 0.0,
                "median_dist_m": float(median.mean()),
            }
    return agg


def write_markdown(path: Path, agg: dict, conds: dict[str, PlantParams], n_episodes: int) -> None:
    modes = sorted(agg)
    lines = [
        f"Per-factor evaluation. Success = final tip within {SUCCESS_RADIUS * 100:.0f} cm; "
        f"{n_episodes} episodes per cell; mean ± std over seeds. "
        "Median dist = final distance median, averaged over seeds.",
        "",
        "| Plant | "
        + " | ".join(f"{m} success" for m in modes)
        + " | "
        + " | ".join(f"{m} median dist (cm)" for m in modes)
        + " |",
        "|---|" + "---|" * (2 * len(modes)),
    ]
    for name, params in conds.items():
        cells = [
            f"{agg[m][name]['success_mean']:.2f} ± {agg[m][name]['success_std']:.2f}" for m in modes
        ]
        cells += [f"{100 * agg[m][name]['median_dist_m']:.1f}" for m in modes]
        lines.append(f"| {describe(name, params)} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def run(run_dirs: list[Path], n_episodes: int, out_dir: Path) -> dict:
    conds = conditions()
    per_run = {}
    for run_dir in run_dirs:
        per_run[run_dir.name] = evaluate_conditions(run_dir, conds, n_episodes)
        print(f"evaluated {run_dir.name}")
    agg = aggregate(per_run, list(conds))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "episodes": n_episodes,
        "conditions": {name: p.to_dict() for name, p in conds.items()},
        "per_run": per_run,
        "aggregate": agg,
    }
    (out_dir / "factors.json").write_text(json.dumps(report, indent=2))
    write_markdown(out_dir / "FACTORS.md", agg, conds, n_episodes)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories with policy.bin")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    out = Path(args.out_dir)
    run([Path(r) for r in args.runs], args.episodes, out)
    print((out / "FACTORS.md").read_text())


if __name__ == "__main__":
    main()

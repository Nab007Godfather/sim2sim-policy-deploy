import dataclasses
import json

from sim2sim.factors import FACTORS, PAIRS, conditions, run
from sim2sim.params import DR_DELAY_CHOICES, HELD_OUT, NOMINAL
from sim2sim.policy_io import make_random_policy, write_policy


def changed_fields(params):
    return {
        f.name
        for f in dataclasses.fields(params)
        if getattr(params, f.name) != getattr(NOMINAL, f.name)
    }


def test_each_single_factor_condition_changes_exactly_that_factor_to_its_held_out_value():
    conds = conditions()
    for factor in FACTORS:
        params = conds[f"only_{factor}"]
        assert changed_fields(params) == {factor}
        assert getattr(params, factor) == getattr(HELD_OUT, factor)


def test_each_pair_condition_changes_exactly_those_two_factors():
    conds = conditions()
    for pair in PAIRS:
        params = conds["+".join(pair)]
        assert changed_fields(params) == set(pair)
        for factor in pair:
            assert getattr(params, factor) == getattr(HELD_OUT, factor)


def test_every_held_out_factor_is_covered():
    assert set(FACTORS) == changed_fields(HELD_OUT)


def test_reference_conditions():
    conds = conditions()
    assert conds["nominal"] == NOMINAL
    assert conds["held_out"] == HELD_OUT
    reduced = conds["held_out_delay1"]
    assert reduced.delay_steps == max(DR_DELAY_CHOICES)
    assert dataclasses.replace(reduced, delay_steps=HELD_OUT.delay_steps) == HELD_OUT


def test_run_writes_a_row_per_condition_and_a_column_per_mode(tmp_path):
    runs = []
    for name, sizes in [("nominal_s0", (8, 16, 2)), ("drh2_s0", (20, 16, 2))]:
        run_dir = tmp_path / name
        run_dir.mkdir()
        write_policy(run_dir / "policy.bin", make_random_policy(seed=1, sizes=sizes).layers)
        runs.append(run_dir)
    run(runs, n_episodes=2, out_dir=tmp_path / "out")

    report = json.loads((tmp_path / "out" / "factors.json").read_text())
    assert set(report["aggregate"]) == {"nominal", "drh2"}
    assert set(report["per_run"]["drh2_s0"]) == set(conditions())
    table = (tmp_path / "out" / "FACTORS.md").read_text().splitlines()
    assert len(table) == 4 + len(conditions())  # caption, blank, header, separator, rows
    assert "drh2 success" in table[2] and "nominal success" in table[2]
    assert any(row.startswith("| delay_steps = 2 |") for row in table)
    assert any(row.startswith("| mass_scale = 1.6, gear_scale = 0.7 |") for row in table)
    assert any(row.startswith("| delay_steps = 2, damping_scale = 3 |") for row in table)

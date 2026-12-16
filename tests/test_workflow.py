import csv
import json

import numpy as np
import pytest

from twinlitho_hackathon.engine import FFTExposure, audit_forward, train_processes, valid_processes
from twinlitho_hackathon.reference import (
    BOWTIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES, Reference,
)
from twinlitho_hackathon.virtual import (
    DRIFT_PROFILES, audit_recipe, blanked_travel_nm, demonstrate, deposition,
    fiducial_experiment, summarize_virtual_audit, virtual_delivery,
)


@pytest.fixture(scope="module")
def reference():
    return Reference()


def test_forward_against_numpy_adjoint_and_gradient(reference):
    errors = audit_forward(reference)
    assert errors["float64"] < 1e-12
    assert errors["float32"] < 8e-6
    assert errors["adjoint"] < 1e-12
    assert errors["direction"] < 1e-7


def test_splits_and_processes_are_disjoint(reference):
    splits = [set(group) for group in (TRAIN_CASES, VALID_CASES, HELD_CASES, BOWTIES,
                                       FRESH_CASES, FRESH_BOWTIES)]
    assert sum(map(len, splits)) == len(set.union(*splits))
    assert [len(group) for group in splits] == [288, 36, 12, 8, 24, 8]
    assert {family for family, _ in TRAIN_CASES} == {"lines", "dots", "rings"}
    test = reference.shifted().process
    assert test not in train_processes(reference.process)
    assert test not in valid_processes(reference.process)
    assert FFTExposure(reference, [test]).transfer.ndim == 3


def test_bilinear_boundary_charge_loss():
    operator = deposition(np.array([0, 1]), np.array([0, 1]), np.array([5., 9.]),
                          lambda time: np.tile([-.5, .25], (len(time), 1)), n=3)
    assert np.allclose(np.asarray(operator.sum(axis=0)).ravel(), [.5, 1.])
    assert np.allclose((operator @ [1, 4]).reshape(3, 3),
                       [[.375, 1.625, .5], [0., 1.5, .5], [0., 0., 0.]])


def test_quantized_recipe_limits_and_no_drift(reference):
    v2 = reference.v2
    dose = np.zeros((80, 80))
    dose[1, 0], dose[1, 1], dose[1, 2] = 4., .005, 2.
    inst = v2.Instrument(tick=.005, min=.015, max=.155, order="serpentine")
    recipe = v2.recipe(dose, v2.Settings(), inst)
    audit_recipe(recipe)
    assert recipe["skipped"] == 1 and recipe["clipped"] == 1
    assert [command["col"] for command in recipe["commands"]] == [2, 0]
    assert blanked_travel_nm(recipe) == pytest.approx(1.0)
    observed, lost = virtual_delivery(recipe, lambda time: np.zeros((len(time), 2)))
    assert lost == pytest.approx(0.)
    assert np.allclose(observed, recipe["delivered_dose"])
    empty = v2.recipe(np.zeros_like(dose), v2.Settings(), inst)
    audit_recipe(empty)
    empty_map, empty_loss = virtual_delivery(empty, lambda time: np.zeros((len(time), 2)))
    assert not empty_map.any() and empty_loss == 0.


def test_virtual_compensation_cleans_dust_and_roundtrips(reference, tmp_path):
    target = reference.geometry("bowtie", 205)
    dose, _ = reference.nominal.inverse(target)
    summary, maps, _, selected, _ = demonstrate(reference, target, dose, tmp_path)
    settings, imported_target, imported_dose = reference.v2.load_result(tmp_path / "inverse.json")
    assert np.array_equal(imported_target, target) and np.array_equal(imported_dose, dose)
    assert json.loads((tmp_path / "forward.json").read_text()) == reference.v2.run(
        "forward", settings, target=imported_target, dose=imported_dose,
    )
    assert len(summary) == 4
    assert selected.endswith("_compensated")
    raster_comp = next(r for r in summary if r["arm"] == "raster_compensated")
    serp_comp = next(r for r in summary if r["arm"] == "serpentine_compensated")
    assert serp_comp["total_move_nm"] < raster_comp["total_move_nm"]
    for row in summary:
        if row["mode"] == "compensated":
            plain = next(other for other in summary
                         if other["scan"] == row["scan"] and other["mode"] == "direct")
            assert row["rmse"] < plain["rmse"]
            assert row["IoU"] >= plain["IoU"]
            # Sub-half-tick solver dust must be zeroed so skipped reflects only min-dwell shots.
            cmd_dose = maps[row["arm"]]["command_dose"]
            inst = maps[row["arm"]]["recipe"]["instrument"]
            s = maps[row["arm"]]["recipe"]["settings"]
            factor = .01 * s["threshold_uC_cm2"] * .5**2 / inst["current"]
            pos = cmd_dose > 0
            assert not np.any(pos & (cmd_dose * factor < .5 * inst["tick"] - 1e-12))
        p = tmp_path / row["arm"]
        recipe = json.loads(p.with_suffix(".json").read_text())
        assert recipe == maps[row["arm"]]["recipe"]
        with p.with_suffix(".csv").open(newline="") as stream:
            commands = list(csv.DictReader(stream))
        assert len(recipe["commands"]) == len(commands)
        for json_command, csv_command in zip(recipe["commands"], commands, strict=True):
            assert {key: str(value) for key, value in json_command.items()} == csv_command
    result = json.loads((tmp_path / "virtual_result.json").read_text())
    assert result["selected_recipe"] == selected
    assert result["recipe"] == maps[selected]["recipe"]
    assert np.array_equal(result["developed"], maps[selected]["developed"])


def test_virtual_audit_profiles_and_pair_signs():
    times = np.array([-20., 0., 20.])
    ref, _, _ = fiducial_experiment(20.)
    reflected, _, _ = fiducial_experiment(20., profile="reflected_x")
    strong, _, _ = fiducial_experiment(20., profile="stronger_excursion")
    assert np.array_equal(reflected(times), ref(times) * [1, -1])
    assert np.array_equal(strong(times[:2]), ref(times[:2]))
    assert not np.array_equal(strong(times[2:]), ref(times[2:]))
    rows = [dict(drift=profile, IoU_gain=gain, RMSE_reduction=.1)
            for profile, gain in zip(DRIFT_PROFILES, (.2, -.1, 0.), strict=True)]
    combined = summarize_virtual_audit(rows)[0]
    assert combined == dict(drift="all", metric="IoU_gain", n=3, improved=1,
                            regressed=1, median=0., worst=-.1)

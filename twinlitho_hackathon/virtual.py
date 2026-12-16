"""v2.0 recipe export and time-resolved virtual drift compensation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from .reference import FRESH_BOWTIES, FRESH_CASES


VIRTUAL_AUDIT_CASES = tuple(case for case in (*FRESH_CASES, *FRESH_BOWTIES)
                           if case[1] in (700, 701, 702, 900, 901, 902))
DRIFT_PROFILES = ("reference", "reflected_x", "stronger_excursion")


def deposition(rows, cols, time, drift, n=80):
    """Bilinear charge deposition with zero support beyond the write field."""
    shifted = np.column_stack([rows, cols]) + drift(time)
    origin = np.floor(shifted).astype(int)
    fraction = shifted - origin
    rr, cc, data = [], [], []
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        fy, fx = fraction.T
        row, col = (origin + [dy, dx]).T
        weight = (fy if dy else 1 - fy) * (fx if dx else 1 - fx)
        inside = (row >= 0) & (row < n) & (col >= 0) & (col < n) & (weight > 0)
        rr.extend((row[inside] * n + col[inside]).tolist())
        cc.extend(np.flatnonzero(inside).tolist())
        data.extend(weight[inside].tolist())
    return coo_matrix((data, (rr, cc)), shape=(n * n, len(rows))).tocsr()


def scan_order(order, n=80):
    rows, cols = np.indices((n, n))
    if order == "serpentine":
        cols[1::2] = cols[1::2, ::-1]
    return rows.ravel(), cols.ravel()


def command_arrays(recipe):
    fields = ("row", "col", "dwell_us")
    commands = recipe["commands"]
    arrays = [np.asarray([row[field] for row in commands], dtype=dtype)
              for field, dtype in zip(fields, (int, int, float), strict=True)]
    rows, cols, dwell = arrays
    t_end = np.cumsum(dwell + recipe["instrument"]["settle"])
    midpoint = t_end - .5 * dwell
    return rows, cols, midpoint, dwell


def blanked_travel_nm(recipe):
    """Total Euclidean deflection distance across blanked inter-shot moves (nm)."""
    commands = recipe["commands"]
    if len(commands) < 2:
        return 0.0
    xs = np.asarray([c["x_nm"] for c in commands], dtype=float)
    ys = np.asarray([c["y_nm"] for c in commands], dtype=float)
    return float(np.hypot(np.diff(xs), np.diff(ys)).sum())


def virtual_delivery(recipe, drift):
    rows, cols, time, dwell = command_arrays(recipe)
    inst, settings = recipe["instrument"], recipe["settings"]
    factor = .01 * settings["threshold_uC_cm2"] * recipe["pitch_nm"]**2 / inst["current"]
    incident = dwell / factor
    delivered = (deposition(rows, cols, time, drift) @ incident).reshape(80, 80)
    return delivered, float(incident.sum() - delivered.sum())


def audit_recipe(recipe, cap=4.):
    rows, cols, times, dwell = command_arrays(recipe)
    assert recipe["schema"] == "TwinLitho.virtual-recipe.v1" and recipe["virtual_only"] is True
    commands, instrument = recipe["commands"], recipe["instrument"]
    assert [command["index"] for command in commands] == list(range(len(commands)))
    assert all(command["blank_during_move"] is True for command in commands)
    assert ((rows >= 0) & (rows < 80) & (cols >= 0) & (cols < 80)).all()
    assert np.unique(rows * 80 + cols).size == len(rows)
    ranked = np.empty((80, 80), dtype=int)
    ranked[scan_order(instrument["order"])] = np.arange(6400)
    assert (np.diff(ranked[rows, cols]) > 0).all()
    assert (np.diff(times) > 0).all()
    ticks = dwell / instrument["tick"]
    assert np.allclose(ticks, ticks.round(), atol=1e-8, rtol=0)
    assert dwell.min(initial=instrument["min"]) >= instrument["min"] - 1e-10
    assert dwell.max(initial=0) <= instrument["max"] + 1e-10
    assert np.allclose([item["x_nm"] for item in commands], (cols - 39.5) * .5)
    assert np.allclose([item["y_nm"] for item in commands], (rows - 39.5) * .5)
    assert np.isclose(recipe["estimated_us"], dwell.sum() + len(dwell) * instrument["settle"])
    stationary = lambda time: np.zeros((len(time), 2))
    dose, lost = virtual_delivery(recipe, stationary)
    assert np.allclose(dose, recipe["delivered_dose"]) and abs(lost) < 1e-9
    assert dose.min() >= 0. and dose.max() <= cap + 1e-9


def fiducial_experiment(scale_us, seed=321, profile="reference"):
    """Truth is used for observations and held-out execution, not for compensation."""
    rng = np.random.default_rng(seed)
    offset = np.array([-.53, .72])
    slope = np.array([.82, 1.50])
    sign = np.array([1., -1.]) if profile == "reflected_x" else np.ones(2)
    severity = 2. if profile == "stronger_excursion" else 1.
    if profile not in DRIFT_PROFILES:
        raise ValueError(f"Unknown drift profile: {profile}")

    def actual(time):
        relative = np.asarray(time) / scale_us
        # Motion during writing has an extra nonlinear term.
        excursion = np.sin(3.4 * np.maximum(relative, 0))[:, None] * [.16, -.12]
        return sign * (offset + relative[:, None] * slope + severity * excursion)

    observed_t = np.linspace(-scale_us, 0, 7)
    observations = actual(observed_t) + rng.normal(0, .025 * severity, (len(observed_t), 2))
    design = np.column_stack([np.ones(len(observed_t)), observed_t / scale_us])
    coefficients, *_ = np.linalg.lstsq(design, observations, rcond=None)

    def estimated(time):
        return coefficients[0] + (np.asarray(time)[:, None] / scale_us) * coefficients[1]

    residual_px = float(np.sqrt(np.mean((observations - estimated(observed_t))**2)))
    return actual, estimated, dict(
        calibration_span_us=float(scale_us), offset_row_col_px=coefficients[0].tolist(),
        velocity_row_col_px_per_us=(coefficients[1] / scale_us).tolist(),
        fiducial_rmse_nm=.5 * residual_px,
        observations_us=observed_t.tolist(), observed_row_col_px=observations.tolist(),
    )


def compensate(v2, planned, settings, instrument, drift):
    """Update a bounded discrete recipe using the estimated time-dependent operator."""
    rr, cc = scan_order(instrument.order)
    rank = np.empty((80, 80), dtype=int)
    rank[rr, cc] = np.arange(rr.size)
    wanted = planned.ravel()
    uncorrected = v2.recipe(planned, settings, instrument)
    if not uncorrected["commands"]:
        return planned.copy(), uncorrected
    predicted, _ = virtual_delivery(uncorrected, drift)
    best_error = np.mean((predicted - planned)**2)
    best_plan, best_recipe = planned.copy(), uncorrected
    current = planned.copy()
    schedule = uncorrected
    factor = .01 * settings.threshold_uC_cm2 * .5**2 / instrument.current
    dose_per_tick = instrument.tick / factor
    half_tick_dose = .5 * dose_per_tick
    bound = min(4., np.floor(instrument.max / instrument.tick + 1e-10) * dose_per_tick)
    regularizer = .025
    for _ in range(3):
        shot_row, shot_col, midtimes, _ = command_arrays(schedule)
        if not len(midtimes):
            break
        all_times = np.interp(np.arange(rr.size), rank[shot_row, shot_col], midtimes)
        operator = deposition(rr, cc, all_times, drift)
        ordered_prior = planned[rr, cc]
        norm_bound = float(operator.sum(axis=0).max() * operator.sum(axis=1).max())
        step = .95 / (norm_bound + regularizer)
        dose = current[rr, cc].copy()
        momentum = dose.copy()
        for k in range(24):
            residual = operator @ momentum - wanted
            gradient = operator.T @ residual + regularizer * (momentum - ordered_prior)
            new_dose = np.clip(momentum - step * gradient, 0, bound)
            momentum = new_dose + k / (k + 3) * (new_dose - dose)
            dose = new_dose
        current[rr, cc] = dose
        # Zero sub-half-tick numerical dust that rounds to 0 ticks anyway so
        # `skipped` counts only genuinely min-dwell-limited shots.
        clean = np.where(current < half_tick_dose, 0., current)
        schedule = v2.recipe(clean, settings, instrument)
        delivered, _ = virtual_delivery(schedule, drift)
        error = np.mean((delivered - planned)**2)
        if error < best_error:
            best_error, best_plan, best_recipe = error, clean.copy(), schedule
    return best_plan, best_recipe


def settings_for(reference, family, seed):
    p = reference.process
    return reference.v2.Settings.preset(
        family=family, seed=seed, core=p.core, halo=p.halo, fraction=p.fraction,
        dx=p.dx, dy=p.dy, gain=p.gain, threshold_uC_cm2=300.,
    )


def instrument_for(v2, order):
    return v2.Instrument(order=order, current=10., tick=.005, min=.010, max=.30, settle=.12)


def build_arms(v2, planned, settings, instrument, estimated):
    direct = v2.recipe(planned, settings, instrument)
    correction, corrected = compensate(v2, planned, settings, instrument, estimated)
    arms = {}
    for mode, command_dose, recipe in (("direct", planned, direct),
                                        ("compensated", correction, corrected)):
        audit_recipe(recipe)
        expected, _ = virtual_delivery(recipe, estimated)
        arms[f"{instrument.order}_{mode}"] = dict(
            mode=mode, command_dose=command_dose, recipe=recipe,
            predicted_rmse=float(np.sqrt(np.mean((planned - expected)**2))),
            total_move_nm=blanked_travel_nm(recipe),
        )
    return arms


def evaluate_arms(v2, settings, target, planned, developed_plan, arms, actual):
    model = v2.Model(settings)
    planned_iou = v2.score(developed_plan, target, planned)[0]
    rows, maps = [], {}
    for arm, command in arms.items():
        recipe = command["recipe"]
        delivered, lost = virtual_delivery(recipe, actual)
        quantized = np.asarray(recipe["delivered_dose"])
        assert (delivered >= 0).all() and lost >= -1e-9
        assert np.isclose(quantized.sum(), delivered.sum() + lost, rtol=0, atol=1e-9)
        exposure = model.forward(delivered)
        developed = exposure >= 1.
        iou, dice, edge, mean_dose = v2.score(developed, target, delivered)
        rows.append(dict(
            arm=arm, scan=recipe["instrument"]["order"], mode=command["mode"],
            commands=len(recipe["commands"]), estimated_us=recipe["estimated_us"],
            total_move_nm=command["total_move_nm"], skipped=recipe["skipped"],
            clipped=recipe["clipped"], quantization_rmse=recipe["rmse"],
            quantized_target_IoU=v2.score(model.forward(quantized) >= 1., target, quantized)[0],
            rmse=float(np.sqrt(np.mean((planned - delivered)**2))),
            predicted_rmse=command["predicted_rmse"], lost_dose_sum=max(0., lost),
            IoU=iou, Dice=dice, edge_nm=edge, mean_dose=mean_dose, planned_IoU=planned_iou,
            transfer_IoU=v2.score(developed, developed_plan, delivered)[0],
        ))
        maps[arm] = dict(command_dose=command["command_dose"], delivered_dose=delivered,
                         exposure=exposure, developed=developed, recipe=recipe)
    return rows, maps


def demonstrate(reference, target, planned, output, *, family="bowtie", seed=205):
    """Serialize the inverse prediction, then drive both workflows from the reimport."""
    v2 = reference.v2
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = settings_for(reference, family, seed)
    inverse = v2.run("forward", settings, target=target, dose=planned)
    inverse.update(workflow="inverse", score_names=["Hybrid inverse prediction"])
    input_path = output / "inverse.json"
    v2.save_json(input_path, inverse)
    settings, target, planned = v2.load_result(input_path)
    forward = v2.run("forward", settings, target=target, dose=planned)
    v2.save_json(output / "forward.json", forward)
    developed_plan = np.asarray(forward["developed"], dtype=bool)
    raster = instrument_for(v2, "raster")
    reference_time = v2.recipe(planned, settings, raster)["estimated_us"]
    actual, estimated, calibration = fiducial_experiment(max(reference_time, 1.))
    arms = {}
    for instrument in (raster, replace(raster, order="serpentine")):
        arms.update(build_arms(v2, planned, settings, instrument, estimated))
    selected = min(arms, key=lambda key: (arms[key]["predicted_rmse"], arms[key]["total_move_nm"]))
    for arm, command in arms.items():
        v2.save_json(output / f"{arm}.json", command["recipe"])
        v2.save_csv(output / f"{arm}.csv", command["recipe"])
    rows, maps = evaluate_arms(v2, settings, target, planned, developed_plan, arms, actual)
    payload = maps[selected]
    output_result = dict(forward, workflow="drive", recipe=payload["recipe"],
                         score_names=["Planned", "Virtual execution with drift"],
                         command_dose=payload["command_dose"].tolist(),
                         virtual_drift_fiducials=calibration, selected_recipe=selected,
                         delivered_dose=payload["delivered_dose"].tolist(),
                         exposure=payload["exposure"].tolist(),
                         developed=payload["developed"].astype(int).tolist())
    output_result["scores"] = [
        forward["scores"][0],
        v2.score(payload["developed"], target, payload["delivered_dose"]),
    ]
    v2.save_json(output / "virtual_result.json", output_result)
    loaded_settings, loaded_target, loaded_dose = v2.load_result(output / "virtual_result.json")
    assert loaded_settings == settings and np.array_equal(loaded_target, target)
    assert np.array_equal(loaded_dose, planned)
    return rows, maps, calibration, selected, developed_plan


def run_virtual_audit(reference, layouts):
    """Evaluate direct and compensated serpentine writes in paired virtual trials."""
    v2 = reference.v2
    instrument = instrument_for(v2, "serpentine")
    trials = []
    for family, seed in VIRTUAL_AUDIT_CASES:
        target, planned = layouts[family, seed]
        settings = settings_for(reference, family, seed)
        developed_plan = v2.Model(settings).forward(planned) >= 1.
        common_duration = max(v2.recipe(planned, settings, instrument)["estimated_us"], 1.)
        for profile in DRIFT_PROFILES:
            actual, estimated, _ = fiducial_experiment(common_duration, seed=seed, profile=profile)
            arms = build_arms(v2, planned, settings, instrument, estimated)
            rows, _ = evaluate_arms(v2, settings, target, planned, developed_plan, arms, actual)
            direct, corrected = rows
            trials.append(dict(family=family, seed=seed, drift=profile,
                               direct_IoU=direct["IoU"], compensated_IoU=corrected["IoU"],
                               IoU_gain=corrected["IoU"] - direct["IoU"],
                               direct_RMSE=direct["rmse"], compensated_RMSE=corrected["rmse"],
                               RMSE_reduction=direct["rmse"] - corrected["rmse"],
                               direct_skipped=direct["skipped"], compensated_skipped=corrected["skipped"],
                               direct_clipped=direct["clipped"], compensated_clipped=corrected["clipped"]))
    return trials


def summarize_virtual_audit(trials):
    rows = []
    for profile in ("all", *DRIFT_PROFILES):
        group = [r for r in trials if profile == "all" or r["drift"] == profile]
        for measure in ("IoU_gain", "RMSE_reduction"):
            changes = np.array([r[measure] for r in group])
            rows.append(dict(drift=profile, metric=measure, n=len(group),
                             improved=int((changes > 1e-12).sum()),
                             regressed=int((changes < -1e-12).sum()),
                             median=float(np.median(changes)), worst=float(changes.min())))
    return rows

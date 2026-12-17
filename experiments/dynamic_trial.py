"""Benchmark choosing a TwinLitho dose planner using pre-exposure measurements."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

from twinlitho_hackathon import configure_runtime

import numpy as np
from scipy.stats import qmc

from .overall_metrics import predict_timed
from .overall_protocol import POCKET, SEEDS, TRAIN, TUNE, confirmation_cases, draws, target
from .overall_trial import build, read_lock
from twinlitho_hackathon.benchmark import ROBUST
from twinlitho_hackathon.reference import BOWTIES, FAMILIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, VALID_CASES, Reference
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.virtual import (
    build_arms, evaluate_arms, fiducial_experiment, instrument_for, settings_for, virtual_delivery,
)
from twinlitho_hackathon.window import AUDIT_CASES, HYBRID_WINDOW, WINDOW_VALIDATION_CASES, WindowEvaluator


METHODS = (HYBRID_WINDOW, ROBUST)
FAMILIES_TESTED = (*FAMILIES, "bowtie", "composite")
TUNED_METHODS = ("dose and PSF", "dose, PSF and drift", "drift only")
NOISE = np.array([.025, .05, .40, .40])
NOMINAL_TOLERANCE = .005
FORECAST_MARGIN = .01


def partitions(reference):
    def mask_id(case):
        return np.packbits(target(reference, case).astype(bool)).tobytes()

    prior_cases = (*TRAIN, *TUNE, *POCKET, *VALID_CASES, *WINDOW_VALIDATION_CASES, *AUDIT_CASES,
                   *HELD_CASES, *BOWTIES, *FRESH_CASES, *FRESH_BOWTIES, *sum(confirmation_cases(reference), ()),
                   *((f, s) for f in FAMILIES_TESTED for s in (*range(9300, 9320), *range(9800, 9815))),
                   *((f, s) for f in (*FAMILIES, "bowtie") for s in range(3100, 3112)),
                   *((f, s) for f in FAMILIES for s in range(2100, 2112)),
                   *(("bowtie", s) for s in range(2200, 2212)))
    seen = set(map(mask_id, prior_cases))
    phases = []
    for base, count in ((11000, 8), (12000, 16)):
        selected = []
        for family in FAMILIES_TESTED:
            seed = base
            for _ in range(count):
                while mask_id((family, seed)) in seen:
                    seed += 1
                selected.append((family, seed))
                seen.add(mask_id((family, seed)))
                seed += 1
        phases.append(tuple(selected))
    return phases


def population(p, seed, stable, stressed):
    small = qmc.LatinHypercube(4, seed=seed).random(stable) - .5
    near = tuple(replace(p, gain=p.gain * (1 + .06 * gain), core=p.core * (1 + .08 * core),
                         halo=p.halo * (1 + .10 * halo), fraction=p.fraction + .025 * fraction)
                 for gain, core, halo, fraction in small)
    return (p, *near, *draws(p, seed + 1, stressed, wider=True)), ("nominal", *("near" for _ in near),
                                                                   *("stress" for _ in range(stressed)))


def preflight(p, process):
    return np.array([process.gain / p.gain, process.core / p.core, process.dx - p.dx, process.dy - p.dy])


def select(reading, policy):
    """Return 0 for Hybrid, 1 for Robust. Missing measurements use the nominal planner."""
    reading = np.asarray(reading, dtype=float)
    gain, core, dx, dy = np.moveaxis(reading, -1, 0)
    broadening = np.maximum(core - 1., 0.)
    underexposure = np.maximum(1. - gain, 0.)
    signal = policy["dose"] * (underexposure + .35 * broadening) + policy["drift"] * np.hypot(dx, dy)
    available = np.isfinite(reading).all(axis=-1) & (gain > 0) & (core > 0)
    return (available & (signal >= policy["threshold"])).astype(int)


def scores_for(measured, decisions):
    return np.where(decisions == 1, measured[..., 1], measured[..., 0])


def calibrate(measured, reading, near):
    options = (
        ("dose and PSF", 1., 0., np.arange(.03, .25, .01)),
        ("dose, PSF and drift", 1., .025, np.arange(.03, .30, .01)),
        ("drift only", 0., 1., np.arange(.5, 3.6, .15)),
    )
    stable_baseline = measured[..., near, 0].mean()
    chosen, detail = {}, []
    for name, dose, drift, thresholds in options:
        rows = []
        for threshold in (*thresholds, 1.e9):
            policy = dict(dose=dose, drift=drift, threshold=float(threshold))
            decisions = select(reading, policy)
            scores = scores_for(measured, decisions)
            nominal_delta = float(scores[..., near].mean() - stable_baseline)
            rows.append(dict(method=name, **policy, feasible=nominal_delta >= -NOMINAL_TOLERANCE,
                             stable_delta=nominal_delta, switch_rate=float(decisions.mean()),
                             objective=float(.65 * scores.mean() + .35 * np.quantile(scores[..., ~near], .1))))
        chosen[name] = max((r for r in rows if r["feasible"]), key=lambda r: (r["objective"], -r["switch_rate"]))
        detail.extend(rows)
    return chosen, detail


def measure(reference, predictors, cases, processes):
    evaluator = WindowEvaluator(reference, processes)
    scores = np.empty((len(cases), len(processes), len(METHODS)))
    latency = np.empty((len(cases), len(METHODS)))
    for predict in predictors.values():
        predict(target(reference, cases[0]))
    for i, case in enumerate(cases):
        mask = target(reference, case)
        pairs = {name: predict_timed(reference, predictors[name], mask, repeats=2)
                 for name in (METHODS if i % 2 == 0 else METHODS[::-1])}
        doses, latency[i] = zip(*(pairs[name] for name in METHODS), strict=True)
        scores[i] = evaluator.score(np.stack(doses), mask).T
    return scores, latency


def paired_interval(diff, stable, samples=2000):
    """Resample layouts within family and processes within regime, in matched pairs."""
    _, total, _ = diff.shape
    rng = np.random.default_rng(7057)
    layout_groups = np.split(np.arange(total), len(FAMILIES_TESTED))
    layouts = np.concatenate([rng.choice(group, (samples, len(group))) for group in layout_groups], axis=1)
    process_groups = (np.asarray([0]), np.flatnonzero(stable & (np.arange(len(stable)) != 0)), np.flatnonzero(~stable))
    processes = np.concatenate([rng.choice(group, (samples, len(group))) for group in process_groups], axis=1)
    estimates = diff.mean(axis=0)[layouts[..., None], processes[:, None, :]].mean(axis=(1, 2))
    return tuple(np.quantile(estimates, (.025, .975)))


def comparison(measured, latency, observations, stable, policies):
    rows, arrays = [], {}
    hybrid, robust = measured[..., 0], measured[..., 1]
    for noise, reading in observations.items():
        choices = {HYBRID_WINDOW: np.zeros(len(stable), dtype=int), ROBUST: np.ones(len(stable), dtype=int),
                   **{name: select(reading, policy) for name, policy in policies.items()},
                   "Oracle (evaluation only)": (robust > hybrid).astype(int)}
        for name, decisions in choices.items():
            scores = scores_for(measured, decisions)
            ms = np.where(decisions == 1, latency[..., 1, None], latency[..., 0, None])
            low, high = paired_interval(scores - hybrid, stable)
            rows.append(dict(noise=noise, method=name, IoU=float(scores.mean()), nominal_IoU=float(scores[..., 0].mean()),
                             stable_IoU=float(scores[..., stable].mean()), stress_IoU=float(scores[..., ~stable].mean()),
                             stress_p10=float(np.quantile(scores[..., ~stable], .1)),
                             stress_zero_rate=float((scores[..., ~stable] == 0).mean()),
                             stable_switch=float(np.broadcast_to(decisions, scores.shape)[..., stable].mean()),
                             stress_switch=float(np.broadcast_to(decisions, scores.shape)[..., ~stable].mean()),
                             mean_ms=float(ms.mean()), delta_ci_low=float(low), delta_ci_high=float(high)))
            arrays[f"{noise}/{name}"] = scores
    return rows, arrays


def predict_delivery(v2, settings, target_mask, arm, reading, estimated):
    """Score a quantized recipe over a small window centered on the preflight estimates."""
    dose, _ = virtual_delivery(arm["recipe"], estimated)
    gain, core = reading[:2]
    scenarios = ((0., 0.), (NOISE[0], 0.), (-NOISE[0], 0.), (0., NOISE[1]), (0., -NOISE[1]))
    ious = []
    for g, c in scenarios:
        model = v2.Model(replace(settings, gain=settings.gain * (gain + g), core=settings.core * (core + c)))
        ious.append(v2.score(model.forward(dose) >= 1., target_mask, dose)[0])
    return .60 * np.mean(ious) + .40 * min(ious)


def virtual_check(reference, predictors, cases, process_population, policy, *, forecast=False):
    """Choose on noisy dose/PSF measurements, then use the same tracking for each plan."""
    v2 = reference.v2
    instrument = instrument_for(v2, "serpentine")
    selected_cases = slice(4, 7) if forecast else slice(0, 2)
    picked = [case for family in (*FAMILIES, "bowtie") for case in [c for c in cases if c[0] == family][selected_cases]]
    # Indices fixed before scoring; the forecast uses a separate process draw.
    indices = (0, 2, 8, 11, 14, 17, 20, 24, 31, 36) if forecast else (0, 1, 5, 13, 22, 26, 33, 43, 53)
    recipes = []
    rng = np.random.default_rng(83321 if forecast else 82831)
    readings = np.stack([preflight(reference.process, process_population[s]) for s in indices])
    readings += rng.normal(size=readings.shape) * NOISE
    readings[:, 2:] = 0.  # The separate fiducial loop corrects observed drift.
    choices = select(readings, policy)
    for model_seed, predict in predictors:
        for family, layout in picked:
            mask = target(reference, (family, layout))
            nominal_settings = settings_for(reference, family, layout)
            model = v2.Model(nominal_settings)
            plans = {name: predict_timed(reference, pred, mask, 2) for name, pred in predict.items()}
            doses = {name: dose for name, (dose, _) in plans.items()}
            developed = {name: model.forward(dose) >= 1. for name, dose in doses.items()}
            for slot, index in enumerate(indices):
                p = process_population[index]
                profile, scale = ("stronger_excursion", 1.) if slot % 2 else ("reference", .16)
                truth, estimate, _ = fiducial_experiment(650., seed=layout + index, profile=profile)

                def actual(time):
                    return scale * truth(time)

                def estimated(time):
                    return scale * estimate(time)

                actual_settings = replace(nominal_settings, gain=p.gain, core=p.core, halo=p.halo, fraction=p.fraction)
                preset, planning = {}, {}
                for name, dose in doses.items():
                    start = perf_counter()
                    preset[name] = build_arms(v2, dose, nominal_settings, instrument, estimated)
                    planning[name] = plans[name][1] + 1000 * (perf_counter() - start)
                prediction = dict.fromkeys(METHODS, float("nan"))
                selected_by_forecast = HYBRID_WINDOW
                forecast_ms = 0.
                if forecast:
                    start = perf_counter()
                    prediction = {name: predict_delivery(v2, nominal_settings, mask, arms["serpentine_compensated"],
                                                         readings[slot], estimated) for name, arms in preset.items()}
                    if prediction[ROBUST] - prediction[HYBRID_WINDOW] >= FORECAST_MARGIN:
                        selected_by_forecast = ROBUST
                    forecast_ms = sum(planning.values()) + 1000 * (perf_counter() - start)
                for name, dose in doses.items():
                    evaluated, _ = evaluate_arms(v2, actual_settings, mask, dose, developed[name], preset[name], actual)
                    chosen = name == METHODS[choices[slot]]
                    recipes.extend(dict(seed=model_seed, family=family, layout=layout, condition=index,
                                        profile=profile, selected=chosen, forecast_chosen=name == selected_by_forecast,
                                        forecast_IoU=prediction[name], planning_ms=planning[name], forecast_ms=forecast_ms,
                                        reading_gain=readings[slot, 0], reading_core=readings[slot, 1], method=name, **row)
                                   for row in evaluated)
    return recipes


def save_virtual(out, recipes, *, forecast=False):
    prefix = "forecast" if forecast else "virtual"
    write_csv(out / f"{prefix}_pairs.csv", recipes)
    rows = []
    for mode in ("direct", "compensated"):
        paired = [row for row in recipes if row["mode"] == mode]
        groups = {name: [r for r in paired if r["method"] == name] for name in METHODS}
        groups["dose and PSF"] = [r for r in paired if r["selected"]]
        if forecast and mode == "compensated":
            groups["estimated deliverability"] = [r for r in paired if r["forecast_chosen"]]
        for name, group in groups.items():
            ms_name = "forecast_ms" if name == "estimated deliverability" else "planning_ms"
            rows.append(dict(method=name, mode=mode, n=len(group), IoU=np.mean([r["IoU"] for r in group]),
                             p10=np.quantile([r["IoU"] for r in group], .1),
                             robust_fraction=np.mean([r["method"] == ROBUST for r in group]),
                             median_plan_ms=np.median([r[ms_name] for r in group]),
                             mean_write_us=np.mean([r["estimated_us"] for r in group]),
                             clipped=sum(r["clipped"] for r in group)))
    write_csv(out / f"{prefix}_summary.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--forecast", action="store_true", help="Evaluate recipe forecasting on a separate virtual holdout.")
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    reference = Reference()
    source = args.results
    primary = source / "overall_trial"
    out = source / "dynamic_trial"
    out.mkdir(exist_ok=True)
    lock, _, old_processes = read_lock(reference, primary)
    p = reference.process
    tune_cases, test_cases = partitions(reference)
    tune_processes, tune_labels = population(p, 11431, 12, 28)
    test_processes, test_labels = population(p, 12431, 20, 36)
    novel_conditions = (*tune_processes[1:], *test_processes[1:])
    if len(set(novel_conditions)) != len(novel_conditions) or not set(novel_conditions).isdisjoint(sum(old_processes, ())):
        raise ValueError("A preflight process condition was repeated.")
    tune_stable, test_stable = (np.asarray(labels) != "stress" for labels in (tune_labels, test_labels))
    predictors = [(seed, build(reference, seed, source, primary, lock["policy"], requested=METHODS)[0]) for seed in SEEDS]
    if args.forecast:
        policy = json.loads((out / "policy.json").read_text(encoding="utf-8"))["dose and PSF"]
        simulated, labels = population(p, 13731, 12, 24)
        if not set(simulated[1:]).isdisjoint((*novel_conditions, *sum(old_processes, ()))):
            raise ValueError("A virtual forecast condition was repeated.")
        write_json(out / "forecast_protocol.json", dict(margin=FORECAST_MARGIN, labels=labels,
                   conditions=[asdict(q) for q in simulated], reading_error_std=NOISE.tolist()))
        recipes = virtual_check(reference, predictors, test_cases, simulated, policy, forecast=True)
        save_virtual(out, recipes, forecast=True)
        print(out / "forecast_summary.csv", flush=True)
        return
    tune = np.stack([measure(reference, predict, tune_cases, tune_processes)[0] for _, predict in predictors])
    tuning_obs = np.stack([preflight(p, process) for process in tune_processes])
    tuning_obs += np.random.default_rng(64752).normal(size=tuning_obs.shape) * NOISE
    policy, grid = calibrate(tune, tuning_obs, tune_stable)
    write_csv(out / "validation.csv", grid)
    write_json(out / "policy.json", policy)
    write_json(out / "protocol.json", dict(seeds=SEEDS, tune_cases=tune_cases, test_cases=test_cases,
               tune_conditions=[asdict(q) for q in tune_processes], test_conditions=[asdict(q) for q in test_processes],
               test_labels=test_labels, noise_std=NOISE.tolist(), nominal_tolerance=NOMINAL_TOLERANCE))
    print(f"Policies locked on {len(tune_cases)} calibration layouts", flush=True)
    pairs = [measure(reference, predict, test_cases, test_processes) for _, predict in predictors]
    measured, latency = (np.stack(arrays) for arrays in zip(*pairs, strict=True))
    inputs = np.stack([preflight(p, process) for process in test_processes])
    errors = np.random.default_rng(72731).normal(size=inputs.shape) * NOISE
    observations = {"standard": inputs + errors, "double": inputs + 2 * errors, "absent": np.full_like(inputs, np.nan)}
    summary, scores = comparison(measured, latency, observations, test_stable, policy)
    write_csv(out / "summary.csv", summary)
    np.savez_compressed(out / "paired_scores.npz", measured=measured, latency=latency, **scores)
    write_csv(out / "readings.csv", [dict(noise=name, condition=i, regime=test_labels[i], gain=reading[0], core=reading[1],
              dx=reading[2], dy=reading[3], **{m: METHODS[select(reading, rule)] for m, rule in policy.items()})
              for name, readings in observations.items() for i, reading in enumerate(readings)])
    recipes = virtual_check(reference, predictors, test_cases, test_processes, policy["dose and PSF"])
    save_virtual(out, recipes)
    print(out / "summary.csv", flush=True)


if __name__ == "__main__":
    main()

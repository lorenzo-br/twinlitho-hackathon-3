"""Benchmark, ablations, official CSV export, and per-layout diagnostics."""

import csv
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.ndimage import label
import torch

from .engine import (
    FFTExposure, NOMINAL_VARIANT, ROBUST_VARIANT, SUPERVISED_VARIANT,
    _sync, features, loss_geometry, refine, train_processes,
)
from .reference import (
    BOWTIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES,
)

UNIFORM = "Uniform"
PHYSICS = "Physics 35"
RIDGE = "ML"
RIDGE_PLUS = "ML + refine 5"
PRIOR = "Analytic prior"
SUPERVISED = SUPERVISED_VARIANT
NOMINAL = NOMINAL_VARIANT
ROBUST = ROBUST_VARIANT
ANALYTIC = "Analytic refine"
HYBRID = "Hybrid"
METHODS = (
    UNIFORM, PHYSICS, RIDGE, RIDGE_PLUS, PRIOR, SUPERVISED, NOMINAL, ROBUST, ANALYTIC, HYBRID,
)
OFFICIAL = ("Held-out layouts", "Unseen bowties", "Process shift")
OFFICIAL_CSV_FIELDS = (
    "split", "family", "seed", "method", "ms", "mean_dose", "IoU", "Dice", "edge_nm",
)


def make_refiner(reference, choice, device="cpu"):
    """Build a reusable refinement callable sharing one FFTExposure operator."""
    device = torch.device(device)
    operator = FFTExposure(reference, train_processes(reference.process)).to(device)

    def refine_from(initial_tensor, target):
        weights, offsets = loss_geometry([target])
        arrays = [torch.as_tensor(a, dtype=initial_tensor.dtype, device=device)
                  for a in (target[None], weights, offsets)]
        dose = refine(operator, initial_tensor, *arrays, choice["steps"], choice["risk"])
        return dose[0].cpu().numpy()

    return refine_from


def make_predictors(reference, models, choice, device="cpu", refiner=None):
    device = torch.device(device)
    cap = reference.process.cap
    nominal = reference.nominal
    official_ml = reference.official_ml()
    refine_from = make_refiner(reference, choice, device) if refiner is None else refiner

    def predict(target, network=None, with_refinement=False):
        if target.shape != (reference.size, reference.size) or not np.isin(target, [0, 1]).all():
            raise ValueError(f"Target mask must be binary with shape {reference.size} x {reference.size}.")
        if not target.any():
            return np.zeros_like(target, dtype=float)
        x = torch.from_numpy(features(reference, target)[None]).to(device)
        with torch.no_grad():
            dose = network(x) if network is not None else cap * x[:, -1].sigmoid()
        if with_refinement:
            return refine_from(dose, target)
        return dose[0].cpu().numpy()

    return {
        UNIFORM: lambda target: 1.6 * target,
        PHYSICS: lambda target: nominal.inverse(target)[0],
        RIDGE: official_ml,
        RIDGE_PLUS: lambda target: nominal.inverse(target, steps=5, initial=official_ml(target))[0],
        PRIOR: lambda target: predict(target, network=None, with_refinement=False),
        SUPERVISED: lambda target: predict(target, models[SUPERVISED]["network"]),
        NOMINAL: lambda target: predict(target, models[NOMINAL]["network"]),
        ROBUST: lambda target: predict(target, models[ROBUST]["network"]),
        ANALYTIC: lambda target: predict(target, with_refinement=True),
        HYBRID: lambda target: predict(target, models[ROBUST]["network"], with_refinement=True),
    }


def bowtie_gap(target, mask):
    components, n = label(target)
    if n != 2:
        return dict(gap_pixels=0, gap_exposed=0, bridged=False)
    ordered = sorted((1, 2), key=lambda index: np.where(components == index)[1].mean())
    left, right = (components == i for i in ordered)
    cols = np.arange(target.shape[1])
    central_gap = []
    for row in np.flatnonzero(left.any(axis=1) & right.any(axis=1)):
        lo, hi = cols[left[row]].max(), cols[right[row]].min()
        if hi > lo:
            central_gap.append((hi - lo - 1, row, lo + 1, hi))
    if not central_gap:
        return dict(gap_pixels=0, gap_exposed=0, bridged=False)
    min_width = min(width for width, *_ in central_gap)
    chosen = [(row, lo, hi) for width, row, lo, hi in central_gap if width <= min_width + 4]
    dev_components, _ = label(mask)
    left_labels = set(dev_components[left]) - {0}
    right_labels = set(dev_components[right]) - {0}
    return dict(gap_pixels=sum(hi - lo for _, lo, hi in chosen),
                gap_exposed=sum(int(mask[row, lo:hi].sum()) for row, lo, hi in chosen),
                bridged=bool(left_labels & right_labels))


def predict_cases(reference, cases, predictors, device="cpu", repeats=3):
    device = torch.device(device)
    example = reference.geometry(*cases[0])
    for method in predictors.values():
        method(example)
    cache = {}
    for case in cases:
        target = reference.geometry(*case)
        for name, method in predictors.items():
            elapsed = []
            for _ in range(repeats):
                _sync(device)
                start = perf_counter()
                dose = method(target)
                _sync(device)
                elapsed.append(1e3 * (perf_counter() - start))
            assert dose.shape == target.shape and np.isfinite(dose).all()
            assert dose.min() >= 0. and dose.max() <= reference.process.cap
            cache[(*case, name)] = (dose, float(np.median(elapsed)))
    return cache


def run_benchmark(reference, predictors, device="cpu", repeats=3):
    all_cases = (*HELD_CASES, *BOWTIES, *FRESH_CASES, *FRESH_BOWTIES)
    train, valid, test = map(set, (TRAIN_CASES, VALID_CASES, all_cases))
    assert len(test) == len(all_cases)
    assert not (train & test or valid & test or train & valid)
    assert all(family != "bowtie" for family, _ in train | valid)
    cache = predict_cases(reference, all_cases, predictors, device, repeats)
    p = reference.process
    fresh_shift = reference.model(replace(
        p, dx=p.dx - 2, dy=p.dy - 1, core=p.core * 1.20, gain=p.gain * .885,
        fraction=p.fraction + .03,
    ))
    splits = (
        (OFFICIAL[0], HELD_CASES, reference.nominal),
        (OFFICIAL[1], BOWTIES, reference.nominal),
        (OFFICIAL[2], HELD_CASES, reference.shifted()),
        ("Extra nominal", FRESH_CASES, reference.nominal),
        ("Extra bowties", FRESH_BOWTIES, reference.nominal),
        ("Extra process shift", FRESH_CASES, fresh_shift),
    )
    rows, evaluations = [], {}
    for split, cases, evaluator in splits:
        for family, seed in cases:
            target = reference.geometry(family, seed)
            for name in predictors:
                dose, ms = cache[family, seed, name]
                exposure = evaluator.forward(dose)
                mask = exposure >= 1
                truth = target.astype(bool)
                key = (split, family, seed, name)
                evaluations[key] = (target, dose, exposure, mask)
                gap = (bowtie_gap(truth, mask) if family == "bowtie"
                       else dict(gap_pixels=0, gap_exposed=0, bridged=False))
                rows.append(dict(
                    split=split, family=family, seed=seed, method=name, ms=ms,
                    mean_dose=float(dose.mean(dtype=float)), dose_sat=int((dose >= 3.999).sum()),
                    missed=int((truth & ~mask).sum()), unintended=int((~truth & mask).sum()),
                    target_pixels=int(truth.sum()), **gap, **reference.metrics(mask, truth)
                ))
    return rows, evaluations


def official_benchmark_rows(rows):
    """Return strictly the 3 official splits with the exact 9 reference CSV columns."""
    return [
        {field: row[field] for field in OFFICIAL_CSV_FIELDS}
        for row in rows if row["split"] in OFFICIAL
    ]


def parity(reference, rows):
    key = lambda row: (row["split"], row["family"], int(row["seed"]), row["method"])
    fresh = {key(row): row for row in rows}
    errors = {metric: 0. for metric in ("IoU", "Dice", "edge_nm", "mean_dose")}
    with (reference.root / "reference-results" / "benchmark.csv").open(newline="") as stream:
        upstream = list(csv.DictReader(stream))
    for row in upstream:
        found = fresh[key(row)]
        for metric in errors:
            expected, actual = float(row[metric]), found[metric]
            assert np.isnan(expected) == np.isnan(actual)
            if np.isfinite(expected):
                error = abs(expected - actual)
                assert error < 2e-10, (key(row), metric, expected, actual)
                errors[metric] = max(errors[metric], error)
    assert len(upstream) == 128
    return errors


def summarize(rows, *, draws=4000):
    rng = np.random.default_rng(490)
    results = []
    lookup = {(r["split"], r["family"], r["seed"], r["method"]): r for r in rows}
    for split in dict.fromkeys(row["split"] for row in rows):
        for method in dict.fromkeys(row["method"] for row in rows):
            group = [row for row in rows if row["split"] == split and row["method"] == method]
            n = len(group)
            baseline = [lookup[split, row["family"], row["seed"], PHYSICS] for row in group]
            deltas = np.array([a["IoU"] - b["IoU"] for a, b in zip(group, baseline, strict=True)])
            # Preserve geometry family counts and resample paired layouts within each family.
            samples = np.zeros(draws)
            for family in sorted({row["family"] for row in group}):
                values = deltas[[row["family"] == family for row in group]]
                samples += values[rng.integers(len(values), size=(draws, len(values)))].sum(axis=1)
            low, high = np.quantile(samples / n, [.025, .975])
            edges = [row["edge_nm"] for row in group if np.isfinite(row["edge_nm"])]
            gap = sum(row["gap_pixels"] for row in group)
            results.append(dict(
                split=split, method=method, n=n,
                IoU=float(np.mean([row["IoU"] for row in group])),
                Dice=float(np.mean([row["Dice"] for row in group])),
                edge_nm=float(np.mean(edges)) if edges else None, missing_contour=n - len(edges),
                mean_dose=float(np.mean([row["mean_dose"] for row in group])),
                ms=float(np.mean([row["ms"] for row in group])),
                delta_IoU=float(deltas.mean()), ci_low=float(low), ci_high=float(high),
                gap_exposed_fraction=sum(row["gap_exposed"] for row in group) / gap if gap else None,
                bridged=sum(row["bridged"] for row in group) if gap else None,
            ))
    return results


def failure_case(rows, maps, method=None):
    if method is None:
        available = {row["method"] for row in rows if row["split"] in OFFICIAL}
        method = "Hybrid + window" if "Hybrid + window" in available else HYBRID
    candidates = [row for row in rows if row["method"] == method and row["split"] in OFFICIAL]
    worst = min(candidates, key=lambda row: (row["IoU"], -row["missed"]))
    same_case = [row for row in candidates
                 if (row["family"], row["seed"]) == (worst["family"], worst["seed"])]
    key = (worst["split"], worst["family"], worst["seed"], method)
    target, _, exposure, _ = maps[key]
    other = next((row["IoU"] for row in same_case if row["split"] == OFFICIAL[0]), None)
    return dict(
        **worst,
        target_best_exposure=float(exposure[target > 0].max()),
        global_best_exposure=float(exposure.max()),
        target_median_exposure=float(np.median(exposure[target > 0])),
        nominal_IoU=other,
    )

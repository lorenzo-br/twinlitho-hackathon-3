"""Shared paired measurements for the overall TwinLitho comparison."""

from time import perf_counter

import numpy as np
from scipy.signal import fftconvolve

from .overall_protocol import REFERENCE_MS, TEST_WEIGHTS, TIME_COST_PER_DOUBLING, target, utility
from twinlitho_hackathon.audit import psf_variant
from twinlitho_hackathon.benchmark import OFFICIAL, bowtie_gap
from twinlitho_hackathon.engine import shift_numpy
from twinlitho_hackathon.reference import BOWTIES, FAMILIES, HELD_CASES
from twinlitho_hackathon.window import WindowEvaluator, iou_batch


def alternate_kernels(reference):
    _, moffat, axis = psf_variant(reference)
    p = reference.process
    theta = np.deg2rad(33.)
    row, col = np.meshgrid(axis, axis, indexing="ij")
    major = row * np.sin(theta) + col * np.cos(theta)
    minor = row * np.cos(theta) - col * np.sin(theta)
    wide = np.exp(-.5 * ((major / (1.42 * p.core))**2 + (minor / (.82 * p.core))**2))
    wide /= wide.sum()
    gaussian_halo = reference.nominal.halo
    halo = np.pad(gaussian_halo, (len(axis) - len(gaussian_halo)) // 2)
    return moffat, (1. - p.fraction) * wide + p.fraction * np.outer(halo, halo)


def predict_timed(reference, predict, mask, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        dose = np.asarray(predict(mask))
        times.append(1000. * (perf_counter() - start))
    if dose.shape != mask.shape or not np.isfinite(dose).all() or dose.min() < 0. or dose.max() > reference.process.cap:
        raise ValueError("A predictor returned an invalid dose map.")
    return dose, float(np.median(times))


def measure(reference, candidates, cases, stress, repeats=1):
    p = reference.process
    evaluator = WindowEvaluator(reference, (p, *stress))
    kernels = alternate_kernels(reference)
    names = list(candidates)
    shape = (len(names), len(cases))
    nominal = np.empty(shape)
    shifted = np.empty((*shape, len(stress)))
    alternate = np.empty((*shape, len(kernels)))
    latency = np.empty(shape)
    warm = target(reference, cases[0])
    for predict in candidates.values():
        predict(warm)
    for j, case in enumerate(cases):
        mask = target(reference, case)
        doses = [None] * len(names)
        for idx in np.roll(np.arange(len(names)), j % len(names)):
            doses[idx], latency[idx, j] = predict_timed(reference, candidates[names[idx]], mask, repeats)
        joint = evaluator.score(np.stack(doses), mask)
        nominal[:, j], shifted[:, j] = joint[:, 0], joint[:, 1:]
        for k, kernel in enumerate(kernels):
            alternate[:, j, k] = iou_batch(np.stack([
                p.gain * shift_numpy(fftconvolve(dose, kernel, mode="same"), p.dx, p.dy) >= 1.
                for dose in doses
            ]), mask)
    return dict(names=np.asarray(names), family=np.asarray([case[0] for case in cases]),
                case_seed=np.asarray([case[1] for case in cases]), nominal=nominal,
                shifted=shifted, alternate=alternate, latency=latency)


def official(reference, candidates, repeats=2):
    rows = []
    nominal, shift = reference.nominal, reference.shifted()
    warm = target(reference, HELD_CASES[0])
    for model in candidates.values():
        model(warm)
    names = list(candidates)
    for offset, case in enumerate((*HELD_CASES, *BOWTIES)):
        family, layout_seed = case
        mask = target(reference, case)
        regimes = ((OFFICIAL[1], nominal),) if family == "bowtie" else ((OFFICIAL[0], nominal), (OFFICIAL[2], shift))
        for i in np.roll(np.arange(len(names)), offset % len(names)):
            name = names[i]
            dose, elapsed = predict_timed(reference, candidates[name], mask, repeats)
            for split, scorer in regimes:
                developed = scorer.forward(dose) >= 1.
                gap = bowtie_gap(mask, developed) if family == "bowtie" else {"bridged": False, "gap_pixels": 0, "gap_exposed": 0}
                rows.append(dict(method=name, split=split, family=family, layout_seed=layout_seed,
                                 median_ms=elapsed, mean_dose=float(np.mean(dose, dtype=np.float64)), **gap,
                                 **reference.metrics(developed, mask)))
    return rows


def metrics(data, index, layouts=None, conditions=None):
    family = data["family"]
    if layouts is None:
        layouts = np.arange(len(family))
    novel_layout = ~np.isin(family[layouts], FAMILIES)
    nominal = data["nominal"][index, layouts]
    joint = data["shifted"][index, layouts]
    if conditions is not None:
        joint = joint[..., conditions]
    ordinary = float(nominal[~novel_layout].mean())
    return dict(nominal=ordinary, novel=float(nominal[novel_layout].mean()) if novel_layout.any() else ordinary,
                stressed=float(joint.mean()), p10=float(np.quantile(joint, .1)),
                alternate_psf=float(data["alternate"][index, layouts].mean()),
                fail_rate=float((joint == 0).mean()), ms=float(np.median(data["latency"][index, layouts])))


def aggregate(parts):
    """Pool model seeds equally and give the wider challenge one third of overall weight."""
    output = {}
    keys = tuple(next(iter(parts.values()))[0][0])
    for name, values in parts.items():
        merged = [{k: (2. * usual[k] + hard[k]) / 3. for k in keys} for usual, hard in values]
        output[name] = {k: float(np.mean([row[k] for row in merged])) for k in keys}
    return output


def summarize(data):
    return [dict(method=str(name), **(values := metrics(data, idx)),
                 quality=utility(values, penalty=0.), utility=utility(values))
            for idx, name in enumerate(data["names"])]


def paired_interval(dataset, candidate, baseline, *, samples=1000, seed=4183):
    """Crossed layout/process bootstrap, paired within family and model seed."""
    rng = np.random.default_rng(seed)
    differences = {key: [] for key in ("quality", "utility", "stressed", "p10", "nominal", "novel")}
    families = []
    for part in dataset[0]:
        groups = [np.flatnonzero(part["family"] == group) for group in np.unique(part["family"])]
        layouts = np.concatenate([rng.choice(group, size=(samples, len(group))) for group in groups], axis=1)
        conditions = rng.integers(0, part["shifted"].shape[-1], size=(samples, part["shifted"].shape[-1]))
        families.append((layouts, conditions))
    indices = [[(list(d["names"]).index(candidate), list(d["names"]).index(baseline)) for d in pair]
               for pair in dataset]
    for sample in range(samples):
        rows = {candidate: [], baseline: []}
        for pair, methods in zip(dataset, indices, strict=True):
            for name, i in ((candidate, 0), (baseline, 1)):
                rows[name].append(tuple(metrics(part, positions[i], layouts[sample], processes[sample])
                                        for part, positions, (layouts, processes) in zip(pair, methods, families, strict=True)))
        pooled = aggregate(rows)
        candidate_row, base_row = pooled[candidate], pooled[baseline]
        differences["quality"].append(utility(candidate_row, 0.) - utility(base_row, 0.))
        differences["utility"].append(utility(candidate_row) - utility(base_row))
        for key in ("stressed", "p10", "nominal", "novel"):
            differences[key].append(candidate_row[key] - base_row[key])
    return [dict(candidate=candidate, baseline=baseline, metric=key,
                 ci_low=float(np.quantile(samples, .025)), ci_high=float(np.quantile(samples, .975)),
                 fraction_positive=float(np.mean(np.asarray(samples) > 0)))
            for key, samples in differences.items()]


def prefer(rows, *, penalty=TIME_COST_PER_DOUBLING, weights=TEST_WEIGHTS):
    top = max(rows, key=lambda row: utility(row, penalty, weights))
    solid = [row for row in rows
             if utility(top, penalty, weights) - utility(row, penalty, weights) <= .005
             and row["stressed"] >= top["stressed"] - .010
             and row["p10"] >= top["p10"] - .015
             and row["novel"] >= top["novel"] - .015]
    return min(solid, key=lambda row: (row["ms"], -utility(row, penalty, weights))), top

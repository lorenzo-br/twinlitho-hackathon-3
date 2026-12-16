"""Independent robustness evaluation and deterministic paired comparisons."""

from dataclasses import replace

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import qmc

from .benchmark import ANALYTIC, HYBRID, NOMINAL, OFFICIAL, PHYSICS, PRIOR, ROBUST, predict_cases
from .engine import shift_numpy
from .window import AUDIT_CASES, FAST_WINDOW, HYBRID_WINDOW, WindowEvaluator, iou_batch

AUDIT_METHODS = (PHYSICS, PRIOR, ANALYTIC, NOMINAL, ROBUST, HYBRID, FAST_WINDOW, HYBRID_WINDOW)
AUDIT_SEED = 20261216


def audit_scenarios(p, seed=AUDIT_SEED):
    uniform = qmc.LatinHypercube(6, seed=seed).random(24)
    joint = []
    for j, (gain, core, halo, fraction, dx, dy) in enumerate(uniform, start=1):
        joint.append(("joint", j, replace(
            p, gain=p.gain * (.84 + .29 * gain), core=p.core * (.90 + .42 * core),
            halo=p.halo * (.90 + .25 * halo), fraction=p.fraction - .025 + .06 * fraction,
            dx=p.dx + int(np.floor(5 * dx)) - 2, dy=p.dy + int(np.floor(5 * dy)) - 2,
        )))
    sweeps = [
        ("gain", x, replace(p, gain=p.gain * x)) for x in (.80, .86, .92, 1., 1.08, 1.14)
    ] + [
        ("core", x, replace(p, core=p.core * x)) for x in (.90, 1., 1.10, 1.20, 1.30, 1.40)
    ] + [
        ("drift x", dx * p.pitch, replace(p, dx=p.dx + dx)) for dx in range(-3, 4)
    ]
    return (("PSF shape", 0., p), *sweeps, *joint)


def psf_variant(reference, beta=2.5):
    """Moffat core at the same half-maximum radius, with the official Gaussian halo."""
    if beta <= 1:
        raise ValueError("beta must be greater than 1 for an integrable 2D tail.")
    p = reference.process
    ref = reference.nominal
    # Normalize on support larger than the field, then retain the PSF tail in convolution.
    support = max(2 * reference.size, len(ref.halo) // 2)
    axis = np.arange(-support, support + 1, dtype=float) * p.pitch
    half_radius = p.core * np.sqrt(2 * np.log(2))
    alpha = half_radius / np.sqrt(2**(1 / beta) - 1)
    core = (1 + (axis[:, None]**2 + axis**2) / alpha**2)**(-beta)
    core /= core.sum()
    halo_weights = np.pad(ref.halo, support - len(ref.halo) // 2)
    nominal_core = np.pad(ref.core, support - len(ref.core) // 2)
    halo = p.fraction * np.outer(halo_weights, halo_weights)
    return ((1 - p.fraction) * np.outer(nominal_core, nominal_core) + halo,
            (1 - p.fraction) * core + halo, axis)


def run_audit(reference, predictors, device="cpu"):
    active = {name: predictors[name] for name in AUDIT_METHODS}
    doses = predict_cases(reference, AUDIT_CASES, active, device, repeats=1)
    scenarios = audit_scenarios(reference.process)
    evaluator = WindowEvaluator(reference, (p for _, _, p in scenarios), device)
    _, alternative, _ = psf_variant(reference)
    p = reference.process
    rows = []
    for family, seed in AUDIT_CASES:
        target = reference.geometry(family, seed)
        block = np.stack([doses[family, seed, name][0] for name in active])
        scores = evaluator.score(block, target)
        alternative_scores = iou_batch(np.stack([
            p.gain * shift_numpy(fftconvolve(dose, alternative, mode="same"), p.dx, p.dy) >= 1
            for dose in block
        ]), target)
        for index, name in enumerate(active):
            for (group, value, process), iou in zip(
                (*scenarios, ("PSF shape", 1., p)), (*scores[index], alternative_scores[index]),
                strict=True,
            ):
                rows.append(dict(family=family, seed=seed, method=name, axis=group, value=value,
                                 gain=process.gain, core_nm=process.core, halo_nm=process.halo,
                                 fraction=process.fraction, dx=process.dx, dy=process.dy,
                                 IoU=float(iou)))
    return rows


def audit_summary(rows):
    result = []
    for method in AUDIT_METHODS:
        group = [row for row in rows if row["method"] == method]
        stress = [row["IoU"] for row in group if row["axis"] == "joint"]
        alt = [row["IoU"] for row in group if row["axis"] == "PSF shape" and row["value"] == 1]
        nom = [row["IoU"] for row in group if row["axis"] == "PSF shape" and row["value"] == 0]
        result.append(dict(method=method, independent_nominal=float(np.mean(nom)),
                           stress_mean=float(np.mean(stress)), stress_p10=float(np.quantile(stress, .1)),
                           stress_zero=float(np.mean(np.asarray(stress) == 0.)),
                           shape_iou=float(np.mean(alt))))
    return result


def paired_audit_differences(rows, draws=4000):
    """Bootstrap paired layout means within each family over the fixed stress window."""
    joint = {(r["family"], r["seed"], r["value"], r["method"]): r["IoU"]
             for r in rows if r["axis"] == "joint"}
    cases = sorted({(family, seed) for family, seed, _, _ in joint})
    scenarios = sorted({scenario for _, _, scenario, _ in joint})
    families = np.asarray([family for family, _ in cases])
    rng = np.random.default_rng(490)
    paired = []
    for family in (*sorted(set(families)), "all"):
        groups = [np.flatnonzero(families == label) for label in sorted(set(families))
                  if family in (label, "all")]
        layout_indices = np.concatenate(groups)
        resamples = np.concatenate([rng.choice(g, size=(draws, len(g))) for g in groups], axis=1)
        for baseline in (PHYSICS, PRIOR, ANALYTIC, HYBRID_WINDOW):
            deltas = np.array([
                [joint[f, seed, scenario, ROBUST] - joint[f, seed, scenario, baseline]
                 for scenario in scenarios] for f, seed in cases
            ]).mean(axis=1)
            low, high = np.quantile(deltas[resamples].mean(axis=1), [.025, .975])
            observed = deltas[layout_indices]
            paired.append(dict(family=family, method=ROBUST, baseline=baseline, n=len(observed),
                               delta=float(observed.mean()), ci_low=float(low), ci_high=float(high),
                               wins=int((observed > 0).sum()), ties=int((observed == 0).sum())))
    return paired


def paired_differences(rows, draws=4000):
    rng = np.random.default_rng(490)
    new = (FAST_WINDOW, HYBRID_WINDOW)
    output = []
    for split in OFFICIAL:
        series = {(r["family"], r["seed"], r["method"]): r["IoU"]
                  for r in rows if r["split"] == split}
        keys = [(f, s) for f, s, method in series if method == HYBRID]
        fields = np.asarray([f for f, _ in keys])
        resamples = []
        for family in np.unique(fields):
            indices = np.flatnonzero(fields == family)
            resamples.append(rng.choice(indices, size=(draws, len(indices))))
        paired = np.concatenate(resamples, axis=1)
        original = np.array([series[(*key, HYBRID)] for key in keys])
        for method in new:
            deltas = np.array([series[(*key, method)] for key in keys]) - original
            low, high = np.quantile(deltas[paired].mean(axis=1), [.025, .975])
            output.append(dict(split=split, method=method, n=len(keys), delta=float(deltas.mean()),
                               ci_low=float(low), ci_high=float(high),
                               wins=int((deltas > 0).sum()), ties=int((deltas == 0).sum())))
    return output

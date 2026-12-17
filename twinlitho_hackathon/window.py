"""Select a bounded dose from CNN proposals using a fixed process window."""

from dataclasses import replace
from itertools import product

import numpy as np
import torch

from .engine import FFTExposure, NOMINAL_VARIANT, ROBUST_VARIANT, features, shift_numpy
from .reference import FAMILIES

FAST_WINDOW = "Window search"
HYBRID_WINDOW = "Hybrid + window"
WINDOW_VALIDATION_CASES = tuple((family, seed) for family in FAMILIES for seed in range(1200, 1208))
AUDIT_CASES = (*((family, seed) for family in FAMILIES for seed in range(1300, 1308)),
               *(("bowtie", seed) for seed in range(1400, 1408)))
SCALES = (1., .94, 1.06, 1.12, 1.18)
# Nominal weight, tolerated nominal IoU drop from best candidate.
POLICIES = tuple(product((.35, .55, .75), (.025, .06, .11)))


def planning_window(p):
    moderate = replace(p, gain=p.gain * .94, core=p.core * 1.12)
    stress = replace(p, gain=p.gain * .88, core=p.core * 1.22, fraction=p.fraction + .02)
    out = [p]
    for base, offsets in (
        (moderate, ((1, 0), (-1, 0), (0, 1), (0, -1))),
        (stress, ((2, 1), (2, -1), (-2, 1), (-2, -1),
                  (1, 2), (1, -2), (-1, 2), (-1, -2))),
    ):
        out.extend(replace(base, dx=p.dx + dx, dy=p.dy + dy) for dx, dy in offsets)
    return tuple(out)


def selection_window(p):
    return (
        p,
        replace(p, dx=p.dx + 1, dy=p.dy + 1, gain=p.gain * .97, core=p.core * 1.11),
        replace(p, dx=p.dx - 1, dy=p.dy - 1, gain=p.gain * .89, core=p.core * 1.15),
        replace(p, dx=p.dx + 1, dy=p.dy - 1, gain=p.gain * .86, core=p.core * 1.18),
        replace(p, dx=p.dx - 1, dy=p.dy + 1, gain=p.gain * 1.04, core=p.core * .96),
        replace(p, dx=p.dx - 2, gain=p.gain * .93, core=p.core * 1.16),
        replace(p, dy=p.dy + 2, gain=p.gain * .90, core=p.core * 1.12,
                fraction=p.fraction + .035),
    )


def iou_batch(masks, target):
    masks, target = np.asarray(masks, dtype=bool), np.asarray(target, dtype=bool)
    overlap = (masks & target).sum(axis=(-2, -1))
    union = (masks | target).sum(axis=(-2, -1))
    return np.divide(overlap, union, out=np.ones_like(union, dtype=float), where=union > 0)


class WindowEvaluator:
    """Batch the unique convolutions once, then threshold and translate each scenario."""

    def __init__(self, reference, processes, device="cpu"):
        self.processes = tuple(processes)
        kernels = tuple(dict.fromkeys(replace(p, dx=0, dy=0) for p in self.processes))
        self.indices = tuple(kernels.index(replace(p, dx=0, dy=0)) for p in self.processes)
        self.operator = FFTExposure(reference, kernels).to(device)
        self.device = device

    @torch.inference_mode()
    def score(self, doses, target):
        tensor = torch.as_tensor(doses, dtype=torch.float32, device=self.device)
        developed = (self.operator(tensor) >= 1).cpu().numpy()
        return np.stack([
            iou_batch(shift_numpy(developed[:, i], p.dx, p.dy), target)
            for i, p in zip(self.indices, self.processes, strict=True)
        ], axis=1)


def doses_from_proposals(proposals, cap):
    proposals = np.stack(proposals).astype(np.float32, copy=False)
    return np.clip(proposals[:, None] * np.asarray(SCALES, dtype=np.float32)[None, :, None, None],
                   0., cap).reshape(-1, *proposals.shape[-2:])


def pick(scores, nominal_weight, nominal_tolerance, dose_means):
    nominal = scores[:, 0]
    shifted = scores[:, 1:]
    tail_count = (shifted.shape[1] + 3) // 4
    tail = np.sort(shifted, axis=1)[:, :tail_count].mean(axis=1)
    criterion = nominal_weight * nominal + (1 - nominal_weight) * (
        .65 * shifted.mean(axis=1) + .35 * tail
    )
    eligible = nominal >= nominal.max() - nominal_tolerance - 1e-12
    keep = np.flatnonzero(eligible)
    order = np.lexsort((keep, np.asarray(dose_means)[keep], -criterion[keep]))
    return int(keep[order[0]])


class DosePortfolio:
    """Shared-feature CNN proposal generator and process-window selector."""

    def __init__(self, reference, nominal, robust, hybrid, device="cpu", refine_from=None):
        self.reference = reference
        self.nominal, self.robust, self.hybrid = nominal, robust, hybrid
        self.refine_from = refine_from
        self.device = device
        self.planner = WindowEvaluator(reference, planning_window(reference.process), device)

    @torch.no_grad()
    def _proposals_with_robust(self, target):
        target = np.asarray(target)
        size = self.reference.size
        if target.shape != (size, size) or not np.isin(target, [0, 1]).all():
            raise ValueError(f"Target mask must be binary with shape {size} x {size}.")
        if not target.any():
            zero = np.zeros_like(target, dtype=np.float32)
            return [zero, zero.copy(), zero.copy()], None
        x = torch.from_numpy(features(self.reference, target)[None]).to(self.device)
        nominal_t = self.nominal(x)
        robust_t = self.robust(x)
        nominal = nominal_t[0].cpu().numpy()
        robust = robust_t[0].cpu().numpy()
        return [nominal, robust, .5 * (nominal + robust)], robust_t

    def proposals(self, target):
        items, _ = self._proposals_with_robust(target)
        return items

    def _anchor(self, target, robust_tensor):
        if robust_tensor is None:
            return np.zeros_like(target, dtype=np.float32)
        if self.refine_from is not None:
            return self.refine_from(robust_tensor, target)
        return self.hybrid(target)

    def predict(self, target, method, policy):
        proposals, robust_tensor = self._proposals_with_robust(target)
        if method == HYBRID_WINDOW:
            anchor = self._anchor(target, robust_tensor)
            proposals = [anchor, .5 * (anchor + proposals[1]), *proposals]
        candidates = doses_from_proposals(proposals, self.reference.process.cap)
        scores = self.planner.score(candidates, target)
        index = pick(scores, policy["nominal_weight"], policy["nominal_tolerance"],
                     candidates.mean(axis=(1, 2), dtype=np.float64))
        return candidates[index]


def selection_metrics(scores):
    nominal, altered = scores[:, 0], scores[:, 1:]
    return dict(val_nominal=float(nominal.mean()), val_shifted=float(altered.mean()),
                val_worst=float(altered.min(axis=1).mean()),
                objective=float(.55 * nominal.mean() + .30 * altered.mean() +
                                .15 * altered.min(axis=1).mean()))


def select_policies(portfolio, device="cpu"):
    reference = portfolio.reference
    evaluator = WindowEvaluator(reference, selection_window(reference.process), device)
    options = (FAST_WINDOW, HYBRID_WINDOW)
    measurements = {method: {pair: [] for pair in POLICIES} for method in options}
    baseline = {name: [] for name in (NOMINAL_VARIANT, ROBUST_VARIANT, "Hybrid")}
    for case in WINDOW_VALIDATION_CASES:
        target = reference.geometry(*case)
        proposals, robust_tensor = portfolio._proposals_with_robust(target)
        anchor = portfolio._anchor(target, robust_tensor)
        for name, dose in zip(baseline, [*proposals[:2], anchor], strict=True):
            baseline[name].append(evaluator.score(dose[None], target)[0])
        extra = [anchor, .5 * (anchor + proposals[1])]
        for method, maps in zip(options, [proposals, [*extra, *proposals]], strict=True):
            candidates = doses_from_proposals(maps, reference.process.cap)
            planner_scores = portfolio.planner.score(candidates, target)
            val_scores = evaluator.score(candidates, target)
            means = candidates.mean(axis=(1, 2), dtype=np.float64)
            for pair in POLICIES:
                index = pick(planner_scores, *pair, means)
                measurements[method][pair].append(val_scores[index])
    rows = [dict(method=method, nominal_weight=None, nominal_tolerance=None,
                 **selection_metrics(np.stack(scores))) for method, scores in baseline.items()]
    best = {}
    for method in options:
        candidates = [dict(method=method, nominal_weight=w, nominal_tolerance=t,
                           **selection_metrics(np.stack(measurements[method][w, t])))
                      for w, t in POLICIES]
        best[method] = max(candidates, key=lambda row: (
            row["objective"], row["val_nominal"], -row["nominal_tolerance"]
        ))
        rows.extend(candidates)
    return best, rows

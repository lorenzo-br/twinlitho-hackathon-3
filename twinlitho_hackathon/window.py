"""Select a bounded dose from CNN proposals using a fixed process window."""

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.special import expit
import torch

from .engine import (
    FFTExposure, NOMINAL_VARIANT, ROBUST_VARIANT, features, loss_geometry, refine, shift_numpy,
)
from .reference import FAMILIES

FAST_WINDOW = "Window search"
HYBRID_WINDOW = "Hybrid + window"
HYBRID_MARGIN = "Hybrid + margin"
# Three separately evaluated interventions, applied only when the Hybrid + window choice is unsafe:
#   selection: re-select among the existing 25 candidates;
#   scale:     add uniformly rescaled candidates (closed-form scale, re-scored after clipping);
#   spatial:   add simulator-refined candidates that start from the Hybrid + window map.
MARGIN_ARMS = ("selection", "scale", "spatial")
MARGIN_LABELS = {"selection": "Margin: selection", "scale": "Margin: uniform scale",
                 "spatial": "Margin: spatial refine"}
# Safety = minimum target recall over every stress-corner scenario (aligned and drifted).
COVERAGE_LEVELS = (.15, .30, .45)
SPATIAL_RISKS = (.35, .60)
MARGIN_GRID = {
    "selection": tuple(dict(coverage=c) for c in COVERAGE_LEVELS),
    "scale": tuple(dict(coverage=c) for c in COVERAGE_LEVELS),
    "spatial": tuple(dict(coverage=c, risk=r) for c in COVERAGE_LEVELS for r in SPATIAL_RISKS),
}
MAX_NOMINAL_LOSS = .12   # explicit per-layout nominal IoU budget versus the best candidate
SCALE_SLACK = .03
SCALE_FACTORS = (1., 1.08, 1.16)
MAX_MARGIN_SCALE = 2.5
SPATIAL_STEPS = 10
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


def margin_process(p):
    """The worst gain/core corner of `planning_window`, at nominal alignment."""
    return replace(p, gain=p.gain * .88, core=p.core * 1.22, fraction=p.fraction + .02)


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

    @torch.inference_mode()
    def evaluate(self, doses, target, margin_index, contrast):
        """Hard IoU, soft IoU, target recall per scenario, and target exposure at one scenario.

        The hard scores equal `score`. Soft development uses `expit(contrast * (E - 1))`,
        the simulator's own resist response. Everything is computed on the doses as given,
        so clipped candidates are scored after clipping.
        """
        tensor = torch.as_tensor(doses, dtype=torch.float32, device=self.device)
        fields = self.operator(tensor).cpu().numpy()
        truth = np.asarray(target, dtype=bool)
        size = max(int(truth.sum()), 1)
        hard, soft, recall = [], [], []
        for i, p in zip(self.indices, self.processes, strict=True):
            exposure = shift_numpy(fields[:, i], p.dx, p.dy)
            developed = exposure >= 1
            hard.append(iou_batch(developed, truth))
            soft.append(soft_iou_batch(expit(contrast * (exposure - 1.)), truth))
            recall.append((developed & truth).sum(axis=(-2, -1)) / size if truth.any()
                          else np.ones(len(doses)))
        p = self.processes[margin_index]
        stressed = shift_numpy(fields[:, self.indices[margin_index]], p.dx, p.dy)[:, truth]
        return (np.stack(hard, axis=1), np.stack(soft, axis=1), np.stack(recall, axis=1),
                stressed)


def soft_iou_batch(developed, target):
    target = np.asarray(target, dtype=float)
    overlap = (developed * target).sum(axis=(-2, -1))
    union = developed.sum(axis=(-2, -1)) + target.sum() - overlap
    return np.divide(overlap, union, out=np.ones_like(union, dtype=float), where=union > 0)


def target_margin(stressed, quantile):
    """Exposure quantile over target pixels; at least (1 - quantile) of the target develops if >= 1."""
    if stressed.shape[-1] == 0:
        return np.full(stressed.shape[0], np.inf)
    return np.quantile(stressed, quantile, axis=-1)


def margin_scales(margins, required):
    """Closed-form dose scale that lifts each margin to `required` (exposure is linear in dose).

    This is a reference only: clipping at the dose cap breaks linearity, so every scaled
    candidate is re-scored after clipping.
    """
    margins = np.asarray(margins, dtype=float)
    with np.errstate(divide="ignore"):
        scales = np.where(margins > 1e-6, required / margins, np.inf)
    return scales


def pick_safe(scores, soft, coverage, means, nominal_weight, nominal_tolerance, required,
              baseline_nominal, max_loss=MAX_NOMINAL_LOSS):
    """Best candidate with coverage >= required inside an explicit nominal budget, else None.

    Budgets are nominal IoU losses relative to `baseline_nominal` (the Hybrid + window choice):
    the original tolerance first, then `max_loss`. No candidate outside the budget is ever
    returned; the caller keeps the original map and records the case as infeasible.
    """
    nominal = scores[:, 0]
    shifted = soft[:, 1:]
    tail_count = (shifted.shape[1] + 3) // 4
    tail = np.sort(shifted, axis=1)[:, :tail_count].mean(axis=1)
    criterion = nominal_weight * nominal + (1 - nominal_weight) * (
        .65 * shifted.mean(axis=1) + .35 * tail
    )
    coverage, means = np.asarray(coverage), np.asarray(means)
    safe = coverage >= required - 1e-9
    for tolerance in dict.fromkeys((nominal_tolerance, max(nominal_tolerance, max_loss))):
        keep = np.flatnonzero(safe & (nominal >= baseline_nominal - tolerance - 1e-12))
        if keep.size:
            order = np.lexsort((keep, means[keep], -coverage[keep], -criterion[keep]))
            return int(keep[order[0]])
    return None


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
        p = reference.process
        self.planner = WindowEvaluator(reference, planning_window(p), device)
        # The aligned stress scenario shares the stress kernel, so it adds no convolution.
        self.margin_planner = WindowEvaluator(reference, (*planning_window(p), margin_process(p)), device)
        stress_kernel = replace(margin_process(p), dx=0, dy=0)
        processes = self.margin_planner.processes
        # Every stress-corner scenario of the planning window (drifted) plus the aligned one.
        self.stress_group = tuple(i for i, q in enumerate(processes)
                                  if replace(q, dx=0, dy=0) == stress_kernel)
        self.spatial_operator = FFTExposure(
            reference, (p, *(processes[i] for i in self.stress_group)),
        ).to(device)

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

    def hybrid_proposals(self, target):
        proposals, robust_tensor = self._proposals_with_robust(target)
        anchor = self._anchor(target, robust_tensor)
        return [anchor, .5 * (anchor + proposals[1]), *proposals]

    def spatial_refine(self, initial, target, risk, steps=SPATIAL_STEPS):
        """Refine a dose map through the simulator over nominal plus every stress scenario.

        `fabrication_loss` raises dose that feeds under-exposed target pixels and penalizes
        exposure outside the target, in each scenario, with the drifted ones included.
        """
        weights, offsets = loss_geometry([target])
        arrays = [torch.as_tensor(a, dtype=torch.float32, device=self.device)
                  for a in (initial[None], np.asarray(target)[None], weights, offsets)]
        dose = refine(self.spatial_operator, arrays[0], *arrays[1:], steps, risk)
        return dose[0].cpu().numpy()

    def _score_margin(self, doses, target):
        planner, p = self.margin_planner, self.reference.process
        last = len(planner.processes) - 1
        hard, soft, recall, stressed = planner.evaluate(doses, target, last, p.contrast)
        coverage = recall[:, list(self.stress_group)].min(axis=1)
        return hard[:, :last], soft[:, :last], coverage, stressed

    def predict_margin(self, target, policy, proposals=None):
        """Hybrid + window with a minimum stress coverage, inside an explicit nominal budget.

        Coverage is the minimum target recall over every stress-corner scenario (aligned and
        drifted), scored on the final, clipped doses. If the Hybrid + window choice is already
        safe, it is returned unchanged. Otherwise the arm adds candidates (none, uniformly
        scaled, or spatially refined) and the best safe one within budget is returned. If none
        exists, the original map is kept and the case is flagged infeasible.
        """
        if proposals is None:
            proposals = self.hybrid_proposals(target)
        p = self.reference.process
        arm, required = policy["arm"], policy["coverage"]
        weight, tolerance = policy["nominal_weight"], policy["nominal_tolerance"]
        candidates = doses_from_proposals(proposals, p.cap)
        hard, soft, coverage, stressed = self._score_margin(candidates, target)
        means = candidates.mean(axis=(1, 2), dtype=np.float64)
        original = pick(hard, weight, tolerance, means)
        info = dict(arm=arm, intervened=False, infeasible=False, source="window",
                    original_coverage=float(coverage[original]), coverage=float(coverage[original]),
                    nominal_loss=0., scale=1.)
        if coverage[original] >= required - 1e-9:
            return candidates[original], info
        sources = ["window"] * len(candidates)
        scales = list(np.tile(SCALES, len(proposals)))
        extra = []
        if arm == "scale":
            unit = target_margin(stressed[::len(SCALES)], 1. - required)  # SCALES[0] == 1
            for proposal, scale in zip(proposals, margin_scales(unit, 1. + SCALE_SLACK), strict=True):
                for factor in SCALE_FACTORS:
                    if 1. < scale * factor <= MAX_MARGIN_SCALE:
                        extra.append(np.clip(scale * factor * proposal, 0., p.cap))
                        sources.append("scale")
                        scales.append(scale * factor)
        elif arm == "spatial":
            refined = self.spatial_refine(candidates[original], target, policy["risk"])
            extra = [refined, .5 * (candidates[original] + refined)]
            sources += ["spatial", "spatial blend"]
            scales += [1., 1.]
        elif arm != "selection":
            raise ValueError(f"Unknown margin arm {arm!r}.")
        if extra:
            extra = np.stack(extra).astype(np.float32)
            h, s, c, _ = self._score_margin(extra, target)
            candidates = np.concatenate([candidates, extra])
            hard, soft = np.concatenate([hard, h]), np.concatenate([soft, s])
            coverage = np.concatenate([coverage, c])
            means = np.concatenate([means, extra.mean(axis=(1, 2), dtype=np.float64)])
        index = pick_safe(hard, soft, coverage, means, weight, tolerance, required,
                          baseline_nominal=hard[original, 0],
                          max_loss=policy.get("max_loss", MAX_NOMINAL_LOSS))
        if index is None:
            return candidates[original], dict(info, intervened=True, infeasible=True)
        return candidates[index], dict(
            info, intervened=True, source=sources[index], coverage=float(coverage[index]),
            nominal_loss=float(hard[original, 0] - hard[index, 0]), scale=float(scales[index]),
        )

    def predict(self, target, method, policy):
        if method == HYBRID_MARGIN:
            return self.predict_margin(target, policy)[0]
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


def select_margin_policies(portfolio, base_policy, device="cpu"):
    """Choose each arm's coverage (and refinement risk) on window-validation layouts only.

    The nominal weight and tolerance stay frozen at the submitted Hybrid + window policy.
    Scoring uses `selection_window`, which is disjoint from the planning window. Each arm is
    chosen independently by the same objective as `select_policies`.
    """
    reference = portfolio.reference
    evaluator = WindowEvaluator(reference, selection_window(reference.process), device)
    base = {key: base_policy[key] for key in ("nominal_weight", "nominal_tolerance")}
    grid = [(arm, settings) for arm in MARGIN_ARMS for settings in MARGIN_GRID[arm]]
    measured = [[] for _ in grid]
    counts = [dict(interventions=0, infeasible=0) for _ in grid]
    baseline = []
    for case in WINDOW_VALIDATION_CASES:
        target = reference.geometry(*case)
        proposals = portfolio.hybrid_proposals(target)
        candidates = doses_from_proposals(proposals, reference.process.cap)
        means = candidates.mean(axis=(1, 2), dtype=np.float64)
        chosen = candidates[pick(portfolio.planner.score(candidates, target),
                                 base["nominal_weight"], base["nominal_tolerance"], means)]
        baseline.append(evaluator.score(chosen[None], target)[0])
        for k, (arm, settings) in enumerate(grid):
            dose, info = portfolio.predict_margin(target, dict(base, arm=arm, **settings), proposals)
            measured[k].append(evaluator.score(dose[None], target)[0])
            counts[k]["interventions"] += info["intervened"]
            counts[k]["infeasible"] += info["infeasible"]
    rows = [dict(method=HYBRID_WINDOW, arm=None, coverage=None, risk=None, interventions=0,
                 infeasible=0, **selection_metrics(np.stack(baseline)))]
    for (arm, settings), scores, count in zip(grid, measured, counts, strict=True):
        rows.append(dict(method=MARGIN_LABELS[arm], arm=arm, coverage=settings["coverage"],
                         risk=settings.get("risk"), **count, **selection_metrics(np.stack(scores))))
    best = {}
    for arm in MARGIN_ARMS:
        row = max((r for r in rows if r["arm"] == arm), key=lambda r: (
            r["objective"], r["val_nominal"], -r["coverage"], -(r["risk"] or 0)))
        best[arm] = dict(base, arm=arm, coverage=row["coverage"],
                         **({"risk": row["risk"]} if row["risk"] is not None else {}),
                         **{k: row[k] for k in ("val_nominal", "val_shifted", "val_worst", "objective")})
    return best, rows

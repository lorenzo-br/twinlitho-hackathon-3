"""Evaluate a frozen empty-pattern-aware selector on fresh, paired layouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.audit import AUDIT_SEED, audit_scenarios
from twinlitho_hackathon.benchmark import HYBRID, NOMINAL, ROBUST, make_predictors, make_refiner, predict_cases
from twinlitho_hackathon.engine import DoseCNN, shift_numpy, train_processes, valid_processes
from twinlitho_hackathon.reference import (
    BOWTIES, FAMILIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES, Reference,
)
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import (
    AUDIT_CASES, HYBRID_WINDOW, WINDOW_VALIDATION_CASES, DosePortfolio, WindowEvaluator,
    doses_from_proposals, iou_batch, planning_window, selection_window,
)
import torch


TRIAL_SEED = 20261217
TRIAL_CASES = (*((family, seed) for family in FAMILIES for seed in range(2100, 2112)),
               *(("bowtie", seed) for seed in range(2200, 2212)))
CANDIDATE = "Empty-pattern-aware window"


def pick_candidate(scores, empty, means):
    nominal, shifted = scores[:, 0], scores[:, 1:]
    tail_count = (shifted.shape[1] + 3) // 4
    tail = np.sort(shifted, axis=1)[:, :tail_count].mean(axis=1)
    failures = empty[:, 1:].sum(axis=1)
    keep = np.flatnonzero(nominal >= nominal.max() - .06 - 1e-12)
    order = np.lexsort((keep, means[keep], -nominal[keep], -shifted.mean(axis=1)[keep],
                        -tail[keep], failures[keep]))
    return int(keep[order[0]])


def experimental_prediction(portfolio, target):
    proposals, robust = portfolio._proposals_with_robust(target)
    anchor = portfolio._anchor(target, robust)
    candidates = doses_from_proposals([anchor, .5 * (anchor + proposals[1]), *proposals],
                                      portfolio.reference.process.cap)
    planner = portfolio.planner
    with torch.inference_mode():
        base = (planner.operator(torch.as_tensor(candidates, device=planner.device)) >= 1).cpu().numpy()
    masks = [shift_numpy(base[:, k], p.dx, p.dy)
             for k, p in zip(planner.indices, planner.processes, strict=True)]
    scores = np.stack([iou_batch(mask, target) for mask in masks], axis=1)
    empty = np.stack([~mask.any(axis=(1, 2)) for mask in masks], axis=1)
    return candidates[pick_candidate(scores, empty, candidates.mean(axis=(1, 2), dtype=np.float64))]


def check_holdouts(reference, scenarios, allowed):
    training_and_reported = (*TRAIN_CASES, *VALID_CASES, *WINDOW_VALIDATION_CASES, *AUDIT_CASES,
                             *HELD_CASES, *BOWTIES, *FRESH_CASES, *FRESH_BOWTIES)

    def mask_key(case):
        return np.packbits(reference.geometry(*case).astype(np.uint8)).tobytes()

    new_masks = {mask_key(case) for case in TRIAL_CASES}
    old_masks = {mask_key(case) for case in training_and_reported}
    assert len(new_masks) == len(TRIAL_CASES) and new_masks.isdisjoint(old_masks)
    assert set(scenarios).isdisjoint(allowed)


def evaluate(reference, metadata, checkpoint, evaluator, seed):
    states = torch.load(checkpoint, map_location="cpu", weights_only=True)
    models = {}
    for name, state in states.items():
        net = DoseCNN(reference.process.cap)
        net.load_state_dict(state)
        models[name] = {"network": net.eval()}
    refiner = make_refiner(reference, metadata["refinement"])
    predictors = make_predictors(reference, models, metadata["refinement"], refiner=refiner)
    plan = DosePortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
                         predictors[HYBRID], refine_from=refiner)
    policy = metadata["policies"][HYBRID_WINDOW]
    methods = {HYBRID_WINDOW: lambda target: plan.predict(target, HYBRID_WINDOW, policy),
               CANDIDATE: lambda target: experimental_prediction(plan, target)}
    doses = predict_cases(reference, TRIAL_CASES, methods, repeats=3)
    detail = []
    score_vectors = []
    for family, layout_seed in TRIAL_CASES:
        target = reference.geometry(family, layout_seed)
        predictions = [doses[family, layout_seed, name] for name in methods]
        scores = evaluator.score(np.stack([dose for dose, _ in predictions]), target)
        score_vectors.append(scores)
        for name, (_, ms), score in zip(methods, predictions, scores, strict=True):
            detail.append(dict(model_seed=seed, family=family, seed=layout_seed, method=name, ms=ms,
                               nominal_IoU=float(score[0]), joint_mean=float(score[1:].mean()),
                               joint_p10=float(np.quantile(score[1:], .1))))
    scores = np.asarray(score_vectors)
    shifted = scores[:, :, 1:]
    p10_base, p10_new = np.quantile(shifted, .1, axis=(0, 2))
    mean_base, mean_new = shifted.mean(axis=(0, 2))
    nominal = scores[:, 1, 0] - scores[:, 0, 0]
    losses = {family: float(nominal[[case[0] == family for case in TRIAL_CASES]].mean())
              for family in (*FAMILIES, "bowtie")}
    latency = float(np.median([row["ms"] for row in detail if row["method"] == CANDIDATE]))
    metrics = dict(seed=seed, n=len(TRIAL_CASES), joint_p10_baseline=float(p10_base),
                   joint_p10_candidate=float(p10_new), joint_mean_baseline=float(mean_base),
                   joint_mean_candidate=float(mean_new), nominal_delta_by_family=losses,
                   median_latency_ms=latency,
                   gates=dict(tail=bool(p10_new - p10_base >= .03),
                              mean=bool(mean_new >= mean_base),
                              nominal=min(losses.values()) >= -.01, cpu=latency <= 110.))
    return metrics, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--second-checkpoint", required=True, type=Path)
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    metadata = json.loads((args.results / "run_metadata.json").read_text(encoding="utf-8"))
    reference = Reference()
    p = reference.process
    joint = [q for kind, _, q in audit_scenarios(p, TRIAL_SEED) if kind == "joint"]
    allowed = {reference.shifted().process, *planning_window(p), *selection_window(p),
               *train_processes(p), *valid_processes(p), *(q for _, _, q in audit_scenarios(p, AUDIT_SEED))}
    check_holdouts(reference, joint, allowed)
    evaluator = WindowEvaluator(reference, (p, *joint))
    results, rows = [], []
    for seed, checkpoint in ((321, args.results / "model_weights.pt"), (821, args.second_checkpoint)):
        metrics, details = evaluate(reference, metadata, checkpoint, evaluator, seed)
        results.append(metrics)
        rows.extend(details)
        print(json.dumps(metrics), flush=True)
    accepted = all(all(r["gates"].values()) for r in results)
    write_csv(args.results / "selector_trial_per_layout.csv", rows)
    write_json(args.results / "selector_trial.json", dict(
        adopted=accepted, process_seed=TRIAL_SEED, process_conditions=[vars(q) for q in joint],
        evaluations=results,
    ))


if __name__ == "__main__":
    main()

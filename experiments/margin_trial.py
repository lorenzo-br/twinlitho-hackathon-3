"""Coverage-aware interventions on Hybrid + window: validate, test with frozen gates, then report.

Three arms act only when the Hybrid + window choice is unsafe (minimum target recall over the
stress-corner scenarios, aligned and drifted, below the required coverage):
  selection - re-select among the existing 25 candidates;
  scale     - add uniformly scaled candidates (closed-form scale, re-scored after clipping);
  spatial   - add simulator-refined candidates that start from the Hybrid + window map.
Every arm keeps an explicit nominal budget and keeps the original map when no candidate is safe.

Order (the official shift is public, so it is looked at last and never tuned on):
1. Choose each arm's settings on window-validation layouts (seed 321 weights), then freeze.
2. Fresh layouts and joint perturbations from the selector trial, both model seeds,
   prespecified gates: tail, mean, per-family nominal, CPU, failures, bowtie bridges.
3. Independent robustness audit (32 layouts).
4. Official splits, the rings 103 decomposition, and a post hoc sensitivity table.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from experiments.margin import (
    HYBRID_MARGIN, MARGIN_ARMS, MARGIN_GRID, MARGIN_LABELS, MarginPortfolio, select_margin_policies,
)
from experiments.selector_trial import TRIAL_CASES, TRIAL_SEED, check_holdouts
from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.audit import AUDIT_SEED, audit_scenarios
from twinlitho_hackathon.benchmark import (
    BOWTIES, HELD_CASES, HYBRID, NOMINAL, OFFICIAL, ROBUST, bowtie_gap, make_predictors, make_refiner,
    predict_cases,
)
from twinlitho_hackathon.engine import DoseCNN, train_processes, valid_processes
from twinlitho_hackathon.reference import FAMILIES, Reference
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import (
    AUDIT_CASES, HYBRID_WINDOW, WindowEvaluator, planning_window, selection_window,
)

ARM_METHODS = tuple(MARGIN_LABELS[arm] for arm in MARGIN_ARMS)
METHODS = (HYBRID_WINDOW, *ARM_METHODS, ROBUST)


def load_portfolio(reference, metadata, checkpoint):
    states = torch.load(checkpoint, map_location="cpu", weights_only=True)
    models = {}
    for name, state in states.items():
        net = DoseCNN(reference.process.cap)
        net.load_state_dict(state)
        models[name] = {"network": net.eval()}
    refiner = make_refiner(reference, metadata["refinement"])
    predictors = make_predictors(reference, models, metadata["refinement"], refiner=refiner)
    plan = MarginPortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
                           predictors[HYBRID], refine_from=refiner)
    return plan, predictors


def method_table(plan, predictors, window_policy, policies):
    def margin(policy):
        return lambda target: plan.predict(target, HYBRID_MARGIN, policy)

    table = {HYBRID_WINDOW: lambda target: plan.predict(target, HYBRID_WINDOW, window_policy)}
    table.update({MARGIN_LABELS[arm]: margin(policies[arm]) for arm in MARGIN_ARMS})
    table[ROBUST] = predictors[ROBUST]
    return table


def bridged(reference, family, layout_seed, dose):
    if family != "bowtie":
        return None
    truth = reference.geometry(family, layout_seed).astype(bool)
    return bowtie_gap(truth, reference.nominal.forward(dose) >= 1)["bridged"]


def fresh_trial(reference, plan, methods, policies, evaluator, seed):
    """Same layouts and perturbations as experiments/selector_trial.py."""
    doses = predict_cases(reference, TRIAL_CASES, methods, repeats=3)
    detail, vectors = [], []
    for family, layout_seed in TRIAL_CASES:
        target = reference.geometry(family, layout_seed)
        predictions = [doses[family, layout_seed, name] for name in METHODS]
        scores = evaluator.score(np.stack([dose for dose, _ in predictions]), target)
        vectors.append(scores)
        infos = {MARGIN_LABELS[arm]: plan.predict_margin(target, policies[arm])[1] for arm in MARGIN_ARMS}
        for name, (dose, ms), score in zip(METHODS, predictions, scores, strict=True):
            info = infos.get(name, {})
            detail.append(dict(
                model_seed=seed, family=family, seed=layout_seed, method=name, ms=ms,
                mean_dose=float(dose.mean()), nominal_IoU=float(score[0]),
                joint_mean=float(score[1:].mean()), joint_p10=float(np.quantile(score[1:], .1)),
                joint_zero=float(np.mean(score[1:] == 0)),
                bridged=bridged(reference, family, layout_seed, dose),
                intervened=info.get("intervened"), infeasible=info.get("infeasible"),
                source=info.get("source"), nominal_loss_planned=info.get("nominal_loss"),
                coverage_planned=info.get("coverage"),
            ))
    scores = np.asarray(vectors)  # (case, method, scenario)
    shifted = scores[:, :, 1:]
    p10 = np.quantile(shifted, .1, axis=(0, 2))
    mean = shifted.mean(axis=(0, 2))
    zero = (shifted == 0).mean(axis=(0, 2))
    bridges = {m: sum(bool(r["bridged"]) for r in detail if r["method"] == m) for m in METHODS}
    base = METHODS.index(HYBRID_WINDOW)
    arms = {}
    for arm, name in zip(MARGIN_ARMS, ARM_METHODS, strict=True):
        k = METHODS.index(name)
        delta = scores[:, k, 0] - scores[:, base, 0]
        losses = {family: float(delta[[case[0] == family for case in TRIAL_CASES]].mean())
                  for family in (*FAMILIES, "bowtie")}
        rows = [r for r in detail if r["method"] == name]
        latency = float(np.median([r["ms"] for r in rows]))
        arms[arm] = dict(
            joint_p10=float(p10[k]), joint_mean=float(mean[k]), joint_zero_fraction=float(zero[k]),
            nominal_mean=float(scores[:, k, 0].mean()), nominal_delta_by_family=losses,
            bowtie_bridges=bridges[name], median_latency_ms=latency,
            interventions=sum(bool(r["intervened"]) for r in rows),
            infeasible=sum(bool(r["infeasible"]) for r in rows),
            gates=dict(tail=bool(p10[k] - p10[base] >= .03), mean=bool(mean[k] >= mean[base]),
                       nominal=min(losses.values()) >= -.01, cpu=latency <= 110.,
                       failures=bool(zero[k] < zero[base]),
                       bridges=bridges[name] <= bridges[HYBRID_WINDOW]),
        )
    reference_rows = {m: dict(joint_p10=float(p10[METHODS.index(m)]), joint_mean=float(mean[METHODS.index(m)]),
                              joint_zero_fraction=float(zero[METHODS.index(m)]),
                              nominal_mean=float(scores[:, METHODS.index(m), 0].mean()),
                              bowtie_bridges=bridges[m])
                      for m in (HYBRID_WINDOW, ROBUST)}
    return dict(seed=seed, n=len(TRIAL_CASES), references=reference_rows, arms=arms), detail


def official(reference, doses, methods, seed):
    splits = ((OFFICIAL[0], HELD_CASES, reference.nominal), (OFFICIAL[1], BOWTIES, reference.nominal),
              (OFFICIAL[2], HELD_CASES, reference.shifted()))
    rows = []
    for split, cases, model in splits:
        for family, layout_seed in cases:
            truth = reference.geometry(family, layout_seed).astype(bool)
            for name in methods:
                dose, ms = doses[family, layout_seed, name]
                exposure = model.forward(dose)
                mask = exposure >= 1
                gap = bowtie_gap(truth, mask) if family == "bowtie" else dict(bridged=False)
                rows.append(dict(model_seed=seed, split=split, family=family, seed=layout_seed,
                                 method=name, ms=ms, mean_dose=float(dose.mean()),
                                 missed=int((truth & ~mask).sum()), unintended=int((~truth & mask).sum()),
                                 target_pixels=int(truth.sum()), target_peak=float(exposure[truth].max()),
                                 bridged=bool(gap["bridged"]), **reference.metrics(mask, truth)))
    return rows


def summarize_official(rows):
    out = []
    for seed, split, method in dict.fromkeys((r["model_seed"], r["split"], r["method"]) for r in rows):
        group = [r for r in rows if (r["model_seed"], r["split"], r["method"]) == (seed, split, method)]
        edges = [r["edge_nm"] for r in group if np.isfinite(r["edge_nm"])]
        out.append(dict(model_seed=seed, split=split, method=method, n=len(group),
                        IoU=float(np.mean([r["IoU"] for r in group])),
                        Dice=float(np.mean([r["Dice"] for r in group])),
                        edge_nm=float(np.mean(edges)) if edges else None,
                        missing_contour=len(group) - len(edges),
                        bridged=sum(r["bridged"] for r in group),
                        mean_dose=float(np.mean([r["mean_dose"] for r in group])),
                        ms=float(np.mean([r["ms"] for r in group]))))
    return out


def decomposition(reference, doses, family, seed):
    """Same scenarios as figures.failure_diagnostics."""
    truth = reference.geometry(family, seed).astype(bool)
    p, q = reference.process, reference.shifted().process
    variants = (("Nominal", p), ("Gain only", replace(p, gain=q.gain)), ("Core only", replace(p, core=q.core)),
                ("Drift only", replace(p, dx=q.dx, dy=q.dy)),
                ("Gain + core", replace(p, gain=q.gain, core=q.core)), ("Combined", q))
    rows = []
    for name in METHODS:
        dose = doses[family, seed, name][0]
        for scenario, process in variants:
            exposure = reference.model(process).forward(dose)
            mask = exposure >= 1
            overlap, union = (mask & truth).sum(), (mask | truth).sum()
            rows.append(dict(method=name, scenario=scenario, IoU=float(overlap / union) if union else 1.,
                             recall=float(overlap / truth.sum()), unintended=int((mask & ~truth).sum()),
                             target_peak=float(exposure[truth].max()), global_peak=float(exposure.max()),
                             mean_dose=float(dose.mean())))
    return rows


def audit(reference, methods):
    doses = predict_cases(reference, AUDIT_CASES, methods, repeats=1)
    scenarios = [q for kind, _, q in audit_scenarios(reference.process) if kind == "joint"]
    evaluator = WindowEvaluator(reference, (reference.process, *scenarios))
    scores = np.stack([evaluator.score(np.stack([doses[(*case, m)][0] for m in METHODS]),
                                       reference.geometry(*case)) for case in AUDIT_CASES])
    return [dict(method=m, nominal=float(scores[:, i, 0].mean()), joint_mean=float(scores[:, i, 1:].mean()),
                 joint_p10=float(np.quantile(scores[:, i, 1:], .1)),
                 joint_zero=float(np.mean(scores[:, i, 1:] == 0)))
            for i, m in enumerate(METHODS)]


def sensitivity(reference, plan, window_policy):
    """Post hoc: every grid setting on the official splits. Not used for any choice."""
    models = {OFFICIAL[0]: reference.nominal, OFFICIAL[1]: reference.nominal, OFFICIAL[2]: reference.shifted()}
    groups = ((OFFICIAL[0], HELD_CASES), (OFFICIAL[1], BOWTIES), (OFFICIAL[2], HELD_CASES))
    cases = tuple(dict.fromkeys((*HELD_CASES, *BOWTIES)))
    proposals = {c: plan.hybrid_proposals(reference.geometry(*c)) for c in cases}
    rows = []
    for arm in MARGIN_ARMS:
        for settings in MARGIN_GRID[arm]:
            policy = dict(window_policy, arm=arm, **settings)
            doses = {c: plan.predict_margin(reference.geometry(*c), policy, proposals[c])[0] for c in cases}
            for split, group in groups:
                values, missing = [], 0
                for case in group:
                    truth = reference.geometry(*case).astype(bool)
                    metrics = reference.metrics(models[split].forward(doses[case]) >= 1, truth)
                    values.append(metrics["IoU"])
                    missing += not np.isfinite(metrics["edge_nm"])
                rows.append(dict(arm=arm, coverage=settings["coverage"], risk=settings.get("risk"),
                                 split=split, IoU=float(np.mean(values)), missing_contour=missing))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--second-checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    second = args.second_checkpoint or args.results / "seed_821_weights.pt"
    output = args.output or args.results / "margin_trial"
    output.mkdir(parents=True, exist_ok=True)
    configure_runtime(preferred_threads=1)
    metadata = json.loads((args.results / "run_metadata.json").read_text(encoding="utf-8"))
    window_policy = {k: metadata["policies"][HYBRID_WINDOW][k] for k in ("nominal_weight", "nominal_tolerance")}
    reference = Reference()
    p = reference.process
    joint = [q for kind, _, q in audit_scenarios(p, TRIAL_SEED) if kind == "joint"]
    allowed = {reference.shifted().process, *planning_window(p), *selection_window(p),
               *train_processes(p), *valid_processes(p), *(q for _, _, q in audit_scenarios(p, AUDIT_SEED))}
    check_holdouts(reference, joint, allowed)

    # 1. Validation-only choice per arm (seed 321), then frozen.
    plan, predictors = load_portfolio(reference, metadata, args.results / "model_weights.pt")
    policies, tuning = select_margin_policies(plan, window_policy)
    write_csv(output / "validation.csv", tuning)
    write_json(output / "policies.json", policies)
    print("policies", json.dumps(policies), flush=True)

    # 2. Fresh layouts and perturbations, both model seeds.
    evaluator = WindowEvaluator(reference, (p, *joint))
    trials, trial_rows, official_rows = [], [], []
    for seed, checkpoint in ((321, args.results / "model_weights.pt"), (821, second)):
        if seed != 321:
            plan, predictors = load_portfolio(reference, metadata, checkpoint)
        methods = method_table(plan, predictors, window_policy, policies)
        metrics, rows = fresh_trial(reference, plan, methods, policies, evaluator, seed)
        trials.append(metrics)
        trial_rows.extend(rows)
        print(json.dumps(metrics), flush=True)
        doses = predict_cases(reference, (*HELD_CASES, *BOWTIES), methods, repeats=3)
        official_rows.extend(official(reference, doses, methods, seed))
        if seed == 321:
            primary = (plan, methods, doses)
    plan, methods, doses = primary

    # 3. Independent audit and 4. public diagnostics (seed 321).
    audit_rows = audit(reference, methods)
    decomposition_rows = decomposition(reference, doses, "rings", 103)
    sensitivity_rows = sensitivity(reference, plan, window_policy)

    adoption = {arm: all(all(t["arms"][arm]["gates"].values()) for t in trials) for arm in MARGIN_ARMS}
    write_csv(output / "trial_per_layout.csv", trial_rows)
    write_csv(output / "official_per_layout.csv", official_rows)
    write_csv(output / "official_summary.csv", summarize_official(official_rows))
    write_csv(output / "audit_summary.csv", audit_rows)
    write_csv(output / "failure_decomposition.csv", decomposition_rows)
    write_csv(output / "sensitivity_posthoc.csv", sensitivity_rows)
    write_json(output / "trial.json", dict(adopted=adoption, policies=policies, process_seed=TRIAL_SEED,
                                           evaluations=trials))
    print("adopted", json.dumps(adoption), flush=True)


if __name__ == "__main__":
    main()

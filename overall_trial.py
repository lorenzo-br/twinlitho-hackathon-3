"""Select and confirm the TwinLitho method under a frozen overall protocol."""

import argparse
import json
from pathlib import Path
from dataclasses import asdict, replace

from twinlitho_hackathon import configure_runtime

import numpy as np
import torch

from attention_trial import ATTENTION, CONTROL, MultiscaleDose, predictor, slug, train
from overall_methods import LEARNED, PhysicsSearch, network, pick_portfolio, prior, train_seed as train_expanded
from overall_metrics import aggregate, measure, metrics, official, paired_interval, prefer, summarize
from overall_protocol import (
    CONFIRM_SEED, HARD_PROCESS_SEED, POCKET, SCREEN_PROCESS_SEED, SEEDS, TEST_PROCESS_SEED,
    TEST_WEIGHTS, TIME_COST_PER_DOUBLING, confirmation_cases, draws, target, utility,
)
from spectral_trial import SPECTRAL, model_for as spectral_model, train_seed as train_spectral
from twinlitho_hackathon.benchmark import (
    ANALYTIC, HYBRID, NOMINAL, PHYSICS, RIDGE, RIDGE_PLUS, ROBUST, UNIFORM, make_predictors, make_refiner,
)
from twinlitho_hackathon.engine import DoseCNN, FFTExposure, features, fit_models, train_processes, training_data, valid_processes
from twinlitho_hackathon.reference import TRAIN_CASES, VALID_CASES, Reference
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import (
    FAST_WINDOW, HYBRID_WINDOW, DosePortfolio, WindowEvaluator, doses_from_proposals, pick, planning_window,
)


PRETRAINED = "DINOv2-S/14 + CNN"
RANDOM = "Random ViT-S/14 + CNN"
MARGIN = "Physics margin"
MARGIN_LONG = "Physics margin 56"
DICE = "Physics Dice"
ENSEMBLE = "Expanded ensemble"
WIDE_REFINE = "Expanded robust refinement"
EXP_WINDOW = "Expanded window"
EXP_HYBRID = "Expanded multistart"
ADAPTIVE = "Adaptive expanded hybrid"
NEW_SEARCH = (MARGIN, MARGIN_LONG, DICE, WIDE_REFINE, EXP_WINDOW, EXP_HYBRID, ADAPTIVE)
OLD_EXPERIMENTS = (ATTENTION, CONTROL, SPECTRAL, PRETRAINED, RANDOM)
MANDATORY = (UNIFORM, PHYSICS, RIDGE, RIDGE_PLUS, ROBUST, NOMINAL, FAST_WINDOW, HYBRID_WINDOW)
GROUPS = (
    (ATTENTION, CONTROL, SPECTRAL), (PRETRAINED, RANDOM), (*LEARNED, ENSEMBLE),
    (MARGIN, MARGIN_LONG, DICE), (HYBRID, ANALYTIC, WIDE_REFINE), (EXP_WINDOW, EXP_HYBRID, ADAPTIVE),
)
DEFAULT_POLICY = dict(weight=.55, tolerance=.06)
POLICY_OPTIONS = tuple((w, t) for w in (.30, .45, .55, .70) for t in (.035, .06, .10))
WEIGHT_SENSITIVITY = {
    "mixed": TEST_WEIGHTS,
    "fidelity": dict(nominal=.43, novel=.27, stressed=.16, p10=.09, alternate_psf=.05),
    "robustness": dict(nominal=.20, novel=.13, stressed=.37, p10=.24, alternate_psf=.06),
    "geometric transfer": dict(nominal=.22, novel=.35, stressed=.23, p10=.15, alternate_psf=.05),
}


def loaded(model, weights):
    model.load_state_dict(weights)
    return model.eval()


def frozen_cnn(reference, seed, reference_results, out):
    paths = {321: reference_results / "model_weights.pt", 821: reference_results / "seed_821_weights.pt",
             CONFIRM_SEED: out / "models" / str(CONFIRM_SEED) / "reference_models.pt"}
    states = torch.load(paths[seed], map_location="cpu", weights_only=True)
    return {name: {"network": loaded(DoseCNN(reference.process.cap), state)} for name, state in states.items()}


def window_conditions(p):
    nominal = planning_window(p)
    corner = replace(p, gain=p.gain * .855, core=p.core * 1.29, fraction=p.fraction + .026)
    softer = replace(p, gain=p.gain * 1.08, core=p.core * .94)
    extra = [replace(corner, dx=p.dx + x, dy=p.dy + y)
             for x, y in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2))]
    return (*nominal, *extra, softer)


def solver_conditions(p):
    nearby = replace(p, gain=p.gain * .94, core=p.core * 1.11)
    broader = replace(p, gain=p.gain * .87, core=p.core * 1.23, fraction=p.fraction + .018)
    return (p, *(replace(nearby, dx=p.dx + x, dy=p.dy + y) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))),
            *(replace(broader, dx=p.dx + x, dy=p.dy + y) for x, y in ((2, 1), (-2, -1), (1, -2), (-1, 2))))


class SearchPortfolio:
    def __init__(self, reference, reference_models, expanded, policy):
        p = reference.process
        self.reference, self.policy = reference, policy
        self.evaluator = WindowEvaluator(reference, window_conditions(p))
        self.physics = PhysicsSearch(reference, solver_conditions(p), self.evaluator)
        self.networks = {NOMINAL: reference_models[NOMINAL]["network"],
                         ROBUST: reference_models[ROBUST]["network"], **expanded}

    @torch.no_grad()
    def maps(self, mask):
        x = torch.from_numpy(features(self.reference, mask)[None])
        maps = {name: model(x)[0].numpy() for name, model in self.networks.items()}
        members = [maps[name] for name in (ROBUST, *LEARNED) if name in maps]
        maps[ENSEMBLE] = np.mean(members, axis=0)
        return maps

    def proposals(self, mask):
        found = self.maps(mask)
        return list(found.values())

    def direct_ensemble(self, mask):
        return self.maps(mask)[ENSEMBLE] if mask.any() else np.zeros(mask.shape, dtype=np.float32)

    def fast(self, mask):
        if not mask.any():
            return np.zeros(mask.shape, dtype=np.float32)
        return pick_portfolio(mask, self.proposals(mask), self.evaluator, self.reference.process.cap,
                              self.policy["weight"], self.policy["tolerance"])

    def hybrid(self, mask, *, adaptive=False):
        if not mask.any():
            return np.zeros(mask.shape, dtype=np.float32)
        start = self.maps(mask)
        base = doses_from_proposals(list(start.values()), self.reference.process.cap)
        if adaptive:
            fast_scores = self.evaluator.score(base, mask)
            goal = pick(fast_scores, self.policy["weight"], self.policy["tolerance"], base.mean(axis=(1, 2)))
            nominal = fast_scores[goal, 0]
            tail = np.quantile(fast_scores[goal, 1:], .25)
            if nominal >= .94 and tail >= .42:
                return base[goal]
        starts = [start[ROBUST], start[ENSEMBLE]] if not adaptive else [base[goal]]
        refined = self.physics.candidates(mask, starts, steps=18, risk=.46, objective="dice")
        blended = doses_from_proposals(refined[-len(starts):], self.reference.process.cap)
        return self.physics.pick(mask, np.concatenate((base, refined, blended)),
                                 self.policy["weight"], self.policy["tolerance"])

    def optimize_prior(self, mask, objective, *, steps=28, risk=.44):
        first = prior(self.reference, mask)
        return self.physics.solve(mask, [first], steps=steps, risk=risk, objective=objective,
                                  weight=self.policy["weight"], tolerance=self.policy["tolerance"])

    def refine_ensemble(self, mask):
        return self.physics.solve(mask, [self.direct_ensemble(mask)], steps=18, risk=.62, objective="dice",
                                  weight=self.policy["weight"], tolerance=self.policy["tolerance"])


def build(reference, seed, reference_results, out, policy, requested=None):
    def needed(name):
        return requested is None or name in requested

    meta = json.loads((reference_results / "run_metadata.json").read_text(encoding="utf-8"))
    ref_models = frozen_cnn(reference, seed, reference_results, out)
    refiner = make_refiner(reference, meta["refinement"])
    base = make_predictors(reference, ref_models, meta["refinement"], refiner=refiner)
    original = DosePortfolio(reference, ref_models[NOMINAL]["network"], ref_models[ROBUST]["network"],
                             base[HYBRID], refine_from=refiner)
    candidates = {**base, **{name: (lambda x, m=name: original.predict(x, m, meta["policies"][m]))
                             for name in (FAST_WINDOW, HYBRID_WINDOW)}}
    for name in (ATTENTION, CONTROL, SPECTRAL):
        if needed(name):
            path = reference_results / ("spectral_trial" if name == SPECTRAL else "attention_trial")
            model = spectral_model(reference) if name == SPECTRAL else MultiscaleDose(reference.process.cap, attention=name == ATTENTION)
            weights = torch.load(path / str(seed) / f"{slug(name)}.pt", map_location="cpu", weights_only=True)
            candidates[name] = predictor(reference, loaded(model, weights))
    if needed(PRETRAINED) or needed(RANDOM):
        from dino_trial import DinoDoseCNN, DinoFeatures, dino_predictor, verify_checkpoint

        checkpoint = Path("../.twinlitho-validation/models/dinov2-small")
        verify_checkpoint(checkpoint)
        for name in (PRETRAINED, RANDOM):
            if needed(name):
                encoder = DinoFeatures(checkpoint, pretrained=name == PRETRAINED)
                head = DinoDoseCNN(reference.process.cap, encoder.encoder.config.hidden_size)
                weights = torch.load(reference_results / "dino_trial" / str(seed) / f"{slug(name)}.pt",
                                     map_location="cpu", weights_only=True)
                candidates[name] = dino_predictor(reference, loaded(head, weights), encoder)
    expanded = {}
    use_portfolio = requested is None or any(needed(name) for name in (*NEW_SEARCH, ENSEMBLE))
    use_expanded = requested is None or any(needed(name) for name in (WIDE_REFINE, EXP_WINDOW, EXP_HYBRID, ADAPTIVE, ENSEMBLE))
    for name in LEARNED:
        if needed(name) or use_expanded:
            weights = torch.load(out / "models" / str(seed) / f"{slug(name)}.pt", map_location="cpu", weights_only=True)
            expanded[name] = loaded(network(reference, name), weights)
            candidates[name] = predictor(reference, expanded[name])
    search = SearchPortfolio(reference, ref_models, expanded, policy) if use_portfolio else None
    if search is not None:
        candidates.update({ENSEMBLE: search.direct_ensemble, EXP_WINDOW: search.fast, EXP_HYBRID: search.hybrid,
                           ADAPTIVE: lambda x: search.hybrid(x, adaptive=True), WIDE_REFINE: search.refine_ensemble,
                           MARGIN: lambda x: search.optimize_prior(x, "margin"),
                           MARGIN_LONG: lambda x: search.optimize_prior(x, "margin", steps=56, risk=.28),
                           DICE: lambda x: search.optimize_prior(x, "dice")})
    return (candidates if requested is None else {name: candidates[name] for name in requested}), search


def tune(reference, reference_results, out):
    wanted = (EXP_WINDOW,)
    _, search = build(reference, SEEDS[0], reference_results, out, DEFAULT_POLICY, requested=wanted)
    dev_process = draws(reference.process, SCREEN_PROCESS_SEED, 19)
    held = WindowEvaluator(reference, (reference.process, *dev_process))
    predictions = {pair: [] for pair in POLICY_OPTIONS}
    for case in POCKET:
        mask = target(reference, case)
        maps = doses_from_proposals(search.proposals(mask), reference.process.cap)
        planning_scores = search.evaluator.score(maps, mask)
        outcomes = held.score(maps, mask)
        means = maps.mean(axis=(1, 2))
        for pair in POLICY_OPTIONS:
            predictions[pair].append(outcomes[pick(planning_scores, *pair, means)])
    records = []
    for (weight, tolerance), samples in predictions.items():
        values = np.asarray(samples)
        nominal, stressed = float(values[:, 0].mean()), float(values[:, 1:].mean())
        p10 = float(np.quantile(values[:, 1:], .1))
        records.append(dict(weight=weight, tolerance=tolerance, nominal=nominal, stressed=stressed,
                            p10=p10, score=.52 * nominal + .32 * stressed + .16 * p10))
    selected = max(records, key=lambda row: (row["score"], row["nominal"], -row["tolerance"]))
    write_csv(out / "policy_validation.csv", records)
    write_json(out / "policy.json", selected)
    return selected


def screen(reference, reference_results, out):
    saved = out / "shortlist.json"
    if saved.exists():
        raise FileExistsError("A shortlist is already locked for this output directory.")
    tests = confirmation_cases(reference)
    policy = tune(reference, reference_results, out)
    stress = draws(reference.process, SCREEN_PROCESS_SEED, 19)
    all_rows = []
    for seed in SEEDS:
        candidates, _ = build(reference, seed, reference_results, out, policy)
        recorded = measure(reference, candidates, POCKET, stress)
        np.savez_compressed(out / f"screen_{seed}.npz", **recorded)
        all_rows.extend(dict(seed=seed, **row) for row in summarize(recorded))
        print(f"Screened {len(candidates)} methods with seed {seed}", flush=True)
    write_csv(out / "screen.csv", all_rows)
    names = sorted({row["method"] for row in all_rows})
    averages = [dict(method=name, **{k: float(np.mean([r[k] for r in all_rows if r["method"] == name]))
                                    for k in (*TEST_WEIGHTS, "ms", "fail_rate")}) for name in names]
    averages.sort(key=utility, reverse=True)
    shortlisted = set(MANDATORY) | {row["method"] for row in averages[:6]}
    shortlisted.update(max(averages, key=lambda row: row[field])["method"]
                       for field in ("nominal", "stressed", "p10", "alternate_psf"))
    shortlisted.update(max((row for row in averages if row["method"] in group), key=utility)["method"]
                       for group in GROUPS)
    locked = [row["method"] for row in averages if row["method"] in shortlisted]
    write_csv(out / "screen_ranking.csv", [dict(**row, shortlisted=row["method"] in shortlisted,
                                                 utility=utility(row)) for row in averages])
    write_json(saved, dict(methods=locked, screened=names, policy=policy,
                           weight_profiles=WEIGHT_SENSITIVITY, time_cost=TIME_COST_PER_DOUBLING,
                           cases=dict(typical=tests[0], severe=tests[1]),
                           process_seeds=dict(typical=TEST_PROCESS_SEED, severe=HARD_PROCESS_SEED),
                           process_parameters=dict(typical=[asdict(p) for p in draws(reference.process, TEST_PROCESS_SEED, 32)],
                                                   severe=[asdict(p) for p in draws(reference.process, HARD_PROCESS_SEED, 20, wider=True)])))
    print(f"Locked {len(locked)} candidates: {', '.join(locked)}", flush=True)


def read_lock(reference, out):
    lock = json.loads((out / "shortlist.json").read_text(encoding="utf-8"))
    cases = tuple(tuple(tuple(case) for case in lock["cases"][name]) for name in ("typical", "severe"))
    conditions = (draws(reference.process, TEST_PROCESS_SEED, 32),
                  draws(reference.process, HARD_PROCESS_SEED, 20, wider=True))
    if cases != confirmation_cases(reference) or any(
        lock["process_parameters"][name] != [asdict(p) for p in procs]
        for name, procs in zip(("typical", "severe"), conditions, strict=True)
    ):
        raise ValueError("The locked confirmation layouts or processes have changed.")
    return lock, cases, conditions


def third_methods(out):
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    return list(dict.fromkeys((decision["recommended"], decision["max_utility"], decision["nearest"], HYBRID_WINDOW, ROBUST)))


def prepare_third(reference, source, out):
    wanted = third_methods(out)
    available = out / "models" / str(CONFIRM_SEED)
    if not (available / "reference_models.pt").is_file():
        raise FileNotFoundError("Run train-reference before preparing the third seed.")
    general = any(name in wanted for name in (WIDE_REFINE, EXP_WINDOW, EXP_HYBRID, ADAPTIVE, ENSEMBLE))
    for name in LEARNED:
        if (general or name in wanted) and not (available / f"{slug(name)}.pt").is_file():
            train_expanded(reference, name, CONFIRM_SEED, available)
    spectral = source / "spectral_trial" / str(CONFIRM_SEED)
    if SPECTRAL in wanted and not (spectral / f"{slug(SPECTRAL)}.pt").is_file():
        train_spectral(reference, CONFIRM_SEED, spectral)
    attention = source / "attention_trial" / str(CONFIRM_SEED)
    for name in (ATTENTION, CONTROL):
        if name in wanted and not (attention / f"{slug(name)}.pt").is_file():
            attention.mkdir(parents=True, exist_ok=True)
            train(reference, name, CONFIRM_SEED, attention, training_data(reference, TRAIN_CASES, "cpu"),
                  training_data(reference, VALID_CASES, "cpu"), FFTExposure(reference, train_processes(reference.process)),
                  FFTExposure(reference, valid_processes(reference.process)))
    dino = source / "dino_trial" / str(CONFIRM_SEED)
    if any(name in wanted and not (dino / f"{slug(name)}.pt").is_file() for name in (PRETRAINED, RANDOM)):
        from dino_trial import train_seed

        train_seed(reference, CONFIRM_SEED, dino, Path("../.twinlitho-validation/models/dino-trial-cache"))


def confirm(reference, reference_results, out, seed):
    lock, cases, processes = read_lock(reference, out)
    wanted = lock["methods"]
    if seed == CONFIRM_SEED:
        wanted = third_methods(out)
    candidates, _ = build(reference, seed, reference_results, out, lock["policy"], requested=wanted)
    phase_rows = []
    for phase, layouts, scenarios in zip(("typical", "severe"), cases, processes, strict=True):
        record = measure(reference, candidates, layouts, scenarios, repeats=2)
        np.savez_compressed(out / f"{phase}_{seed}.npz", **record)
        phase_rows.extend(dict(seed=seed, phase=phase, **row) for row in summarize(record))
        print(f"Confirmed {len(candidates)} methods on {len(layouts)} {phase} layouts with seed {seed}", flush=True)
    write_csv(out / f"confirmation_{seed}.csv", phase_rows)


def ranking_rows(data):
    names = data[0][0]["names"].tolist()
    split = {name: [] for name in names}
    for pair in data:
        assert all(part["names"].tolist() == names for part in pair)
        for index, name in enumerate(names):
            split[name].append(tuple(metrics(part, index) for part in pair))
    values = aggregate(split)
    return sorted([dict(method=name, **row, quality=utility(row, penalty=0.), utility=utility(row))
                   for name, row in values.items()], key=lambda row: -row["utility"])


def rank(out):
    def load(phase, seed):
        with np.load(out / f"{phase}_{seed}.npz", allow_pickle=False) as record:
            return {key: record[key] for key in record.files}

    data = [[load(phase, seed) for phase in ("typical", "severe")] for seed in SEEDS]
    rows = ranking_rows(data)
    recommended, high = prefer(rows)
    write_csv(out / "ranking.csv", rows)
    sensitivity = []
    for description, weights in WEIGHT_SENSITIVITY.items():
        for penalty in (0., .0025, .005, .010):
            choice, top = prefer(rows, penalty=penalty, weights=weights)
            sensitivity.append(dict(weights=description, penalty=penalty, recommended=choice["method"],
                                    max_utility=top["method"], utility=utility(choice, penalty, weights)))
    write_csv(out / "ranking_sensitivity.csv", sensitivity)
    frontier = []
    for row in sorted(rows, key=lambda item: item["ms"]):
        if not frontier or row["quality"] > frontier[-1]["quality"]:
            frontier.append(row)
    write_csv(out / "pareto.csv", frontier)
    candidates = list(dict.fromkeys((recommended["method"], high["method"], HYBRID_WINDOW, ROBUST)))
    nearest = next(row["method"] for row in rows if row["method"] != recommended["method"])
    differences = []
    for name in candidates:
        for baseline in dict.fromkeys((HYBRID_WINDOW, ROBUST, nearest)):
            if name != baseline:
                differences.extend(paired_interval(data, name, baseline))
    write_csv(out / "paired_intervals.csv", differences)
    writing = dict(recommended=recommended["method"], max_utility=high["method"],
                   nearest=nearest,
                   best_fidelity=max(rows, key=lambda row: row["quality"])["method"],
                   best_stress=max(rows, key=lambda row: row["stressed"])["method"],
                   finalists=candidates)
    write_json(out / "decision.json", writing)
    print(json.dumps(writing, ensure_ascii=False), flush=True)


def official_report(reference, reference_results, out):
    lock = json.loads((out / "shortlist.json").read_text(encoding="utf-8"))
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    families = (*decision["finalists"], decision["best_fidelity"], decision["best_stress"], *MANDATORY)
    wanted = list(dict.fromkeys(families))
    rows = []
    for seed in SEEDS:
        candidates, _ = build(reference, seed, reference_results, out, lock["policy"], requested=wanted)
        rows.extend(dict(model_seed=seed, **row) for row in official(reference, candidates))
    write_csv(out / "official_per_layout.csv", rows)
    write_csv(out / "benchmark.csv", [dict(
        split=r["split"], family=r["family"], seed=r["layout_seed"], method=r["method"],
        ms=r["median_ms"], mean_dose=r["mean_dose"], IoU=r["IoU"], Dice=r["Dice"], edge_nm=r["edge_nm"],
    ) for r in rows if r["model_seed"] == SEEDS[0]])
    summary = []
    for name in wanted:
        for split in ("Held-out layouts", "Unseen bowties", "Process shift"):
            group = [r for r in rows if r["method"] == name and r["split"] == split]
            edges = [r["edge_nm"] for r in group if np.isfinite(r["edge_nm"])]
            summary.append(dict(method=name, split=split, n=len(group),
                                IoU=float(np.mean([r["IoU"] for r in group])),
                                Dice=float(np.mean([r["Dice"] for r in group])),
                                contour_nm=float(np.mean(edges)) if edges else None,
                                missing_contour=len(group) - len(edges),
                                mean_dose=float(np.mean([r["mean_dose"] for r in group])),
                                median_ms=float(np.median([r["median_ms"] for r in group])),
                                bridged=sum(r["bridged"] for r in group)))
    write_csv(out / "official_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "confirm", "rank", "official", "train-reference", "prepare-third"))
    parser.add_argument("--seed", type=int, choices=(*SEEDS, CONFIRM_SEED))
    parser.add_argument("--reference-results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/overall_trial"))
    args = parser.parse_args()
    if args.phase == "confirm" and args.seed is None:
        parser.error("confirm requires --seed")
    configure_runtime(preferred_threads=1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "rank":
        rank(args.output)
        return
    reference = Reference()
    if args.phase == "screen":
        screen(reference, args.reference_results, args.output)
    elif args.phase == "confirm":
        confirm(reference, args.reference_results, args.output, args.seed)
    elif args.phase == "official":
        official_report(reference, args.reference_results, args.output)
    elif args.phase == "prepare-third":
        prepare_third(reference, args.reference_results, args.output)
    else:
        out = args.output / "models" / str(CONFIRM_SEED)
        out.mkdir(parents=True, exist_ok=True)
        models, history, prep = fit_models(reference, seed=CONFIRM_SEED)
        torch.save({key: value["network"].state_dict() for key, value in models.items()},
                   out / "reference_models.pt")
        write_csv(out / "reference_training.csv", history)
        write_json(out / "reference_training.json", dict(preparation_seconds=prep, seed=CONFIRM_SEED))


if __name__ == "__main__":
    main()

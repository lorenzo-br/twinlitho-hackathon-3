from dataclasses import replace

import numpy as np

from twinlitho_hackathon.benchmark import (
    HYBRID, NOMINAL, OFFICIAL, OFFICIAL_CSV_FIELDS, ROBUST, SUPERVISED,
    make_predictors, make_refiner, official_benchmark_rows,
)
from twinlitho_hackathon.engine import DoseCNN, train_processes, valid_processes
from twinlitho_hackathon.reference import (
    BOWTIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES, Reference,
)
from twinlitho_hackathon.window import (
    AUDIT_CASES, HYBRID_MARGIN, HYBRID_WINDOW, MARGIN_ARMS, MAX_NOMINAL_LOSS, WINDOW_VALIDATION_CASES,
    DosePortfolio, WindowEvaluator, doses_from_proposals, iou_batch, margin_process, margin_scales,
    pick, pick_safe, planning_window, selection_window, target_margin,
)


def test_window_disjoint_from_training_and_audit():
    groups = (TRAIN_CASES, VALID_CASES, HELD_CASES, BOWTIES, FRESH_CASES, FRESH_BOWTIES,
              WINDOW_VALIDATION_CASES, AUDIT_CASES)
    assert len(set().union(*groups)) == sum(map(len, groups))
    reference = Reference()
    masks = {reference.geometry(*case).tobytes() for group in groups for case in group}
    assert len(masks) == sum(map(len, groups))
    nominal = reference.process
    selection = set(selection_window(nominal)[1:])
    planning = set(planning_window(nominal)[1:])
    assert selection.isdisjoint(planning | set(train_processes(nominal)) | set(valid_processes(nominal)))
    assert reference.shifted().process not in selection | planning


def test_batch_window_matches_scoring_with_large_drift():
    reference = Reference()
    p = reference.process
    scenarios = (p, replace(p, dx=-13, dy=8), replace(p, gain=.89, core=1.26))
    evaluator = WindowEvaluator(reference, scenarios)
    target = reference.geometry("dots", 1300)
    random = np.random.default_rng(3).uniform(0, 4, (80, 80))
    edge = np.pad(np.full((19, 19), 4.), [(0, 61), (61, 0)])
    doses = doses_from_proposals([random, edge], p.cap)
    expected = np.array([[iou_batch(reference.model(q).forward(d) >= 1, target)
                          for q in scenarios] for d in doses])
    assert np.array_equal(evaluator.score(doses, target), expected)
    assert doses.shape == (10, 80, 80) and doses.max() == p.cap and doses.min() == 0
    assert iou_batch(np.zeros_like(target), np.zeros_like(target)) == 1


def test_pick_uses_guard_robustness_and_lower_dose_on_ties():
    scores = np.array([[.90, .1, .1, .1, .1],
                       [.86, .5, .5, .5, .5],
                       [.81, .8, .8, .8, .8],
                       [.86, .5, .5, .5, .5]])
    assert pick(scores, .5, .03, [2, 2, 1, 1]) == 0
    assert pick(scores, .5, .06, [2, 2, 1, 1]) == 3
    assert pick(scores, .5, .10, [2, 2, 1, 1]) == 2


def test_shared_attributes_and_refiner_match_independent_predictions():
    reference = Reference()
    models = {name: {"network": DoseCNN(reference.process.cap).eval()}
              for name in (SUPERVISED, NOMINAL, ROBUST)}
    choice = {"steps": 2, "risk": .2}
    refiner = make_refiner(reference, choice)
    predictors = make_predictors(reference, models, choice, refiner=refiner)
    portfolio = DosePortfolio(
        reference, models[NOMINAL]["network"], models[ROBUST]["network"],
        predictors[HYBRID], refine_from=refiner,
    )
    policy = {"nominal_weight": 0.55, "nominal_tolerance": 0.06}
    for target in (reference.geometry("rings", 1200), np.zeros((80, 80))):
        proposals, rob_tensor = portfolio._proposals_with_robust(target)
        nominal, robust, mixed = proposals
        assert np.array_equal(nominal, predictors[NOMINAL](target))
        assert np.array_equal(robust, predictors[ROBUST](target))
        assert np.array_equal(mixed, .5 * (nominal + robust))
        assert np.array_equal(portfolio._anchor(target, rob_tensor), predictors[HYBRID](target))
        # Ensure shared-refiner predict matches legacy fallback predict bit-for-bit.
        fallback = DosePortfolio(reference, models[NOMINAL]["network"],
                                 models[ROBUST]["network"], predictors[HYBRID])
        assert np.array_equal(portfolio.predict(target, HYBRID_WINDOW, policy),
                              fallback.predict(target, HYBRID_WINDOW, policy))
    with np.testing.assert_raises(ValueError):
        portfolio.proposals(np.full((80, 80), .5))


def test_margin_scenario_is_inside_planning_window_and_evaluate_matches_score():
    reference = Reference()
    p = reference.process
    stress = margin_process(p)
    planning = planning_window(p)
    assert replace(stress, dx=0, dy=0) in {replace(q, dx=0, dy=0) for q in planning}
    evaluator = WindowEvaluator(reference, (*planning, stress))
    target = reference.geometry("rings", 1201)
    doses = np.random.default_rng(5).uniform(0, 1.2, (4, 80, 80)).astype(np.float32)
    hard, soft, recall, stressed = evaluator.evaluate(doses, target, len(planning), p.contrast)
    assert np.array_equal(hard, evaluator.score(doses, target))
    assert soft.shape == hard.shape == recall.shape and np.all((soft >= 0) & (soft <= 1))
    truth = target.astype(bool)
    exposure = np.stack([reference.model(stress).forward(d) for d in doses])
    np.testing.assert_allclose(stressed, exposure[:, truth], atol=2e-5)
    drifted = planning[5]  # a stress-corner scenario with drift
    expected = [((reference.model(drifted).forward(d) >= 1) & truth).sum() / truth.sum() for d in doses]
    np.testing.assert_allclose(recall[:, 5], expected)


def test_closed_form_scale_reaches_required_margin():
    reference = Reference()
    p = reference.process
    stress = margin_process(p)
    evaluator = WindowEvaluator(reference, (p, stress))
    target = reference.geometry("rings", 1202)
    proposal = (.8 * target + .02).astype(np.float32)[None]
    *_, stressed = evaluator.evaluate(proposal, target, 1, p.contrast)
    for quantile in (.1, .5):
        # The evaluator is unclipped and linear; clipping happens only when candidates are built.
        scale = margin_scales(target_margin(stressed, quantile), 1.05)[0]
        assert scale > 1
        *_, lifted = evaluator.evaluate(scale * proposal, target, 1, p.contrast)
        np.testing.assert_allclose(target_margin(lifted, quantile), 1.05, rtol=1e-5)
    assert margin_scales([0.], 1.)[0] == np.inf
    assert target_margin(np.zeros((2, 0)), .1).tolist() == [np.inf, np.inf]


def test_pick_safe_respects_explicit_budget_and_reports_infeasible():
    hard = np.array([[.90, 0, 0], [.86, .2, .2], [.80, .3, .3], [.60, .5, .5]])
    soft = hard.copy()
    means = [1., 1., 1., 1.]
    # Candidate 1 is safe and within the 0.06 budget of the 0.90 baseline.
    assert pick_safe(hard, soft, [.0, .5, .6, .7], means, .55, .06, .3, .90) == 1
    # Only candidate 2 is safe within budget: the 0.12 budget admits it.
    assert pick_safe(hard, soft, [.0, .1, .6, .7], means, .55, .06, .3, .90) == 2
    # Candidate 3 is safe but loses 0.30: never returned, the case is infeasible.
    assert pick_safe(hard, soft, [.0, .1, .2, .7], means, .55, .06, .3, .90) is None
    assert pick_safe(hard, soft, [.0, .1, .2, .7], means, .55, .06, .3, .90, max_loss=.35) == 3


def test_margin_arms_reduce_to_window_when_safe_and_stay_in_budget():
    reference = Reference()
    models = {name: {"network": DoseCNN(reference.process.cap).eval()}
              for name in (SUPERVISED, NOMINAL, ROBUST)}
    choice = {"steps": 2, "risk": .2}
    refiner = make_refiner(reference, choice)
    predictors = make_predictors(reference, models, choice, refiner=refiner)
    portfolio = DosePortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
                              predictors[HYBRID], refine_from=refiner)
    assert len(portfolio.stress_group) == 9  # eight drifted stress scenarios plus the aligned one
    window = {"nominal_weight": .55, "nominal_tolerance": .06}
    target = reference.geometry("rings", 1203)
    expected = portfolio.predict(target, HYBRID_WINDOW, window)
    proposals = portfolio.hybrid_proposals(target)
    for arm in MARGIN_ARMS:
        settings = dict(window, arm=arm, risk=.35)
        dose, info = portfolio.predict_margin(target, dict(settings, coverage=0.), proposals)
        assert not info["intervened"] and np.array_equal(dose, expected)
        dose, info = portfolio.predict_margin(target, dict(settings, coverage=.99), proposals)
        assert info["intervened"] and dose.min() >= 0 and dose.max() <= reference.process.cap
        if info["infeasible"]:
            assert np.array_equal(dose, expected)
        else:
            assert info["coverage"] >= .99 - 1e-9 and info["nominal_loss"] <= MAX_NOMINAL_LOSS + 1e-9
    policy = dict(window, arm="spatial", coverage=.99, risk=.35)
    assert np.array_equal(portfolio.predict(target, HYBRID_MARGIN, policy),
                          portfolio.predict_margin(target, policy)[0])
    zero, info = portfolio.predict_margin(np.zeros((80, 80)), policy)
    assert not zero.any() and not info["intervened"]


def test_spatial_refine_raises_stress_coverage_on_underexposed_map():
    reference = Reference()
    models = {name: {"network": DoseCNN(reference.process.cap).eval()}
              for name in (SUPERVISED, NOMINAL, ROBUST)}
    choice = {"steps": 2, "risk": .2}
    predictors = make_predictors(reference, models, choice)
    portfolio = DosePortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
                              predictors[HYBRID])
    target = reference.geometry("rings", 1204)
    weak = (.6 * predictors[ROBUST](target)).astype(np.float32)
    refined = portfolio.spatial_refine(weak, target, risk=.6)
    assert refined.min() >= 0 and refined.max() <= reference.process.cap
    _, _, before, _ = portfolio._score_margin(weak[None], target)
    _, _, after, _ = portfolio._score_margin(refined[None], target)
    assert after[0] > before[0]


def test_official_benchmark_rows_match_reference_schema():
    sample = [
        dict(split=split, family="lines", seed=100, method="Hybrid", ms=1.0, mean_dose=0.5,
             dose_sat=0, missed=0, unintended=0, target_pixels=10, gap_pixels=0, gap_exposed=0,
             bridged=False, IoU=0.9, Dice=0.95, edge_nm=0.1)
        for split in (*OFFICIAL, "Extra nominal")
    ]
    filtered = official_benchmark_rows(sample)
    assert len(filtered) == 3
    assert all(tuple(row.keys()) == OFFICIAL_CSV_FIELDS for row in filtered)
    assert {row["split"] for row in filtered} == set(OFFICIAL)

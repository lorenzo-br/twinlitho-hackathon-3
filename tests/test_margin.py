from dataclasses import replace

import numpy as np

from experiments.margin import (
    HYBRID_MARGIN, MARGIN_ARMS, MAX_NOMINAL_LOSS, MarginEvaluator, MarginPortfolio, margin_process,
    margin_scales, pick_safe, target_margin,
)
from twinlitho_hackathon.benchmark import HYBRID, NOMINAL, ROBUST, SUPERVISED, make_predictors, make_refiner
from twinlitho_hackathon.engine import DoseCNN
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.window import HYBRID_WINDOW, planning_window


def test_margin_scenario_is_inside_planning_window_and_evaluate_matches_score():
    reference = Reference()
    p = reference.process
    stress = margin_process(p)
    planning = planning_window(p)
    assert replace(stress, dx=0, dy=0) in {replace(q, dx=0, dy=0) for q in planning}
    evaluator = MarginEvaluator(reference, (*planning, stress))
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
    evaluator = MarginEvaluator(reference, (p, stress))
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
    portfolio = MarginPortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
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
    portfolio = MarginPortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
                              predictors[HYBRID])
    target = reference.geometry("rings", 1204)
    weak = (.6 * predictors[ROBUST](target)).astype(np.float32)
    refined = portfolio.spatial_refine(weak, target, risk=.6)
    assert refined.min() >= 0 and refined.max() <= reference.process.cap
    _, _, before, _ = portfolio._score_margin(weak[None], target)
    _, _, after, _ = portfolio._score_margin(refined[None], target)
    assert after[0] > before[0]

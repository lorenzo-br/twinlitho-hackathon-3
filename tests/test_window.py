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
    AUDIT_CASES, HYBRID_WINDOW, WINDOW_VALIDATION_CASES, DosePortfolio, WindowEvaluator,
    doses_from_proposals, iou_batch, pick, planning_window, selection_window,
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

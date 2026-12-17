from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.exact_dose import ExactPlanner, Prior
from experiments.worlds import Gaussians, translate
from twinlitho_hackathon.engine import features
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.window import iou_batch

FAST_STAGES = ((20, 60, .2), (80, 60, .1))


@pytest.fixture(scope="module")
def reference():
    return Reference()


@pytest.fixture(scope="module")
def planner(reference):
    return ExactPlanner(reference, Prior(kernels=2, gains=2))


@pytest.mark.parametrize("case, scale", [(("lines", 1000), 1.2), (("dots", 1203), 1.), (("rings", 1002), .8)])
def test_window_iou_matches_official_simulator_inside_field(reference, planner, case, scale):
    cap = planner.cap
    target = reference.geometry(*case)
    dose = np.clip(scale * cap / (1 + np.exp(-features(reference, target)[-1].astype(float))), 0, cap)
    _, shifted, area, _ = planner._prepare([target])
    exposure = planner.operator(torch.tensor(dose[None]))
    # The union in window_iou assumes that no developed pixel leaves the field.
    reach = max(abs(offset) for drift in planner.drifts for offset in drift)
    inside = np.zeros_like(target, dtype=bool)
    inside[reach:-reach, reach:-reach] = True
    assert not (exposure[0].numpy() * float(planner.gains.max()) >= 1)[:, ~inside].any()
    scores = planner.window_iou(exposure[:, 1:], shifted.double(), area.double(), 1e9)[0].numpy()
    expected = np.array([[[iou_batch(reference.model(
        replace(kernel, gain=float(gain), dx=dx, dy=dy)).forward(dose) >= 1, target)
        for dx, dy in planner.drifts] for gain in planner.gains]
        for kernel in planner.operator.processes[1:]])
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    assert np.ptp(expected) > .1


@pytest.mark.parametrize("case", [("lines", 1000), ("dots", 1001)])
def test_positive_margin_certifies_official_metrics(reference, planner, case):
    target = reference.geometry(*case)
    dose = planner.max_margin([target], FAST_STAGES)[0].numpy().astype(float)
    assert planner.margin([dose], [target])[0] > 0
    scores = reference.metrics(reference.nominal.forward(dose) >= 1, target)
    assert scores == {"IoU": 1., "Dice": 1., "edge_nm": 0.}
    weak = .8 * dose
    assert planner.margin([weak], [target])[0] < 0
    assert reference.metrics(reference.nominal.forward(weak) >= 1, target)["IoU"] < 1


def test_plan_respects_dose_bounds_and_barrier_keeps_pattern(reference, planner):
    targets = [reference.geometry("lines", 1200), reference.geometry("dots", 1001)]
    start = planner.max_margin(targets, FAST_STAGES)
    for weight in (None, .35):
        doses = planner.plan(targets, weight, start, stages=((10, 15, .05), (40, 15, .02))).numpy()
        assert doses.shape == (2, 80, 80) and np.isfinite(doses).all()
        assert doses.min() >= 0 and doses.max() <= reference.process.cap
        assert not np.array_equal(doses, start.numpy())
        if weight is None:
            assert (planner.margin(doses.astype(float), targets) > 0).all()


def test_world_physics_and_drift_match_official_model(reference):
    # gain, core, halo, fraction: nominal, then both ends of the inference box.
    theta = np.array([[1., 1.1, 13., .18], [.8, 1.54, 15.6, .23], [1.2, .93, 11., .15]])
    dose = np.random.default_rng(4).uniform(0, 4, (2, 80, 80))
    processes = [replace(reference.process, gain=g, core=c, halo=h, fraction=f, dx=3, dy=-2)
                 for g, c, h, f in theta]
    expected = np.array([[reference.model(p).forward(d) for p in processes] for d in dose])
    flexible = np.column_stack([theta, np.tile([0., 3., 1.], (3, 1))])  # no tail, round beam
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 8e-6)):
        for parameters in (theta, flexible):
            exposure = Gaussians(torch.tensor(parameters, dtype=dtype))(torch.tensor(dose, dtype=dtype))
            np.testing.assert_allclose(translate(exposure, (3, -2)).numpy(), expected, atol=tolerance, rtol=0)


def test_deposit_adjoint_matches_the_sparse_transpose():
    from experiments.drift_tracking import Deposit, csr
    from twinlitho_hackathon.virtual import deposition, scan_order

    matrix = deposition(*scan_order("serpentine"), np.linspace(0, 400, 6400),
                        lambda t: np.column_stack([.3 + t / 900, -.6 + t / 500]))
    dose, pull = torch.rand(6400, requires_grad=True), torch.rand(6400)
    Deposit.apply(dose, csr(matrix), csr(matrix.T.tocsr())).backward(pull)
    np.testing.assert_allclose(dose.grad.numpy(), matrix.T @ pull.numpy(), atol=1e-5)


def test_drift_posterior_follows_linear_readings():
    from experiments.drift_tracking import trajectories

    times = np.linspace(-100., 0., 7)
    line = lambda t: np.column_stack([-.5 + .008 * t, .7 + .015 * t])
    later = np.array([50., 100.])
    np.testing.assert_allclose(trajectories(times, line(times), 100.)[0](later), line(later), atol=.03)


def test_gratings_have_only_full_lines():
    from experiments.printability import GAPS, WIDTHS, grating

    for width in WIDTHS:
        for gap in GAPS:
            edges = np.flatnonzero(np.diff(np.r_[0, grating(width, gap)[40], 0]))
            assert set(edges[1::2] - edges[::2]) == {width}

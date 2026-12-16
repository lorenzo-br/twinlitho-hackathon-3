from dataclasses import replace

import numpy as np
from scipy.signal import fftconvolve

from twinlitho_hackathon.audit import audit_scenarios, paired_differences, psf_variant
from twinlitho_hackathon.benchmark import HYBRID, OFFICIAL
from twinlitho_hackathon.engine import shift_numpy
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.window import FAST_WINDOW, HYBRID_WINDOW, planning_window, selection_window


def test_alternative_psf_shape_mass_and_reference_convolution():
    reference = Reference()
    dose = np.random.default_rng(24).random((80, 80))
    base, tail, grid = psf_variant(reference)
    mid = len(grid) // 2
    assert np.isclose(base.sum(), 1) and np.isclose(tail.sum(), 1)
    assert (tail >= 0).all() and np.array_equal(tail, tail.T)
    assert tail[mid, mid + 12] > base[mid, mid + 12]
    assert np.array_equal(tail, tail[::-1])
    p = reference.process
    actual = p.gain * shift_numpy(fftconvolve(dose, base, mode="same"), p.dx, p.dy)
    assert np.allclose(actual, reference.nominal.forward(dose), rtol=0, atol=2e-14)


def test_independent_joint_scenarios_are_repeatable_and_held_out():
    p = Reference().process
    scenarios = audit_scenarios(p)
    joint = {spec for group, _, spec in scenarios if group == "joint"}
    assert scenarios == audit_scenarios(replace(p))
    assert len(joint) == 24
    assert joint.isdisjoint(planning_window(p)) and joint.isdisjoint(selection_window(p))


def test_paired_ci_degenerate_when_deltas_are_identical():
    rows = [
        dict(split=split, family=family, seed=seed, method=method, IoU=iou)
        for split in OFFICIAL for family in ("lines", "dots") for seed in (1, 2)
        for method, iou in ((HYBRID, .50), (FAST_WINDOW, .75), (HYBRID_WINDOW, .50))
    ]
    result = paired_differences(rows)
    assert len(result) == 6
    assert all(row["delta"] == row["ci_low"] == row["ci_high"] for row in result)
    assert all(row["wins"] + row["ties"] == row["n"] == 4 for row in result)

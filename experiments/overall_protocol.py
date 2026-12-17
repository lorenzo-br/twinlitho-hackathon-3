"""Frozen partitions, process distributions and decision weights for the model comparison."""

from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from twinlitho_hackathon.audit import AUDIT_SEED, audit_scenarios
from twinlitho_hackathon.engine import train_processes, valid_processes
from twinlitho_hackathon.reference import (
    BOWTIES, FAMILIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES,
)
from twinlitho_hackathon.window import AUDIT_CASES, WINDOW_VALIDATION_CASES, planning_window, selection_window


SEEDS = (321, 821)
CONFIRM_SEED = 1321
EPOCHS = 20
BATCH = 12
TRAIN = (*TRAIN_CASES, *((family, seed) for family in FAMILIES for seed in range(4000, 4160)))
TUNE = tuple((family, seed) for family in FAMILIES for seed in range(5000, 5016))
POCKET = tuple((family, seed) for family in FAMILIES for seed in range(5100, 5110))
TEST = (*((family, seed) for family in FAMILIES for seed in range(7000, 7016)),
        *(("bowtie", seed) for seed in range(7100, 7116)),
        *(("composite", seed) for seed in range(7200, 7216)))
HARD_TEST = (*((family, seed) for family in FAMILIES for seed in range(8100, 8108)),
             *(("bowtie", seed) for seed in range(8200, 8208)),
             *(("composite", seed) for seed in range(8300, 8308)))
TUNE_PROCESS_SEED = 51104
TRAIN_PROCESS_SEED = 43199
SCREEN_PROCESS_SEED = 51339
TEST_PROCESS_SEED = 71492
HARD_PROCESS_SEED = 81631
TEST_WEIGHTS = dict(nominal=.30, novel=.20, stressed=.30, p10=.15, alternate_psf=.05)
TIME_COST_PER_DOUBLING = .005
REFERENCE_MS = 2.


def draws(p, seed, n, *, wider=False):
    """Joint gain, scattering and direction changes, sampled without benchmark scores."""
    unit = qmc.LatinHypercube(6, seed=seed).random(n)
    base_gain, gain_width, max_drift = (.80, .34, 3) if wider else (.84, .29, 2)
    return tuple(replace(
        p, gain=p.gain * (base_gain + gain_width * g), core=p.core * (.89 + .46 * c),
        halo=p.halo * (.88 + .29 * h), fraction=p.fraction - .025 + .065 * f,
        dx=p.dx + int((2 * max_drift + 1) * dx) - max_drift,
        dy=p.dy + int((2 * max_drift + 1) * dy) - max_drift,
    ) for g, c, h, f, dx, dy in unit)


def composite(reference, seed):
    """Four layout motifs with disconnected features, turns, and several line widths."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((reference.size, reference.size))
    x, y = x - 39.5, y - 39.5
    dx, dy = rng.integers(-4, 5, size=2)
    x, y = x - dx, y - dy
    width = int(rng.integers(2, 5))
    size = int(rng.integers(17, 22))
    phase = int(rng.integers(-3, 4))
    motif = seed % 4
    if motif == 0:
        mask = ((abs(x + size) <= width) & (abs(y) <= size)) | (
            (abs(y - size) <= width) & (abs(x) <= size)
        ) | ((abs(x - 4) <= width) & (abs(y + 6) <= size // 2))
        mask |= (x - size)**2 + (y + size + phase)**2 <= (width + 1)**2
    elif motif == 1:
        mask = (abs(y - 12) <= width) & (abs(x) <= size + 4)
        for a, b in ((-size, -10), (-size//3, -20), (size//3, -10), (size, -20)):
            mask |= (x-a)**2 + (y-b-phase)**2 <= (width + 1)**2
    elif motif == 2:
        radius = np.hypot(x + 4, y + 4)
        mask = (abs(radius - size) <= width) & ((x < size // 2) | (abs(y + 4) > width + 3))
        mask |= (abs(x - size - phase) <= width) & (abs(y) <= size)
    else:
        mask = (abs(x + y - phase) <= width) & (abs(x - y) <= 2 * size)
        mask |= (abs(x - y + size) <= width + 1) & (abs(x + y - size) <= size)
        mask |= (x + size)**2 + (y + size)**2 <= (width + 2)**2
    mask = np.rot90(mask, int(rng.integers(0, 4)))
    return np.ascontiguousarray(mask, dtype=float)


def target(reference, case):
    family, seed = case
    return composite(reference, seed) if family == "composite" else reference.geometry(family, seed)


def confirmation_cases(reference):
    prior_extra = (*((f, s) for f in (*FAMILIES, "bowtie") for s in range(3100, 3112)),
                   *((f, s) for f in FAMILIES for s in range(2100, 2112)),
                   *(("bowtie", s) for s in range(2200, 2212)))
    groups = (TRAIN, VALID_CASES, WINDOW_VALIDATION_CASES, HELD_CASES, BOWTIES,
              FRESH_CASES, FRESH_BOWTIES, AUDIT_CASES, prior_extra, TUNE, POCKET)
    seen = set()

    def key(case):
        return np.packbits(target(reference, case).astype(np.uint8)).tobytes()

    for group in groups:
        hashes = set(map(key, group))
        if len(hashes) != len(group) or not seen.isdisjoint(hashes):
            raise AssertionError(f"Duplicate mask in partition starting at {group[0]}.")
        seen.update(hashes)
    partitions = []
    for requested in (TEST, HARD_TEST):
        chosen = []
        for family, seed in requested:
            while key((family, seed)) in seen:
                seed += 100000
            chosen.append((family, seed))
            seen.add(key((family, seed)))
        partitions.append(tuple(chosen))
    p = reference.process
    history = {reference.shifted().process, *train_processes(p), *valid_processes(p),
               *planning_window(p), *selection_window(p)}
    for seed in (AUDIT_SEED, 20261217, 20261218):
        history.update(condition for _, _, condition in audit_scenarios(p, seed))
    for seed, n, wider in ((TRAIN_PROCESS_SEED, 48, True), (TUNE_PROCESS_SEED, 16, False),
                           (SCREEN_PROCESS_SEED, 19, False), (TEST_PROCESS_SEED, 32, False),
                           (HARD_PROCESS_SEED, 20, True)):
        checks = set(draws(p, seed, n, wider=wider))
        if len(checks) != n or not checks.isdisjoint(history):
            raise AssertionError(f"Process overlap for seed {seed}.")
        history.update(checks)
    return tuple(partitions)


def utility(metrics, penalty=TIME_COST_PER_DOUBLING, weights=None):
    weights = TEST_WEIGHTS if weights is None else weights
    fidelity = sum(value * metrics[key] for key, value in weights.items())
    cost = penalty * np.log2(max(metrics["ms"] / REFERENCE_MS, 1.))
    return float(fidelity - cost)

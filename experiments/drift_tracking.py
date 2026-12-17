"""Write under uncertain drift: plan for a drift posterior and re-read fiducials during the write.

Pre-write fiducials cannot reveal how drift bends once writing starts. Drift is modelled as a random
walk in velocity (a Gaussian process with an integrated Wiener kernel). The planner maximizes the
worst margin over posterior trajectories, then the expected IoU if they cannot all be exact. With
reads, writing pauses between rows, the posterior is updated, and only the unwritten rows are
re-planned around the charge already deposited.

All arms share layouts, physical drift, instrument and effective beam. Extra reads are extra
information, so arms with and without them answer different questions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import vstack
import torch

from experiments.exact_dose import ExactPlanner
from experiments.exact_twin import aware_reference, hybrid_planner
from experiments.worlds import Gaussians
from twinlitho_hackathon.engine import shift_numpy
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.virtual import (
    DRIFT_PROFILES, VIRTUAL_AUDIT_CASES, command_arrays, deposition, fiducial_experiment,
    instrument_for, scan_order, settings_for,
)

READ_EVERY, READ_US = .2, 5.  # read interval as a share of the calibration span, and its pause
DOSE_COST = .02  # margin traded per unit of mean dose; keeps writes short
BENDS, READ_NOISE = (.05, .1, .2, .4, .8), .03  # velocity walk per write duration and noise, px
VALIDATION = [(f, s) for f in ("lines", "dots", "rings") for s in (1000, 1001)]
FRESH = [(f, s) for f in ("lines", "dots", "rings", "bowtie") for s in (1900, 1901, 1902)]


def trajectories(times, seen, scale, count=8, seed=0):
    """Posterior mean and antithetic samples of the drift, as callables for `deposition`.

    The readings weight the candidate bend sizes by their marginal likelihood.
    """
    grid = np.linspace(0, 6 * scale, 241)  # beyond the longest write
    s, g, seen = np.asarray(times) / scale + 1, grid / scale + 1, np.asarray(seen)

    def kernel(a, b, bend):
        low, high = np.minimum.outer(a, b), np.maximum.outer(a, b)
        return 25 * (1 + np.outer(a, b)) + bend**2 * low**2 * (3 * high - low) / 6

    evidence, means, roots = [], [], []
    for bend in BENDS:
        observed = kernel(s, s, bend) + READ_NOISE**2 * np.eye(len(s))
        gain = np.linalg.solve(observed, kernel(s, g, bend)).T
        evidence.append(-.5 * (seen * np.linalg.solve(observed, seen)).sum()
                        - np.linalg.slogdet(observed)[1])  # two axes share one bend size
        means.append(gain @ seen)
        covariance = kernel(g, g, bend) - gain @ kernel(s, g, bend)
        values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
        roots.append(vectors * np.sqrt(np.maximum(values, 0)))
    weights = np.exp(np.array(evidence) - max(evidence))
    weights /= weights.sum()
    paths = [np.tensordot(weights, means, 1)]
    rng = np.random.default_rng(seed)
    for quantile in (np.arange(count // 2) + .5) / (count // 2):
        k = min(int(np.searchsorted(weights.cumsum(), quantile)), len(BENDS) - 1)
        step = roots[k] @ rng.normal(size=(len(grid), 2))
        paths += [means[k] + step, means[k] - step]
    follow = lambda path: lambda t: np.column_stack([np.interp(t, grid, path[:, i]) for i in (0, 1)])
    return [follow(path) for path in paths]


def csr(matrix):
    return torch.sparse_csr_tensor(*(torch.tensor(a) for a in (
        matrix.indptr, matrix.indices, matrix.data.astype(np.float32))), size=matrix.shape)


class Deposit(torch.autograd.Function):
    """Sparse deposition with a stored adjoint; the built-in backward re-transposes every step."""

    @staticmethod
    def forward(ctx, dose, operator, adjoint):
        ctx.adjoint = adjoint
        return (operator @ dose[:, None])[:, 0]

    @staticmethod
    def backward(ctx, gradient):
        return (ctx.adjoint @ gradient[:, None])[:, 0], None, None


class Writer:
    """Write one layout, row by row, with the committed virtual instrument."""

    def __init__(self, v2, settings, instrument, target):
        self.v2, self.settings, self.instrument, self.target = v2, settings, instrument, target
        self.model = v2.Model(settings)
        self.order = scan_order(instrument.order)
        self.rank = np.empty((80, 80), dtype=int)
        self.rank[self.order] = np.arange(6400)
        self.factor = .01 * settings.threshold_uC_cm2 * .5**2 / instrument.current
        self.physics = Gaussians(torch.tensor([[settings.gain, settings.effective_core, settings.halo,
                                                settings.fraction]], dtype=torch.float32))
        aligned = shift_numpy(target, -settings.dx, -settings.dy)
        self.sign = torch.tensor(2 * aligned - 1, dtype=torch.float32)

    def land(self, shots, drift):
        rows, cols, times, dwell = shots
        return (deposition(rows, cols, times, drift) @ (dwell / self.factor)).reshape(80, 80)

    def schedule(self, dose, start):
        rows, cols, times, dwell = command_arrays(self.v2.recipe(dose, self.settings, self.instrument))
        return rows, cols, times + start, dwell

    def judge(self, deposits):
        margins, ious = [], []
        for deposit in deposits:
            exposure = self.model.forward(deposit)
            margins.append(((2 * self.target - 1) * (exposure - 1)).min())
            ious.append(self.v2.score(exposure >= 1., self.target, deposit)[0])
        return float(np.mean(ious)), float(min(margins))

    def plan(self, dose, drifts, first_row=0, start=0., written=None):
        """Doses for the rows from `first_row`, given the shots already written."""
        rows, cols = self.order
        free = rows >= first_row
        past = np.stack([self.land(written, d) if written else np.zeros((80, 80)) for d in drifts])
        past_tensor = torch.tensor(past, dtype=torch.float32)
        current = np.where(np.arange(80)[:, None] >= first_row, dose, 0.)
        shots = self.schedule(current, start)
        judge = lambda s: self.judge([p + self.land(s, d) for p, d in zip(past, drifts, strict=True)])
        best = judge(shots), current, shots  # a re-plan never replaces a better current plan
        plans = (((20, 200, .10), (60, 300, .05), (200, 400, .02)), ((200, 300, .02),),
                       ((200, 300, .01),), ((40, 150, -.04), (100, 250, -.02)))  # a negative rate marks the IoU stage
        for stages in plans[1 if written else 0:]:
            if not len(shots[0]):
                break
            times = np.interp(np.arange(6400), self.rank[shots[0], shots[1]], shots[2])
            stacked = vstack([deposition(rows[free], cols[free], times[free], d) for d in drifts], "csr")
            operator, adjoint = csr(stacked), csr(stacked.T.tocsr())
            fraction = np.clip(current[rows, cols][free] / 4, 1e-3, .995)
            z = torch.logit(torch.tensor(fraction, dtype=torch.float32)).requires_grad_(True)
            for sharpness, steps, rate in stages:
                optimizer = torch.optim.Adam([z], lr=abs(rate))
                for _ in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    landed = past_tensor + Deposit.apply(4 * z.sigmoid(), operator, adjoint).view(-1, 80, 80)
                    slack = self.sign * (self.physics(landed)[:, 0] - 1)
                    if rate > 0:
                        loss = torch.logsumexp(-sharpness * slack.flatten(), 0) / sharpness
                    else:
                        developed = (sharpness * self.sign * slack).sigmoid()
                        wanted = (self.sign > 0).float()
                        overlap = (developed * wanted).sum((-2, -1))
                        loss = -(overlap / (developed.sum((-2, -1)) + wanted.sum() - overlap)).mean()
                    (loss + DOSE_COST * 4 * z.sigmoid().mean()).backward()
                    optimizer.step()
            current = np.zeros((80, 80))
            current[rows[free], cols[free]] = (4 * z.sigmoid()).detach().double().numpy()
            current[current < self.instrument.min / self.factor] = 0.
            shots = self.schedule(current, start)
            score = judge(shots)
            if score > best[0]:
                best = score, current, shots
            if best[0][0] == 1 and len(stages) == 1:
                break
        return best[1], best[2]


def write_with_reads(writer, dose, times, seen, scale, actual, rng, noise, count):
    """Read the fiducials at the first row end after each READ_EVERY share of the calibration span."""
    times, seen = list(times), [*map(np.asarray, seen)]
    written = tuple(np.empty(0, t) for t in (int, int, float, float))
    first_row = reads = 0
    clock = 0.
    while True:
        paths = trajectories(times, seen, scale)[:count]
        dose, shots = writer.plan(dose, paths, first_row, clock, written if reads else None)
        later = shots[0][shots[2] > clock + READ_EVERY * scale]
        stop = max(int(later.min()), int(shots[0].min()) + 1) if len(later) else 80
        now = shots[0] < stop
        written = tuple(np.concatenate([w, s[now]]) for w, s in zip(written, shots, strict=True))
        if now.all():
            return written, reads
        clock = written[2][-1] + .5 * written[3][-1] + writer.instrument.settle + READ_US
        times.append(clock)
        seen.append(actual(np.array([clock]))[0] + rng.normal(0, noise, 2))
        first_row, reads = stop, reads + 1


def random_drift(scale, seed):
    """Smooth drift unrelated to the audit profiles: offset, velocity and two random oscillations."""
    rng = np.random.default_rng((77, seed))
    offset, slope = rng.normal(0, .8, 2), rng.normal(0, 1.2, 2)
    size, rate, phase = rng.uniform(0, .2, (2, 2)), rng.uniform(1, 8, (2, 2)), rng.uniform(0, 6.28, (2, 2))

    def actual(time):
        t = np.asarray(time)[:, None] / scale
        return offset + slope * t + sum(a * np.sin(r * t + p) for a, r, p in zip(size, rate, phase))

    times = np.linspace(-scale, 0, 7)
    return actual, times, actual(times) + rng.normal(0, .025, (7, 2))


def trial(job):
    (family, seed), profile, results = job
    torch.set_num_threads(1)
    reference = Reference()
    v2, instrument = reference.v2, instrument_for(reference.v2, "serpentine")
    target, settings = reference.geometry(family, seed), settings_for(reference, family, seed)
    hybrid = np.asarray(hybrid_planner(reference, results)(target), dtype=float)
    scale = max(v2.recipe(hybrid, settings, instrument)["estimated_us"], 1.)  # as in the audit
    noise = .05 if profile == "stronger_excursion" else .025
    if profile in DRIFT_PROFILES:
        actual, _, record = fiducial_experiment(scale, seed=seed, profile=profile)
        times, seen = np.array(record["observations_us"]), np.array(record["observed_row_col_px"])
    else:
        actual, times, seen = random_drift(scale, seed * 10 + int(profile[-1]))
    line = np.polynomial.polynomial.polyfit(times / scale, seen, 1)
    linear = lambda t: line[0] + np.asarray(t)[:, None] / scale * line[1]
    writer = Writer(v2, settings, instrument, target)
    start = ExactPlanner(aware_reference(reference, settings.effective_core)).plan([target])[0]
    start = start.numpy().astype(float)
    reads = lambda count: write_with_reads(writer, start, times, seen, scale, actual,
                                           np.random.default_rng((5, seed)), noise, count)
    arms = {
        "Linear extrapolation": lambda: (writer.plan(start, [linear])[1], 0),
        "Drift posterior": lambda: (writer.plan(start, trajectories(times, seen, scale))[1], 0),
        "Reads, mean track": lambda: reads(1),
        "Reads, drift posterior": lambda: reads(9),
        "Known drift": lambda: (writer.plan(start, [actual])[1], 0),
    }
    rows = []
    for name, write in arms.items():
        shots, count = write()
        iou, margin = writer.judge([writer.land(shots, actual)])
        rows.append(dict(family=family, seed=seed, drift=profile, method=name, IoU=iou, margin=margin,
                         reads=count, shots=len(shots[0]), write_us=float(shots[2][-1])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "audit", "random"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cases, profiles = {"validation": (VALIDATION, DRIFT_PROFILES),
                       "audit": (VIRTUAL_AUDIT_CASES, DRIFT_PROFILES),
                       "random": (FRESH, ("random 0", "random 1", "random 2"))}[args.split]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for block in pool.map(trial, [(c, p, args.results) for c in cases for p in profiles]):
            rows.extend(block)
            print(block[0]["family"], block[0]["seed"], block[0]["drift"],
                  {r["method"]: round(r["IoU"], 4) for r in block}, flush=True)
    for name in dict.fromkeys(r["method"] for r in rows):
        values = np.array([r["IoU"] for r in rows if r["method"] == name])
        print(f"{name:24s} IoU {values.mean():.4f} p10 {np.quantile(values, .1):.4f} min "
              f"{values.min():.4f} exact {(values == 1).sum()}/{len(values)}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, rows)


if __name__ == "__main__":
    main()

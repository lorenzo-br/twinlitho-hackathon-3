"""Closed-loop dose design in simulated worlds the planner does not know (experimental).

This is outside the official benchmark, which only allows nominal planner inputs.
Each world hides its process, and three of the four also break the planner's physics. One noisy
test exposure is read as a binary image. A Bayesian filter infers the process, and the dose is
re-planned for the whole posterior instead of a single best fit.

Two extensions are crossed on the same worlds: a flexible beam model (extra Gaussian tail and
astigmatism) and a second exposure, either a repeat or the pattern with the largest expected
information gain under the current posterior.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import qmc
import torch

from twinlitho_hackathon.reference import FAMILIES, Reference
from twinlitho_hackathon.report import write_csv

N = 80
KINDS = ("two-Gaussian", "Moffat core", "astigmatic core", "rough resist")
# gain, core (nm), halo (nm), halo fraction: wider than the open-loop prior.
LOW, HIGH = np.array([.80, .93, 11., .15]), np.array([1.20, 1.54, 15.6, .23])
# The flexible beam adds tail share of the core, tail width (nm) and astigmatic stretch.
FLEX_LOW = np.append(LOW, [0., 1.5, .85])
FLEX_HIGH = np.append(HIGH, [.45, 6., 1.18])
MAX_DRIFT = 6  # inference range around nominal alignment, px; worlds drift by up to 4 px
NOISE, FLIP, TEMPER = .03, .005, .25  # threshold roughness, misread pixels, pixel correlation


def toeplitz(sigma_px):
    """Zero-boundary 1D blur matrices with the official truncation and normalisation."""
    sigma = sigma_px[:, None]
    offsets = torch.arange(-160, 161, device=sigma.device, dtype=sigma.dtype)
    weights = torch.exp(-.5 * (offsets / sigma)**2) * (offsets.abs() <= torch.ceil(4 * sigma))
    weights = weights / weights.sum(1, keepdim=True)
    index = torch.arange(N, device=sigma.device)
    return weights[:, index[:, None] - index[None] + 160]


class Gaussians:
    """Aligned exposure for a batch of processes: dose (L, N, N) -> (L, S, N, N)."""

    def __init__(self, theta, stretch=1.):
        self.gain, _, _, self.fraction = (c[:, None, None] for c in theta.T[:4])
        self.tail = None
        if theta.shape[1] == 7:
            stretch = theta[:, 6]
            self.share, self.tail = theta[:, 4, None, None], toeplitz(theta[:, 5] / .5)
        self.rows, self.cols = (toeplitz(theta[:, 1] / .5 * s) for s in (stretch, 1 / stretch))
        self.halo = toeplitz(theta[:, 2] / .5)

    def __call__(self, dose):
        dose = dose[:, None]
        core = self.rows @ dose @ self.cols.mT
        if self.tail is not None:
            core = (1 - self.share) * core + self.share * (self.tail @ dose @ self.tail.mT)
        return self.gain * ((1 - self.fraction) * core +
                            self.fraction * (self.halo @ dose @ self.halo.mT))


class Moffat:
    """Long-tailed core with the same half-maximum radius as the Gaussian one."""

    def __init__(self, theta, beta=2.5):
        self.base, self.theta = Gaussians(theta), theta[0]
        axis = torch.arange(-N + 1, N, device=theta.device, dtype=theta.dtype) * .5
        alpha = theta[0, 1] * np.sqrt(2 * np.log(2)) / np.sqrt(2**(1 / beta) - 1)
        wide = torch.arange(-400, 401, device=theta.device, dtype=theta.dtype) * .5
        kernel = lambda a: (1 + (a[:, None]**2 + a**2) / alpha**2)**(-beta)
        self.kernel = torch.fft.rfft2(kernel(axis) / kernel(wide).sum(), s=(240, 240))

    def __call__(self, dose):
        gain, _, _, fraction = self.theta
        full = torch.fft.irfft2(torch.fft.rfft2(dose, s=(240, 240)) * self.kernel, s=(240, 240))
        core = full[:, N - 1:2 * N - 1, N - 1:2 * N - 1]
        halo = self.base.halo @ dose[:, None] @ self.base.halo.mT
        return gain * ((1 - fraction) * core[:, None] + fraction * halo)


def translate(maps, drift):
    """Integer translation with zero fill; drift is (dx, dy)."""
    dx, dy = drift
    padded = torch.nn.functional.pad(maps, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)))
    return padded[..., max(-dy, 0):max(-dy, 0) + N, max(-dx, 0):max(-dx, 0) + N]


class World:
    def __init__(self, kind, theta, drift, seed, device):
        self.kind, self.theta, self.drift = kind, theta, drift
        self.seed, self.device = seed, device
        t = torch.tensor(theta[None], device=device, dtype=torch.float32)
        self.physics = (Moffat(t) if kind == "Moffat core" else
                        Gaussians(t, 1.12 if kind == "astigmatic core" else 1.))

    def _roughness(self, shape, rng):
        field = gaussian_filter(rng.normal(size=shape), (0, 1, 1))
        return torch.tensor(NOISE * field / field.std(), device=self.device, dtype=torch.float32)

    def write(self, doses):
        """Developed pattern after the hidden process, (L, N, N) bool."""
        exposure = translate(self.physics(doses)[:, 0], self.drift)
        if self.kind == "rough resist":
            # Same resist noise for every method, so comparisons stay paired.
            exposure = exposure + self._roughness(tuple(doses.shape), np.random.default_rng(self.seed))
        return exposure >= 1

    def test_exposure(self, dose, shot=1):
        rng = np.random.default_rng((*self.seed, shot))
        exposure = translate(self.physics(dose[None])[:, 0], self.drift)
        image = exposure + self._roughness((1, N, N), rng) >= 1
        flips = torch.tensor(rng.random((1, N, N)) < FLIP, device=self.device)
        return (image ^ flips)[0].float()


def test_pattern(device):
    """Dose wedge over bars, dots and blocks: widths fix the core, doses the gain, edges the drift."""
    dose = np.zeros((N, N))
    levels = (1.1, 1.35, 1.7, 2.2, 2.9, 3.8)
    for i, level in enumerate(levels):
        row = 12 + 10 * i
        for column, width in ((12, 1), (19, 2), (27, 3), (36, 5)):
            dose[row:row + 6, column:column + width] = level
        dose[row + 1:row + 4, 48:51] = level
    dose[14:36, 56:68] = 1.15
    dose[44:66, 56:68] = 1.45
    return torch.tensor(dose, device=device, dtype=torch.float32)


def detection(exposure):
    """Probability that a pixel is read as developed."""
    return FLIP + (1 - 2 * FLIP) * ((exposure - 1) / (.6 * NOISE)).sigmoid()


def infer(images, doses, flexible=False, particles=1024, moves=6, keep=24, seed=0):
    """Posterior samples by tempered sequential Monte Carlo with a uniform prior.

    The data enter gradually: each step raises the likelihood power until half the particles
    remain effective, resamples, then moves every particle by random-walk Metropolis.
    Drift is summed out exactly, scoring every translation by correlation with the image.
    """
    low, high = (FLEX_LOW, FLEX_HIGH) if flexible else (LOW, HIGH)
    device, rng, size = doses.device, np.random.default_rng(seed), len(low)
    steps = range(-MAX_DRIFT, MAX_DRIFT + 1)
    drifts = [(dx, dy) for dy in steps for dx in steps]
    observed = torch.stack([translate(images, (-dx, -dy)) for dx, dy in drifts], 1).flatten(2)

    def score(theta):
        """Tempered log-likelihood with axes (particle, drift)."""
        p = detection(Gaussians(torch.tensor(theta, device=device, dtype=torch.float32))(doses))
        p = p.flatten(2)
        total = (torch.logit(p) @ observed.mT + torch.log1p(-p).sum(2)[:, :, None]).sum(0)
        return TEMPER * total.double().cpu().numpy()

    evidence = lambda table, power: logsumexp(power * table, axis=1)
    theta = low + qmc.LatinHypercube(size, seed=rng).random(particles) * (high - low)
    table, power, scale = score(theta), 0., 1.
    while power < 1:
        def weights(new):
            log_w = evidence(table, new) - evidence(table, power)
            w = np.exp(log_w - log_w.max())
            return w / w.sum()

        effective = lambda new: 1 / (weights(new)**2).sum() - .5 * particles
        new = 1. if effective(1.) >= 0 else brentq(effective, power, 1.)
        chosen = rng.choice(particles, size=particles, p=weights(new))
        theta, table, power = theta[chosen], table[chosen], new
        factor = np.linalg.cholesky(np.cov(theta.T) + np.diag(((high - low) * 1e-4)**2))
        for _ in range(moves):
            proposal = theta + scale * 2.38 / size**.5 * rng.normal(size=theta.shape) @ factor.T
            inside = ((proposal >= low) & (proposal <= high)).all(1)
            trial = score(np.where(inside[:, None], proposal, theta))
            ratio = evidence(trial, power) - evidence(table, power)
            accept = inside & (np.log(rng.random(particles)) < ratio)
            theta, table = np.where(accept[:, None], proposal, theta), np.where(accept[:, None], trial, table)
            scale *= np.exp(accept.mean() - .25)
    shares = np.exp(table - evidence(table, 1.)[:, None])
    row = rng.choice(particles, size=keep, replace=False)
    column = [rng.choice(len(drifts), p=shares[i] / shares[i].sum()) for i in row]
    best = np.unravel_index(table.argmax(), table.shape)
    return (theta[row], [drifts[c] for c in column]), (theta[best[0]][None], [drifts[best[1]]])


def candidates(device, count=160, seed=0):
    """Test patterns for the second exposure: rescaled wedges and random bars, dots and blocks."""
    rng, base = np.random.default_rng(seed), test_pattern(device)
    out = [k * d for k in (.75, .85, .95, 1.05, 1.15, 1.3) for d in (base, base.T)]
    while len(out) < count:
        dose = np.zeros((N, N))
        for _ in range(rng.integers(10, 60)):
            height, width = rng.integers(1, 14, 2) if rng.random() < .6 else rng.integers(10, 26, 2)
            row, column = rng.integers(8, 72 - height), rng.integers(8, 72 - width)
            dose[row:row + height, column:column + width] = np.exp(rng.uniform(0, np.log(4)))
        out.append(torch.tensor(dose, device=device, dtype=torch.float32))
    return torch.stack(out).clamp(0, 4)


def most_informative(posterior, options):
    """Mutual information between the developed image and the process, summed over pixels."""
    theta, drifts = posterior
    physics = Gaussians(torch.tensor(theta, device=options.device, dtype=torch.float32))
    entropy = lambda q: -(q * q.log() + (1 - q) * (1 - q).log())
    gains = []
    for block in options.split(16):
        exposure = physics(block)
        p = detection(torch.stack([translate(exposure[:, i], d) for i, d in enumerate(drifts)], 1))
        gains.append((entropy(p.mean(1)) - entropy(p).mean(1)).sum((-2, -1)))
    return options[torch.cat(gains).argmax()]


def replan(targets, physics, drifts, steps=(400, 400), cap=4.):
    """Max worst-case margin over the process set (convex), then expected IoU if not all exact."""
    wanted = torch.stack([translate(targets, (-dx, -dy)) for dx, dy in drifts], 1)
    sign, area = 2 * wanted - 1, targets.sum((-2, -1))[:, None]
    dose = 2. * wanted.mean(1) + .02

    def hard(d):
        developed = (physics(d) >= 1).float()
        overlap = (developed * wanted).sum((-2, -1))
        return (overlap / (developed.sum((-2, -1)) + area - overlap)).mean(1)

    best, best_score = dose, hard(dose)
    z = torch.logit(dose / cap).requires_grad_(True)
    for stage, sharpness_set in enumerate(((20, 60, 200), (15, 40, 100))):
        for sharpness, rate in zip(sharpness_set, (.1, .05, .02), strict=True):
            optimizer = torch.optim.Adam([z], lr=rate)
            for _ in range(steps[stage]):
                optimizer.zero_grad(set_to_none=True)
                slack = sign * (physics(cap * z.sigmoid()) - 1)
                if stage == 0:
                    loss = (torch.logsumexp(-sharpness * slack.flatten(1), 1) / sharpness).sum()
                else:
                    developed = (sharpness * sign * slack).sigmoid()
                    overlap = (developed * wanted).sum((-2, -1))
                    loss = -(overlap / (developed.sum((-2, -1)) + area - overlap)).mean(1).sum()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                dose = cap * z.sigmoid()
                score = hard(dose)
                better = score > best_score
                best = torch.where(better[:, None, None], dose, best)
                best_score = torch.maximum(best_score, score)
        if (best_score == 1).all():
            break
    return best


def iou(developed, targets):
    overlap = (developed & (targets > 0)).sum((-2, -1))
    return (overlap / (developed | (targets > 0)).sum((-2, -1))).cpu().numpy()


def summarize(rows, primary="2 tests, adaptive, flexible", draws=10000):
    """Means over worlds, the independent unit, with intervals for `method - primary`."""
    kinds = {r["world"]: r["kind"] for r in rows}
    worlds, rng = sorted(kinds), np.random.default_rng(0)
    groups = [np.flatnonzero([kinds[w] == k for w in worlds]) for k in KINDS]
    means = {m: np.array([np.mean([r["IoU"] for r in rows if r["method"] == m and r["world"] == w])
                          for w in worlds]) for m in dict.fromkeys(r["method"] for r in rows)}
    out = []
    for method, values in means.items():
        gap = values - means[primary]
        resampled = np.concatenate([gap[rng.choice(g, (draws, len(g)))] for g in groups], 1).mean(1)
        low, high = np.quantile(resampled, [.025, .975])
        out.append(dict(method=method, worlds=len(worlds), IoU=values.mean(),
                        world_p10=np.quantile(values, .1),
                        **{k: values[g].mean() for k, g in zip(KINDS, groups, strict=True)},
                        difference=gap.mean(), low=low, high=high))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=10, help="Hidden processes per world kind.")
    parser.add_argument("--layout-seed", type=int, default=1000)
    parser.add_argument("--world-seed", type=int, default=11)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)  # torch 2.4.0 CPU logit and logsumexp can return inf with more
    reference, device = Reference(), args.device
    p = reference.process
    cases = [(f, s) for f in FAMILIES for s in range(args.layout_seed, args.layout_seed + 4)]
    targets = torch.tensor(np.stack([reference.geometry(*c) for c in cases]), device=device,
                           dtype=torch.float32)
    tensor = lambda a: torch.tensor(a, device=device, dtype=torch.float32)
    nominal = np.array([[p.gain, p.core, p.halo, p.fraction]])
    open_loop = replan(targets, Gaussians(tensor(nominal)), [(0, 0)])
    pattern, options, rows = test_pattern(device), candidates(device), []
    # Open-loop control: the same planner averaged over the filter's own prior.
    unit = qmc.LatinHypercube(6, seed=7).random(24)
    blind = replan(targets, Gaussians(tensor(LOW + unit[:, :4] * (HIGH - LOW))),
                   [tuple(int(v) for v in np.floor(9 * u) - 4) for u in unit[:, 4:]])
    draws = qmc.LatinHypercube(6, seed=args.world_seed).random(args.worlds * len(KINDS))
    for index, u in enumerate(draws):
        kind = KINDS[index % len(KINDS)]
        theta = LOW + (.1 + .8 * u[:4]) * (HIGH - LOW)
        drift = tuple(int(v) for v in np.floor(9 * u[4:]) - 4)
        world = World(kind, theta, drift, (args.world_seed, index), device)
        first = world.test_exposure(pattern)
        doses = {"No measurement": open_loop, "No measurement, prior average": blind}
        for beam in ("two-Gaussian", "flexible"):
            fit = lambda images, patterns: infer(torch.stack(images), torch.stack(patterns),
                                                 beam == "flexible")
            posterior, best = fit([first], [pattern])
            if beam == "two-Gaussian":
                point, point_drift = best
                doses["1 test, best fit"] = replan(targets, Gaussians(tensor(point)), point_drift)
            chosen = most_informative(posterior, options)
            # The fixed different pattern separates adaptivity from pattern diversity.
            for name, second in (("1 test", None), ("2 tests, repeat", pattern),
                                 ("2 tests, fixed other", options[12]), ("2 tests, adaptive", chosen)):
                if second is not None:
                    posterior, _ = fit([first, world.test_exposure(second, 2)], [pattern, second])
                doses[f"{name}, {beam}"] = replan(targets, Gaussians(tensor(posterior[0])), posterior[1])
        doses["Known process"] = replan(targets, world.physics, [drift])
        error = point[0] - theta
        for method, dose in doses.items():
            for case, value in zip(cases, iou(world.write(dose), targets), strict=True):
                rows.append(dict(world=index, kind=kind, family=case[0], seed=case[1], method=method,
                                 IoU=float(value), gain_error=error[0], core_error_nm=error[1],
                                 drift_exact=point_drift[0] == drift))
        print(index, kind, {m: round(float(np.mean([r["IoU"] for r in rows if r["method"] == m
                                                    and r["world"] == index])), 3) for m in doses},
              flush=True)
    summary = summarize(rows)
    for r in summary:
        print(f"{r['method']:32s} {r['IoU']:.3f} world p10 {r['world_p10']:.3f} | "
              + " ".join(f"{r[k]:.3f}" for k in KINDS)
              + f" | behind {r['difference']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, rows)
        write_csv(args.output.with_name(args.output.stem + "_summary.csv"), summary)


if __name__ == "__main__":
    main()

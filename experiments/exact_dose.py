"""Certified nominal dose design with process-window optimisation (experimental).

At the nominal process the exposure A(D) is linear in the dose. "A(D) >= 1 on the target, A(D) < 1
elsewhere, 0 <= D <= cap" is therefore a convex feasibility problem, and any dose with a positive
worst-pixel margin has nominal IoU exactly 1. `max_margin` approaches the widest margin by
log-sum-exp continuation. A negative result alone does not prove that a pattern is infeasible.

`plan` then spends the remaining freedom on the process window. Gain only scales the exposure and
drift only translates the developed map, so one convolution per scattering kernel scores every
gain x drift combination: the overlap with a drifted map equals the overlap of the undrifted map
with the target shifted the other way. This assumes that drift does not push developed pixels off the
field, which holds for the benchmark layouts.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import qmc
import torch
from torch.nn import functional as F

from twinlitho_hackathon.engine import FFTExposure, features, shift_numpy


@dataclass(frozen=True)
class Prior:
    """Process tolerance around the nominal planner inputs: the joint ranges of `audit.py`.

    Drift is symmetric; gain and core lean towards loss and broadening. The public shift lies inside.
    """
    gain: tuple = (.84, 1.13)
    core: tuple = (.90, 1.32)
    halo: tuple = (.90, 1.15)
    fraction: tuple = (-.025, .035)
    drift: int = 2
    kernels: int = 6
    gains: int = 5
    seed: int = 1


MARGIN_STAGES = ((20, 300, .10), (60, 500, .05), (200, 800, .02))  # sharpness, steps, rate
WINDOW_STAGES = ((10, 200, .05), (20, 200, .03), (40, 200, .02))
BARRIER_MARGIN = .004


class ExactPlanner:
    def __init__(self, reference, prior=Prior(), device="cpu"):
        self.reference, self.device, p = reference, device, reference.process
        self.cap = p.cap
        aligned = replace(p, gain=1., dx=0, dy=0)
        draws = qmc.scale(qmc.LatinHypercube(3, seed=prior.seed).random(prior.kernels),
                          *zip(prior.core, prior.halo, prior.fraction, strict=True))
        kernels = [replace(aligned, core=p.core * c, halo=p.halo * h, fraction=p.fraction + f)
                   for c, h, f in draws]
        self.operator = FFTExposure(reference, (aligned, *kernels)).to(device)
        edges = np.linspace(*prior.gain, prior.gains + 1)
        self.gains = p.gain * torch.tensor((edges[1:] + edges[:-1]) / 2, dtype=torch.float32,
                                           device=device)
        steps = range(-prior.drift, prior.drift + 1)
        self.drifts = [(p.dx + dx, p.dy + dy) for dy in steps for dx in steps]

    def _prepare(self, targets):
        p = self.reference.process
        tensor = lambda a: torch.as_tensor(np.stack(a), dtype=torch.float32, device=self.device)
        shifted = tensor([[shift_numpy(t, -dx, -dy) for dx, dy in self.drifts] for t in targets])
        aligned = tensor([shift_numpy(t, -p.dx, -p.dy) for t in targets])
        prior = tensor([features(self.reference, t)[-1] for t in targets])
        return aligned, shifted.flatten(2), aligned.sum((-2, -1)), prior

    def _slack(self, exposure, aligned):
        return (2 * aligned - 1) * (self.reference.process.gain * exposure - 1)

    def margin(self, doses, targets):
        """Worst signed slack under the official simulator. Positive proves nominal IoU = 1."""
        return np.array([((2 * t - 1) * (self.reference.nominal.forward(d) - 1)).min()
                         for d, t in zip(doses, targets, strict=True)])

    def max_margin(self, targets, stages=MARGIN_STAGES):
        aligned, _, _, z = self._prepare(targets)
        z = z.requires_grad_(True)
        for sharpness, steps, rate in stages:
            optimizer = torch.optim.Adam([z], lr=rate)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                slack = self._slack(self.operator(self.cap * z.sigmoid(), [0])[:, 0], aligned)
                (torch.logsumexp(-sharpness * slack.flatten(1), 1) / sharpness).sum().backward()
                optimizer.step()
        return (self.cap * z.sigmoid()).detach()

    def window_iou(self, exposure, shifted, area, sharpness):
        """Soft IoU with axes (layout, kernel, gain, drift)."""
        developed = (sharpness * (exposure[:, :, None] * self.gains[:, None, None] - 1)).sigmoid()
        developed = developed.flatten(3)
        overlap = torch.einsum("lkgp,ldp->lkgd", developed, shifted)
        return overlap / (developed.sum(-1, keepdim=True) + area[:, None, None, None] - overlap)

    def plan(self, targets, nominal_weight=None, start=None, stages=WINDOW_STAGES):
        """Maximise expected IoU over the prior.

        nominal_weight=None holds the nominal pattern exact with a margin barrier. The barrier is a
        penalty, so callers confirm exactness with `margin`.
        A number in [0, 1] trades nominal IoU against the window instead.
        """
        aligned, shifted, area, _ = self._prepare(targets)
        start = self.max_margin(targets) if start is None else start
        z = torch.logit((start / self.cap).clamp(1e-4, .995)).requires_grad_(True)
        for sharpness, steps, rate in stages:
            optimizer = torch.optim.Adam([z], lr=rate)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                exposure = self.operator(self.cap * z.sigmoid())
                window = self.window_iou(exposure[:, 1:], shifted, area, sharpness).mean((1, 2, 3))
                slack = self._slack(exposure[:, 0], aligned)
                if nominal_weight is None:
                    barrier = F.softplus(400 * (BARRIER_MARGIN - slack)).sum((-2, -1)) / 400
                    loss = 1 - window + barrier
                else:
                    developed = (3 * sharpness * (2 * aligned - 1) * slack).sigmoid()
                    overlap = (developed * aligned).sum((-2, -1))
                    nominal = overlap / (developed.sum((-2, -1)) + area - overlap)
                    loss = 1 - (1 - nominal_weight) * window - nominal_weight * nominal
                loss.sum().backward()
                optimizer.step()
        return (self.cap * z.sigmoid()).detach()

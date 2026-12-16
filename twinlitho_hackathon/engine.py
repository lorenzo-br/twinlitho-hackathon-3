"""Differentiable zero-boundary forward model and CPU-friendly dose predictor."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import distance_transform_edt
from scipy.special import logit
import torch
from torch import nn
from torch.nn import functional as F

from .reference import TRAIN_CASES, VALID_CASES

SUPERVISED_VARIANT = "Supervised CNN"
NOMINAL_VARIANT = "Nominal CNN"
ROBUST_VARIANT = "Robust CNN"


def train_processes(p):
    """A fixed local design distribution, independent of public scoring processes."""
    return (
        p,
        replace(p, dx=p.dx + 1, core=p.core * 1.13, gain=p.gain * .91),
        replace(p, dx=p.dx - 1, core=p.core * 1.10, gain=p.gain * .94),
        replace(p, dy=p.dy + 1, core=p.core * 1.12, gain=p.gain * .93),
        replace(p, dy=p.dy - 1, core=p.core * .92, gain=p.gain * 1.08),
        replace(p, halo=p.halo * 1.18, fraction=p.fraction + .04, gain=p.gain * .96),
    )


def valid_processes(p):
    return (
        p,
        replace(p, dx=p.dx + 1, dy=p.dy - 1, core=p.core * 1.16, gain=p.gain * .90),
        replace(p, dx=p.dx - 1, dy=p.dy + 1, core=p.core * 1.07,
                halo=p.halo * .87, gain=p.gain * 1.06),
    )


def _slices(dx, dy, n):
    return (slice(max(0, -dy), min(n, n - dy)),
            slice(max(0, -dx), min(n, n - dx)),
            slice(max(0, dy), min(n, n + dy)),
            slice(max(0, dx), min(n, n + dx)))


def shift_numpy(array, dx, dy):
    y, x, ty, tx = _slices(dx, dy, array.shape[-1])
    result = np.zeros_like(array)
    if max(abs(dx), abs(dy)) < array.shape[-1]:
        result[..., ty, tx] = array[..., y, x]
    return result


class FFTExposure(nn.Module):
    """Output axes are (batch, scenario, row, col). Dose axes are (batch, row, col)."""

    def __init__(self, reference, processes):
        super().__init__()
        self.processes = tuple(processes)
        self.n = n = reference.size
        self.fft_size = k = next_fast_len(2 * n - 1)
        self._slice_specs = tuple((max(abs(p.dx), abs(p.dy)) < n, *_slices(p.dx, p.dy, n), p.gain)
                                  for p in self.processes)
        kernels = []
        for p in self.processes:
            model = reference.model(p)
            kernel = np.zeros((k, k))
            for weights, fraction in ((model.core, 1 - p.fraction), (model.halo, p.fraction)):
                middle = weights.size // 2
                support = min(n - 1, middle)
                offsets = np.arange(-support, support + 1)
                values = weights[middle + offsets]
                kernel[np.ix_(offsets % k, offsets % k)] += fraction * np.outer(values, values)
            kernels.append(kernel)
        transfer = torch.fft.rfft2(torch.tensor(np.stack(kernels)))
        self.register_buffer("transfer", transfer)
        self.register_buffer("transfer32", transfer.to(torch.complex64))

    def forward(self, dose, indices=None):
        extent = (self.fft_size, self.fft_size)
        base = self.transfer if dose.dtype == torch.float64 else self.transfer32
        if indices is None:
            indices = range(len(self.processes))
            transfer = base
        else:
            indices = tuple(indices)
            transfer = base[list(indices)]
        spectrum = torch.fft.rfft2(dose, s=extent)
        fields = torch.fft.irfft2(spectrum[:, None] * transfer, s=extent)[..., :self.n, :self.n]
        out = fields.new_zeros((dose.shape[0], len(indices), self.n, self.n))
        for position, index in enumerate(indices):
            valid, y, x, ty, tx, gain = self._slice_specs[index]
            if valid:
                out[:, position, ty, tx] = fields[:, position, y, x] * gain
        return out


def audit_forward(reference):
    p = reference.process
    processes = (*train_processes(p), replace(p, halo=31, dx=-74, dy=6),
                 replace(p, dx=80))
    model = FFTExposure(reference, processes)
    rng = np.random.default_rng(21)
    n = reference.size
    impulse, border = np.zeros((2, n, n))
    impulse[n // 2, n // 2] = border[0, -1] = 4
    dose = np.stack([impulse, border, rng.uniform(0, 4, (n, n)), np.full((n, n), 4.)])
    expected = np.stack([[reference.model(p).forward(d) for p in processes] for d in dose])
    actual64 = model(torch.tensor(dose)).numpy()
    actual32 = model(torch.tensor(dose, dtype=torch.float32)).numpy()
    error64 = float(np.max(np.abs(expected - actual64)))
    error32 = float(np.max(np.abs(expected - actual32)))
    assert error64 < 1e-12 and error32 < 8e-6
    signal, direction = rng.normal(size=(2, n, n))
    probe = torch.tensor(dose[2:3], requires_grad=True)
    score = (model(probe, [0])[0, 0] * torch.tensor(signal)).sum()
    derivative, = torch.autograd.grad(score, probe)
    error_adjoint = float(np.abs(derivative[0].numpy() - reference.nominal.adjoint(signal)).max())
    epsilon = 1e-4
    plus = model(probe.detach() + epsilon * torch.tensor(direction), [0])[0, 0]
    minus = model(probe.detach() - epsilon * torch.tensor(direction), [0])[0, 0]
    finite_difference = ((plus - minus) * torch.tensor(signal)).sum().item() / (2 * epsilon)
    directional = (derivative[0] * torch.tensor(direction)).sum().item()
    error_gradient = abs(finite_difference - directional)
    assert error_adjoint < 1e-12 and error_gradient < 1e-7
    return dict(float64=error64, float32=error32, adjoint=error_adjoint, direction=error_gradient)


def features(reference, target):
    p = reference.process
    aligned = shift_numpy(target, -p.dx, -p.dy)
    signed = (distance_transform_edt(aligned) - distance_transform_edt(1 - aligned)
              if aligned.any() else np.full_like(aligned, -8.))
    context = reference.nominal.blur(aligned)
    # The local logit prior raises dose where a narrow exposed feature has low context.
    prior = aligned * np.clip(1.18 / np.maximum(context, .25), 1.15, 3.92)
    near = np.exp(np.minimum(signed, 0.) / 1.1) * .035 + .001
    dose_fraction = np.clip((prior + near) / p.cap, 1e-4, .99)
    return np.stack([aligned, np.clip(signed / 8, -1, 1), context, context**2,
                     logit(dose_fraction)]).astype(np.float32)


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 3, dilation=dilation, padding=dilation,
                                   groups=width)
        self.mix = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x):
        return x + self.mix(F.silu(self.norm(self.depthwise(x))))


class DoseCNN(nn.Module):
    def __init__(self, cap, width=16):
        super().__init__()
        self.cap = cap
        self.layers = nn.Sequential(
            nn.Conv2d(5, width, 1), nn.SiLU(),
            *(ResidualBlock(width, dilation) for dilation in (1, 2, 4)),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.cap * torch.sigmoid(x[:, -1] + self.layers(x)[:, 0])


def loss_geometry(targets):
    weights, offsets = [], []
    for target in targets:
        inside = distance_transform_edt(target)
        outside = distance_transform_edt(1 - target)
        # A 0.03 margin at the nearest pixel; a larger margin in the bulk.
        offsets.append((2 * target - 1) * np.clip(.045 * (inside + outside - .5), .0225, .18))
        pos = target * (1 + 1.7 * np.exp(-inside / 2))
        neg = (1 - target) * (.04 + np.exp(-outside / 2))
        weights.append(.5 * (pos / max(pos.sum(), 1e-9) + neg / max(neg.sum(), 1e-9)))
    return np.asarray(weights, dtype=np.float32), np.asarray(offsets, dtype=np.float32)


def fabrication_loss(exposures, dose, target, weights, offsets, risk):
    target = target[:, None]
    raw = 14 * (exposures - 1.)
    adj_margin = 14 * (exposures - 1. - offsets[:, None]) * (2 * target - 1)
    log_loss = (F.softplus(-adj_margin) * weights[:, None]).sum(dim=(-2, -1))
    developed = raw.sigmoid()
    overlap = (target * developed).sum(dim=(-2, -1))
    dice_loss = 1 - (2 * overlap + 1) / (target.sum(dim=(-2, -1)) +
                                       developed.sum(dim=(-2, -1)) + 1)
    scenario_loss = .55 * dice_loss + .45 * log_loss
    nominal = scenario_loss[:, 0]
    if scenario_loss.shape[1] > 1:
        shifted = scenario_loss[:, 1:]
        nominal = (1 - risk) * nominal + risk * (.75 * shifted.mean(dim=1) +
                                                  .25 * shifted.amax(dim=1))
    return nominal.mean() + .009 * dose.mean()


def hard_iou(exposures, target):
    predicted = exposures >= 1
    desired = target[:, None].bool()
    axes = (-2, -1)
    union = (predicted | desired).sum(dim=axes)
    return torch.where(union > 0, (predicted & desired).sum(dim=axes) / union, 1.)


def training_data(reference, cases, device, labels=False):
    targets = np.stack([reference.geometry(*case) for case in cases])
    weights, offsets = loss_geometry(targets)
    x = np.stack([features(reference, t) for t in targets])
    arrays = [x, targets, weights, offsets]
    if labels:
        arrays.append(np.stack([reference.nominal.inverse(t)[0] for t in targets]))
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in arrays)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_models(reference, *, epochs=18, seed=321, batch_size=12, device="cpu"):
    device = torch.device(device)
    torch.manual_seed(seed)
    generation_start = perf_counter()
    train = training_data(reference, TRAIN_CASES, device, labels=True)
    valid_x, valid_y, *_ = training_data(reference, VALID_CASES, device)
    label_and_feature_seconds = perf_counter() - generation_start
    simulator = FFTExposure(reference, train_processes(reference.process)).to(device)
    validation = FFTExposure(reference, valid_processes(reference.process)).to(device)
    history, models = [], {}
    for variant in (SUPERVISED_VARIANT, NOMINAL_VARIANT, ROBUST_VARIANT):
        torch.manual_seed(seed)
        shuffler = torch.Generator().manual_seed(seed)
        network = DoseCNN(reference.process.cap).to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.004, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0005)
        best_score = -1.
        _sync(device)
        start = perf_counter()
        for epoch in range(1, epochs + 1):
            network.train()
            total = 0.
            for idx in torch.randperm(len(TRAIN_CASES), generator=shuffler).split(batch_size):
                x, y, weights, offsets, labels = (a[idx.to(device)] for a in train)
                optimizer.zero_grad(set_to_none=True)
                dose = network(x)
                if variant == SUPERVISED_VARIANT:
                    loss = ((dose - labels).square() * (1 + 6 * (labels > .1))).mean()
                else:
                    # Nominal + the same dose evaluated in two randomly sampled processes.
                    sample = (torch.randperm(len(simulator.processes) - 1, generator=shuffler)[:2]
                              + 1).tolist()
                    indices = [0] if variant == NOMINAL_VARIANT else [0, *sample]
                    loss = fabrication_loss(simulator(dose, indices), dose, y, weights, offsets, .52)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 4.)
                optimizer.step()
                total += loss.detach().item() * len(idx)
            scheduler.step()
            network.eval()
            with torch.no_grad():
                score = torch.cat([
                    hard_iou(validation(network(x)), y)
                    for x, y in zip(valid_x.split(batch_size), valid_y.split(batch_size), strict=True)
                ]).mean(dim=0)
            nominal, shifted = score[0].item(), score[1:].mean().item()
            validation_score = nominal if variant != ROBUST_VARIANT else .60 * nominal + .40 * shifted
            history.append(dict(method=variant, epoch=epoch, loss=total / len(TRAIN_CASES),
                                val_nominal=nominal, val_shifted=shifted, score=validation_score))
            if validation_score > best_score:
                best_score = validation_score
                best = {name: value.detach().clone() for name, value in network.state_dict().items()}
                best_epoch = epoch
        network.load_state_dict(best)
        _sync(device)
        models[variant] = dict(network=network.eval(), epoch=best_epoch, seconds=perf_counter()-start)
        print(f"{variant} · epoch {best_epoch}/{epochs} · {models[variant]['seconds']:.1f} s")
    return models, history, label_and_feature_seconds


def refine(simulator, initial, target, weights, offsets, steps, risk=.36, lr=.20):
    """Bounded Adam refinement over the local process window."""
    cap = simulator.processes[0].cap
    with torch.enable_grad():
        dose = initial.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([dose], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = fabrication_loss(simulator(dose), dose, target, weights, offsets, risk)
            loss.backward()
            opt.step()
            with torch.no_grad():
                dose.clamp_(0, cap)
    return dose.detach()


def select_refinement(reference, robust, device):
    device = torch.device(device)
    train_sim = FFTExposure(reference, train_processes(reference.process)).to(device)
    val_sim = FFTExposure(reference, valid_processes(reference.process)).to(device)
    x, y, weights, offsets = training_data(reference, VALID_CASES, device)
    batch_size = 12
    options = [(steps, risk) for steps in (6, 10, 14) for risk in (.20, .36, .52)]
    rows = []
    for steps, risk in options:
        scores = []
        for xx, yy, ww, oo in zip(*(arr.split(batch_size) for arr in (x, y, weights, offsets)),
                                  strict=True):
            with torch.no_grad():
                initial = robust(xx)
            dose = refine(train_sim, initial, yy, ww, oo, steps, risk)
            scores.append(hard_iou(val_sim(dose), yy))
        means = torch.cat(scores).mean(dim=0)
        nominal, shifted = means[0].item(), means[1:].mean().item()
        rows.append(dict(steps=steps, risk=risk, val_nominal=nominal,
                         val_shifted=shifted, score=.60 * nominal + .40 * shifted))
    best = max(rows, key=lambda row: (row["score"], -row["steps"], -row["risk"]))
    return best, rows

"""Dose predictors and physics-search candidates for the overall comparison."""

import argparse
from pathlib import Path
from time import perf_counter

from twinlitho_hackathon import configure_runtime

import numpy as np
import torch
from torch.nn import functional as F

from .attention_trial import slug
from .overall_protocol import BATCH, CONFIRM_SEED, EPOCHS, SEEDS, TRAIN, TRAIN_PROCESS_SEED, TUNE, TUNE_PROCESS_SEED, draws
from .spectral_trial import model_for as spectral_model
from twinlitho_hackathon.engine import (
    DoseCNN, FFTExposure, fabrication_loss, features, hard_iou, loss_geometry, training_data,
)
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import WindowEvaluator, doses_from_proposals, pick


LEARNED = ("Expanded CNN 16", "Expanded CNN 32", "Expanded spectral CNN")


def network(reference, name):
    if name == LEARNED[2]:
        return spectral_model(reference)
    return DoseCNN(reference.process.cap, width=32 if name == LEARNED[1] else 16)


def train_seed(reference, name, seed, out):
    """Train on a wider EBL process distribution and freeze the best validation checkpoint."""
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    shuffler = torch.Generator().manual_seed(seed)
    model = network(reference, name)
    train_data = training_data(reference, TRAIN, "cpu")
    valid_x, valid_y, *_ = training_data(reference, TUNE, "cpu")
    p = reference.process
    simulator = FFTExposure(reference, (p, *draws(p, TRAIN_PROCESS_SEED, 48, wider=True)))
    validator = FFTExposure(reference, (p, *draws(p, TUNE_PROCESS_SEED, 16)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00035)
    best = -np.inf
    history = []
    start = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.
        for indices in torch.randperm(len(TRAIN), generator=shuffler).split(BATCH):
            picked = (torch.randperm(len(simulator.processes) - 1, generator=shuffler)[:3] + 1).tolist()
            x, y, weights, offsets = (data[indices] for data in train_data)
            optimizer.zero_grad(set_to_none=True)
            dose = model(x)
            loss = fabrication_loss(simulator(dose, [0, *picked]), dose, y, weights, offsets, .60)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
            total += loss.item() * len(indices)
        schedule.step()
        model.eval()
        with torch.no_grad():
            measured = torch.cat([hard_iou(validator(model(x)), y)
                                  for x, y in zip(valid_x.split(BATCH), valid_y.split(BATCH), strict=True)])
        nominal = measured[:, 0].mean().item()
        stressed = measured[:, 1:]
        mean, p10 = stressed.mean().item(), stressed.quantile(.1).item()
        criterion = .52 * nominal + .32 * mean + .16 * p10
        history.append(dict(seed=seed, method=name, epoch=epoch, nominal=nominal, stressed=mean,
                            p10=p10, loss=total / len(TRAIN), criterion=criterion))
        if criterion > best:
            best, best_epoch = criterion, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, 15, EPOCHS):
            print(f"{seed} {name}, epoch {epoch}, validation {criterion:.4f}, "
                  f"elapsed {perf_counter() - start:.0f} s", flush=True)
    stem = slug(name)
    torch.save(state, out / f"{stem}.pt")
    write_csv(out / f"{stem}_training.csv", history)
    write_json(out / f"{stem}_training.json", dict(seed=seed, best_epoch=best_epoch,
                                                  selection=best, seconds=perf_counter() - start,
                                                  parameters=sum(p.numel() for p in model.parameters())))


def prior(reference, target):
    if not np.any(target):
        return np.zeros(target.shape, dtype=np.float32)
    logit_prior = features(reference, target)[-1]
    return reference.process.cap / (1. + np.exp(-logit_prior))


class PhysicsSearch:
    """Projected, restartable optimization against known planning scenarios."""

    def __init__(self, reference, processes, scoring):
        self.cap = reference.process.cap
        self.operator = FFTExposure(reference, processes)
        self.scoring = scoring

    @torch.enable_grad()
    def candidates(self, target, starts, *, steps, risk, objective, lr=.20):
        weights, offsets = loss_geometry([target])
        y, weight, margin = (torch.as_tensor(array, dtype=torch.float32) for array in
                             (target[None], weights, offsets))
        sign = (2 * y - 1)[:, None]
        dose = torch.tensor(np.stack(starts), dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.Adam([dose], lr=lr)
        saved = [dose.detach().numpy().copy()]
        checkpoints = {max(1, steps // 3), max(1, 2 * steps // 3), steps}
        num = dose.shape[0]
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            exposed = self.operator(dose)
            if objective == "margin":
                losses = (F.softplus(-18. * (exposed - 1. - margin[:, None]) * sign)
                          * weight[:, None]).sum(dim=(-2, -1))
                tail = losses[:, 1:].topk(max(1, losses.shape[1] // 4), dim=1).values.mean(dim=1)
                loss = ((1. - risk) * losses[:, 0] + risk * (.65 * losses[:, 1:].mean(dim=1) + .35 * tail)).sum()
                loss = loss + .008 * dose.mean(dim=(1, 2)).sum()
            else:
                loss = num * fabrication_loss(exposed, dose, y, weight, margin, risk)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                dose.clamp_(0, self.cap)
                if step in checkpoints:
                    saved.append(dose.detach().numpy().copy())
            if step == max(1, steps * 2 // 3):
                optimizer.param_groups[0]["lr"] = lr * .5
        return np.concatenate(saved)

    def pick(self, target, maps, weight, tolerance):
        scores = self.scoring.score(maps, target)
        return maps[pick(scores, weight, tolerance, maps.mean(axis=(1, 2), dtype=np.float64))]

    def solve(self, target, starts, *, steps, risk, objective, weight, tolerance):
        if not np.any(target):
            return np.zeros(target.shape, dtype=np.float32)
        maps = self.candidates(target, starts, steps=steps, risk=risk, objective=objective)
        return self.pick(target, maps, weight, tolerance)


def pick_portfolio(target, maps, evaluator, cap, weight, tolerance):
    candidates = doses_from_proposals(maps, cap)
    scores = evaluator.score(candidates, target)
    means = candidates.mean(axis=(1, 2), dtype=np.float64)
    return candidates[pick(scores, weight, tolerance, means)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(*SEEDS, CONFIRM_SEED), required=True)
    parser.add_argument("--model", choices=LEARNED, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/overall_trial/models"))
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    train_seed(Reference(), args.model, args.seed, args.output / str(args.seed))


if __name__ == "__main__":
    main()

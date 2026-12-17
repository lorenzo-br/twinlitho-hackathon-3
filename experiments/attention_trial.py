"""Compare the frozen Robust CNN with shifted-window attention and a convolutional control."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from twinlitho_hackathon import configure_runtime

import numpy as np
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F

from twinlitho_hackathon.audit import AUDIT_SEED, audit_scenarios, psf_variant
from twinlitho_hackathon.benchmark import OFFICIAL, ROBUST, run_benchmark
from twinlitho_hackathon.engine import (
    DoseCNN, FFTExposure, ResidualBlock, fabrication_loss, features, hard_iou,
    shift_numpy, train_processes, training_data, valid_processes,
)
from twinlitho_hackathon.reference import TRAIN_CASES, VALID_CASES, Reference
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import AUDIT_CASES, WindowEvaluator, iou_batch


ATTENTION = "Local attention"
CONTROL = "Multiscale CNN"
METHODS = (ROBUST, ATTENTION, CONTROL)
SEEDS = (321, 821)
EPOCHS = 18
BATCH = 12
SIZE = 40
WINDOW = 5
BENCHMARK = (*OFFICIAL, "Extra nominal", "Extra bowties", "Extra process shift")


def partition(x):
    batch, height, width, channels = x.shape
    return (x.reshape(batch, height // WINDOW, WINDOW, width // WINDOW, WINDOW, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, -1, WINDOW * WINDOW, channels))


def merge(windows):
    batch, _, _, channels = windows.shape
    scale = SIZE // WINDOW
    return (windows.reshape(batch, scale, scale, WINDOW, WINDOW, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, SIZE, SIZE, channels))


class WindowAttention(nn.Module):
    def __init__(self, width, shift, heads=4):
        super().__init__()
        self.shift, self.heads = shift, heads
        self.scale = (width // heads) ** -.5
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.bias = nn.Parameter(torch.zeros((2 * WINDOW - 1)**2, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(WINDOW), torch.arange(WINDOW), indexing="ij"))
        offsets = coords.flatten(1)[:, :, None] - coords.flatten(1)[:, None, :] + WINDOW - 1
        self.register_buffer("offset_index", offsets[0] * (2 * WINDOW - 1) + offsets[1], persistent=False)
        if shift:
            axis = torch.zeros(SIZE, dtype=torch.long)
            axis[-WINDOW:-shift] = 1
            axis[-shift:] = 2
            regions = partition((3 * axis[:, None] + axis)[None, :, :, None])[0, :, :, 0]
            blocked = regions[:, :, None] != regions[:, None, :]
            self.register_buffer("blocked", blocked, persistent=False)

    def forward(self, x):
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(1, 2))
        tokens = partition(x)
        batch, count, pixels, width = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, count, pixels, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(3, 0, 1, 4, 2, 5).unbind()
        scores = (q * self.scale) @ k.transpose(-2, -1)
        scores = scores + self.bias[self.offset_index].permute(2, 0, 1)
        if self.shift:
            scores = scores.masked_fill(self.blocked[None, :, None], float("-inf"))
        mixed = (scores.softmax(dim=-1) @ v).transpose(2, 3).reshape(tokens.shape)
        x = merge(self.proj(mixed))
        return torch.roll(x, (self.shift, self.shift), dims=(1, 2)) if self.shift else x


class SpatialConv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 5, padding=2, groups=4)

    def forward(self, x):
        return self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class MixerBlock(nn.Module):
    def __init__(self, width, mixer):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.mixer = mixer
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class MultiscaleDose(nn.Module):
    def __init__(self, cap, attention, width=16, *, mixer_factory=None):
        super().__init__()
        self.cap = cap
        self.stem = nn.Sequential(nn.Conv2d(5, width, 1), nn.SiLU(), ResidualBlock(width, 1))
        if mixer_factory is None:
            mixer_factory = ((lambda channels, shift: WindowAttention(channels, shift)) if attention
                             else (lambda channels, shift: SpatialConv(channels)))
        self.blocks = nn.Sequential(*(MixerBlock(width, mixer_factory(width, shift)) for shift in (0, 2)))
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        skip = self.stem(x)
        low = F.avg_pool2d(skip, 2).permute(0, 2, 3, 1)
        low = self.blocks(low).permute(0, 3, 1, 2)
        fine = skip + F.interpolate(low, scale_factor=2., mode="bilinear", align_corners=False)
        return self.cap * torch.sigmoid(x[:, -1] + self.head(fine)[:, 0])


def train(reference, method, seed, out, train_data, validation_data, simulator, validator,
          *, model_factory=None):
    """Match the predeclared Robust CNN training schedule and checkpoint criterion."""
    torch.manual_seed(seed)
    shuffler = torch.Generator().manual_seed(seed)
    model = (MultiscaleDose(reference.process.cap, attention=method == ATTENTION)
             if model_factory is None else model_factory())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0005)
    *valid_inputs, valid_y, _, _ = validation_data
    best = -1.
    history = []
    started = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.
        for idx in torch.randperm(len(TRAIN_CASES), generator=shuffler).split(BATCH):
            *inputs, y, weights, offsets = (a[idx] for a in train_data)
            process = (torch.randperm(len(simulator.processes) - 1, generator=shuffler)[:2] + 1).tolist()
            optimizer.zero_grad(set_to_none=True)
            dose = model(*inputs)
            loss = fabrication_loss(simulator(dose, [0, *process]), dose, y, weights, offsets, .52)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
            total += loss.item() * len(idx)
        schedule.step()
        model.eval()
        with torch.no_grad():
            batches = zip(*(x.split(BATCH) for x in valid_inputs), valid_y.split(BATCH), strict=True)
            scores = torch.cat([hard_iou(validator(model(*inputs)), y)
                                for *inputs, y in batches]).mean(dim=0)
        nominal, shifted = scores[0].item(), scores[1:].mean().item()
        selection = .60 * nominal + .40 * shifted
        history.append(dict(model_seed=seed, method=method, epoch=epoch,
                            loss=total / len(TRAIN_CASES), nominal=nominal, shifted=shifted, score=selection))
        if selection > best:
            best, best_epoch = selection, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 6, 12, 18):
            print(f"{seed} {method} epoch {epoch:2d}  validation={selection:.4f}  "
                  f"elapsed={perf_counter() - started:.0f}s", flush=True)
    name = slug(method)
    torch.save(state, out / f"{name}.pt")
    write_csv(out / f"{name}_training.csv", history)
    return dict(best_epoch=best_epoch, validation_score=best, seconds=perf_counter() - started,
                parameters=sum(p.numel() for p in model.parameters()))


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def predictor(reference, model):
    @torch.no_grad()
    def predict(target):
        if not target.any():
            return np.zeros_like(target, dtype=np.float32)
        return model(torch.from_numpy(features(reference, target)[None]))[0].numpy()

    return predict


def stress_audit(reference, predictors, model_seed, *, cases=AUDIT_CASES, scenario_seed=AUDIT_SEED):
    p = reference.process
    processes = [condition for kind, _, condition in audit_scenarios(p, scenario_seed) if kind == "joint"]
    evaluator = WindowEvaluator(reference, (p, *processes))
    _, alternative, _ = psf_variant(reference)
    rows = []
    for family, layout_seed in cases:
        target = reference.geometry(family, layout_seed)
        doses = np.stack([predict(target) for predict in predictors.values()])
        scores = evaluator.score(doses, target)
        transfer = iou_batch(np.stack([
            p.gain * shift_numpy(fftconvolve(dose, alternative, mode="same"), p.dx, p.dy) >= 1
            for dose in doses
        ]), target)
        for name, score, moffat in zip(predictors, scores, transfer, strict=True):
            for index, iou in enumerate([*score, moffat]):
                rows.append(dict(model_seed=model_seed, family=family, seed=layout_seed, method=name,
                                 scenario=index, IoU=float(iou)))
    return rows


def score_seed(reference, frozen, trained, seed):
    reference_name = "model_weights.pt" if seed == SEEDS[0] else "seed_821_weights.pt"
    cnn = DoseCNN(reference.process.cap)
    cnn.load_state_dict(torch.load(frozen / reference_name, map_location="cpu", weights_only=True)[ROBUST])
    models = {ROBUST: cnn}
    for method in METHODS[1:]:
        model = MultiscaleDose(reference.process.cap, attention=method == ATTENTION)
        model.load_state_dict(torch.load(trained / f"{slug(method)}.pt", map_location="cpu", weights_only=True))
        models[method] = model
    predictors = {name: predictor(reference, model.eval()) for name, model in models.items()}
    benchmark, _ = run_benchmark(reference, predictors, repeats=5)
    return [dict(model_seed=seed, **row) for row in benchmark], stress_audit(reference, predictors, seed)


def summarize(benchmark, stress, methods=METHODS):
    scores, audits = [], []
    for seed in SEEDS:
        for method in methods:
            for split in BENCHMARK:
                rows = [r for r in benchmark if r["model_seed"] == seed and r["method"] == method
                        and r["split"] == split]
                edges = [r["edge_nm"] for r in rows if np.isfinite(r["edge_nm"])]
                gap = sum(r["gap_pixels"] for r in rows)
                scores.append(dict(model_seed=seed, method=method, split=split, n=len(rows),
                                   mean_IoU=np.mean([r["IoU"] for r in rows]),
                                   mean_Dice=np.mean([r["Dice"] for r in rows]),
                                   contour_nm=np.mean(edges) if edges else np.nan,
                                   missing_contour=len(rows) - len(edges),
                                   median_ms=np.median([r["ms"] for r in rows]),
                                   bridged=sum(r["bridged"] for r in rows),
                                   gap_fraction=sum(r["gap_exposed"] for r in rows) / gap if gap else np.nan))
            rows = [r for r in stress if r["model_seed"] == seed and r["method"] == method]
            joint = np.asarray([r["IoU"] for r in rows if 1 <= r["scenario"] <= 24])
            audits.append(dict(model_seed=seed, method=method, n=len(joint),
                               nominal=np.mean([r["IoU"] for r in rows if r["scenario"] == 0]),
                               mean_IoU=joint.mean(), p10_IoU=np.quantile(joint, .1),
                               zero_fraction=np.mean(joint == 0),
                               moffat_IoU=np.mean([r["IoU"] for r in rows if r["scenario"] == 25])))
    return scores, audits


def paired_contrasts(benchmark, stress, draws=4000, *, candidate=ATTENTION, baselines=(ROBUST, CONTROL)):
    import collections

    rng = np.random.default_rng(490)
    means = collections.defaultdict(list)
    for row in stress:
        if 1 <= row["scenario"] <= 24:
            means[row["model_seed"], row["family"], row["seed"], row["method"]].append(row["IoU"])
    cases = sorted({key[:3] for key in means})
    data = [dict(model_seed=ms, family=family, seed=seed, method=method,
                 split="Joint stress mean", IoU=np.mean(means[ms, family, seed, method]))
            for ms, family, seed in cases for method in (candidate, *baselines)]
    data.extend(benchmark)
    rows = []
    for seed in SEEDS:
        for split in (*BENCHMARK, "Joint stress mean"):
            lookup = {(r["family"], r["seed"], r["method"]): r["IoU"]
                      for r in data if r["model_seed"] == seed and r["split"] == split}
            keys = sorted({item[:2] for item in lookup})
            families = np.asarray([family for family, _ in keys])
            groups = (np.flatnonzero(families == family) for family in sorted(set(families)))
            resamples = np.concatenate([rng.choice(g, size=(draws, len(g))) for g in groups], axis=1)
            for baseline in baselines:
                deltas = np.asarray([lookup[*key, candidate] - lookup[*key, baseline] for key in keys])
                low, high = np.quantile(deltas[resamples].mean(axis=1), [.025, .975])
                rows.append(dict(model_seed=seed, split=split, baseline=baseline, n=len(deltas),
                                 delta=deltas.mean(), ci_low=low, ci_high=high,
                                 wins=int((deltas > 0).sum()), ties=int((deltas == 0).sum())))
    return rows


def adoption_checks(scores, audits, candidate=ATTENTION):
    official_nominal = (OFFICIAL[0], OFFICIAL[1], "Extra nominal", "Extra bowties")
    findings = []
    for seed in SEEDS:
        summary = {(r["method"], r["split"]): r for r in scores if r["model_seed"] == seed}
        stress = {r["method"]: r for r in audits if r["model_seed"] == seed}
        deltas = {split: float(summary[candidate, split]["mean_IoU"] - summary[ROBUST, split]["mean_IoU"])
                  for split in official_nominal}
        p10_delta = float(stress[candidate]["p10_IoU"] - stress[ROBUST]["p10_IoU"])
        mean_delta = float(stress[candidate]["mean_IoU"] - stress[ROBUST]["mean_IoU"])
        latency = float(summary[candidate, OFFICIAL[0]]["median_ms"])
        bridges = all(summary[candidate, split]["bridged"] <= summary[ROBUST, split]["bridged"]
                      for split in (OFFICIAL[1], "Extra bowties"))
        findings.append(dict(seed=seed, p10_delta=p10_delta, stress_mean_delta=mean_delta,
                             nominal_deltas=deltas, held_out_latency_ms=latency,
                             gates=dict(p10=p10_delta >= .03, mean=mean_delta >= 0,
                                        nominal=min(deltas.values()) >= -.01,
                                        bowtie_bridges=bridges, cpu=latency <= 10.)))
    return dict(adopt=all(all(result["gates"].values()) for result in findings), results=findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "score"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--frozen-results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/attention_trial"))
    args = parser.parse_args()
    if args.phase == "train" and args.seed is None:
        parser.error("train requires --seed")
    configure_runtime(preferred_threads=1)
    reference = Reference()
    if args.phase == "train":
        out = args.output / str(args.seed)
        out.mkdir(parents=True, exist_ok=True)
        train_data = training_data(reference, TRAIN_CASES, "cpu")
        valid_data = training_data(reference, VALID_CASES, "cpu")
        simulator = FFTExposure(reference, train_processes(reference.process))
        validator = FFTExposure(reference, valid_processes(reference.process))
        metadata = {method: train(reference, method, args.seed, out, train_data, valid_data,
                                  simulator, validator) for method in METHODS[1:]}
        write_json(out / "training.json", metadata)
        return

    benchmark, stress = [], []
    for seed in SEEDS:
        rows, audit = score_seed(reference, args.frozen_results, args.output / str(seed), seed)
        benchmark.extend(rows)
        stress.extend(audit)
    scores, audits = summarize(benchmark, stress)
    write_csv(args.output / "benchmark_per_layout.csv", benchmark)
    write_csv(args.output / "audit_per_layout.csv", stress)
    write_csv(args.output / "benchmark_summary.csv", scores)
    write_csv(args.output / "audit_summary.csv", audits)
    write_csv(args.output / "paired_differences.csv", paired_contrasts(benchmark, stress))
    write_json(args.output / "decision.json", adoption_checks(scores, audits))
    write_json(args.output / "protocol.json", dict(
        seeds=SEEDS, audit_seed=AUDIT_SEED, epochs=EPOCHS, batch_size=BATCH,
        threads=torch.get_num_threads(), torch_version=torch.__version__, train_layouts=len(TRAIN_CASES),
        validation_layouts=len(VALID_CASES), audit_layouts=len(AUDIT_CASES), joint_scenarios=24,
        comparison="Frozen Robust CNN and two multiscale models under the same training protocol",
    ))


if __name__ == "__main__":
    main()

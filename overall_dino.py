"""Test DINOv3 transfer on a separate, previously unscored TwinLitho split."""

import argparse
import hashlib
from pathlib import Path

from twinlitho_hackathon import configure_runtime

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from attention_trial import CONTROL, slug, train
from dino_trial import DinoDoseCNN, RANDOM_SEED, dino_predictor
from overall_metrics import measure, official, paired_interval, prefer
from overall_protocol import (
    HARD_PROCESS_SEED, POCKET, SCREEN_PROCESS_SEED, SEEDS, TEST_PROCESS_SEED, TRAIN, TUNE,
    TUNE_PROCESS_SEED, TRAIN_PROCESS_SEED, confirmation_cases, draws, target,
)
from overall_trial import PRETRAINED, RANDOM, build, ranking_rows, read_lock
from twinlitho_hackathon.audit import AUDIT_SEED, audit_scenarios
from twinlitho_hackathon.benchmark import OFFICIAL, ROBUST
from twinlitho_hackathon.engine import FFTExposure, training_data, train_processes, valid_processes
from twinlitho_hackathon.reference import (
    BOWTIES, FAMILIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES, Reference,
)
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import AUDIT_CASES, FAST_WINDOW, HYBRID_WINDOW, WINDOW_VALIDATION_CASES, planning_window, selection_window


REPO = "timm/vit_small_patch16_dinov3.lvd1689m"
REVISION = "3bf4720a82ec2066db88137180ff1f83a675cef0"
SHA256 = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
MODEL = "vit_small_patch16_dinov3.lvd1689m"
V3 = "DINOv3-S/16 224 + CNN"
V3_FAST = "DINOv3-S/16 128 + CNN"
V3_RANDOM = "Random ViT-S/16 224 + CNN"
ARMS = {V3: (224, True), V3_FAST: (128, True), V3_RANDOM: (224, False)}
BASELINES = (PRETRAINED, RANDOM, CONTROL, ROBUST, FAST_WINDOW, HYBRID_WINDOW)


class DinoV3Features(nn.Module):
    def __init__(self, checkpoint, size, pretrained):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(RANDOM_SEED)
            self.encoder = timm.create_model(MODEL, img_size=size, pretrained=False)
        if pretrained:
            self.encoder.load_state_dict(load_file(checkpoint), strict=True)
        self.encoder.requires_grad_(False).eval()
        self.size = size
        self.grid = size // 16
        self.prefix = self.encoder.num_prefix_tokens
        cfg = self.encoder.pretrained_cfg
        self.register_buffer("mean", torch.as_tensor(cfg["mean"])[None, :, None, None])
        self.register_buffer("std", torch.as_tensor(cfg["std"])[None, :, None, None])

    @torch.no_grad()
    def forward(self, x):
        image = F.interpolate(x[:, :1], size=(self.size, self.size), mode="bilinear", align_corners=False)
        patches = self.encoder.forward_features((image - self.mean) / self.std)[:, self.prefix:]
        return patches.transpose(1, 2).reshape(x.shape[0], -1, self.grid, self.grid).contiguous()


def cache_features(reference, checkpoint, cache):
    cache.mkdir(parents=True, exist_ok=True)
    data = [training_data(reference, cases, "cpu")[0] for cases in (TRAIN_CASES, VALID_CASES)]
    for name, (size, pretrained) in ARMS.items():
        encoder = DinoV3Features(checkpoint, size, pretrained)
        tokens = [torch.cat([encoder(batch) for batch in split.split(8)]) for split in data]
        if any(t.shape[1:] != (384, size // 16, size // 16) or not torch.isfinite(t).all() for t in tokens):
            raise ValueError(f"Invalid cached features for {name}.")
        torch.save(tokens, cache / f"{slug(name)}.pt")
        print(f"Cached {name}", flush=True)


def fit(reference, cache, out, seed):
    datasets = [training_data(reference, cases, "cpu") for cases in (TRAIN_CASES, VALID_CASES)]
    simulator = FFTExposure(reference, train_processes(reference.process))
    validator = FFTExposure(reference, valid_processes(reference.process))
    training = {}
    out.mkdir(parents=True, exist_ok=True)
    for name in ARMS:
        tokens = torch.load(cache / f"{slug(name)}.pt", map_location="cpu", weights_only=True)
        prepared = [(x, context, y, weights, offsets)
                    for (x, y, weights, offsets), context in zip(datasets, tokens, strict=True)]
        training[name] = train(reference, name, seed, out, *prepared, simulator, validator,
                               model_factory=lambda: DinoDoseCNN(reference.process.cap, 384))
    write_json(out / "training.json", training)


def splits(reference):
    seen = set()

    def key(case):
        return np.packbits(target(reference, case).astype(bool)).tobytes()

    for cases in (TRAIN, VALID_CASES, TUNE, POCKET, HELD_CASES, BOWTIES, FRESH_CASES, FRESH_BOWTIES,
                  WINDOW_VALIDATION_CASES, AUDIT_CASES, *confirmation_cases(reference),
                  tuple((f, s) for f in (*FAMILIES, "bowtie") for s in range(3100, 3112)),
                  tuple((f, s) for f in FAMILIES for s in range(2100, 2112)),
                  tuple(("bowtie", s) for s in range(2200, 2212))):
        seen.update(map(key, cases))
    p = reference.process
    history = {p, reference.shifted().process, *train_processes(p), *valid_processes(p),
               *planning_window(p), *selection_window(p)}
    for seed in (AUDIT_SEED, 20261217, 20261218):
        history.update(condition for _, _, condition in audit_scenarios(p, seed))
    for seed, n, wide in ((TRAIN_PROCESS_SEED, 48, True), (TUNE_PROCESS_SEED, 16, False),
                          (SCREEN_PROCESS_SEED, 19, False), (TEST_PROCESS_SEED, 32, False),
                          (HARD_PROCESS_SEED, 20, True)):
        history.update(draws(p, seed, n, wider=wide))
    result = []
    for name, start, count, process_seed, n, wide in (("typical", 9300, 12, 93715, 24, False),
                                                      ("severe", 9800, 6, 98715, 16, True)):
        cases = []
        for family in (*FAMILIES, "bowtie", "composite"):
            index = start
            while sum(case[0] == family for case in cases) < count:
                case = (family, index)
                index += 1
                digest = key(case)
                if digest not in seen:
                    cases.append(case)
                    seen.add(digest)
        conditions = draws(p, process_seed, n, wider=wide)
        if not history.isdisjoint(conditions):
            raise ValueError("The DINOv3 evaluation has an overlapping process condition.")
        history.update(conditions)
        result.append((name, cases, conditions, process_seed))
    return result


def evaluate(reference, checkpoint, source, out, primary):
    data, official_rows = [], []
    lock, _, _ = read_lock(reference, primary)
    partitions = splits(reference)
    write_json(out / "protocol.json", dict(checkpoint=REPO, revision=REVISION, sha256=SHA256, timm=timm.__version__,
                                           cpu_threads=torch.get_num_threads(), random_seed=RANDOM_SEED,
                                           arms=ARMS, seeds=SEEDS, splits=[dict(name=name, cases=cases,
                                           process_seed=seed, processes=len(conditions))
                                           for name, cases, conditions, seed in partitions]))
    encoders = {name: DinoV3Features(checkpoint, size, pretrained) for name, (size, pretrained) in ARMS.items()}
    for seed in SEEDS:
        predictors, _ = build(reference, seed, source, primary, lock["policy"], requested=BASELINES)
        for name, encoder in encoders.items():
            head = DinoDoseCNN(reference.process.cap, 384)
            head.load_state_dict(torch.load(out / str(seed) / f"{slug(name)}.pt", map_location="cpu", weights_only=True))
            predictors[name] = dino_predictor(reference, head.eval(), encoder)
        pair = []
        for phase, layouts, conditions, _ in partitions:
            part = measure(reference, predictors, layouts, conditions, repeats=2)
            np.savez_compressed(out / f"{phase}_{seed}.npz", **part)
            pair.append(part)
        data.append(pair)
        official_rows.extend(dict(model_seed=seed, **r) for r in official(reference, predictors))
        print(f"Scored DINO transfer with seed {seed}", flush=True)
    rows = ranking_rows(data)
    write_csv(out / "ranking.csv", rows)
    write_csv(out / "official_per_layout.csv", official_rows)
    write_csv(out / "official_summary.csv", [dict(method=name, split=split,
              IoU=float(np.mean([r["IoU"] for r in official_rows if r["method"] == name and r["split"] == split])))
              for name in (*BASELINES, *ARMS) for split in OFFICIAL])
    differences = [row for candidate, baseline in ((V3, V3_RANDOM), (V3, PRETRAINED), (V3, CONTROL),
                   (V3_FAST, V3), (V3_FAST, CONTROL), (PRETRAINED, RANDOM))
                   for row in paired_interval(data, candidate, baseline)]
    write_csv(out / "paired_intervals.csv", differences)
    preferred, top = prefer(rows)
    write_json(out / "decision.json", dict(preferred=preferred["method"], max_utility=top["method"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cache", "train", "score"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--checkpoint", type=Path, default=Path("../.twinlitho-validation/models/dinov3/model.safetensors"))
    parser.add_argument("--cache", type=Path, default=Path("../.twinlitho-validation/models/dinov3-tokens"))
    parser.add_argument("--source", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.phase == "train" and args.seed is None:
        parser.error("train requires --seed")
    configure_runtime(preferred_threads=1)
    reference = Reference()
    primary = args.source / "overall_trial"
    out = primary / "dino_transfer"
    if args.phase != "train":
        with args.checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("DINOv3 checkpoint SHA-256 differs from the pinned release.")
    if args.phase == "cache":
        cache_features(reference, args.checkpoint, args.cache)
    elif args.phase == "train":
        fit(reference, args.cache, out / str(args.seed), args.seed)
    else:
        evaluate(reference, args.checkpoint, args.source, out, primary)


if __name__ == "__main__":
    main()

"""Evaluate an official frozen DINOv2 ViT-S/14 on TwinLitho's inverse-dose task."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from twinlitho_hackathon import configure_runtime

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import Dinov2Config, Dinov2Model

from .attention_trial import (
    ATTENTION, BATCH, EPOCHS, SEEDS, MultiscaleDose, adoption_checks, paired_contrasts,
    predictor, slug, stress_audit, summarize, train,
)
from twinlitho_hackathon.audit import AUDIT_SEED
from twinlitho_hackathon.benchmark import ROBUST, run_benchmark
from twinlitho_hackathon.engine import (
    DoseCNN, FFTExposure, features, train_processes, training_data, valid_processes,
)
from twinlitho_hackathon.reference import TRAIN_CASES, VALID_CASES, Reference
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import AUDIT_CASES


REPO = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
PRETRAINED = "DINOv2-S/14 + CNN"
RANDOM = "Random ViT-S/14 + CNN"
METHODS = (ROBUST, ATTENTION, PRETRAINED, RANDOM)
ENCODER_SIZE = 224
RANDOM_SEED = 611


def verify_checkpoint(path):
    with (path / "model.safetensors").open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA256:
        raise ValueError("DINOv2 checkpoint SHA-256 differs from the pinned release.")


class DinoFeatures(nn.Module):
    def __init__(self, checkpoint, pretrained):
        super().__init__()
        config = Dinov2Config.from_pretrained(checkpoint, local_files_only=True)
        if pretrained:
            self.encoder = Dinov2Model.from_pretrained(checkpoint, local_files_only=True,
                                                       use_safetensors=True, attn_implementation="sdpa")
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(RANDOM_SEED)
                self.encoder = Dinov2Model._from_config(config, attn_implementation="sdpa")
        self.encoder.requires_grad_(False).eval()
        self.grid = ENCODER_SIZE // config.patch_size
        config_processor = json.loads((checkpoint / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.register_buffer("mean", torch.as_tensor(config_processor["image_mean"])[None, :, None, None])
        self.register_buffer("std", torch.as_tensor(config_processor["image_std"])[None, :, None, None])

    @torch.no_grad()
    def forward(self, x):
        gray = F.interpolate(x[:, :1], size=(ENCODER_SIZE, ENCODER_SIZE), mode="bilinear", align_corners=False)
        pixels = (gray - self.mean) / self.std
        tokens = self.encoder(pixel_values=pixels).last_hidden_state[:, 1:]
        return tokens.transpose(1, 2).reshape(x.shape[0], -1, self.grid, self.grid).contiguous()


class DinoDoseCNN(nn.Module):
    def __init__(self, cap, hidden_size, width=16):
        super().__init__()
        self.cap = cap
        base = DoseCNN(cap, width=width)
        self.spatial = base.layers[:-1]
        self.head = base.layers[-1]
        self.context = nn.Sequential(nn.Conv2d(hidden_size, width, 1), nn.GroupNorm(4, width), nn.SiLU())

    def forward(self, native, tokens):
        context = F.interpolate(self.context(tokens), size=native.shape[-2:], mode="bilinear", align_corners=False)
        corrections = self.head(self.spatial(native) + context)[:, 0]
        return self.cap * torch.sigmoid(native[:, -1] + corrections)


def create_cache(reference, checkpoint, cache):
    cache.mkdir(parents=True, exist_ok=True)
    native = [torch.from_numpy(np.stack([features(reference, reference.geometry(*case)) for case in cases]))
              for cases in (TRAIN_CASES, VALID_CASES)]
    for method in (PRETRAINED, RANDOM):
        started = perf_counter()
        extractor = DinoFeatures(checkpoint, pretrained=method == PRETRAINED)
        output = [torch.cat([extractor(batch) for batch in array.split(8)]) for array in native]
        assert all(token.shape[1:] == (384, 16, 16) and torch.isfinite(token).all() for token in output)
        torch.save(output, cache / f"{slug(method)}_tokens.pt")
        print(f"{method} cached {sum(len(a) for a in output)} layouts in {perf_counter() - started:.1f}s",
              flush=True)
    write_json(cache / "metadata.json", dict(checkpoint=REPO, revision=REVISION, sha256=SHA256,
                                             resolution=ENCODER_SIZE, random_encoder_seed=RANDOM_SEED))


def train_seed(reference, seed, out, cache):
    out.mkdir(parents=True, exist_ok=True)
    verified = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if verified != dict(checkpoint=REPO, revision=REVISION, sha256=SHA256,
                        resolution=ENCODER_SIZE, random_encoder_seed=RANDOM_SEED):
        raise ValueError("Frozen feature cache differs from the declared experiment.")
    datasets = [training_data(reference, cases, "cpu") for cases in (TRAIN_CASES, VALID_CASES)]
    simulator = FFTExposure(reference, train_processes(reference.process))
    validator = FFTExposure(reference, valid_processes(reference.process))
    results = {}
    for method in (PRETRAINED, RANDOM):
        contexts = torch.load(cache / f"{slug(method)}_tokens.pt", map_location="cpu", weights_only=True)
        prepared = [(x, tokens, y, weights, offsets)
                    for (x, y, weights, offsets), tokens in zip(datasets, contexts, strict=True)]
        assert all(len(x) == len(tokens) for x, tokens, *_ in prepared)
        results[method] = train(reference, method, seed, out, *prepared, simulator, validator,
                                model_factory=lambda: DinoDoseCNN(reference.process.cap, hidden_size=384))
    write_json(out / "training.json", results)


def dino_predictor(reference, head, extractor):
    @torch.no_grad()
    def predict(target):
        if not target.any():
            return np.zeros_like(target, dtype=np.float32)
        native = torch.from_numpy(features(reference, target)[None])
        return head(native, extractor(native))[0].numpy()

    return predict


def score(reference, checkpoint, frozen, attention, out):
    extractors = {method: DinoFeatures(checkpoint, pretrained=method == PRETRAINED)
                  for method in (PRETRAINED, RANDOM)}
    benchmark, stress = [], []
    for seed in SEEDS:
        ckpt = "model_weights.pt" if seed == SEEDS[0] else "seed_821_weights.pt"
        cnn = DoseCNN(reference.process.cap)
        cnn.load_state_dict(torch.load(frozen / ckpt, map_location="cpu", weights_only=True)[ROBUST])
        swin = MultiscaleDose(reference.process.cap, attention=True)
        swin.load_state_dict(torch.load(attention / str(seed) / f"{slug(ATTENTION)}.pt",
                                       map_location="cpu", weights_only=True))
        predictors = {ROBUST: predictor(reference, cnn.eval()), ATTENTION: predictor(reference, swin.eval())}
        for method, extractor in extractors.items():
            head = DinoDoseCNN(reference.process.cap, extractor.encoder.config.hidden_size)
            head.load_state_dict(torch.load(out / str(seed) / f"{slug(method)}.pt",
                                            map_location="cpu", weights_only=True))
            predictors[method] = dino_predictor(reference, head.eval(), extractor)
        cases, _ = run_benchmark(reference, predictors, repeats=3)
        benchmark.extend(dict(model_seed=seed, **case) for case in cases)
        stress.extend(stress_audit(reference, predictors, seed))
        print(f"Scored seed {seed}", flush=True)
    scores, audit = summarize(benchmark, stress, METHODS)
    write_csv(out / "benchmark_per_layout.csv", benchmark)
    write_csv(out / "audit_per_layout.csv", stress)
    write_csv(out / "benchmark_summary.csv", scores)
    write_csv(out / "audit_summary.csv", audit)
    write_csv(out / "paired_differences.csv", paired_contrasts(benchmark, stress, candidate=PRETRAINED,
                                                              baselines=(ROBUST, ATTENTION, RANDOM)))
    write_json(out / "decision.json", adoption_checks(scores, audit, candidate=PRETRAINED))
    write_json(out / "protocol.json", dict(
        checkpoint=REPO, revision=REVISION, sha256=SHA256, encoder_resolution=ENCODER_SIZE,
        patch_size=14, feature_grid=16, frozen_parameters=sum(p.numel() for p in extractors[PRETRAINED].parameters()),
        random_encoder_seed=RANDOM_SEED, model_seeds=SEEDS, epochs=EPOCHS, batch_size=BATCH,
        train_layouts=len(TRAIN_CASES), validation_layouts=len(VALID_CASES),
        audit_layouts=len(AUDIT_CASES), audit_seed=AUDIT_SEED, joint_scenarios=24,
        cpu_threads=torch.get_num_threads(), ms_repeats=3,
        torch_version=torch.__version__, transformers_version=transformers.__version__,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cache", "train", "score"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--frozen-results", type=Path, default=Path("results"))
    parser.add_argument("--attention-results", type=Path, default=Path("results/attention_trial"))
    parser.add_argument("--output", type=Path, default=Path("results/dino_trial"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.phase == "train" and args.seed is None:
        parser.error("train requires --seed")
    configure_runtime(preferred_threads=1)
    verify_checkpoint(args.checkpoint)
    reference = Reference()
    if args.phase == "cache":
        create_cache(reference, args.checkpoint, args.cache)
    elif args.phase == "train":
        train_seed(reference, args.seed, args.output / str(args.seed), args.cache)
    else:
        score(reference, args.checkpoint, args.frozen_results, args.attention_results, args.output)


if __name__ == "__main__":
    main()

"""Test an EBL-trained spectral dose predictor under matched refinement and fresh process stress."""

import argparse
import json
from pathlib import Path

from twinlitho_hackathon import configure_runtime

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .attention_trial import (
    AUDIT_CASES, AUDIT_SEED, EPOCHS, SEEDS, MultiscaleDose, paired_contrasts,
    predictor, slug, stress_audit, summarize, train,
)
from twinlitho_hackathon.audit import audit_scenarios
from twinlitho_hackathon.benchmark import ROBUST, make_refiner, run_benchmark
from twinlitho_hackathon.engine import DoseCNN, FFTExposure, train_processes, training_data, valid_processes
from twinlitho_hackathon.reference import (
    BOWTIES, FAMILIES, FRESH_BOWTIES, FRESH_CASES, HELD_CASES, TRAIN_CASES, VALID_CASES, Reference,
)
from twinlitho_hackathon.report import write_csv, write_json
from twinlitho_hackathon.window import WINDOW_VALIDATION_CASES, planning_window, selection_window


SPECTRAL = "Spectral CNN"
ROBUST_REFINE = "Robust CNN + equal refinement"
SPECTRAL_REFINE = "Spectral CNN + equal refinement"
METHODS = (ROBUST, SPECTRAL, ROBUST_REFINE, SPECTRAL_REFINE)
FRESH_AUDIT_SEED = 20261218
FRESH_AUDIT_CASES = tuple((family, seed) for family in (*FAMILIES, "bowtie") for seed in range(3100, 3112))


class SpectralMixer(nn.Module):
    """A low-mode Fourier filter with channel mixing and an explicit zero-padded boundary."""

    def __init__(self, width, modes=8, channels=8, padding=8):
        super().__init__()
        self.modes, self.padding = modes, padding
        self.lift = nn.Conv2d(width, channels, 1)
        self.project = nn.Conv2d(channels, width, 1)
        self.filter = nn.Parameter(.05 * torch.randn(2, channels, modes, modes, 2))

    def forward(self, x):
        pad, modes = self.padding, self.modes
        padded = F.pad(self.lift(x.permute(0, 3, 1, 2)), (pad,) * 4)
        spectrum = torch.fft.rfft2(padded, norm="ortho")
        filters = torch.view_as_complex(self.filter)
        mixed = torch.zeros_like(spectrum)
        mixed[:, :, :modes, :modes] = spectrum[:, :, :modes, :modes] * filters[0]
        mixed[:, :, -modes:, :modes] = spectrum[:, :, -modes:, :modes] * filters[1]
        spatial = torch.fft.irfft2(mixed, s=padded.shape[-2:], norm="ortho")
        return self.project(spatial[:, :, pad:-pad, pad:-pad]).permute(0, 2, 3, 1)


def model_for(reference):
    return MultiscaleDose(reference.process.cap, attention=False,
                          mixer_factory=lambda width, _: SpectralMixer(width))


def verify_fresh(reference):
    prior = (*TRAIN_CASES, *VALID_CASES, *WINDOW_VALIDATION_CASES, *HELD_CASES, *BOWTIES,
             *FRESH_CASES, *FRESH_BOWTIES, *AUDIT_CASES,
             *((family, seed) for family in FAMILIES for seed in range(2100, 2112)),
             *(("bowtie", seed) for seed in range(2200, 2212)))

    def key(case):
        return np.packbits(reference.geometry(*case).astype(np.uint8)).tobytes()

    fresh_keys = {key(case) for case in FRESH_AUDIT_CASES}
    assert len(fresh_keys) == len(FRESH_AUDIT_CASES) and fresh_keys.isdisjoint(map(key, prior))
    p = reference.process
    prior_processes = {reference.shifted().process, *train_processes(p), *valid_processes(p),
                       *planning_window(p), *selection_window(p),
                       *(q for _, _, q in audit_scenarios(p, AUDIT_SEED)),
                       *(q for _, _, q in audit_scenarios(p, 20261217))}
    fresh_processes = {q for kind, _, q in audit_scenarios(p, FRESH_AUDIT_SEED) if kind == "joint"}
    assert len(fresh_processes) == 24 and fresh_processes.isdisjoint(prior_processes)


def train_seed(reference, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    train_data = training_data(reference, TRAIN_CASES, "cpu")
    valid_data = training_data(reference, VALID_CASES, "cpu")
    simulator = FFTExposure(reference, train_processes(reference.process))
    validator = FFTExposure(reference, valid_processes(reference.process))
    result = train(reference, SPECTRAL, seed, out, train_data, valid_data, simulator, validator,
                   model_factory=lambda: model_for(reference))
    write_json(out / "training.json", result)


def refined(predict, refiner):
    def estimate(target):
        dose = predict(target)
        if not target.any():
            return dose
        initial = torch.as_tensor(dose[None], dtype=torch.float32)
        return refiner(initial, target)

    return estimate


def score(reference, source, out):
    verify_fresh(reference)
    metadata = json.loads((source / "run_metadata.json").read_text(encoding="utf-8"))
    refiner = make_refiner(reference, metadata["refinement"])
    benchmark, stress, fresh = [], [], []
    for seed in SEEDS:
        reference_weights = "model_weights.pt" if seed == SEEDS[0] else "seed_821_weights.pt"
        cnn = DoseCNN(reference.process.cap)
        cnn.load_state_dict(torch.load(source / reference_weights, map_location="cpu", weights_only=True)[ROBUST])
        model = model_for(reference)
        model.load_state_dict(torch.load(out / str(seed) / f"{slug(SPECTRAL)}.pt",
                                         map_location="cpu", weights_only=True))
        robust, spectral = (predictor(reference, m.eval()) for m in (cnn, model))
        predictors = {ROBUST: robust, SPECTRAL: spectral, ROBUST_REFINE: refined(robust, refiner),
                      SPECTRAL_REFINE: refined(spectral, refiner)}
        rows, _ = run_benchmark(reference, predictors, repeats=3)
        benchmark.extend(dict(model_seed=seed, **row) for row in rows)
        stress.extend(stress_audit(reference, predictors, seed))
        fresh.extend(stress_audit(reference, predictors, seed, cases=FRESH_AUDIT_CASES,
                                  scenario_seed=FRESH_AUDIT_SEED))
        print(f"Scored seed {seed}", flush=True)
    summary, audit = summarize(benchmark, stress, METHODS)
    _, fresh_audit = summarize(benchmark, fresh, METHODS)
    pairs = []
    matched = ((SPECTRAL, ROBUST), (SPECTRAL_REFINE, ROBUST_REFINE))
    for candidate, baseline in matched:
        for kind, rows in (("previous", stress), ("fresh", fresh)):
            for row in paired_contrasts(benchmark, rows, candidate=candidate, baselines=(baseline,)):
                if kind == "previous" or row["split"] == "Joint stress mean":
                    pairs.append(dict(candidate=candidate, audit=kind, **row))
    write_csv(out / "benchmark_per_layout.csv", benchmark)
    write_csv(out / "benchmark_summary.csv", summary)
    write_csv(out / "audit_summary.csv", audit)
    write_csv(out / "fresh_audit_summary.csv", fresh_audit)
    write_csv(out / "audit_per_layout.csv", stress)
    write_csv(out / "fresh_audit_per_layout.csv", fresh)
    write_csv(out / "paired_differences.csv", pairs)
    write_json(out / "protocol.json", dict(
        model_seeds=SEEDS, epochs=EPOCHS, train_layouts=len(TRAIN_CASES), validation_layouts=len(VALID_CASES),
        fresh_audit_seed=FRESH_AUDIT_SEED, fresh_audit_cases=FRESH_AUDIT_CASES,
        reference_audit_seed=AUDIT_SEED, joint_scenarios=24, cpu_threads=torch.get_num_threads(),
        refinement=metadata["refinement"], modes=8, spatial_padding=8, spectral_channels=8,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "score"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--reference-results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/spectral_trial"))
    args = parser.parse_args()
    if args.phase == "train" and args.seed is None:
        parser.error("train requires --seed")
    configure_runtime(preferred_threads=1)
    reference = Reference()
    if args.phase == "train":
        train_seed(reference, args.seed, args.output / str(args.seed))
    else:
        score(reference, args.reference_results, args.output)


if __name__ == "__main__":
    main()

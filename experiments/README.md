# FineWare supplementary experiments

The primary submission uses Hybrid + window with the [official benchmark](../results/benchmark.csv) and the [fixed v2.0 demonstration](../results/virtual_summary.csv). The experiments below examine other operating points and candidate architectures. Their committed tables are frozen records of their respective runs, including the measured latency on the original hardware. [Model selection protocol](../docs/OVERALL_PROTOCOL.md) · [Overall assessment](../results/overall_trial/ASSESSMENT.md)

Run commands from the repository root after [setting up the CPU environment and upstream checkout](../README.md#reproduce-from-a-fresh-checkout). The examples use PowerShell. Copy the published results before running commands that write to an output directory.

```powershell
New-Item -ItemType Directory -Force results_replay | Out-Null
Copy-Item -Recurse results results_replay/experiments
$work = "results_replay/experiments"
```

## Second seed, selector, and architecture ablations

Use seed 821 with the frozen primary policies. The selector uses the second-seed weights. To use the shipped weights, run the selector directly.

```powershell
python -m experiments.seed_sensitivity --results $work --checkpoint "$work/seed_821_weights.pt"
python -m experiments.selector_trial --results $work --second-checkpoint "$work/seed_821_weights.pt"

foreach ($seed in 321, 821) {
    python -m experiments.attention_trial train --seed $seed --frozen-results $work --output "$work/attention_trial"
    python -m experiments.spectral_trial train --seed $seed --reference-results $work --output "$work/spectral_trial"
}
python -m experiments.attention_trial score --frozen-results $work --output "$work/attention_trial"
python -m experiments.spectral_trial score --reference-results $work --output "$work/spectral_trial"
```

[Attention assessment](../results/attention_trial/ASSESSMENT.md) · [Spectral assessment](../results/spectral_trial/ASSESSMENT.md) · [Selector decision](../results/selector_trial.json)

## Stress-coverage interventions

The margin trial tests three interventions that act only when the Hybrid + window choice leaves too little of the target developed in the planning window's stress corner. The corner includes the aligned scenario and the drifted ones. The three arms re-select among the existing candidates, add uniformly scaled candidates, or add simulator-refined candidates. Each arm keeps an explicit nominal budget and falls back to the original map when no candidate is safe. Settings are chosen on window-validation layouts. Each arm then faces the selector trial's fresh layouts and perturbations with prespecified gates, and the official splits come last. The method is in [margin.py](margin.py) and extends `DosePortfolio` without changing `twinlitho_hackathon/`, so the source hashes in the published run still match.

```powershell
python -m experiments.margin_trial --results $work --second-checkpoint "$work/seed_821_weights.pt" --output "$work/margin_trial"
python -m experiments.recalibration_ceiling --results $work --output "$work/margin_trial"
```

The second command re-plans the submitted map for a measured process under the official shift, with and without measurement errors. It uses shift knowledge, so it is not a benchmark entry.

[Margin assessment](../results/margin_trial/ASSESSMENT.md) · [Margin trial outcomes](../results/margin_trial/trial.json)

## DINO checkpoints and training

Install the optional dependencies in the CPU environment. The file pins Transformers, timm, and the matching CPU editions of PyTorch and torchvision.

```powershell
python -m pip install -r experiments/requirements-dino-cpu.txt
python -m pip check
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-small', revision='ed25f3a31f01632728cabb09d1542f84ab7b0056', local_dir='experiments/models/dinov2-small', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])"
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('timm/vit_small_patch16_dinov3.lvd1689m', 'model.safetensors', revision='3bf4720a82ec2066db88137180ff1f83a675cef0', local_dir='experiments/models/dinov3')"
```

Each loader checks its weights against the expected SHA-256. Model and token-cache files in `experiments/models/` are ignored by Git. Regenerate DINOv2 token caches, train both heads at both seeds, and score them with the attention results:

```powershell
$model = "experiments/models/dinov2-small"
$cache = "experiments/models/dino-trial-cache"
python -m experiments.dino_trial cache --checkpoint $model --cache $cache
foreach ($seed in 321, 821) {
    python -m experiments.dino_trial train --seed $seed --checkpoint $model --cache $cache --output "$work/dino_trial"
}
python -m experiments.dino_trial score --checkpoint $model --cache $cache --frozen-results $work --attention-results "$work/attention_trial" --output "$work/dino_trial"
```

The DINOv3 trial relies on the expanded comparison's frozen policy and DINOv2 and CNN reference heads. Use the copied results or rerun the expanded comparison first.

```powershell
python -m experiments.overall_dino cache --source $work
python -m experiments.overall_dino train --seed 321 --source $work
python -m experiments.overall_dino train --seed 821 --source $work
python -m experiments.overall_dino score --source $work
```

[DINOv2 assessment](../results/dino_trial/ASSESSMENT.md) · [DINOv3 protocol and tables](../results/overall_trial/dino_transfer/)

## Expanded comparison and adaptive writing

For a fresh expanded-model run, train `Expanded CNN 16`, `Expanded CNN 32`, and `Expanded spectral CNN` with `python -m experiments.overall_methods --seed SEED --model MODEL --output "$work/overall_trial/models"` for seeds 321 and 821. Use the pinned DINOv2 files and trained heads from the previous section. Confirm the frozen shortlist shipped with the repository, or run `python -m experiments.overall_trial screen --reference-results $work --output "$work/overall_trial"` before confirmation to repeat screening.

```powershell
$trial = "$work/overall_trial"
foreach ($seed in 321, 821) {
    python -m experiments.overall_trial confirm --seed $seed --reference-results $work --output $trial
}
python -m experiments.overall_trial rank --output $trial
python -m experiments.overall_trial train-reference --reference-results $work --output $trial
python -m experiments.overall_trial prepare-third --reference-results $work --output $trial
python -m experiments.overall_trial confirm --seed 1321 --reference-results $work --output $trial
python -m experiments.overall_trial official --reference-results $work --output $trial
python -m experiments.overall_virtual --reference-results $work --output $trial
python -m experiments.overall_report --output $trial

python -m experiments.dynamic_trial --results $work
python -m experiments.dynamic_trial --results $work --forecast
```

[Expanded comparison](../results/overall_trial/ASSESSMENT.md) · [Adaptive recipe selection](../results/dynamic_trial/ASSESSMENT.md)

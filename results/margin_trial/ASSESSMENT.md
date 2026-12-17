# Stress-coverage interventions and process recalibration

None of the three single-map interventions passed its adoption gates, and Hybrid + window remains the submitted method. With an explicit nominal budget of 0.12 IoU, no candidate developed any of the target in the stress corner for the layouts that collapse. Making the pattern survive required a loss of roughly 0.3 nominal IoU. Re-planning the map for a measured process recovered most of the official-shift loss, even with realistic measurement errors. That analysis uses shift knowledge, so it is not a benchmark entry.

## Why rings 103 collapses

The official shift lies inside the planning window. Its stress corner (gain ×0.88, core ×1.22, drift offsets including (+2, +1)) almost matches the official shift (gain ×0.87, core ×1.227, drift change (+2, +1)). In rings 103, 20 of the 25 candidates had positive IoU in that corner. The 0.06 nominal tolerance left one eligible candidate, and it developed nothing under stress. A soft IoU alone would not change this filter. The binding constraint is the trade-off between nominal fidelity and coverage under perturbation.

## Interventions

Each arm acts only when the Hybrid + window choice develops less than the required fraction of the target in any stress-corner scenario. The corner has nine scenarios: aligned and eight drifted. Coverage is scored on the final, clipped doses. If no candidate is safe within the budget, the original map is kept and the case is counted as infeasible.

- **Selection** re-selects among the existing 25 candidates.
- **Uniform scale** adds candidates scaled by the closed-form factor (×1, ×1.08, ×1.16), re-scored after clipping.
- **Spatial refine** adds a simulator-refined map that starts from the Hybrid + window map, plus its average with that map. The refinement optimizes `fabrication_loss` over nominal and the nine stress scenarios.

Settings were chosen on the 24 window-validation layouts. All arms selected the weakest coverage (0.15), because every intervention lowered the validation objective. At that level, all five validation interventions were infeasible. [Validation grid](validation.csv) · [Frozen settings](policies.json)

## Fresh layouts and perturbations

The test reused the selector trial's 48 layouts and 24 joint perturbations, for both model seeds. Gates were fixed before the run: p10 gain ≥ 0.03, mean not lower, nominal change ≥ −0.01 in every family, CPU ≤ 110 ms, fewer zero-IoU scenarios, and no added bowtie bridges.

| Seed | Method | Nominal | Stress mean | Stress p10 | IoU = 0 | Interventions (infeasible) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 321 | Hybrid + window | 0.955 | 0.551 | 0.161 | 5.6% | — |
| 321 | Selection / scale | 0.948 | 0.557 | 0.179 | 5.3% | 13 (9) |
| 321 | Spatial refine | 0.948 | 0.557 | 0.179 | 5.3% | 13 (9) |
| 321 | Robust CNN | 0.864 | 0.566 | 0.262 | 1.0% | — |
| 821 | Hybrid + window | 0.959 | 0.549 | 0.147 | 5.6% | — |
| 821 | Selection / scale | 0.951 | 0.554 | 0.165 | 5.4% | 13 (9) |
| 821 | Spatial refine | 0.951 | 0.554 | 0.165 | 5.4% | 13 (9) |
| 821 | Robust CNN | 0.873 | 0.564 | 0.257 | 0.9% | — |

All arms failed the tail and nominal gates on both seeds. Ring nominal IoU fell by 0.024 to 0.031. The four feasible interventions per seed were all rings, and three of the four arms chose an existing candidate. Uniform scaling never produced a safe candidate within budget. No arm added bowtie bridges. Per-family nominal changes and gates are in [trial outcomes](trial.json). [Per-layout rows](trial_per_layout.csv)

The independent audit (32 layouts) agrees: spatial refine moved stress p10 from 0.123 to 0.133 and zero-IoU scenarios from 5.2% to 4.9%, at a nominal cost of 0.007. [Audit](audit_summary.csv)

On the official splits, every arm returned the Hybrid + window map for all 20 layouts, so the official IoU is unchanged (0.924, 0.987, 0.276; 3/12 missing contours under shift). The post hoc table runs all 12 settings on the official splits and never reaches fewer than 3/12 missing contours. [Official summary](official_summary.csv) · [Rings 103 decomposition](failure_decomposition.csv) · [Post hoc sensitivity](sensitivity_posthoc.csv)

Latency: the arms cost about 112 to 128 ms per layout, against 44 ms for Hybrid + window on the same run, even without intervening. The extra soft-IoU and recall scoring could be skipped when the original choice is safe. That was not optimized because no arm was adopted.

## Feasibility frontier

On the infeasible validation layouts and on rings 103, maps with nonzero stress coverage lost 0.25 to 0.7 nominal IoU. For rings 103 (nominal 0.879), the best candidate within the budget had coverage 0. The best candidate overall reached coverage 0.48 at nominal 0.575. Spatial refinement with 10 to 60 steps did not improve on that frontier: for example, 30 steps at risk 0.6 reached coverage 0.58 at nominal 0.50. With this PSF, thin features lose about a quarter of their edge exposure in the stress corner. A single map that covers this loss overexposes at nominal.

## Re-planning for a measured process

Not a benchmark entry. The Hybrid + window map is compensated for the measured drift change and relative gain, then refined for 20 steps through the simulator for the measured process.

| Variant | Shift IoU | Missing contours | Rings 103 |
| --- | ---: | ---: | ---: |
| Submitted Hybrid + window | 0.276 | 3/12 | 0.000 |
| Gain rescaled | 0.322 | 1/12 | 0.046 |
| Gain rescaled, drift compensated | 0.621 | 1/12 | 0.117 |
| Re-planned, exact process | 0.867 | 0/12 | 0.717 |
| Re-planned, gain +3% and core −10% | 0.819 | 0/12 | 0.617 |
| Re-planned, gain −3% and core +10% | 0.703 | 0/12 | 0.532 |
| Re-planned, drift off by 1 px | 0.631 | 0/12 | 0.585 |
| Re-planned, core not measured | 0.712 | 1/12 | 0.578 |
| Re-planned, all three errors | 0.599 | 0/12 | 0.519 |

Drift accounts for most of the shift loss, and FineWare already tracks it with fiducials in the v2.0 workflow. Beam-current measurement would supply the gain. A test exposure would supply the scattering core. [Summary](recalibration_summary.csv) · [Per layout](recalibration_per_layout.csv)

## Scope

All outcomes are simulated. The re-planning analysis assumes the measured parameters are the only change; real characterization adds its own noise and time. The official benchmark requires nominal planner inputs, so these results support a pre-write calibration workflow, not a change to the submitted predictor. [Commands](../../experiments/README.md)

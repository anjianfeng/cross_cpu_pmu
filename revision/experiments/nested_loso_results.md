# Nested LOSO Results

Five outer suite-disjoint folds; five suite-stratified program-grouped inner folds; 54 GBDT configurations; base18 and rich33 tuned separately. MAPE is computed after phase-to-program aggregation. Intervals use 5000 program-level bootstrap resamples (seed=0). Marginal MAPE intervals and paired gain intervals are computed separately; no CI endpoints are subtracted.

## Outer-fold performance

| Outer test suite | n | Base18 MAPE % [95% CI] | Rich33 MAPE % [95% CI] | Paired gain pp [95% CI] | Positive fraction |
|---|---:|---:|---:|---:|---:|
| PolyBench | 30 | 33.54 [25.32, 41.62] | 27.52 [20.44, 34.58] | 6.02 [1.20, 11.73] | 0.9944 |
| MiBench | 15 | 20.23 [12.25, 31.14] | 15.70 [10.22, 21.78] | 4.53 [-0.50, 11.03] | 0.9514 |
| SD-VBS | 8 | 17.53 [8.96, 26.70] | 12.69 [5.15, 25.34] | 4.84 [-3.72, 13.19] | 0.8656 |
| SPEC | 7 | 15.60 [5.63, 29.06] | 10.70 [5.18, 16.29] | 4.91 [-2.11, 14.60] | 0.8720 |
| LLVM | 99 | 23.54 [19.21, 28.23] | 19.62 [15.64, 24.24] | 3.91 [0.95, 6.97] | 0.9942 |

## Aggregates

| Aggregation | n | Base18 MAPE % | Rich33 MAPE % | Gain pp | Uncertainty |
|---|---:|---:|---:|---:|---|
| Pooled outer predictions | 159 | 24.4618 | 20.0009 | +4.4609 | Base CI [21.01, 28.01]; rich CI [16.92, 23.27]; gain CI [2.21, 6.72] |
| Macro average over five suites | 5 | 22.0883 | 17.2448 | +4.8435 | Fold SD: base 7.06, rich 6.66, gain 0.77 |

## Inner-selected configurations

Configuration notation: n_estimators/max_depth/learning_rate.

| Outer test suite | Base18 configuration | Base18 inner MAPE % | Rich33 configuration | Rich33 inner MAPE % |
|---|---:|---:|---:|---:|
| PolyBench | 500/3/0.01 | 15.8780 | 200/3/0.05 | 15.3838 |
| MiBench | 500/4/0.03 | 16.0733 | 300/4/0.03 | 16.3821 |
| SD-VBS | 500/4/0.03 | 16.6414 | 200/5/0.1 | 16.4451 |
| SPEC | 300/3/0.1 | 16.8071 | 300/5/0.03 | 16.4783 |
| LLVM | 300/3/0.02 | 18.0847 | 500/4/0.02 | 17.9073 |

## Hyperparameter stability

Base18 selected configurations were not identical across outer folds. The configuration `500/4/0.03` was selected for both MiBench and SD-VBS; `500/3/0.01`, `300/3/0.10`, and `300/3/0.02` were each selected once. Rich33 had five distinct selected configurations across the five outer folds. Therefore the qualitative result—rich33 has lower or comparable outer MAPE—is stable across folds, but the selected GBDT hyperparameters are not fold-invariant and should not be interpreted as universally optimal.

## Interpretation boundaries

Outer test suites never enter inner tuning. The five outer training sets overlap, so folds are not independent experimental replicates. Pooled intervals describe program-level resampling variability conditional on this fixed benchmark collection; they are not confidence intervals over new hardware, new suites, or random suite draws.
The macro aggregate weights all five suites equally; the pooled aggregate weights each of the 159 programs equally and is therefore dominated by the 99 LLVM programs.

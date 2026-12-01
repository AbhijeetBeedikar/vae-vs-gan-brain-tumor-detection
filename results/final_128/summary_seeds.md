# Results over seeds (128×128)

Mean ± standard deviation across training seeds (sample sd, ddof = 1): how much a result depends on the random initialisation. It says nothing about which test subjects were drawn; that is the bootstrap interval below. n = number of seeds (the intensity baseline has no training, so n = 1).

## Residual: `positive` (main setting)

| Model | n | Dice (subject mean) | Dice (global) | Pixel AUROC | Pixel AUPRC | Slice AUROC (MSD) | Slice AUROC (vs IXI) | Healthy pixel FPR |
|---|---|---|---|---|---|---|---|---|
| Intensity baseline | 1 | 0.371 | 0.402 | 0.837 | 0.308 | 0.736 | 0.691 | 6.42% |
| AE | 3 | 0.320 ± 0.011 | 0.345 ± 0.012 | 0.731 ± 0.009 | 0.295 ± 0.014 | 0.832 ± 0.007 | 0.785 ± 0.016 | 7.44% ± 0.97% |
| VAE | 3 | 0.455 ± 0.010 | 0.496 ± 0.012 | 0.847 ± 0.006 | 0.472 ± 0.023 | 0.822 ± 0.004 | 0.829 ± 0.002 | 5.32% ± 0.08% |
| f-AnoGAN | 3 | 0.418 ± 0.010 | 0.450 ± 0.013 | 0.812 ± 0.008 | 0.406 ± 0.019 | 0.817 ± 0.007 | 0.843 ± 0.010 | 4.25% ± 1.05% |

## Residual: `abs`

| Model | n | Dice (subject mean) | Dice (global) | Pixel AUROC | Pixel AUPRC | Slice AUROC (MSD) | Slice AUROC (vs IXI) | Healthy pixel FPR |
|---|---|---|---|---|---|---|---|---|
| Intensity baseline | 1 | 0.371 | 0.402 | 0.837 | 0.308 | 0.736 | 0.691 | 6.42% |
| AE | 3 | 0.311 ± 0.013 | 0.338 ± 0.014 | 0.777 ± 0.012 | 0.287 ± 0.018 | 0.827 ± 0.006 | 0.757 ± 0.016 | 10.40% ± 0.84% |
| VAE | 3 | 0.395 ± 0.018 | 0.434 ± 0.022 | 0.807 ± 0.015 | 0.401 ± 0.025 | 0.824 ± 0.003 | 0.833 ± 0.001 | 4.07% ± 0.19% |
| f-AnoGAN | 3 | 0.363 ± 0.015 | 0.399 ± 0.018 | 0.807 ± 0.012 | 0.342 ± 0.026 | 0.819 ± 0.006 | 0.822 ± 0.007 | 5.42% ± 0.88% |

## Subject Dice averaged over seeds, with 95% bootstrap CI over subjects

Each subject's Dice is first averaged over the seeds; the interval is a 95% percentile bootstrap of the mean over test subjects (10,000 resamples). It reflects test-subject sampling only, not seed-to-seed variation. Separate intervals are not a test of a difference between models (the subjects are shared, so the paired tests below are the comparison).

| Model | Subject Dice | 95% CI | Subjects with Dice < 0.2 |
|---|---|---|---|
| Intensity baseline | 0.371 | [0.350, 0.393] | 29.1% |
| AE | 0.320 | [0.308, 0.331] | 17.9% |
| VAE | 0.455 | [0.437, 0.472] | 12.2% |
| f-AnoGAN | 0.418 | [0.402, 0.434] | 14.2% |

## Paired comparisons (Wilcoxon signed-rank on seed-averaged subject Dice)

| Comparison (A vs. B) | Mean Dice difference (A − B) | A better in | raw p | Bonferroni-adjusted p |
|---|---|---|---|---|
| Intensity baseline vs. AE | +0.051 | 62% of 436 subjects | 5.1e-11 | 3.1e-10 |
| Intensity baseline vs. VAE | -0.084 | 19% of 436 subjects | 9.3e-43 | 5.6e-42 |
| Intensity baseline vs. f-AnoGAN | -0.047 | 28% of 436 subjects | 2.1e-16 | 1.3e-15 |
| AE vs. VAE | -0.135 | 6% of 436 subjects | 1.2e-69 | 7.1e-69 |
| AE vs. f-AnoGAN | -0.098 | 11% of 436 subjects | 1.3e-62 | 7.9e-62 |
| VAE vs. f-AnoGAN | +0.037 | 70% of 436 subjects | 1.5e-26 | 8.8e-26 |

Raw p = two-sided Wilcoxon signed-rank p-value of each test, unadjusted (`p_value` in model_comparisons.csv). Bonferroni-adjusted p = min(1, 6 × raw p) for the 6 pairwise comparisons (`p_bonferroni`); comparing it with 0.05 is the same as comparing the raw p with 0.05 / 6 ≈ 0.0083. The tests treat subjects as independent and the seed average as fixed; they do not account for seed-to-seed variation.

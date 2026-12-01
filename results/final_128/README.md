# Final results: 128×128, three training seeds

The midway results (64×64, one seed) in `results/` (`*_64/`, `summary.md`, ...) are unchanged. This folder holds
the final experiments only.

## What was run

* **Code:** commit `4ed94a073099da13f76bff8db97f132fc604a6ff` (branch `fix/gpu-checkpoint-resume`,
  fork `Daksh906/vae-vs-gan-brain-tumor-detection`) for all training and per-run evaluation.
  `summary_seeds.*`, `model_comparisons.csv` and the three top-level figures were then regenerated locally with
  `scripts/aggregate_seeds.py` from the commit that adds this folder. That commit only labels raw and
  Bonferroni-adjusted p-values and explains seed SD vs. bootstrap CI. Every number in `summary_seeds.csv` and
  `model_comparisons.csv` is identical to the Kaggle output, which is kept in `kaggle_original/`
  (`model_comparisons.csv` only gains the `p_bonferroni` column).
* **Data:** the same preprocessed slices and fixed split as midway (`splits.json`, SHA-256 checked in every job):
  IXI train/val/test 462/58/58 subjects, MSD validation 48 and test 436 subjects (25,288 test slices).
  The five splits are pairwise disjoint.
* **Hardware:** Kaggle notebooks on an NVIDIA T4, PyTorch 2.11.0+cu130. Private notebooks
  `dk0009/brainad-train-{ae,vae,fanogan}-s{42,43,44}` and `dk0009/brainad-eval-final` (version 1 of each).
  Each run trained in one session from scratch.
* **Training seeds:** 42, 43, 44 (initialisation, shuffling, noise; the data split is fixed).

| | AE | VAE | f-AnoGAN |
|---|---|---|---|
| Image size | 128 | 128 | 128 |
| Latent dim / base channels | 128 / 32 | 128 / 32, β = 1 | 128 / 32 |
| Training | 100 epochs, Adam lr 2e-4 | 100 epochs, Adam lr 2e-4 | WGAN-GP 100 epochs (lr 1e-4, β = (0, 0.9), n_critic 5, GP weight 10), then izi_f encoder 50 epochs (κ = 1) |
| Batch size, augmentation | 64, horizontal flip | 64, horizontal flip | 64, horizontal flip |
| Checkpoint kept | lowest healthy validation MSE (IXI val) | same | same (encoder stage) |

Anomaly maps (all models): positive residual max(x − x̂, 0) (the `abs` residual is reported too), Gaussian
smoothing σ = 1 px, brain mask eroded by 2 px, slice score = mean of the top 1% of in-brain values. These are fixed
settings, not tuned. Intensity baseline: the same pipeline on the image intensity itself (no training).

**Threshold:** for each run, the pixel threshold maximising Dice on the MSD validation split (48 subjects) only.
It is then applied unchanged to MSD test and to IXI test (healthy false-positive rate).

## Checkpoints used (best `model.pt` of each run)

| Run | Seed | Best epoch | Healthy val MSE | Training started (UTC) | Session (min) | `model.pt` SHA-256 |
|---|---|---|---|---|---|---|
| `ae_128_s42` | 42 | 45 | 0.002774 | 2026-11-30 06:23 | 53 | `0e8110ad6064db330387278d4aa6f0b07ff169658c37a2c920460ca41f5c6922` |
| `ae_128_s43` | 43 | 39 | 0.002769 | 2026-12-01 03:00 | 52 | `ae19adcc5dc4d4f1f87ecc0c63283b4b91c0effd9ebefb387adf98b2fea29930` |
| `ae_128_s44` | 44 | 34 | 0.002771 | 2026-12-01 04:05 | 50 | `3ca63c934db81a03633280bf21abd468908102259eff9d38f01e1f0d3908d834` |
| `vae_128_s42` | 42 | 97 | 0.004546 | 2026-11-30 06:23 | 50 | `e8379fe85ab6a9c4f838705ad1968ffe27465a3cf9312cd738eb06d1c7fbdc4b` |
| `vae_128_s43` | 43 | 99 | 0.004542 | 2026-12-01 02:59 | 52 | `63a29a60aa6b60f85d9b9fd45d5ac88827878c4ffeb7b10e1691574ca89173a9` |
| `vae_128_s44` | 44 | 100 | 0.004543 | 2026-12-01 04:05 | 53 | `1c0cd4eabaabe16b6ac1b53400b855496350792c8d54afeb465d4569dc00547a` |
| `fanogan_128_s42` | 42 | 47 (encoder) | 0.006775 | 2026-11-30 17:34 | 167 | `3cab6c14d1c11c1520d6fad0cb6a890776d6249566d15c0db6f305fd24d3ec53` |
| `fanogan_128_s43` | 43 | 47 (encoder) | 0.006572 | 2026-11-30 20:56 | 172 | `6403628bc0324cf6b1369c2b110eb1abf7a60a24f58116aa3b9313aeb0e4decf` |
| `fanogan_128_s44` | 44 | 44 (encoder) | 0.006613 | 2026-11-30 20:57 | 173 | `50702cafb0eb3a36b8e566f73143661ca7586f7e679ff67710a9635689e873f0` |

The checkpoints themselves are not in git (about 42 MB each). The evaluation recorded each fingerprint in
`<run>/provenance.json`, and it matches the checkpoint downloaded from the training job.

## Files

* `<run>/metrics.json`: all metrics for both residual types (threshold, validation Dice, test Dice, AUROC/AUPRC,
  slice AUROC, healthy FPR).
* `<run>/per_subject.csv`: Dice per MSD test subject (main residual).
* `<run>/examples.png` and `<run>/examples.npz`: example maps.
* `<run>/history.json`: training curve.
* `<run>/provenance.json`: checkpoint fingerprint and commit.
* `summary_seeds.md`, `summary_seeds.csv`: all metrics as mean ± seed SD, both residuals; per-seed values in the CSV.
* `model_comparisons.csv`: paired tests (raw and Bonferroni-adjusted p).
* Figures:
  * `metrics_bar_seeds.png`: error bars = seed SD.
  * `comparison.png`: example panel, seed 42 of each model.
  * `training_curves.png`.
* `kaggle_original/`: the summary files and job report (`report.json`: checks, timings, peak RAM) exactly as the
  Kaggle evaluation wrote them.

## Main results (positive residual)

| Model | Subject Dice, mean ± seed SD | 95% CI (subject bootstrap) | Global Dice | Pixel AUROC | Pixel AUPRC | Healthy pixel FPR |
|---|---|---|---|---|---|---|
| Intensity baseline (n = 1) | 0.371 | [0.350, 0.393] | 0.402 | 0.837 | 0.308 | 6.42% |
| AE | 0.320 ± 0.011 | [0.308, 0.331] | 0.345 ± 0.012 | 0.731 ± 0.009 | 0.295 ± 0.014 | 7.44% ± 0.97% |
| VAE | 0.455 ± 0.010 | [0.437, 0.472] | 0.496 ± 0.012 | 0.847 ± 0.006 | 0.472 ± 0.023 | 5.32% ± 0.08% |
| f-AnoGAN | 0.418 ± 0.010 | [0.402, 0.434] | 0.450 ± 0.013 | 0.812 ± 0.008 | 0.406 ± 0.019 | 4.25% ± 1.05% |

### Two different kinds of uncertainty

* **Seed SD** (± values): the sample standard deviation (ddof = 1) of each metric over the 3 training seeds. It
  measures sensitivity to random initialisation and data order, on a fixed test set. With n = 3 it is itself a
  rough estimate. The baseline has no seed SD because it is not trained.
* **Subject-bootstrap 95% CI**: each subject's Dice is first averaged over the 3 seeds; the interval is a
  percentile bootstrap (10,000 resamples) of the mean over the 436 test subjects. It measures uncertainty from
  which patients are in the test set, and ignores seed variation.

  The four intervals are pairwise disjoint. The closest pair is baseline (upper 0.393) vs. f-AnoGAN (lower 0.402),
  a gap of 0.009. Disjoint marginal intervals are not the comparison test: the subjects are shared, so models are
  compared with the paired tests below.

### Paired comparisons

Two-sided Wilcoxon signed-rank tests on seed-averaged per-subject Dice (436 subjects). Raw p is the unadjusted
p-value from `scipy.stats.wilcoxon`; Bonferroni-adjusted p = min(1, 6 × raw p) for the 6 pairwise comparisons.
All six adjusted p-values are below 0.05 (largest 3.1e-10). The tests treat subjects as independent and the seed
average as fixed, so they do not include seed-to-seed variation.

| Comparison (A vs. B) | Mean Dice difference | A better in | Raw p | Bonferroni-adjusted p |
|---|---|---|---|---|
| VAE vs. f-AnoGAN | +0.037 | 70% | 1.5e-26 | 8.8e-26 |
| f-AnoGAN vs. baseline | +0.047 | 72% | 2.1e-16 | 1.3e-15 |
| Baseline vs. AE | +0.051 | 62% | 5.1e-11 | 3.1e-10 |

The full table is in `summary_seeds.md`.

## Comparison with the midway results

| Subject Dice (positive residual) | Midway: 64×64, seed 42 | Final: 128×128, seeds 42-44 | Change |
|---|---|---|---|
| Intensity baseline | 0.394 | 0.371 | −0.023 |
| AE | 0.380 | 0.320 ± 0.011 | −0.060 |
| VAE | 0.514 | 0.455 ± 0.010 | −0.059 |
| f-AnoGAN | 0.474 | 0.418 ± 0.010 | −0.056 |

Healthy pixel FPR rose for every trained model (VAE 1.21% → 5.32%, f-AnoGAN 1.31% → 4.25%, AE 4.01% → 7.44%;
baseline 4.52% → 6.42%). The ranking VAE > f-AnoGAN > baseline > AE is the same as at midway.

The two settings differ in more than one way, so the size of each effect cannot be separated:

* **Resolution:** 64×64 → 128×128.
* **Training length:** AE/VAE 40 → 100 epochs; f-AnoGAN 60 + 30 → 100 + 50 epochs.
* **Seeds:** the midway numbers are one seed (42), the final numbers average three.

**Possible explanations (untested hypotheses; no experiment here isolates any of them):**

1. The anomaly-map settings are in pixels (σ = 1 px smoothing, 2 px mask erosion), so at 128×128 they cover half
   the physical extent they did at 64×64. Noisier maps and a thinner edge margin could raise false positives. The
   untrained baseline also dropped (−0.023 Dice, +1.9 points FPR), which fits a resolution-related cause outside
   the models. It does not prove one.
2. At 128×128 the models reconstruct finer detail. Sharper reconstructions may also reproduce more of the tumour,
   lowering its residual. The AE has the lowest healthy reconstruction error but the worst detection, which is
   consistent with this.
3. Longer training could let the models reconstruct anomalous inputs better. The best checkpoint is chosen by
   healthy validation MSE, not by detection, so this would not be corrected by checkpoint selection.

Testing these would need, for example, 128×128 runs with matched epochs, or σ/erosion scaled to 2 px / 4 px and
chosen on the validation split only. None of these experiments has been run.

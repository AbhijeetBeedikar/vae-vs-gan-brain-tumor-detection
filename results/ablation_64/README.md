# Post-processing ablation and threshold diagnostic

Written by `scripts/postprocess_ablation.py` from the seed-42 midway checkpoints (runs/ae_64, runs/vae_64, runs/fanogan_64 + intensity baseline).

* `postprocess.csv`: one row per model and anomaly-map setting. Each setting changes one of residual / sigma / erosion away from the main setting (positive, 1 px, 2 px); the threshold is re-chosen on MSD validation every time.
* `threshold.csv`: main setting, test Dice with the validation threshold scaled by 0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0; the `oracle` row is the threshold that maximises global Dice on MSD test itself (for diagnosis only, never used for reported results).

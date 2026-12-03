"""Post-processing ablation and threshold diagnostic for trained models.

Re-scores already trained models (no retraining) while varying one
anomaly-map setting at a time around the main setting
(positive residual, Gaussian sigma = 1 px, mask erosion = 2 px):

    residual   positive | abs
    sigma      0 | 1 | 2 pixels
    erosion    0 | 2 | 4 pixels

For every setting the threshold is chosen again on the MSD validation split
only, exactly as in the main evaluation, and then applied to MSD test (subject
and global Dice) and to healthy IXI test (false-positive rate).

Threshold diagnostic (main setting): test Dice when the validation threshold is
scaled by 0.5-2x, and the "oracle" threshold that would maximise Dice on the
test set itself, to show how well the validation-chosen threshold transfers.

Usage (64x64 midway checkpoints in runs/):
    python scripts/postprocess_ablation.py --runs runs/ae_64 runs/vae_64 runs/fanogan_64 --baseline \
        --out results/ablation_64

Writes <out>/postprocess.csv, <out>/threshold.csv and <out>/README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brainad.anomaly import anomaly_maps  # noqa: E402
from brainad.config import load_config  # noqa: E402
from brainad.data import load_split  # noqa: E402
from brainad.evaluate import IntensityBaseline  # noqa: E402
from brainad.metrics import best_dice_threshold, dice  # noqa: E402
from brainad.train import load_trained, reconstruct_all  # noqa: E402

MAIN = {"residual": "positive", "sigma": 1.0, "erosion": 2}
VARIANTS = [MAIN] + [dict(MAIN, residual="abs")] + [dict(MAIN, sigma=s) for s in (0.0, 2.0)] \
    + [dict(MAIN, erosion=e) for e in (0, 4)]
SCALES = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0)


def subject_dice(pred: torch.Tensor, label: torch.Tensor, subject: np.ndarray) -> float:
    """Mean Dice over test subjects that have tumour pixels inside the evaluation mask."""
    vals = []
    for s in np.unique(subject):
        sel = torch.from_numpy(subject == s)
        if label[sel].any():
            vals.append(dice(pred[sel].numpy(), label[sel].numpy()))
    return float(np.mean(vals))


def score(sets, recons, v) -> tuple[dict, dict]:
    """Metrics for one post-processing variant, plus what the threshold diagnostic needs."""
    vm, vmask = anomaly_maps(sets["msd_val"].image, recons["msd_val"], sets["msd_val"].brain,
                             v["residual"], v["sigma"], v["erosion"])
    inside = vmask.numpy()
    tau, val_dice = best_dice_threshold(vm.numpy()[inside], sets["msd_val"].label.numpy()[inside])

    test = sets["msd_test"]
    tm, tmask = anomaly_maps(test.image, recons["msd_test"], test.brain, v["residual"], v["sigma"], v["erosion"])
    label = test.label.bool() & tmask
    pred = (tm >= tau) & tmask

    hm, hmask = anomaly_maps(sets["ixi_test"].image, recons["ixi_test"], sets["ixi_test"].brain,
                             v["residual"], v["sigma"], v["erosion"])
    h_pred = (hm >= tau) & hmask
    metrics = {"threshold": tau, "val_dice": val_dice,
               "dice_subject": subject_dice(pred, label, test.subject),
               "dice_global": dice(pred.numpy(), label.numpy()),
               "healthy_fpr": float(h_pred.numpy()[hmask.numpy()].mean())}
    return metrics, {"tau": tau, "test_map": tm, "test_mask": tmask, "label": label, "subject": test.subject}


def threshold_rows(name, d) -> list[dict]:
    rows = []
    for k in SCALES:
        pred = (d["test_map"] >= k * d["tau"]) & d["test_mask"]
        rows.append({"model": name, "scale": k, "threshold": k * d["tau"],
                     "dice_subject": subject_dice(pred, d["label"], d["subject"]),
                     "dice_global": dice(pred.numpy(), d["label"].numpy())})
    inside = d["test_mask"].numpy()
    tau_oracle, dice_oracle = best_dice_threshold(d["test_map"].numpy()[inside], d["label"].numpy()[inside])
    rows.append({"model": name, "scale": "oracle", "threshold": tau_oracle,
                 "dice_subject": float("nan"), "dice_global": dice_oracle})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--baseline", action="store_true", help="also score the intensity baseline")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    models = []
    if args.baseline:
        models.append(("intensity", IntensityBaseline(), load_config(args.config)))
    for r in args.runs:
        m, cfg = load_trained(r, device="cpu")
        models.append((cfg["model"]["name"], m, cfg))

    pp_rows, th_rows, sets, size = [], [], None, None
    for name, model, cfg in models:
        if sets is None or cfg["data"]["image_size"] != size:
            size = cfg["data"]["image_size"]
            sets = {s: load_split(cfg, s) for s in ("ixi_test", "msd_val", "msd_test")}
        recons = {s: reconstruct_all(model, d.image, device="cpu") for s, d in sets.items()}
        for v in VARIANTS:
            metrics, diag = score(sets, recons, v)
            row = {"model": name, "image_size": size, **v, **metrics}
            pp_rows.append(row)
            print("  ".join(f"{k}={x:.4g}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()), flush=True)
            if v == MAIN:
                th_rows += threshold_rows(name, diag)
            del diag

    for fname, rows in (("postprocess.csv", pp_rows), ("threshold.csv", th_rows)):
        with open(out / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / "README.md").write_text(
        "# Post-processing ablation and threshold diagnostic\n\n"
        "Written by `scripts/postprocess_ablation.py` from the seed-42 midway checkpoints "
        f"({', '.join(args.runs) or 'none'}{' + intensity baseline' if args.baseline else ''}).\n\n"
        "* `postprocess.csv`: one row per model and anomaly-map setting. Each setting changes one of "
        "residual / sigma / erosion away from the main setting (positive, 1 px, 2 px); the threshold is "
        "re-chosen on MSD validation every time.\n"
        "* `threshold.csv`: main setting, test Dice with the validation threshold scaled by "
        f"{', '.join(map(str, SCALES))}; the `oracle` row is the threshold that maximises global Dice on "
        "MSD test itself (for diagnosis only, never used for reported results).\n", encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()

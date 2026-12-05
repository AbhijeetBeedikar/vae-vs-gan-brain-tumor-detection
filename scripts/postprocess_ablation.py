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

Uncertainty: every setting also gets a 95% subject-bootstrap interval for
subject Dice (10,000 resamples, as in aggregate_seeds.py) and a paired
Wilcoxon test against the main setting on the same subjects (Bonferroni over
the five changed settings of each model).

Writes <out>/postprocess.csv, <out>/threshold.csv, <out>/per_subject.csv,
<out>/pr_curves.npz and <out>/README.md.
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
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

MAIN = {"residual": "positive", "sigma": 1.0, "erosion": 2}
VARIANTS = [MAIN] + [dict(MAIN, residual="abs")] + [dict(MAIN, sigma=s) for s in (0.0, 2.0)] \
    + [dict(MAIN, erosion=e) for e in (0, 4)]
SCALES = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0)


def per_subject_dice(pred: torch.Tensor, label: torch.Tensor, subject: np.ndarray) -> dict:
    """Dice of every test subject that has tumour pixels inside the evaluation mask."""
    out = {}
    for s in np.unique(subject):
        sel = torch.from_numpy(subject == s)
        if label[sel].any():
            out[str(s)] = dice(pred[sel].numpy(), label[sel].numpy())
    return out


def subject_dice(pred: torch.Tensor, label: torch.Tensor, subject: np.ndarray) -> float:
    """Mean Dice over test subjects that have tumour pixels inside the evaluation mask."""
    return float(np.mean(list(per_subject_dice(pred, label, subject).values())))


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean, resampling subjects."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pr_curve(scores: np.ndarray, labels: np.ndarray, n_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Pixel precision-recall curve, thinned to about n_points points for plotting."""
    prec, rec, _ = precision_recall_curve(labels, scores)
    idx = np.unique(np.linspace(0, len(rec) - 1, n_points).astype(int))
    return prec[idx], rec[idx]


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
    per_subj = per_subject_dice(pred, label, test.subject)
    vals = np.array(list(per_subj.values()))
    lo, hi = bootstrap_ci(vals)
    metrics = {"threshold": tau, "val_dice": val_dice,
               "dice_subject": float(vals.mean()), "ci_low": lo, "ci_high": hi,
               "dice_global": dice(pred.numpy(), label.numpy()),
               "healthy_fpr": float(h_pred.numpy()[hmask.numpy()].mean())}
    return metrics, {"per_subject": per_subj, "tau": tau, "test_map": tm, "test_mask": tmask, "label": label, "subject": test.subject}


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
    subj_rows, curves = [], {}
    for name, model, cfg in models:
        if sets is None or cfg["data"]["image_size"] != size:
            size = cfg["data"]["image_size"]
            sets = {s: load_split(cfg, s) for s in ("ixi_test", "msd_val", "msd_test")}
        recons = {s: reconstruct_all(model, d.image, device="cpu") for s, d in sets.items()}
        main_subj = None
        for i, v in enumerate(VARIANTS):
            metrics, diag = score(sets, recons, v)
            subj = diag["per_subject"]
            if v == MAIN:
                main_subj = subj
                metrics.update(diff_vs_main=0.0, p_vs_main=float("nan"), p_bonferroni=float("nan"))
            else:
                keys = sorted(main_subj)
                a, b = np.array([subj[k] for k in keys]), np.array([main_subj[k] for k in keys])
                p = float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
                metrics.update(diff_vs_main=float((a - b).mean()), p_vs_main=p,
                               p_bonferroni=min(1.0, p * (len(VARIANTS) - 1)))
            subj_rows += [{"model": name, "setting": i, "subject": k, "dice": d} for k, d in subj.items()]
            row = {"model": name, "image_size": size, **v, **metrics}
            pp_rows.append(row)
            print("  ".join(f"{k}={x:.4g}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()), flush=True)
            if v == MAIN:
                th_rows += threshold_rows(name, diag)
                inside = diag["test_mask"].numpy()
                curves[name] = pr_curve(diag["test_map"].numpy()[inside], diag["label"].numpy()[inside])
            del diag

    np.savez(out / "pr_curves.npz", **{f"{m}_{k}": c[j] for m, c in curves.items()
                                        for j, k in enumerate(("precision", "recall"))})
    for fname, rows in (("postprocess.csv", pp_rows), ("threshold.csv", th_rows), ("per_subject.csv", subj_rows)):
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
        "re-chosen on MSD validation every time. `ci_low`/`ci_high` are a 95% subject-bootstrap interval "
        "(10,000 resamples); `diff_vs_main`, `p_vs_main` and `p_bonferroni` compare each setting with the "
        "main setting on the same subjects (paired Wilcoxon, Bonferroni over the five changed settings).\n"
        "* `per_subject.csv`: subject Dice for every model and setting (`setting` indexes the rows of "
        "`postprocess.csv` within each model, 0 = main).\n"
        "* `pr_curves.npz`: pixel precision-recall curves on MSD test at the main setting, thinned for "
        "plotting.\n"
        "* `threshold.csv`: main setting, test Dice with the validation threshold scaled by "
        f"{', '.join(map(str, SCALES))}; the `oracle` row is the threshold that maximises global Dice on "
        "MSD test itself (for diagnosis only, never used for reported results).\n", encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()

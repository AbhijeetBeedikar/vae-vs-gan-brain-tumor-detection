"""Combine results from several training seeds into one summary.

Each trained run is first evaluated on its own (scripts/evaluate.py), which
writes <results-dir>/<run name>/metrics.json and per_subject.csv, where the
run name looks like ``vae_128_s43`` (model, image size, seed). This script
groups those folders by model and reports:

1. every metric as mean ± standard deviation **across seeds** (seed-to-seed
   variability, i.e. how much the result depends on the random initialisation),
2. subject-level Dice averaged over seeds, with a bootstrap 95% confidence
   interval **over test subjects** (how much it depends on which patients
   happen to be in the test set),
3. paired two-sided Wilcoxon signed-rank tests between models on those
   seed-averaged per-subject Dice values (the same 436 test subjects for every
   model): the raw p-value of each test and its Bonferroni-adjusted value
   min(1, k * p) for k pairwise comparisons, and
4. figures: metric bars with seed error bars, an example panel (first seed of
   each model) and, if --runs-dir is given, the training curves of every run.

Usage:
    python scripts/aggregate_seeds.py --results-dir results/final_128 --size 128 \
        [--runs-dir runs]

Outputs (in --results-dir): summary_seeds.md, summary_seeds.csv,
model_comparisons.csv, metrics_bar_seeds.png, comparison.png, training_curves.png.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from brainad.utils import load_json  # noqa: E402
from brainad.visualize import save_comparison_panel, save_training_curves  # noqa: E402

# Metrics reported (key, column title); same as scripts/evaluate.py.
TABLE = [
    ("dice_subject_mean", "Dice (subject mean)"),
    ("dice_global", "Dice (global)"),
    ("pixel_auroc", "Pixel AUROC"),
    ("pixel_auprc", "Pixel AUPRC"),
    ("slice_auroc_msd", "Slice AUROC (MSD)"),
    ("slice_auroc_vs_healthy", "Slice AUROC (vs IXI)"),
    ("healthy_fpr", "Healthy pixel FPR"),
]
PRETTY = {"intensity": "Intensity baseline", "ae": "AE", "vae": "VAE", "fanogan": "f-AnoGAN"}
ORDER = list(PRETTY)  # table order

# Run folder names: "<model>_<size>" or "<model>_<size>_s<seed>".
RUN_NAME = re.compile(r"^(?P<model>[a-z]+)_(?P<size>\d+)(?:_s(?P<seed>\d+))?$")


def find_runs(results_dir: Path, size: int) -> dict[str, list[Path]]:
    """Group evaluated run folders by model: {'vae': [.../vae_128_s42, ...], ...}."""
    groups = defaultdict(list)
    for metrics in sorted(results_dir.glob("*/metrics.json")):
        m = RUN_NAME.match(metrics.parent.name)
        if m and int(m["size"]) == size:
            groups[m["model"]].append(metrics.parent)
    return {k: groups[k] for k in ORDER if k in groups} | {k: v for k, v in groups.items() if k not in ORDER}


def per_subject_dice(run_dirs: list[Path]) -> tuple[list[str], np.ndarray]:
    """Per-subject Dice for each seed -> (subjects, array of shape (n_seeds, n_subjects))."""
    tables = []
    for d in run_dirs:
        with open(d / "per_subject.csv", encoding="utf-8") as f:
            tables.append({r["subject"]: float(r["dice"]) for r in csv.DictReader(f)})
    subjects = sorted(set.intersection(*(set(t) for t in tables)))
    return subjects, np.array([[t[s] for s in subjects] for t in tables])


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean, resampling subjects."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(key: str, mean: float, sd: float | None) -> str:
    """'0.514 ± 0.012', or a percentage for the false-positive rate."""
    scale, unit, digits = (100, "%", 2) if key == "healthy_fpr" else (1, "", 3)
    text = f"{scale * mean:.{digits}f}{unit}"
    return text if sd is None else f"{text} ± {scale * sd:.{digits}f}{unit}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--size", type=int, default=128, help="image size of the runs to combine")
    parser.add_argument("--runs-dir", default=None, help="folder with the run checkpoints, for training curves")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    groups = find_runs(results_dir, args.size)
    if not groups:
        sys.exit(f"No evaluated runs of size {args.size} found in {results_dir}")

    # ---------------- 1. metrics: mean ± sd across seeds ----------------
    lines = [f"# Results over seeds ({args.size}×{args.size})", ""]
    lines.append("Mean ± standard deviation across training seeds (sample sd, ddof = 1): how much a result "
                 "depends on the random initialisation. It says nothing about which test subjects were drawn; "
                 "that is the bootstrap interval below. n = number of seeds (the intensity baseline has no "
                 "training, so n = 1).")
    lines.append("")
    csv_rows = []
    agg = {}  # model -> residual -> key -> (mean, sd)
    for residual in ("positive", "abs"):
        lines.append(f"## Residual: `{residual}`" + (" (main setting)" if residual == "positive" else ""))
        lines.append("")
        lines.append("| Model | n | " + " | ".join(t for _, t in TABLE) + " |")
        lines.append("|---" * (len(TABLE) + 2) + "|")
        for model, dirs in groups.items():
            ms = [load_json(d / "metrics.json")[residual] for d in dirs]
            cells = []
            for key, _ in TABLE:
                vals = np.array([m[key] for m in ms])
                mean, sd = float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else None)
                agg.setdefault(model, {}).setdefault(residual, {})[key] = (mean, sd)
                cells.append(fmt(key, mean, sd))
                csv_rows.append({"model": model, "residual": residual, "metric": key, "n_seeds": len(vals),
                                 "mean": mean, "sd": "" if sd is None else sd,
                                 "per_seed": ";".join(f"{v:.6f}" for v in vals)})
            lines.append(f"| {PRETTY.get(model, model)} | {len(dirs)} | " + " | ".join(cells) + " |")
        lines.append("")

    # ---------------- 2. subject-level Dice with bootstrap CI ----------------
    lines += ["## Subject Dice averaged over seeds, with 95% bootstrap CI over subjects", ""]
    lines += ["Each subject's Dice is first averaged over the seeds; the interval is a 95% percentile bootstrap "
              "of the mean over test subjects (10,000 resamples). It reflects test-subject sampling only, not "
              "seed-to-seed variation. Separate intervals are not a test of a difference between models (the "
              "subjects are shared, so the paired tests below are the comparison).", ""]
    lines += ["| Model | Subject Dice | 95% CI | Subjects with Dice < 0.2 |", "|---|---|---|---|"]
    subject_dice = {}
    for model, dirs in groups.items():
        subjects, dice = per_subject_dice(dirs)
        avg = dice.mean(axis=0)  # average each subject's Dice over seeds
        subject_dice[model] = dict(zip(subjects, avg))
        lo, hi = bootstrap_ci(avg)
        lines.append(f"| {PRETTY.get(model, model)} | {avg.mean():.3f} | [{lo:.3f}, {hi:.3f}] | "
                     f"{100 * (avg < 0.2).mean():.1f}% |")
    lines.append("")

    # ---------------- 3. paired Wilcoxon tests between models ----------------
    lines += ["## Paired comparisons (Wilcoxon signed-rank on seed-averaged subject Dice)", ""]
    n_pairs = len(list(combinations(groups, 2)))
    lines += ["| Comparison (A vs. B) | Mean Dice difference (A − B) | A better in | raw p | "
              "Bonferroni-adjusted p |", "|---|---|---|---|---|"]
    comp_rows = []
    for a, b in combinations(groups, 2):
        common = sorted(set(subject_dice[a]) & set(subject_dice[b]))
        da = np.array([subject_dice[a][s] for s in common])
        db = np.array([subject_dice[b][s] for s in common])
        diff = da - db
        p = float(wilcoxon(da, db).pvalue) if np.any(diff != 0) else 1.0
        p_adj = min(1.0, n_pairs * p)
        row = {"a": a, "b": b, "n_subjects": len(common), "mean_diff": float(diff.mean()),
               "a_better_fraction": float((diff > 0).mean()), "p_value": p, "p_bonferroni": p_adj}
        comp_rows.append(row)
        lines.append(f"| {PRETTY.get(a, a)} vs. {PRETTY.get(b, b)} | {diff.mean():+.3f} | "
                     f"{100 * row['a_better_fraction']:.0f}% of {len(common)} subjects | {p:.2g} | {p_adj:.2g} |")
    lines.append("")
    if len(comp_rows) > 1:
        k = len(comp_rows)
        lines.append(f"Raw p = two-sided Wilcoxon signed-rank p-value of each test, unadjusted (`p_value` in "
                     f"model_comparisons.csv). Bonferroni-adjusted p = min(1, {k} × raw p) for the {k} pairwise "
                     f"comparisons (`p_bonferroni`); comparing it with 0.05 is the same as comparing the raw p "
                     f"with 0.05 / {k} ≈ {0.05 / k:.4f}. The tests treat subjects as independent and the seed "
                     f"average as fixed; they do not account for seed-to-seed variation.")

    (results_dir / "summary_seeds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(results_dir / "summary_seeds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    with open(results_dir / "model_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0]) if comp_rows else ["a"])
        writer.writeheader()
        writer.writerows(comp_rows)

    # ---------------- 4. figures ----------------
    # Bars = mean over seeds, error bars = sd over seeds (main residual).
    keys = [k for k, _ in TABLE if k != "healthy_fpr"]
    fig, ax = plt.subplots(figsize=(1.6 * len(keys) + 2, 3.6))
    width = 0.8 / len(groups)
    for i, model in enumerate(groups):
        means = [agg[model]["positive"][k][0] for k in keys]
        sds = [agg[model]["positive"][k][1] or 0.0 for k in keys]
        ax.bar(np.arange(len(keys)) + (i - (len(groups) - 1) / 2) * width, means, width, yerr=sds,
               capsize=2, label=PRETTY.get(model, model))
    ax.set_xticks(np.arange(len(keys)), [t for k, t in TABLE if k != "healthy_fpr"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=len(groups), loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(results_dir / "metrics_bar_seeds.png", dpi=150)
    plt.close(fig)

    # Example panel from the first seed of each model (all models use the same slices).
    examples = {PRETTY.get(m, m): dict(np.load(dirs[0] / "examples.npz")) for m, dirs in groups.items()}
    save_comparison_panel(examples, results_dir / "comparison.png")

    if args.runs_dir:  # one validation curve per trained run
        histories = {}
        for model, dirs in groups.items():
            for d in dirs:
                hist = Path(args.runs_dir) / d.name / "history.json"
                if hist.exists():
                    histories[d.name] = load_json(hist)
        if histories:
            save_training_curves(histories, results_dir / "training_curves.png")

    # The tables contain ±, × and ≈; avoid a crash on consoles that cannot show them (Windows cp1252).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print("\n".join(lines))
    print(f"\nWritten to {results_dir}")


if __name__ == "__main__":
    main()

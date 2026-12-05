"""Make the figures used in the final report (report/figures/final_*.pdf).

Everything is read from the committed results/final_128/ folder (128x128,
training seeds 42-44), so this runs without the datasets or the checkpoints:

    python report/make_final_figures.py

Figures:
    final_examples.pdf  test slices with each model's reconstruction and anomaly map (seed 42)
    final_curves.pdf    healthy validation error during training (mean over seeds), plus the
                        f-AnoGAN Wasserstein estimate for each seed
    final_size.pdf      seed-averaged Dice per subject, grouped by tumour size
    final_paired.pdf    per-subject Dice, VAE vs. f-AnoGAN (seed-averaged)
    final_ecdf.pdf      cumulative distribution of seed-averaged subject Dice
    final_diag.pdf      healthy reconstruction error vs. subject Dice for every run, plus
                        64x64 pixel precision-recall curves (from results/ablation_64)
    final_ablation.pdf  post-processing ablation with 95% bootstrap intervals (64x64)

It also prints the numbers that the report text quotes for these analyses.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final_128"
OUT = Path(__file__).resolve().parent / "figures"

SEEDS = (42, 43, 44)
MODELS = {"intensity": "Intensity", "ae": "AE", "vae": "VAE", "fanogan": "f-AnoGAN"}
COLORS = {"Intensity": "#8c8c8c", "AE": "#1f77b4", "VAE": "#ff7f0e", "f-AnoGAN": "#2ca02c"}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False})


def run_dirs(key: str) -> list[Path]:
    """The result folders of one model: one per seed (the untrained baseline has one)."""
    if key == "intensity":
        return [RESULTS / "intensity_128"]
    return [RESULTS / f"{key}_128_s{s}" for s in SEEDS]


def examples_figure(rows=(2, 1, 4, 5)) -> None:
    """Full-width panel: input + truth, then reconstruction / anomaly map per model (seed 42).

    Green = expert tumour outline, cyan = prediction at the validation-chosen threshold.
    """
    ex = {name: dict(np.load(run_dirs(key)[0] / "examples.npz")) for key, name in MODELS.items()}
    cols = [("input + truth", "Intensity", None), ("Intensity: map", "Intensity", "map")]
    for name in ("AE", "VAE", "f-AnoGAN"):
        cols += [(f"{name}: recon", name, "recon"), (f"{name}: map", name, "map")]

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(6.9, 0.9 * len(rows) + 0.15))
    for r, i in enumerate(rows):
        for c, (title, name, kind) in enumerate(cols):
            ax = axes[r, c]
            e = ex[name]
            if kind is None:
                ax.imshow(e["image"][i], cmap="gray", vmin=0, vmax=1)
                ax.contour(e["label"][i], levels=[0.5], colors="lime", linewidths=0.6)
            elif kind == "recon":
                ax.imshow(e["recon"][i], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(e["map"][i], cmap="inferno", vmin=0, vmax=np.percentile(e["map"], 99.9))
                ax.contour(e["pred"][i], levels=[0.5], colors="cyan", linewidths=0.5)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=6.5)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.005, wspace=0.03, hspace=0.03)
    fig.savefig(OUT / "final_examples.pdf")
    plt.close(fig)


def curves_figure() -> None:
    """Left: healthy validation MSE per epoch (mean over seeds, band = min-max).
    Right: the f-AnoGAN critic's Wasserstein estimate for each seed."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.3, 1.45))
    for key in ("ae", "vae", "fanogan"):
        name = MODELS[key]
        curves = []
        for d in run_dirs(key):
            h = json.loads((d / "history.json").read_text())
            val = [e for e in h if "val_mse" in e]  # f-AnoGAN: only the encoder stage has val_mse
            curves.append([e["val_mse"] for e in val])
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves])
        x = np.arange(1, n + 1)
        a1.plot(x, arr.mean(0), color=COLORS[name], label=name, lw=1)
        a1.fill_between(x, arr.min(0), arr.max(0), color=COLORS[name], alpha=0.25, lw=0)
        best = [float(np.min(c)) for c in curves]
        print(f"{name:9s} best healthy val MSE per seed: " + ", ".join(f"{b:.5f}" for b in best))
    a1.set_yscale("log")
    a1.set_xlabel("epoch (f-AnoGAN: encoder stage)")
    a1.set_ylabel("healthy val. MSE")
    a1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.92))

    for s, d in zip(SEEDS, run_dirs("fanogan")):
        gan = [e for e in json.loads((d / "history.json").read_text()) if e.get("stage") == "gan"]
        w = [e["wasserstein"] for e in gan]
        a2.plot([e["epoch"] for e in gan], w, color=COLORS["f-AnoGAN"], lw=0.8,
                alpha=0.5 + 0.25 * SEEDS.index(s) / 2, label=f"seed {s}")
        print(f"f-AnoGAN seed {s}: Wasserstein {w[0]:.1f} -> {w[-1]:.2f}")
    a2.set_xlabel("GAN epoch")
    a2.set_ylabel("Wasserstein estimate")
    a2.set_yscale("log")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "final_curves.pdf")
    plt.close(fig)


def seed_averaged_dice() -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Per-subject Dice averaged over seeds, plus each subject's tumour size."""
    per, size = {}, {}
    for key, name in MODELS.items():
        seeds = []
        for d in run_dirs(key):
            with open(d / "per_subject.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            seeds.append({r["subject"]: float(r["dice"]) for r in rows})
            size.update({r["subject"]: int(r["tumour_pixels"]) for r in rows})
        subjects = sorted(seeds[0])
        per[name] = np.array([np.mean([s[x] for s in seeds]) for x in subjects])
    return subjects, np.array([size[x] for x in subjects]), per


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean, resampling subjects (as in aggregate_seeds.py)."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def size_figure(subjects, size, per) -> None:
    """Mean seed-averaged Dice (95% bootstrap interval) in three equal-count groups of tumour size."""
    cuts = np.quantile(size, [1 / 3, 2 / 3])
    group = np.digitize(size, cuts)  # 0 = small, 1 = medium, 2 = large
    labels = ["small", "medium", "large"]
    print(f"tumour-size tertile cut points (128x128 pixels, summed over slices): {cuts.round(0)}")

    fig, ax = plt.subplots(figsize=(3.3, 1.55))
    width = 0.2
    for m, name in enumerate(MODELS.values()):
        dice = per[name]
        means = np.array([dice[group == g].mean() for g in range(3)])
        cis = np.array([bootstrap_ci(dice[group == g]) for g in range(3)])
        x = np.arange(3) + (m - 1.5) * width
        ax.bar(x, means, width, yerr=np.abs(cis.T - means), color=COLORS[name], label=name,
               error_kw={"lw": 0.6, "capsize": 1.5})
        print(f"{name:9s} Dice small/medium/large = " + " / ".join(
            f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, (lo, hi) in zip(means, cis)))
    for g, l in enumerate(labels):  # VAE vs. f-AnoGAN within each size group, Bonferroni over 3 groups
        a, b = per["VAE"][group == g], per["f-AnoGAN"][group == g]
        print(f"VAE - f-AnoGAN, {l}: {np.mean(a - b):+.3f}, VAE better {np.mean(a > b):.0%}, "
              f"p_bonf = {min(1.0, 3 * wilcoxon(a, b).pvalue):.1e}")
    ax.set_xticks(range(3), [f"{l} (n={(group == g).sum()})" for g, l in enumerate(labels)])
    ax.set_ylabel("Dice (subject mean)")
    ax.set_ylim(0, 0.8)
    ax.legend(ncol=4, frameon=False, loc="upper left", columnspacing=0.8, handlelength=1)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "final_size.pdf")
    plt.close(fig)


def paired_figure(subjects, size, per) -> None:
    """Scatter of seed-averaged subject Dice: VAE (x) vs. f-AnoGAN (y), coloured by tumour size."""
    v, g = per["VAE"], per["f-AnoGAN"]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    sc = ax.scatter(v, g, c=np.log10(size), s=4, cmap="viridis", lw=0)
    ax.plot([0, 1], [0, 1], color="0.4", lw=0.6, ls="--")
    ax.set_xlim(0, 0.9), ax.set_ylim(0, 0.9)
    ax.set_xlabel("VAE Dice (subject, mean of 3 seeds)")
    ax.set_ylabel("f-AnoGAN Dice")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("log$_{10}$ tumor pixels", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "final_paired.pdf")
    plt.close(fig)
    print(f"VAE above diagonal: {(v > g).mean():.1%}; corr(VAE, f-AnoGAN) = {np.corrcoef(v, g)[0, 1]:.2f}")
    for name, d in per.items():
        print(f"{name:9s} subjects with Dice < 0.2: {(d < 0.2).mean():.1%}   median Dice {np.median(d):.3f}")


def ecdf_figure(subjects, size, per) -> None:
    """Cumulative distribution of seed-averaged subject Dice: how many patients fall below each score."""
    fig, ax = plt.subplots(figsize=(3.3, 1.5))
    for name, d in per.items():
        x = np.sort(d)
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=COLORS[name], label=name, lw=1)
    ax.axvline(0.2, color="0.5", lw=0.5, ls=":")
    ax.set_xlabel("subject Dice (mean of seeds)")
    ax.set_ylabel("fraction of subjects")
    ax.set_xlim(0, 0.9)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "final_ecdf.pdf")
    plt.close(fig)


ABLATION = ROOT / "results" / "ablation_64"


def diagnostics_figure() -> None:
    """Left: best healthy validation MSE vs. subject Dice for every 128x128 run.
    Right: pixel precision-recall curves on MSD test (64x64 models, main setting)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.3, 1.55))
    for key, name in MODELS.items():
        if key == "intensity":
            continue
        mse, dsc = [], []
        for d in run_dirs(key):
            hist = json.load(open(d / "history.json", encoding="utf-8"))
            mse.append(min(h["val_mse"] for h in hist if "val_mse" in h))
            dsc.append(json.load(open(d / "metrics.json", encoding="utf-8"))["positive"]["dice_subject_mean"])
        a1.scatter(1e3 * np.array(mse), dsc, s=9, color=COLORS[name], label=name, lw=0)
        print(f"{name:9s} healthy val MSE x1e3 = {1e3 * np.mean(mse):.2f}, subject Dice = {np.mean(dsc):.3f}")
    a1.set_xlabel("healthy val. MSE (×10$^{-3}$)")
    a1.set_ylabel("subject Dice")
    a1.set_xlim(2, 7.5), a1.set_ylim(0.28, 0.5)
    a1.legend(frameon=False, loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    curves = np.load(ABLATION / "pr_curves.npz")
    for key, name in MODELS.items():
        a2.plot(curves[f"{key}_recall"], curves[f"{key}_precision"], color=COLORS[name], lw=1)
    a2.set_xlabel("recall")
    a2.set_ylabel("precision (64×64)")
    a2.set_xlim(0, 1), a2.set_ylim(0, 1)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "final_diag.pdf")
    plt.close(fig)


def ablation_figure() -> None:
    """Left: subject Dice for each one-at-a-time post-processing change (64x64 models).
    Right: test Dice when the validation threshold is scaled."""
    pp = list(csv.DictReader(open(ABLATION / "postprocess.csv", encoding="utf-8")))
    th = list(csv.DictReader(open(ABLATION / "threshold.csv", encoding="utf-8")))
    variants = [("positive", "1.0", "2", "main"), ("abs", "1.0", "2", "|residual|"),
                ("positive", "0.0", "2", "σ=0"), ("positive", "2.0", "2", "σ=2"),
                ("positive", "1.0", "0", "erosion 0"), ("positive", "1.0", "4", "erosion 4")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 1.7), gridspec_kw={"width_ratios": [1.6, 1]})
    width = 0.2
    for m, (key, name) in enumerate(MODELS.items()):
        vals, err = [], []
        for res, sig, ero, _ in variants:
            r = [x for x in pp if x["model"] == key and x["residual"] == res
                 and float(x["sigma"]) == float(sig) and int(x["erosion"]) == int(ero)][0]
            vals.append(float(r["dice_subject"]))
            err.append((float(r["dice_subject"]) - float(r["ci_low"]), float(r["ci_high"]) - float(r["dice_subject"])))
        a1.bar(np.arange(len(variants)) + (m - 1.5) * width, vals, width, yerr=np.array(err).T,
               color=COLORS[name], label=name, error_kw={"lw": 0.5, "capsize": 1})
    a1.set_xticks(range(len(variants)), [v[3] for v in variants])
    a1.set_ylabel("subject Dice (64×64)")
    a1.set_ylim(0, 0.6)
    a1.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), columnspacing=0.8, handlelength=1)

    for key, name in MODELS.items():
        rows = [x for x in th if x["model"] == key and x["scale"] != "oracle"]
        a2.plot([float(x["scale"]) for x in rows], [float(x["dice_subject"]) for x in rows],
                marker="o", ms=2, color=COLORS[name], lw=1, label=name)
    a2.set_xscale("log", base=2)
    a2.set_xticks([0.5, 0.67, 1, 1.5, 2], ["0.5", "0.67", "1", "1.5", "2"])
    a2.minorticks_off()
    a2.axvline(1, color="0.5", lw=0.5, ls=":")
    a2.set_xlabel("threshold ÷ validation threshold")
    a2.set_ylabel("subject Dice (64×64)")
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "final_ablation.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    examples_figure()
    curves_figure()
    data = seed_averaged_dice()
    size_figure(*data)
    paired_figure(*data)
    ecdf_figure(*data)
    if (ABLATION / "postprocess.csv").exists():
        ablation_figure()
        diagnostics_figure()
    print(f"figures written to {OUT}")

"""Smoke test: train and evaluate every model end-to-end on tiny synthetic data.

The synthetic "brains" are ellipses with some internal structure; the
"tumours" are bright blobs added to the MSD-like set. This checks that all
pieces (splits, training, anomaly maps, metrics, figures) fit together
without needing the real datasets.
"""

import copy

import numpy as np
import pytest
import torch

from brainad.config import load_config
from brainad.data import load_split
from brainad.evaluate import IntensityBaseline, evaluate_model
from brainad.train import load_trained, train_model


def _fake_dataset(path, n_subjects, prefix, tumours, rng, size=128, slices=6):
    yy, xx = np.mgrid[:size, :size] / size - 0.5
    brain = (xx / 0.38) ** 2 + (yy / 0.45) ** 2 < 1
    images, brains, labels, subj, zs = [], [], [], [], []
    for s in range(n_subjects):
        for z in range(slices):
            img = 0.35 + 0.1 * np.sin(12 * xx + z) * np.cos(9 * yy + s) + rng.normal(0, 0.02, brain.shape)
            lab = np.zeros_like(brain)
            if tumours and z % 2 == 0:
                cx, cy = rng.uniform(-0.15, 0.15, 2)
                lab = ((xx - cx) ** 2 + (yy - cy) ** 2 < 0.08**2) & brain
                img = np.where(lab, 0.9, img)
            images.append(np.clip(img, 0, 1) * brain)
            brains.append(brain)
            labels.append(lab)
            subj.append(s)
            zs.append(z)
    np.savez(path, image=np.array(images, np.float16), brain=np.array(brains), label=np.array(labels),
             subject=np.array(subj, np.int32), z=np.array(zs, np.int16),
             subjects=np.array([f"{prefix}{i:03d}" for i in range(n_subjects)]),
             ncc=np.ones(n_subjects, np.float32))


@pytest.fixture()
def tiny_cfg(tmp_path):
    rng = np.random.default_rng(0)
    processed = tmp_path / "processed"
    processed.mkdir()
    _fake_dataset(processed / "ixi.npz", 20, "IXI", tumours=False, rng=rng)
    _fake_dataset(processed / "msd.npz", 20, "BRATS_", tumours=True, rng=rng)
    return {
        "paths": {"processed_dir": str(processed), "results_dir": str(tmp_path / "results")},
        "training": {"epochs": 1, "gan_epochs": 1, "encoder_epochs": 1, "batch_size": 16, "num_threads": 2},
        "model": {"latent_dim": 16, "base_channels": 8},
        "splits": {"msd_val_fraction": 0.2},
    }


@pytest.mark.parametrize("model_name", ["ae", "vae", "fanogan"])
def test_train_and_evaluate(model_name, tiny_cfg, tmp_path):
    cfg = load_config(f"configs/{model_name}.yaml", tiny_cfg)
    run_dir = tmp_path / "runs" / model_name
    train_model(cfg, load_split(cfg, "ixi_train"), load_split(cfg, "ixi_val"), run_dir)
    assert (run_dir / "model.pt").exists() and (run_dir / "val_reconstructions.png").exists()

    model, saved_cfg = load_trained(run_dir, "cpu")
    results = evaluate_model(model, saved_cfg, model_name, tmp_path / "results" / model_name)
    for residual in ("positive", "abs"):
        m = results[residual]
        assert 0.0 <= m["dice_global"] <= 1.0
        assert 0.0 <= m["pixel_auroc"] <= 1.0
    assert (tmp_path / "results" / model_name / "examples.png").exists()


def test_intensity_baseline_detects_bright_blobs(tiny_cfg, tmp_path):
    cfg = load_config("configs/base.yaml", tiny_cfg)
    results = evaluate_model(IntensityBaseline(), cfg, "intensity", tmp_path / "results" / "intensity")
    # Synthetic tumours are much brighter than the background tissue.
    assert results["positive"]["pixel_auroc"] > 0.95


@pytest.mark.parametrize("model_name", ["vae", "fanogan"])
def test_resume_continues_from_last_epoch(model_name, tiny_cfg, tmp_path):
    """A rerun with more epochs continues from last.pt instead of starting over
    (this is what makes interrupted Colab runs resumable)."""
    from brainad.utils import load_json

    cfg = load_config(f"configs/{model_name}.yaml", tiny_cfg)
    train, val = load_split(cfg, "ixi_train"), load_split(cfg, "ixi_val")
    run_dir = tmp_path / "runs" / model_name
    train_model(cfg, train, val, run_dir)
    assert (run_dir / "last.pt").exists()

    # "Resume" with one more epoch: only the new epoch is trained.
    more = {"training": {"epochs": 2, "encoder_epochs": 2}}
    cfg2 = load_config(f"configs/{model_name}.yaml", {**tiny_cfg, **{"training": {**tiny_cfg["training"], **more["training"]}}})
    train_model(cfg2, train, val, run_dir)
    history = load_json(run_dir / "history.json")
    if model_name == "fanogan":
        assert [(h["stage"], h["epoch"]) for h in history] == [("gan", 1), ("encoder", 1), ("encoder", 2)]
    else:
        assert [h["epoch"] for h in history] == [1, 2]


# ---------------------------------------------------------------------------
# Resuming restores the complete training state
# ---------------------------------------------------------------------------

class _Interrupted(Exception):
    """Stands in for a lost session: raised straight after a checkpoint is written."""


def _interrupt_after(monkeypatch, stage: str, epoch: int) -> None:
    """Make training stop right after last.pt has been saved for (stage, epoch)."""
    import brainad.train as T

    original = T._save_state

    def save_then_stop(run_dir, model, optimizers, gen, **progress):
        original(run_dir, model, optimizers, gen, **progress)
        if (progress.get("stage", "train"), progress["epoch"]) == (stage, epoch):
            raise _Interrupted

    monkeypatch.setattr(T, "_save_state", save_then_stop)


def _record_restored_state(monkeypatch) -> dict:
    """Capture what _load_state actually puts back into the model, optimisers and RNGs."""
    import brainad.train as T

    original = T._load_state
    captured: dict = {}

    def load_and_record(run_dir, model, optimizers, gen):
        state = original(run_dir, model, optimizers, gen)
        if state is not None:
            # Deep copies: state_dict() tensors and the history list keep changing as training continues.
            captured.update(copy.deepcopy(dict(
                model=model.state_dict(),
                optimizers={k: o.state_dict() for k, o in optimizers.items()},
                generator=gen.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                **{k: state[k] for k in ("epoch", "best", "history", "stage", "step") if k in state},
                device=next(model.parameters()).device.type,
            )))
        return state

    monkeypatch.setattr(T, "_load_state", load_and_record)
    return captured


def _assert_same(a, b, where: str = "state", drop=("minutes",)) -> None:
    """Exact recursive equality of nested dicts/lists/tensors (tensors compared on the CPU).

    ``minutes`` (wall-clock time in the history) is the only field allowed to differ.
    """
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor), where
        assert a.dtype == b.dtype and a.shape == b.shape, where
        assert torch.equal(a.detach().cpu(), b.detach().cpu()), where
    elif isinstance(a, dict):
        keys = set(a) - set(drop)
        assert keys == set(b) - set(drop), f"{where}: keys differ: {sorted(keys ^ (set(b) - set(drop)))}"
        for k in keys:
            _assert_same(a[k], b[k], f"{where}.{k}", drop)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{where}[{i}]", drop)
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _checkpoint(run_dir):
    return torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)


def _resume_cfg(model_name, tiny_cfg, epochs: int):
    training = {**tiny_cfg["training"], "epochs": epochs, "gan_epochs": epochs, "encoder_epochs": epochs,
                "num_threads": 1}  # one CPU thread: results are bit-for-bit reproducible
    return load_config(f"configs/{model_name}.yaml", {**tiny_cfg, "training": training})


# (model, stage, epoch after which the "session" is lost). For f-AnoGAN this covers
# resuming inside the GAN stage (and then crossing into the encoder stage) and
# resuming inside the encoder stage.
INTERRUPTIONS = [("ae", "train", 1), ("vae", "train", 1), ("fanogan", "gan", 1), ("fanogan", "encoder", 1)]
STATE_KEYS = ("model", "optimizers", "generator", "torch_rng", "epoch", "best", "history", "stage", "step")


@pytest.mark.parametrize("model_name,stage,epoch", INTERRUPTIONS)
def test_resume_restores_exact_state(model_name, stage, epoch, tiny_cfg, tmp_path, monkeypatch):
    """An interrupted run that is resumed must first restore exactly what last.pt holds
    (weights, optimiser state, all RNG states, epoch/step counters, best score, history)
    and must then end exactly like a run that was never interrupted (CPU, so bit-exact)."""
    import brainad.train as T
    from brainad.utils import load_json

    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    cfg = _resume_cfg(model_name, tiny_cfg, epochs=2)
    train, val = load_split(cfg, "ixi_train"), load_split(cfg, "ixi_val")

    straight = tmp_path / "straight"
    train_model(cfg, train, val, straight)

    resumed = tmp_path / "resumed"
    with monkeypatch.context() as m:
        _interrupt_after(m, stage, epoch)
        with pytest.raises(_Interrupted):
            train_model(cfg, train, val, resumed)
    saved = _checkpoint(resumed)
    assert (saved.get("stage", "train"), saved["epoch"]) == (stage, epoch)
    assert not (resumed / "history.json").exists()  # the run really did stop early

    restored = _record_restored_state(monkeypatch)
    train_model(cfg, train, val, resumed)

    # 1. What was loaded is exactly what was saved.
    for key in STATE_KEYS:
        if key in saved:
            _assert_same(restored[key], saved[key], f"restored.{key}")

    # 2. The resumed run ends exactly like the uninterrupted one.
    _assert_same(load_json(resumed / "history.json"), load_json(straight / "history.json"), "history")
    end_straight, end_resumed = _checkpoint(straight), _checkpoint(resumed)
    for key in STATE_KEYS:
        if key in end_straight:
            _assert_same(end_resumed[key], end_straight[key], f"final.{key}")
    _assert_same(torch.load(resumed / "model.pt", weights_only=False)["state_dict"],
                 torch.load(straight / "model.pt", weights_only=False)["state_dict"], "model.pt")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("model_name,stage,epoch", INTERRUPTIONS)
def test_resume_on_gpu(model_name, stage, epoch, tiny_cfg, tmp_path, monkeypatch):
    """Regression test: resuming on a GPU failed with "RNG state must be a torch.ByteTensor"
    because last.pt was loaded with map_location="cuda". The resumed run must restore the
    saved state exactly (including the CUDA RNG) and then train to the end. GPU kernels are
    not bit-for-bit deterministic, so the final weights are only checked to be finite."""
    import math
    from brainad.utils import load_json

    cfg = _resume_cfg(model_name, tiny_cfg, epochs=2)
    train, val = load_split(cfg, "ixi_train"), load_split(cfg, "ixi_val")
    run_dir = tmp_path / "run"
    with monkeypatch.context() as m:
        _interrupt_after(m, stage, epoch)
        with pytest.raises(_Interrupted):
            train_model(cfg, train, val, run_dir)
    saved = _checkpoint(run_dir)
    assert saved["cuda_rng"] is not None

    restored = _record_restored_state(monkeypatch)
    train_model(cfg, train, val, run_dir)
    assert restored["device"] == "cuda"
    for key in STATE_KEYS + ("cuda_rng",):
        if key in saved:
            _assert_same(restored[key], saved[key], f"restored.{key}")

    history = load_json(run_dir / "history.json")
    expected = ([("train", 1), ("train", 2)] if model_name != "fanogan"
                else [("gan", 1), ("gan", 2), ("encoder", 1), ("encoder", 2)])
    assert [(h.get("stage", "train"), h["epoch"]) for h in history] == expected
    assert all(math.isfinite(v) for h in history for v in h.values() if isinstance(v, float))
    end = _checkpoint(run_dir)
    assert (end.get("stage", "train"), end["epoch"]) == expected[-1]
    assert all(torch.isfinite(t).all() for t in end["model"].values() if t.is_floating_point())

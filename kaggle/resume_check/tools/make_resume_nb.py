"""Build the Kaggle GPU resume-verification notebook (kaggle/resume_check/).

Usage: python -P kaggle/resume_check/tools/make_resume_nb.py kaggle/resume_check [deadline_minutes]
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "smoke" / "tools"))
from guard import GUARD  # same deadline guard as the smoke test (verified on Kaggle)

out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
DEADLINE_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
FORK_URL = "https://github.com/Daksh906/vae-vs-gan-brain-tumor-detection.git"
FIXED = "4ed94a073099da13f76bff8db97f132fc604a6ff"
OLD = "19b84ec8df6ba4dd0089f80eecbc55473fa8b321"
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(f"""
# brainad: GPU checkpoint-resume verification

Only verifies resuming on a GPU; no full training.

1. **Old code** (`{OLD[:7]}`): an AE run at 128x128 is killed mid-epoch and resumed. Expected to fail with
   `RNG state must be a torch.ByteTensor` (the bug found by the smoke test).
2. **Fixed code** (`{FIXED[:7]}`, from the fork `Daksh906/vae-vs-gan-brain-tumor-detection`):
   * the resume tests in `tests/test_pipeline.py`, including the GPU regression tests, which must run (not skip) here;
   * AE, VAE and f-AnoGAN at 128x128 on the real data: killed (SIGKILL) part-way through the epoch after a checkpoint,
     then resumed. At the moment of resuming, the restored weights, optimiser state, all RNG states (shuffling,
     torch, CUDA) and epoch/step counters, best score and history are compared **exactly** with `last.pt`; then
     training must continue to the target epoch with finite losses.

Outputs: `/kaggle/working/resume_check/` (report.json, logs, small verification JSONs). Checkpoints stay in `/tmp`.
The notebook stops its own work at DEADLINE_MIN = {DEADLINE_MIN:g} min and always finishes normally.
""")

code(f"""
import time
from pathlib import Path
T0 = time.time()
DEADLINE_MIN = {DEADLINE_MIN!r}
FORK_URL = {FORK_URL!r}
FIXED = {FIXED!r}
OLD = {OLD!r}
OUT = Path("/kaggle/working/resume_check"); LOGS = OUT / "logs"; VERIFY = OUT / "verify"
for d in (LOGS, VERIFY):
    d.mkdir(parents=True, exist_ok=True)
CLONE, FIXED_DIR, OLD_DIR, RUNS = Path("/tmp/fork"), Path("/tmp/fixed"), Path("/tmp/old"), Path("/tmp/runs")
SIZE, SEED = 128, 42
report = {{"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "deadline_min": DEADLINE_MIN,
          "fixed_commit": FIXED, "old_commit": OLD, "checks": {{}}, "timings_s": {{}}}}
READY = {{"cuda": False, "data": False, "code": False}}
""")

md("## Deadline guard (identical to the smoke test)")
code(GUARD)
code(r"""
import re, shutil
import numpy as np
def check(name, ok, detail=""):
    report["checks"][name] = {"ok": bool(ok), "detail": str(detail)[:500]}
    save_report()
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    return ok
def need(*keys):
    missing = [k for k in keys if not READY[k]]
    if missing:
        raise Skip(f"prerequisite failed: {missing}")
""")

md("## 1. GPU")
code(r"""
import torch, psutil
with stage("environment"):
    report["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                     "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "cpu_count": os.cpu_count()}
    print(json.dumps(report["env"], indent=2))
    READY["cuda"] = check("cuda_available", torch.cuda.is_available(), torch.__version__)
""")

md("## 2. Dataset (read-only)")
code(r"""
with stage("dataset"):
    hits = sorted(Path("/kaggle/input").rglob("splits.json"))
    if not hits:
        raise RuntimeError("dk0009/brainad-processed is not attached")
    DATA = hits[0].parent
    report["data_dir"] = str(DATA)
    sizes = {f: (DATA / f).stat().st_size for f in ("ixi.npz", "msd.npz")}
    READY["data"] = check("dataset_sizes", sizes == {"ixi.npz": 2197248030, "msd.npz": 1839916098}, sizes)
""")

md("## 3. Code: clone the fork, check out the fixed and the old commit side by side")
code(r"""
with stage("code"):
    subprocess.run(["git", "clone", "--quiet", "--no-single-branch", FORK_URL, str(CLONE)], check=True, timeout=300)
    for commit, d in ((FIXED, FIXED_DIR), (OLD, OLD_DIR)):
        subprocess.run(["git", "-C", str(CLONE), "worktree", "add", "--detach", "--quiet", str(d), commit], check=True)
    heads = {str(d): subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
             for d in (FIXED_DIR, OLD_DIR)}
    ok = check("fixed_commit_checked_out", heads[str(FIXED_DIR)] == FIXED, heads[str(FIXED_DIR)])
    ok &= check("old_commit_checked_out", heads[str(OLD_DIR)] == OLD, heads[str(OLD_DIR)])
    fixed_src = (FIXED_DIR / "src/brainad/train.py").read_text()
    old_src = (OLD_DIR / "src/brainad/train.py").read_text()
    ok &= check("fixed_code_loads_on_cpu", 'torch.load(path, map_location="cpu"' in fixed_src)
    ok &= check("old_code_loads_on_device", "torch.load(path, map_location=device" in old_src)
    READY["code"] = bool(ok)
def env_for(code_dir):
    return dict(os.environ, PYTHONPATH=str(Path(code_dir) / "src"), PYTHONUNBUFFERED="1")
""")

md("## 4. Resume tests from the fixed commit (the GPU regression tests must run here, not skip)")
code(r"""
with stage("pytest resume tests (fixed)"):
    need("cuda", "code")
    log = LOGS / "pytest_resume_fixed.log"
    report["timings_s"]["pytest"] = round(run([sys.executable, "-m", "pytest", "-v", "-rs", "-p", "no:cacheprovider",
                                               "tests/test_pipeline.py", "-k", "resume"], log, cwd=FIXED_DIR,
                                              env=env_for(FIXED_DIR)), 1)
    text = log.read_text()
    gpu = re.findall(r"test_resume_on_gpu\[[^\]]+\] (\w+)", text)
    exact = re.findall(r"test_resume_restores_exact_state\[[^\]]+\] (\w+)", text)
    check("pytest_gpu_regression_tests", len(gpu) == 4 and all(s == "PASSED" for s in gpu), gpu)
    check("pytest_exact_resume_tests", len(exact) == 4 and all(s == "PASSED" for s in exact), exact)
    check("pytest_summary", "failed" not in text.splitlines()[-1] and "error" not in text.splitlines()[-1].lower(),
          text.strip().splitlines()[-1])
""")

md("""
## 5. Real-data kill-and-resume helper

`verify_resume.py` runs `scripts/train.py` unchanged, except that `_load_state` is wrapped: right after the checkpoint
is restored it compares the model weights, optimiser state, shuffling/torch/CUDA RNG states and the saved progress
(epoch, stage, step, best, history) exactly with the `last.pt` file on disk, and writes the result as JSON.
""")
code(r'''
VERIFIER = Path("/tmp/verify_resume.py")
VERIFIER.write_text(r"""
import copy, json, runpy, sys
from pathlib import Path
code_dir, out_json, *train_args = sys.argv[1:]
sys.path.insert(0, str(Path(code_dir) / "src"))
import torch
import brainad.train as T

def compare(a, b, where, bad):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype
                and a.shape == b.shape and torch.equal(a.detach().cpu(), b.detach().cpu())):
            bad.append(where)
        return 1
    if isinstance(a, dict):
        if set(a) != set(b):
            bad.append(where + " (keys)"); return 0
        return sum(compare(a[k], b[k], f"{where}.{k}", bad) for k in a)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            bad.append(where + " (length)"); return 0
        return sum(compare(x, y, f"{where}[{i}]", bad) for i, (x, y) in enumerate(zip(a, b)))
    if a != b:
        bad.append(f"{where}: {a!r} != {b!r}")
    return 0

original = T._load_state
def load_and_verify(run_dir, model, optimizers, gen, *rest):
    path = Path(run_dir) / "last.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    state = original(run_dir, model, optimizers, gen, *rest)
    if state is None:
        Path(out_json).write_text(json.dumps({"resumed": False}))
        return state
    restored = copy.deepcopy({
        "model": model.state_dict(),
        "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
        "generator": gen.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        **{k: state[k] for k in ("epoch", "stage", "step", "best", "history") if k in state},
    })
    result = {"resumed": True, "model_device": next(model.parameters()).device.type,
              "saved_epoch": saved["epoch"], "saved_stage": saved.get("stage", "train"), "checks": {}}
    for key in restored:
        bad = []
        n = compare(restored[key], saved[key], key, bad) if saved.get(key) is not None or restored[key] is None else 0
        if saved.get(key) is None and restored[key] is not None and key != "cuda_rng":
            bad.append(f"{key} missing from last.pt")
        result["checks"][key] = {"ok": not bad, "tensors_compared": n, "mismatches": bad[:5]}
    Path(out_json).write_text(json.dumps(result, indent=2, default=str))
    print("RESTORE CHECK:", {k: v["ok"] for k, v in result["checks"].items()}, flush=True)
    return state

T._load_state = load_and_verify
sys.argv = [str(Path(code_dir) / "scripts" / "train.py"), *train_args]
runpy.run_path(sys.argv[0], run_name="__main__")
""")

def train_args(model, run_dir, extra):
    return ["--config", f"configs/{model}.yaml", "--seed", SEED, "--run-dir", run_dir, "--set",
            f"data.image_size={SIZE}", f"paths.processed_dir={report['data_dir']}",
            f"training.num_threads={os.cpu_count()}", *extra]

def kill_mid_next_epoch(code_dir, model, run_dir, extra, tag):
    """Start training, wait for the first checkpoint, then SIGKILL the process group part-way through the
    next epoch (like a lost session). Returns (stage, epoch) held by last.pt afterwards."""
    log = LOGS / f"{tag}_part1_killed.log"
    p = start([sys.executable, Path(code_dir) / "scripts/train.py", *train_args(model, run_dir, extra)], log,
              cwd=code_dir, env=env_for(code_dir))
    t_start = time.time()
    while not (Path(run_dir) / "last.pt").exists():
        if p.poll() is not None:
            raise RuntimeError(f"{tag}: training exited before the first checkpoint:\n" + log.read_text()[-2000:])
        if remaining() < 0:
            kill_group(p, "notebook deadline"); raise DeadlineHit(f"{tag}: deadline before first checkpoint")
        time.sleep(1)
    m = re.search(r"epoch=1 .*minutes=([\d.]+)", log.read_text())
    epoch_s = 60 * float(m.group(1)) if m else 30.0
    time.sleep(max(3.0, min(0.4 * epoch_s, remaining())))
    kill_group(p, f"deliberate mid-epoch kill ({tag})"); p._log.close()
    saved = torch.load(Path(run_dir) / "last.pt", map_location="cpu", weights_only=False)
    report["timings_s"][f"{tag}_epoch1"] = round(epoch_s, 1)
    print(f"{tag}: killed; last.pt holds stage={saved.get('stage', 'train')} epoch={saved['epoch']}; "
          f"history.json exists: {(Path(run_dir) / 'history.json').exists()}", flush=True)
    return saved.get("stage", "train"), saved["epoch"]
''')

md("## 6. Old code: the resume must fail with the RNG error")
code(r"""
with stage("old code: AE kill + resume"):
    need("cuda", "data", "code")
    run_dir = RUNS / "old_ae"
    killed_at = kill_mid_next_epoch(OLD_DIR, "ae", run_dir, ["training.epochs=2"], "old_ae")
    check("old_ae_killed_after_epoch_1", killed_at == ("train", 1), killed_at)
    log = LOGS / "old_ae_part2_resume.log"
    try:
        run([sys.executable, OLD_DIR / "scripts/train.py", *train_args("ae", run_dir, ["training.epochs=2"])], log,
            cwd=OLD_DIR, env=env_for(OLD_DIR))
        resumed_ok = True
    except RuntimeError:
        resumed_ok = False
    text = log.read_text()
    report["old_code_error_line"] = next((l for l in text.splitlines() if "Error" in l), None)
    check("old_code_resume_fails", not resumed_ok, "exit code 0" if resumed_ok else "non-zero exit")
    check("old_code_fails_with_expected_rng_error", "RNG state must be a torch.ByteTensor" in text,
          report["old_code_error_line"])
""")

md("""
## 7. Fixed code: kill and resume AE, VAE and f-AnoGAN on the real data

f-AnoGAN is killed inside the GAN stage (after GAN epoch 1) and must resume the GAN and then cross into the encoder stage.
""")
code(r"""
# Uninterrupted seed-42 values measured on a T4 in the smoke test (same data and settings), for an informal
# comparison only: GPU training is not bit-for-bit reproducible, so these are not pass/fail.
SMOKE_REFERENCE = {"vae": {"train 2": {"loss": 174.21, "val_mse": 0.0083514}},
                   "fanogan": {"gan 2": {"wasserstein": 86.066}, "encoder 1": {"loss": 0.12479, "val_mse": 0.041625}}}
JOBS = [("ae", ["training.epochs=2"], ("train", 1), [("train", 1), ("train", 2)]),
        ("vae", ["training.epochs=2"], ("train", 1), [("train", 1), ("train", 2)]),
        ("fanogan", ["training.gan_epochs=2", "training.encoder_epochs=1"], ("gan", 1),
         [("gan", 1), ("gan", 2), ("encoder", 1)])]
for model, extra, kill_at, expected in JOBS:
    with stage(f"fixed code: {model} kill + resume"):
        need("cuda", "data", "code")
        run_dir = RUNS / f"fixed_{model}"
        killed_at = kill_mid_next_epoch(FIXED_DIR, model, run_dir, extra, f"fixed_{model}")
        check(f"{model}_killed_after_{kill_at[0]}_{kill_at[1]}", killed_at == kill_at, killed_at)
        out_json = VERIFY / f"{model}_restore.json"
        report["timings_s"][f"fixed_{model}_resume"] = round(run(
            [sys.executable, VERIFIER, FIXED_DIR, out_json, *train_args(model, run_dir, extra)],
            LOGS / f"fixed_{model}_part2_resume.log", cwd=FIXED_DIR, env=env_for(FIXED_DIR)), 1)
        v = json.loads(out_json.read_text())
        check(f"{model}_resumed_on_gpu", v.get("resumed") and v.get("model_device") == "cuda", v.get("model_device"))
        for key, c in v["checks"].items():
            check(f"{model}_restored_{key}_exact", c["ok"], f"{c['tensors_compared']} tensors; mismatches: {c['mismatches']}")
        hist = json.loads((run_dir / "history.json").read_text())
        got = [(h.get("stage", "train"), h["epoch"]) for h in hist]
        check(f"{model}_history_contiguous", got == expected, got)
        finite = all(np.isfinite(x) for h in hist for x in h.values() if isinstance(x, float))
        check(f"{model}_losses_finite", finite)
        end = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        check(f"{model}_trained_to_target", (end.get("stage", "train"), end["epoch"]) == expected[-1],
              (end.get("stage", "train"), end["epoch"]))
        check(f"{model}_weights_finite", all(torch.isfinite(t).all() for t in end["model"].values() if t.is_floating_point()))
        check(f"{model}_best_checkpoint_written", (run_dir / "model.pt").exists() and (run_dir / "val_reconstructions.png").exists())
        report.setdefault("histories", {})[model] = hist
        ref = SMOKE_REFERENCE.get(model, {})
        for h in hist:
            key = f"{h.get('stage', 'train')} {h['epoch']}"
            for metric, ref_val in ref.get(key, {}).items():
                report.setdefault("vs_smoke_reference", {})[f"{model} {key} {metric}"] = {
                    "resumed": h[metric], "uninterrupted_smoke": ref_val,
                    "rel_diff_%": round(100 * (h[metric] - ref_val) / abs(ref_val), 2)}
        shutil.copy(run_dir / "history.json", VERIFY / f"{model}_history.json")
""")

md("## 8. Wrap-up (always runs)")
code(r"""
report["total_minutes"] = round((time.time() - T0) / 60, 1)
report["all_checks_passed"] = all(c["ok"] for c in report["checks"].values()) and not report["errors"]
report["notebook_completed"] = True
save_report()
print(json.dumps(report.get("vs_smoke_reference", {}), indent=2))
for name, c in report["checks"].items():
    print(("PASS " if c["ok"] else "FAIL ") + name)
print("\nerrors:", list(report["errors"]), "\nskipped:", report["skipped"], f"\ntotal {report['total_minutes']} min")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
(out_dir / "brainad_resume_check.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
(out_dir / "kernel-metadata.json").write_text(json.dumps({
    "id": "dk0009/brainad-resume-check", "title": "brainad-resume-check", "code_file": "brainad_resume_check.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
    "enable_internet": True, "dataset_sources": ["dk0009/brainad-processed"], "competition_sources": [],
    "kernel_sources": [], "model_sources": []}, indent=2), encoding="utf-8")
print("wrote", out_dir, "with DEADLINE_MIN =", DEADLINE_MIN)

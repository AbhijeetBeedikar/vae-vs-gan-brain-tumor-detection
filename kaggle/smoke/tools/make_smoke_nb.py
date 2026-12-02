import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from guard import GUARD

out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
DEADLINE_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(f"""
# brainad: Kaggle GPU smoke test (128x128)

Checks the whole pipeline on a Kaggle GPU **without** running the real experiments:

1. environment: GPU, CUDA, the preinstalled PyTorch (nothing is pip-installed)
2. the private dataset `dk0009/brainad-processed`: exact file sizes, `splits.json` checksum, array shapes
3. code pinned to commit `19b84ec` (same code as the midway results)
4. short training of AE, VAE and f-AnoGAN at 128x128, seed 42
5. checkpoint restoration: AE is **killed mid-epoch** and resumed; f-AnoGAN is extended across its stage boundary
6. evaluation + seed aggregation of the smoke runs
7. measured timings -> estimate of the full `colab_final` plan

Everything is written to `/kaggle/working/smoke/` and kept apart from any real results.
The dataset is read in place (read-only); the epoch counts here are smoke-test values only.

**Time safety.** The notebook stops its own work at `DEADLINE_MIN` = {DEADLINE_MIN:g} minutes: a running child process
group is killed (SIGKILL) and later stages are skipped. Every stage records its errors instead of raising, so the final
cells always run, `report.json` is written and the notebook ends normally, which is what makes Kaggle save the outputs.
Kaggle's own run-time limit (`kaggle kernels push -t`) is set later than the deadline and is only a backstop.
""")

code(f"""
import time
from pathlib import Path
import numpy as np
T0 = time.time()
DEADLINE_MIN = {DEADLINE_MIN!r}       # the notebook stops its own work after this many minutes
REPO_URL = "https://github.com/AbhijeetBeedikar/vae-vs-gan-brain-tumor-detection.git"
COMMIT = "19b84ec8df6ba4dd0089f80eecbc55473fa8b321"
REPO = Path("/tmp/repo")                 # code lives outside /kaggle/working, so it is not part of the outputs
OUT = Path("/kaggle/working/smoke")      # smoke-test outputs only
RUNS, RESULTS, LOGS = OUT / "runs", OUT / "results", OUT / "logs"
for d in (RUNS, RESULTS, LOGS):
    d.mkdir(parents=True, exist_ok=True)
SIZE, SEED = 128, 42
EXPECTED_BYTES = {{"ixi.npz": 2197248030, "msd.npz": 1839916098}}
EXPECTED_SPLITS_SHA256 = "2ffd1a5675dae7c6cdd56dc0fa4bf93d99ed3c8912b11040058c727255d70154"
EXPECTED_SHAPES = {{"ixi.npz": (33524, 128, 128), "msd.npz": (28072, 128, 128)}}
report = {{"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "deadline_min": DEADLINE_MIN,
          "checks": {{}}, "timings_s": {{}}}}
READY = {{"cuda": False, "data": False, "repo": False}}
""")

md("## 0. Deadline guard (shared with the timeout test notebooks)")
code(GUARD)
code(r"""
def check(name, ok, detail=""):
    report["checks"][name] = {"ok": bool(ok), "detail": detail}
    save_report()
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    return ok
def need(*keys):
    missing = [k for k in keys if not READY[k]]
    if missing:
        raise Skip(f"prerequisite failed: {missing}")
def mins():
    return (time.time() - T0) / 60
""")

md("## 1. Environment (GPU, CUDA, preinstalled PyTorch)")
code(r"""
import platform, psutil, torch
TORCH_BEFORE = torch.__version__
with stage("environment"):
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "capability": [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())],
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "disk_free_working_gb": round(psutil.disk_usage("/kaggle/working").free / 1e9, 1),
    }
    report["env"] = env
    print(json.dumps(env, indent=2))
    if not check("cuda_available", torch.cuda.is_available(), f"torch {torch.__version__}"):
        raise RuntimeError("no CUDA GPU in this session (CPU-only torch build or no GPU attached); training stages will be skipped")
    subprocess.run(["nvidia-smi"])
    # Real conv kernels forward + backward: an unsupported GPU fails here ("no kernel image"), not hours later.
    x = torch.randn(64, 1, SIZE, SIZE, device="cuda", requires_grad=True)
    torch.nn.Conv2d(1, 32, 4, 2, 1).cuda()(x).square().mean().backward()
    torch.cuda.synchronize()
    READY["cuda"] = check("cuda_conv_forward_backward", x.grad is not None and bool(torch.isfinite(x.grad).all()))
""")

md("## 2. Dataset: locate, check sizes, checksum and shapes (read-only)")
code(r"""
import hashlib, zipfile
from numpy.lib import format as npf
with stage("dataset"):
    hits = sorted(Path("/kaggle/input").rglob("splits.json"))
    print("splits.json found at:", [str(h) for h in hits])
    if not hits:
        raise RuntimeError("dk0009/brainad-processed is not attached (no splits.json under /kaggle/input)")
    DATA = hits[0].parent
    report["data_dir"] = str(DATA)
    print("DATA =", DATA, "->", sorted(p.name for p in DATA.iterdir()))
    ok = True
    for f, n in EXPECTED_BYTES.items():
        p = DATA / f
        ok &= check(f"{f}_is_file", p.is_file(), "a directory would mean Kaggle unzipped the .npz" if p.is_dir() else "")
        ok &= check(f"{f}_bytes", p.is_file() and p.stat().st_size == n, f"{p.stat().st_size if p.is_file() else None} vs local {n}")
    sha = hashlib.sha256((DATA / "splits.json").read_bytes()).hexdigest()
    ok &= check("splits.json_sha256_matches_local", sha == EXPECTED_SPLITS_SHA256, sha)
    def npy_header(zf, member):
        with zf.open(member) as fh:
            version = npf.read_magic(fh)
            reader = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
            shape, _, dtype = reader(fh)
        return shape, str(dtype)
    for f, shape in EXPECTED_SHAPES.items():
        with zipfile.ZipFile(DATA / f) as zf:
            heads = {m[:-4]: npy_header(zf, m) for m in zf.namelist()}
        print(f, heads)
        ok &= check(f"{f}_image_shape", heads["image"][0] == shape, str(heads["image"]))
    counts = {k: len(v) for k, v in json.loads((DATA / "splits.json").read_text()).items()}
    ok &= check("split_sizes", counts == {"ixi_train": 462, "ixi_val": 58, "ixi_test": 58, "msd_val": 48, "msd_test": 436}, str(counts))
    READY["data"] = bool(ok)
""")

md("## 3. Code at the pinned commit (no pip installs) + unit tests")
code(r"""
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1")
def krun(args, log, min_needed_s=0):
    return run(args, log, cwd=REPO, env=ENV, min_needed_s=min_needed_s)
with stage("code"):
    if not REPO.exists():
        subprocess.run(["git", "clone", "--quiet", REPO_URL, str(REPO)], check=True, timeout=300)
    subprocess.run(["git", "-C", str(REPO), "checkout", "--quiet", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ok = check("repo_at_pinned_commit", head == COMMIT, head)
    probe = subprocess.run([sys.executable, "-c",
        "import numpy, scipy, sklearn, matplotlib, yaml, tqdm, torch; print(torch.__version__, torch.cuda.is_available())"],
        capture_output=True, text=True)
    ok &= check("deps_importable_without_installs", probe.returncode == 0, (probe.stdout + probe.stderr).strip()[-300:])
    READY["repo"] = bool(ok)
with stage("unit tests"):
    need("repo")
    report["timings_s"]["pytest_units"] = round(krun([sys.executable, "-m", "pytest", "-q", "tests/test_units.py"],
                                                     LOGS / "pytest_units.log"), 1)
    check("unit_tests", True, (LOGS / "pytest_units.log").read_text().strip().splitlines()[-1])
""")

md("## 4. Helpers: training commands, GPU and RAM monitors")
code(r"""
gpu_mon = None
try:   # optional: a missing nvidia-smi (CPU-only session) must not stop the notebook
    gpu_mon = start(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total", "--format=csv", "-l", "5"],
                    LOGS / "gpu_usage.csv")
except Exception as e:
    report["errors"]["gpu monitor"] = repr(e); save_report(); print("GPU monitor not started:", repr(e))
ram_peak = {"gb": 0.0}; _stop = threading.Event()
def _ram():
    while not _stop.is_set():
        ram_peak["gb"] = max(ram_peak["gb"], psutil.virtual_memory().used / 1e9); time.sleep(1)
threading.Thread(target=_ram, daemon=True).start()

COMMON = [f"data.image_size={SIZE}", f"paths.processed_dir={report.get('data_dir')}", f"training.num_threads={os.cpu_count()}"]
def train_cmd(model, run_dir, extra):
    return [sys.executable, "scripts/train.py", "--config", f"configs/{model}.yaml", "--seed", SEED,
            "--run-dir", run_dir, "--set", *COMMON, *extra]
def history(run_dir):
    return json.loads((Path(run_dir) / "history.json").read_text())
def epoch_seconds(hist):
    # Per-epoch wall time from the cumulative 'minutes' field. The clock restarts when a process resumes,
    # so only differences inside one process are used; the first epoch of each process includes warm-up.
    out = []
    for prev, cur in zip(hist, hist[1:]):
        if cur["minutes"] >= prev["minutes"]:
            out.append({"stage": cur.get("stage", "train"), "epoch": cur["epoch"], "s": 60 * (cur["minutes"] - prev["minutes"])})
    return out
""")

md("## 5. VAE: 2 epochs (training + checkpoint files + steady-state epoch time)")
code(r"""
vae_dir = RUNS / f"vae_{SIZE}_s{SEED}"
with stage("train VAE"):
    need("cuda", "data", "repo")
    report["timings_s"]["vae_process_2ep"] = round(krun(train_cmd("vae", vae_dir, ["training.epochs=2"]), LOGS / "train_vae.log", 180), 1)
    h = history(vae_dir)
    report["vae_history"] = h
    report["timings_s"]["vae_epoch_first"] = round(60 * h[0]["minutes"], 1)
    report["timings_s"]["vae_epoch_steady"] = round(epoch_seconds(h)[-1]["s"], 1)
    check("vae_files", all((vae_dir / f).exists() for f in ["model.pt", "last.pt", "history.json", "val_reconstructions.png"]))
    check("vae_kl_not_collapsed", h[-1]["kl"] > 0.1, f"kl={h[-1]['kl']:.3f}")
""")

md("""
## 6. Checkpoint restoration, test 1: AE killed mid-epoch, then resumed

Starts a 3-epoch AE run. As soon as epoch 1 has been checkpointed (`last.pt`), the process group is killed
part-way through epoch 2 (SIGKILL, like a lost session). The same command is then run again and must continue
from the saved epoch, without repeating or skipping epochs.
""")
code(r"""
import re
ae_dir = RUNS / f"ae_{SIZE}_s{SEED}"
with stage("AE kill + resume"):
    need("cuda", "data", "repo")
    if remaining() < 240:
        raise Skip("not enough time left for the kill/resume test")
    cmd = train_cmd("ae", ae_dir, ["training.epochs=3"])
    log1 = LOGS / "train_ae_part1_killed.log"
    p = start(cmd, log1, cwd=REPO, env=ENV)
    while not (ae_dir / "last.pt").exists():
        if p.poll() is not None:
            raise RuntimeError("AE run ended before writing last.pt: " + log1.read_text()[-2000:])
        if remaining() < 0:
            kill_group(p, "notebook deadline"); raise DeadlineHit("deadline while waiting for AE epoch 1")
        time.sleep(1)
    m = re.search(r"epoch=1 .*minutes=([\d.]+)", log1.read_text())
    ep1_s = 60 * float(m.group(1)) if m else 30.0
    time.sleep(max(3.0, min(0.4 * ep1_s, remaining())))        # roughly 40% into epoch 2
    kill_group(p, "deliberate mid-epoch kill (resume test)"); p._log.close()
    killed_after = torch.load(ae_dir / "last.pt", map_location="cpu", weights_only=False)["epoch"]
    print(f"killed; last.pt holds epoch {killed_after}; history.json exists: {(ae_dir / 'history.json').exists()}")
    report["ae_killed_after_epoch"] = killed_after
    report["timings_s"]["ae_epoch_first"] = round(ep1_s, 1)

    report["timings_s"]["ae_resume_process"] = round(krun(cmd, LOGS / "train_ae_part2_resumed.log"), 1)
    log2 = (LOGS / "train_ae_part2_resumed.log").read_text()
    h = history(ae_dir)
    report["ae_history"] = h
    check("ae_resume_message", f"epoch={killed_after})" in log2, next((l for l in log2.splitlines() if "Resuming" in l), "no 'Resuming' line"))
    check("ae_epochs_contiguous_after_resume", [e["epoch"] for e in h] == [1, 2, 3], str([e["epoch"] for e in h]))
    if killed_after < 3:
        check("ae_loss_continues_after_resume", h[killed_after]["loss"] <= 1.05 * h[killed_after - 1]["loss"],
              f"epoch {killed_after}: {h[killed_after-1]['loss']:.5g} -> epoch {killed_after+1}: {h[killed_after]['loss']:.5g}")
    steady = [e["s"] for e in epoch_seconds(h) if e["epoch"] > killed_after + 1]
    report["timings_s"]["ae_epoch_steady"] = round(steady[-1], 1) if steady else None
""")

md("""
## 7. Checkpoint restoration, test 2: f-AnoGAN across its two stages

2 GAN epochs + 1 encoder epoch, then the same run is **extended** to 2 encoder epochs. The second process must
resume in the encoder stage and must not retrain the GAN.
""")
code(r"""
fa_dir = RUNS / f"fanogan_{SIZE}_s{SEED}"
with stage("train f-AnoGAN + extend"):
    need("cuda", "data", "repo")
    report["timings_s"]["fanogan_process_2gan_1enc"] = round(krun(
        train_cmd("fanogan", fa_dir, ["training.gan_epochs=2", "training.encoder_epochs=1"]), LOGS / "train_fanogan_part1.log", 240), 1)
    h1 = history(fa_dir)
    gan = [e for e in h1 if e["stage"] == "gan"]
    report["timings_s"]["fanogan_gan_epoch_first"] = round(60 * gan[0]["minutes"], 1)
    report["timings_s"]["fanogan_gan_epoch_steady"] = round(60 * (gan[1]["minutes"] - gan[0]["minutes"]), 1)
    report["timings_s"]["fanogan_encoder_epoch"] = round(60 * (h1[2]["minutes"] - gan[1]["minutes"]), 1)

    report["timings_s"]["fanogan_resume_process"] = round(krun(
        train_cmd("fanogan", fa_dir, ["training.gan_epochs=2", "training.encoder_epochs=2"]), LOGS / "train_fanogan_part2_extended.log"), 1)
    log2 = (LOGS / "train_fanogan_part2_extended.log").read_text()
    h2 = history(fa_dir)
    report["fanogan_history"] = h2
    check("fanogan_resumed_in_encoder_stage", "stage=encoder, epoch=1)" in log2,
          next((l for l in log2.splitlines() if "Resuming" in l), "no 'Resuming' line"))
    check("fanogan_gan_not_retrained", sum(e["stage"] == "gan" for e in h2) == 2 and "stage=gan" not in log2.split("Resuming", 1)[-1])
    check("fanogan_history_stages", [(e["stage"], e["epoch"]) for e in h2] == [("gan", 1), ("gan", 2), ("encoder", 1), ("encoder", 2)],
          str([(e["stage"], e["epoch"]) for e in h2]))
    check("fanogan_files", all((fa_dir / f).exists() for f in ["model.pt", "last.pt", "history.json", "gan_samples.png"]))
""")

md("## 8. Evaluation at 128x128 (smoke checkpoints -> smoke results folder) and seed aggregation")
code(r"""
for name in [f"vae_{SIZE}_s{SEED}", f"fanogan_{SIZE}_s{SEED}", f"ae_{SIZE}_s{SEED}"]:
    with stage(f"evaluate {name}"):
        need("cuda", "data", "repo")
        if not (RUNS / name / "model.pt").exists():
            raise Skip("no checkpoint")
        ram_peak["gb"] = 0.0
        report["timings_s"][f"eval_{name}"] = round(krun([sys.executable, "scripts/evaluate.py", "--runs", RUNS / name,
                                                          "--results-dir", RESULTS], LOGS / f"evaluate_{name}.log", 180), 1)
        report.setdefault("eval_peak_ram_gb", {})[name] = round(ram_peak["gb"], 1)
        check(f"eval_{name}_outputs", all((RESULTS / name / f).exists() for f in ["metrics.json", "per_subject.csv", "examples.png"]))
with stage("evaluate intensity baseline"):
    need("data", "repo")
    report["timings_s"]["eval_intensity"] = round(krun([sys.executable, "scripts/evaluate.py", "--baseline", "--set",
        f"data.image_size={SIZE}", f"paths.processed_dir={report.get('data_dir')}", "--results-dir", RESULTS, "--skip-existing"],
        LOGS / "evaluate_intensity.log", 180), 1)
with stage("aggregate seeds"):
    evaluated = sorted(p.parent.name for p in RESULTS.glob("*/metrics.json"))
    report["evaluated"] = evaluated
    if not evaluated:
        raise Skip("nothing evaluated")
    krun([sys.executable, "scripts/aggregate_seeds.py", "--results-dir", RESULTS, "--size", SIZE, "--runs-dir", RUNS],
         LOGS / "aggregate.log", 30)
    check("aggregate_outputs", (RESULTS / "summary_seeds.md").exists())
""")

md("""
## 9. Full-run estimate from the measured timings

The plan in `notebooks/colab_final.ipynb`: 3 seeds x (AE 100 epochs, VAE 100 epochs, f-AnoGAN 100 GAN + 50 encoder epochs),
each run evaluated once, plus the intensity baseline and aggregation. Steady-state epoch times are used (epoch 1 includes warm-up).
""")
code(r"""
with stage("estimate"):
    T = report["timings_s"]
    startup = max(0.0, T["vae_process_2ep"] - 60 * report["vae_history"][-1]["minutes"])  # data loading + model build + final figures
    evals = [v for k, v in T.items() if k.startswith("eval_") and k != "eval_intensity"]
    eval_s = max(evals) if evals else None
    ae_ep = T.get("ae_epoch_steady") or T.get("ae_epoch_first") or T["vae_epoch_steady"]
    per_run = {
        "ae": startup + 100 * ae_ep,
        "vae": startup + 100 * T["vae_epoch_steady"],
        "fanogan": startup + 100 * T["fanogan_gan_epoch_steady"] + 50 * T["fanogan_encoder_epoch"],
    }
    train_total = 3 * sum(per_run.values())
    eval_total = (9 * eval_s + T.get("eval_intensity", eval_s)) if eval_s else 0.0
    total = train_total + eval_total
    report["estimate"] = {
        "startup_per_process_min": round(startup / 60, 1),
        "per_run_hours": {k: round(v / 3600, 2) for k, v in per_run.items()},
        "training_hours_3_seeds": round(train_total / 3600, 1),
        "evaluation_hours": round(eval_total / 3600, 2) if eval_s else "not measured",
        "total_hours_point": round(total / 3600, 1),
        "total_hours_range_-10%_+30%": [round(0.9 * total / 3600, 1), round(1.3 * total / 3600, 1)],
        "ae_epoch_source": "steady" if T.get("ae_epoch_steady") else "first epoch (includes warm-up)",
    }
    print(json.dumps(report["estimate"], indent=2))
""")

md("## 10. Wrap-up (always runs): stop monitors, confirm PyTorch was not changed, list outputs")
code(r"""
_stop.set()
try:
    if gpu_mon is not None:
        os.killpg(gpu_mon.pid, signal.SIGTERM); gpu_mon.wait(timeout=10)
except Exception:
    pass
import importlib.metadata as md_
torch_after = md_.version("torch")
check("torch_unchanged", torch_after.split("+")[0] == TORCH_BEFORE.split("+")[0], f"{TORCH_BEFORE} -> {torch_after}")
report["total_minutes"] = round(mins(), 1)
report["all_checks_passed"] = all(c["ok"] for c in report["checks"].values()) and not report["errors"]
report["notebook_completed"] = True
save_report()
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size / 1e6:9.1f} MB  {p.relative_to(OUT)}")
print("\nchecks passed:", sum(c["ok"] for c in report["checks"].values()), "/", len(report["checks"]))
print("errors:", list(report["errors"]))
print("skipped:", report["skipped"])
print(f"total {report['total_minutes']} min")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
(out_dir / "brainad_smoke_test.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
(out_dir / "kernel-metadata.json").write_text(json.dumps({
    "id": "dk0009/brainad-smoke-test", "title": "brainad-smoke-test", "code_file": "brainad_smoke_test.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
    "enable_internet": True, "dataset_sources": ["dk0009/brainad-processed"], "competition_sources": [],
    "kernel_sources": [], "model_sources": []}, indent=2), encoding="utf-8")
print("wrote", out_dir, "with DEADLINE_MIN =", DEADLINE_MIN)

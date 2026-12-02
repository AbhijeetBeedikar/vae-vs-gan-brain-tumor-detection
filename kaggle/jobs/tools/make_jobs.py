"""Generate the Kaggle jobs for the final experiments (nothing is launched).

    python -P kaggle/jobs/tools/make_jobs.py

Writes kaggle/jobs/<job>/ (notebook + kernel-metadata.json) for
  * 9 training jobs  train-<model>-s<seed>   (AE, VAE, f-AnoGAN x seeds 42, 43, 44)
  * 1 evaluation job eval                     (evaluates finished runs one at a time, then aggregates)
Settings match notebooks/colab_final.ipynb: 128x128, AE/VAE 100 epochs, f-AnoGAN 100 GAN + 50 encoder epochs.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = HERE.parent
sys.path.insert(0, str(JOBS.parent / "smoke" / "tools"))
from guard import GUARD  # deadline guard verified on Kaggle (timeout tests + smoke + resume check)

OWNER = "dk0009"
DATASET = f"{OWNER}/brainad-processed"
FORK_URL = "https://github.com/Daksh906/vae-vs-gan-brain-tumor-detection.git"
COMMIT = "4ed94a073099da13f76bff8db97f132fc604a6ff"   # fix/gpu-checkpoint-resume (GPU resume verified)
SEEDS = [42, 43, 44]
MODELS = {  # config overrides and number of history entries when finished (as in colab_final.ipynb)
    "ae": (["training.epochs=100"], 100),
    "vae": (["training.epochs=100"], 100),
    "fanogan": (["training.gan_epochs=100", "training.encoder_epochs=50"], 150),
}
TRAIN_DEADLINE_MIN = 660   # 11 h: stop cleanly before Kaggle's 12 h session limit
EVAL_DEADLINE_MIN = 240
SPLITS_SHA256 = "2ffd1a5675dae7c6cdd56dc0fa4bf93d99ed3c8912b11040058c727255d70154"


def run_name(model, seed):
    return f"{model}_128_s{seed}"


def job_id(model, seed):
    return f"brainad-train-{model}-s{seed}"


def sub(template: str, **values) -> str:
    for k, v in values.items():
        template = template.replace(f"__{k}__", str(v))
    left = re.findall(r"__[A-Z][A-Z_]*__", template)   # unfilled placeholders only (not torch.__version__)
    assert not left, left
    return template


# ---------------------------------------------------------------------------
# Cells shared by both kinds of job
# ---------------------------------------------------------------------------

COMMON_SETUP = r'''
import re, shutil, hashlib, glob
import numpy as np

INPUT = Path(os.environ.get("BRAINAD_INPUT_ROOT", "/kaggle/input"))
DATA_LINK = Path("/tmp/brainad_data")   # stable data path stored in every checkpoint's config
REPO = Path("/tmp/repo")

def check(name, ok, detail=""):
    report["checks"][name] = {"ok": bool(ok), "detail": str(detail)[:500]}
    save_report()
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    return ok

def need(*keys):
    missing = [k for k in keys if not READY[k]]
    if missing:
        raise Skip(f"prerequisite failed: {missing}")

def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

with stage("environment"):
    import torch
    report["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                     "cpu_count": os.cpu_count()}
    print(json.dumps(report["env"]))
    READY["cuda"] = check("cuda_available", torch.cuda.is_available(), torch.__version__)

with stage("dataset"):
    hits = sorted(INPUT.rglob("splits.json"))
    hits = [h for h in hits if (h.parent / "ixi.npz").exists()]
    if not hits:
        raise RuntimeError(f"{DATASET} is not attached")
    data = hits[0].parent
    sizes = {f: (data / f).stat().st_size for f in ("ixi.npz", "msd.npz")}
    ok = check("dataset_sizes", sizes == {"ixi.npz": 2197248030, "msd.npz": 1839916098}, sizes)
    ok &= check("splits_sha256", sha256(data / "splits.json") == SPLITS_SHA256)
    if DATA_LINK.is_symlink() or DATA_LINK.exists():
        DATA_LINK.unlink()
    DATA_LINK.symlink_to(data, target_is_directory=True)
    report["data_dir"] = str(data)
    READY["data"] = bool(ok)

with stage("code"):
    if not REPO.exists():
        subprocess.run(["git", "clone", "--quiet", FORK_URL, str(REPO)], check=True, timeout=300)
    subprocess.run(["git", "-C", str(REPO), "fetch", "--quiet", "origin", COMMIT], check=False, timeout=300)
    subprocess.run(["git", "-C", str(REPO), "checkout", "--quiet", "--detach", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ok = check("code_at_fixed_commit", head == COMMIT, head)
    ok &= check("resume_fix_present", 'torch.load(path, map_location="cpu"' in (REPO / "src/brainad/train.py").read_text())
    READY["code"] = bool(ok)

ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1")
'''

# ---------------------------------------------------------------------------
# Training job
# ---------------------------------------------------------------------------

TRAIN_INTRO = r'''
# brainad training job: __MODEL__, seed __SEED__ (128x128)

One run of the final experiment: **__RUN__**, trained on healthy IXI slices with the fixed code
(commit `__SHORT__` from `Daksh906/vae-vs-gan-brain-tumor-detection`). Settings as in `notebooks/colab_final.ipynb`:
`__OVERRIDES__`.

**Outputs** (`/kaggle/working/`, saved as this version's output):
`runs/__RUN__/` with `last.pt` (full training state), `model.pt` (best checkpoint), `history.json` (when finished),
figures, `train.log` (all sessions) and `status.json` (complete / paused / failed + one entry per session);
`report.json` (this session's checks).

**Resuming across sessions.** At start the notebook searches every attached input for `runs/__RUN__/last.pt` and
continues from the most advanced copy. Attach either this notebook's own previous output or a private checkpoint
dataset made from it (see `kaggle/jobs/RUNBOOK.md`). A finished run is detected and not retrained.

**Time limit.** Training stops itself at __DEADLINE_H__ h (before Kaggle's 12 h limit) at a clean point: `last.pt`
always holds the last finished epoch (it is replaced atomically), so a stop loses at most the current epoch.
Evaluation is a separate job.
'''

TRAIN_SETTINGS = r'''
import os, time, json
from pathlib import Path
T0 = time.time()
MODEL, SEED = "__MODEL__", __SEED__
RUN = "__RUN__"
OVERRIDES = __OVERRIDES_LIST__
EXPECTED_ENTRIES = __EXPECTED__          # history entries of a finished run
DEADLINE_MIN = __DEADLINE__
DATASET = "__DATASET__"
FORK_URL = "__FORK_URL__"
COMMIT = "__COMMIT__"
SPLITS_SHA256 = "__SPLITS__"
OUT = Path(os.environ.get("BRAINAD_OUTPUT_ROOT", "/kaggle/working"))
RUN_DIR = OUT / "runs" / RUN
RUN_DIR.mkdir(parents=True, exist_ok=True)
report = {"job": "train", "run": RUN, "commit": COMMIT, "deadline_min": DEADLINE_MIN,
          "session_started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "checks": {}}
READY = {"cuda": False, "data": False, "code": False}
'''

TRAIN_RESUME = r'''
STAGE_ORDER = {"train": 0, "gan": 0, "encoder": 1}

def progress(last_pt):
    """(stage rank, epoch, stage name) saved in a last.pt, without keeping the tensors."""
    s = torch.load(last_pt, map_location="cpu", weights_only=False)
    stage_name = s.get("stage", "train")
    return (STAGE_ORDER[stage_name], s["epoch"], stage_name)

def is_finished(run_dir):
    h = Path(run_dir) / "history.json"
    return h.exists() and len(json.loads(h.read_text())) >= EXPECTED_ENTRIES

def candidates(input_root, run):
    """Every attached copy of this run's folder: runs/<run>/ (a notebook output) or any folder whose run.json
    names this run (e.g. a flat checkpoint dataset)."""
    found = set(Path(input_root).rglob(f"runs/{run}/last.pt"))
    for marker in Path(input_root).rglob("run.json"):
        try:
            if json.loads(marker.read_text()).get("run") == run and (marker.parent / "last.pt").exists():
                found.add(marker.parent / "last.pt")
        except (OSError, ValueError):
            pass
    return sorted(found)

def find_previous(input_root, run):
    """Most advanced attached copy of this run (finished runs win), or None."""
    best = None
    for last in candidates(input_root, run):
        key = (is_finished(last.parent),) + progress(last)[:2]
        if best is None or key > best[0]:
            best = (key, last.parent)
    return best

def restore_previous(input_root, run, run_dir):
    found = find_previous(input_root, run)
    if found is None:
        return None
    key, src = found
    here = (is_finished(run_dir),) + progress(run_dir / "last.pt")[:2] if (run_dir / "last.pt").exists() else None
    if here is not None and here >= key:
        return {"source": str(run_dir), "progress": here, "copied": False}
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, run_dir / f.name)
    return {"source": str(src), "progress": key, "copied": True}
'''

TRAIN_MAIN = r'''
session = {"started_utc": report["session_started_utc"], "commit": COMMIT}
previous_sessions = []
with stage("restore checkpoint from attached inputs"):
    restored = restore_previous(INPUT, RUN, RUN_DIR)
    report["restored"] = restored
    if (RUN_DIR / "status.json").exists():
        previous_sessions = json.loads((RUN_DIR / "status.json").read_text()).get("sessions", [])
    if restored is None:
        print(f"No previous checkpoint for {RUN} in {INPUT}: starting from scratch.")
        session["start"] = "scratch"
    else:
        f, rank_epoch = restored["progress"][0], restored["progress"][1:]
        session["start"] = {"finished": f, "stage_rank_epoch": rank_epoch, "from": restored["source"]}
        print(f"Restored {RUN} from {restored['source']}: finished={f}, (stage rank, epoch)={rank_epoch}")
        check("restored_last_pt_readable", (RUN_DIR / "last.pt").exists() and progress(RUN_DIR / "last.pt")[1] >= 1)
# Marks this folder as <RUN> wherever a copy of it is attached later (e.g. as a flat checkpoint dataset).
(RUN_DIR / "run.json").write_text(json.dumps({"run": RUN, "model": MODEL, "seed": SEED, "commit": COMMIT}))

with stage("train"):
    need("cuda", "data", "code")
    if is_finished(RUN_DIR):
        print(f"{RUN} is already finished ({EXPECTED_ENTRIES} history entries): nothing to train.")
    else:
        cmd = [sys.executable, "scripts/train.py", "--config", f"configs/{MODEL}.yaml", "--seed", SEED,
               "--run-dir", RUN_DIR, "--set", "data.image_size=128", f"paths.processed_dir={DATA_LINK}",
               f"training.num_threads={os.cpu_count()}", *OVERRIDES]
        with open(RUN_DIR / "train.log", "a", encoding="utf-8") as lf:
            lf.write(f"\n===== session {session['started_utc']} UTC, commit {COMMIT[:7]} =====\n")
        session["train_seconds"] = round(run(cmd, RUN_DIR / "train.log", cwd=REPO, env=ENV), 1)

# Always runs: record where this run stands and how to continue.
end = None
if (RUN_DIR / "last.pt").exists():
    rank, epoch, stage_name = progress(RUN_DIR / "last.pt")
    end = {"stage": stage_name, "epoch": epoch}
finished = is_finished(RUN_DIR)
state = "complete" if finished else ("paused" if end is not None and not report["errors"] else "failed")
if not READY["cuda"] or not READY["data"] or not READY["code"]:
    state = "failed" if not finished else state
session.update(ended_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
               minutes=round((time.time() - T0) / 60, 1), end=end, state=state,
               errors=list(report["errors"]), skipped=report["skipped"], gpus=report.get("env", {}).get("gpus"))
status = {"run": RUN, "model": MODEL, "seed": SEED, "commit": COMMIT, "expected_entries": EXPECTED_ENTRIES,
          "state": state, "progress": end, "sessions": previous_sessions + [session]}
(RUN_DIR / "status.json").write_text(json.dumps(status, indent=2))
report["state"] = state; report["progress"] = end; report["notebook_completed"] = True
save_report()
print(json.dumps(status, indent=2))
if state == "complete":
    print(f"\n{RUN} finished. Next: run the evaluation job once all 9 training jobs are complete.")
elif state == "paused":
    print(f"\n{RUN} stopped at {end}. To continue: attach this version's output (or a checkpoint dataset made from it)"
          f" and run the notebook again; it resumes from last.pt (see kaggle/jobs/RUNBOOK.md).")
else:
    print(f"\n{RUN} FAILED this session; see report.json errors. Checkpoints (if any) are kept in runs/{RUN}/.")
'''

# ---------------------------------------------------------------------------
# Evaluation job
# ---------------------------------------------------------------------------

EVAL_INTRO = r'''
# brainad evaluation job (128x128, all models and seeds)

Evaluates every **finished** training run attached as an input, **one at a time** (each evaluation needs ~15 GB of
RAM at 128x128, so they never overlap), then the intensity baseline, then combines the seeds with
`scripts/aggregate_seeds.py` (mean ± sd over seeds, bootstrap CIs, paired Wilcoxon tests).

Inputs: the dataset and the 9 training notebooks' outputs. Runs that are missing or not `complete` are listed and
skipped. Restartable: results from this notebook's own previous output (if attached) are reused when they were
computed from the same `model.pt` (checked by SHA-256); everything else is (re-)evaluated.

Outputs (`/kaggle/working/`): `results/<run>/` (metrics.json, per_subject.csv, examples), `results/summary_seeds.md`,
`summary_seeds.csv`, `model_comparisons.csv`, figures, `runs_meta/<run>/history.json` (training curves), `report.json`.
'''

EVAL_SETTINGS = r'''
import os, time, json
from pathlib import Path
T0 = time.time()
RUNS = __RUNS__
DEADLINE_MIN = __DEADLINE__
DATASET = "__DATASET__"
FORK_URL = "__FORK_URL__"
COMMIT = "__COMMIT__"
SPLITS_SHA256 = "__SPLITS__"
OUT = Path(os.environ.get("BRAINAD_OUTPUT_ROOT", "/kaggle/working"))
RESULTS, META = OUT / "results", OUT / "runs_meta"
for d in (RESULTS, META, OUT / "logs"):
    d.mkdir(parents=True, exist_ok=True)
LOGS = OUT / "logs"
report = {"job": "eval", "commit": COMMIT, "deadline_min": DEADLINE_MIN,
          "session_started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "checks": {}, "timings_s": {}}
READY = {"cuda": False, "data": False, "code": False}
'''

EVAL_FIND = r'''
def find_finished_run(input_root, run):
    """A complete training run folder for <run> among the inputs, or (None, reason)."""
    seen = []
    for status in sorted(Path(input_root).rglob(f"runs/{run}/status.json")):
        d = status.parent
        s = json.loads(status.read_text())
        seen.append(s.get("state"))
        if s.get("state") == "complete" and (d / "model.pt").exists() and (d / "history.json").exists():
            return d, None
    return None, ("not attached" if not seen else f"not complete (state: {seen})")

def reusable_result(input_root, run, model_sha):
    """Earlier metrics for this exact model.pt, from this notebook's previous output, if any."""
    for prov in sorted(Path(input_root).rglob(f"results/{run}/provenance.json")):
        if json.loads(prov.read_text()).get("model_pt_sha256") == model_sha and (prov.parent / "metrics.json").exists():
            return prov.parent
    return None
'''

EVAL_MAIN = r'''
import psutil, threading
ram_peak = {"gb": 0.0}; _stop = threading.Event()
def _ram():
    while not _stop.is_set():
        ram_peak["gb"] = max(ram_peak["gb"], psutil.virtual_memory().used / 1e9); time.sleep(1)
threading.Thread(target=_ram, daemon=True).start()

found, missing = {}, {}
with stage("find finished training runs"):
    for r in RUNS:
        d, why = find_finished_run(INPUT, r)
        if d is None:
            missing[r] = why
        else:
            found[r] = d
    report["found"] = {k: str(v) for k, v in found.items()}
    report["missing"] = missing
    check("all_9_runs_complete", not missing, missing or "all present")

for r, d in found.items():      # strictly one evaluation at a time
    with stage(f"evaluate {r}"):
        need("data", "code")
        model_sha = sha256(d / "model.pt")
        old = reusable_result(INPUT, r, model_sha)
        if old is not None and old != RESULTS / r:
            shutil.copytree(old, RESULTS / r, dirs_exist_ok=True)
            print(f"{r}: reusing results computed earlier from the same model.pt")
        elif (RESULTS / r / "metrics.json").exists() and (RESULTS / r / "provenance.json").exists() and \
                json.loads((RESULTS / r / "provenance.json").read_text()).get("model_pt_sha256") == model_sha:
            print(f"{r}: already evaluated in this session")
        else:
            ram_peak["gb"] = 0.0
            report["timings_s"][r] = round(run([sys.executable, "scripts/evaluate.py", "--runs", d, "--results-dir", RESULTS],
                                              LOGS / f"evaluate_{r}.log", cwd=REPO, env=ENV), 1)
            report.setdefault("peak_ram_gb", {})[r] = round(ram_peak["gb"], 1)
            (RESULTS / r / "provenance.json").write_text(json.dumps(
                {"model_pt_sha256": model_sha, "source": str(d), "commit": COMMIT,
                 "evaluated_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}, indent=2))
        (META / r).mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "history.json", META / r / "history.json")
        check(f"{r}_evaluated", (RESULTS / r / "metrics.json").exists())

with stage("evaluate intensity baseline"):
    need("data", "code")
    report["timings_s"]["intensity_128"] = round(run([sys.executable, "scripts/evaluate.py", "--baseline", "--set",
        "data.image_size=128", f"paths.processed_dir={DATA_LINK}", "--results-dir", RESULTS, "--skip-existing"],
        LOGS / "evaluate_intensity.log", cwd=REPO, env=ENV), 1)

with stage("aggregate seeds"):
    need("code")
    if not found:
        raise Skip("no finished runs to aggregate")
    run([sys.executable, "scripts/aggregate_seeds.py", "--results-dir", RESULTS, "--size", 128, "--runs-dir", META],
        LOGS / "aggregate.log", cwd=REPO, env=ENV)
    check("summary_written", (RESULTS / "summary_seeds.md").exists())

_stop.set()
report["complete_evaluation"] = not missing and all(report["checks"].get(f"{r}_evaluated", {}).get("ok") for r in RUNS)
report["total_minutes"] = round((time.time() - T0) / 60, 1)
report["notebook_completed"] = True
save_report()
if (RESULTS / "summary_seeds.md").exists():
    print((RESULTS / "summary_seeds.md").read_text())
print("missing runs:", missing or "none", "| errors:", list(report["errors"]), "| skipped:", report["skipped"])
'''


def notebook(cells):
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    return nb


def write_job(slug, cells, kernel_sources):
    d = JOBS / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.ipynb").write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
    meta_path = d / "kernel-metadata.json"
    # Keep resume sources that were added later with tools/resume_source.py.
    extra = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": sorted(set([DATASET] + extra.get("dataset_sources", []))),
            "kernel_sources": sorted(set(kernel_sources + extra.get("kernel_sources", []))),
            "competition_sources": [], "model_sources": []}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def main():
    values = dict(DATASET=DATASET, FORK_URL=FORK_URL, COMMIT=COMMIT, SPLITS=SPLITS_SHA256, SHORT=COMMIT[:7])
    for model, (overrides, expected) in MODELS.items():
        for seed in SEEDS:
            v = dict(values, MODEL=model, SEED=seed, RUN=run_name(model, seed), OVERRIDES=" ".join(overrides),
                     OVERRIDES_LIST=json.dumps(overrides), EXPECTED=expected, DEADLINE=float(TRAIN_DEADLINE_MIN),
                     DEADLINE_H=TRAIN_DEADLINE_MIN / 60)
            cells = [("markdown", sub(TRAIN_INTRO, **v)), ("code", sub(TRAIN_SETTINGS, **v)),
                     ("markdown", "## Deadline guard (shared, verified on Kaggle)"), ("code", GUARD),
                     ("markdown", "## Environment, data and code"), ("code", sub(COMMON_SETUP, **v)),
                     ("markdown", "## Resume helpers"), ("code", TRAIN_RESUME),
                     ("markdown", "## Restore, train, record status (always completes)"), ("code", TRAIN_MAIN)]
            print("wrote", write_job(job_id(model, seed), cells, kernel_sources=[]))
    runs = [run_name(m, s) for s in SEEDS for m in MODELS]   # seed-major: a finished seed is usable early
    v = dict(values, RUNS=json.dumps(runs), DEADLINE=float(EVAL_DEADLINE_MIN))
    cells = [("markdown", sub(EVAL_INTRO, **v)), ("code", sub(EVAL_SETTINGS, **v)),
             ("markdown", "## Deadline guard (shared, verified on Kaggle)"), ("code", GUARD),
             ("markdown", "## Environment, data and code"), ("code", sub(COMMON_SETUP, **v)),
             ("markdown", "## Finding runs and earlier results"), ("code", EVAL_FIND),
             ("markdown", "## Evaluate sequentially, baseline, aggregate"), ("code", EVAL_MAIN)]
    print("wrote", write_job("brainad-eval-final", cells,
                             kernel_sources=[f"{OWNER}/{job_id(m, s)}" for m in MODELS for s in SEEDS]))


if __name__ == "__main__":
    main()

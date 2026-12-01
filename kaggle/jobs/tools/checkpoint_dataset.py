"""Option B for resuming: turn a training job's latest output into a PRIVATE checkpoint dataset and attach it.

    python -P kaggle/jobs/tools/checkpoint_dataset.py brainad-train-vae-s42            # plan only (no upload)
    python -P kaggle/jobs/tools/checkpoint_dataset.py brainad-train-vae-s42 --upload   # download, upload, attach

Steps with --upload:
  1. download the job's latest output (kaggle kernels output) into kaggle/jobs/_checkpoints/<run>/download/
  2. copy runs/<run>/* flat into kaggle/jobs/_checkpoints/<run>/dataset/ (it carries run.json, so the notebook
     recognises it wherever Kaggle mounts it)
  3. create the private dataset dk0009/brainad-ckpt-<run> (first time) or add a new version of it
  4. attach it to the job's kernel-metadata.json (tools/resume_source.py)
Then push the job again to continue training (see RUNBOOK.md). Nothing is pushed by this script.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

JOBS = Path(__file__).resolve().parents[1]
OWNER = "dk0009"


def kaggle(*args, check=True):
    cmd = [sys.executable, "-P", "-m", "kaggle", *map(str, args)]  # -P: the repo's kaggle/ folder must not shadow the CLI
    print("$", " ".join(cmd[3:]), flush=True)
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def main():
    if len(sys.argv) < 2 or not (JOBS / sys.argv[1] / "kernel-metadata.json").exists():
        sys.exit(__doc__)
    job, upload = sys.argv[1], "--upload" in sys.argv
    _, _, model, seed = job.split("-")          # brainad-train-<model>-s<seed>
    run = f"{model}_128_{seed}"
    slug = f"brainad-ckpt-{model}-128-{seed}"
    work = JOBS / "_checkpoints" / run
    print(f"job {OWNER}/{job} -> run {run} -> private dataset {OWNER}/{slug}")
    if not upload:
        print("plan only; add --upload to download the latest output, upload it and attach it")
        return

    download, dataset = work / "download", work / "dataset"
    shutil.rmtree(work, ignore_errors=True)
    download.mkdir(parents=True)
    kaggle("kernels", "output", f"{OWNER}/{job}", "-p", download)
    src = download / "runs" / run
    if not (src / "last.pt").exists():
        sys.exit(f"no runs/{run}/last.pt in the latest output of {job}; nothing to resume from")
    status = json.loads((src / "status.json").read_text()) if (src / "status.json").exists() else {}
    print("latest output:", {k: status.get(k) for k in ("state", "progress")})
    dataset.mkdir()
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dataset / f.name)
    (dataset / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{OWNER}/{slug}", "licenses": [{"name": "other"}]}, indent=2))

    exists = kaggle("datasets", "status", f"{OWNER}/{slug}", check=False)
    if exists.returncode == 0 and "ready" in exists.stdout.lower():
        r = kaggle("datasets", "version", "-p", dataset, "-m", f"checkpoint at {status.get('progress')}", check=False)
    else:
        r = kaggle("datasets", "create", "-p", dataset, check=False)   # private unless --public is given
    print(r.stdout[-800:], r.stderr[-800:])
    if r.returncode != 0:
        sys.exit("upload failed; the job's metadata was not changed")
    subprocess.run([sys.executable, "-P", str(Path(__file__).with_name("resume_source.py")), job, "dataset",
                    f"{OWNER}/{slug}"], check=True)
    print(f"\nReady. Wait until `kaggle datasets status {OWNER}/{slug}` says ready, then push {job} again.")


if __name__ == "__main__":
    main()

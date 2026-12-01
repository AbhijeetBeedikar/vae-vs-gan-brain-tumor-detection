"""Attach a checkpoint source to a training job before pushing it again (edits kernel-metadata.json only).

    python -P kaggle/jobs/tools/resume_source.py brainad-train-vae-s42 self
        -> attaches this notebook's own latest output (option A)
    python -P kaggle/jobs/tools/resume_source.py brainad-train-vae-s42 dataset dk0009/brainad-ckpt-vae-128-s42
        -> attaches a private checkpoint dataset (option B)
    python -P kaggle/jobs/tools/resume_source.py brainad-train-vae-s42 clear
        -> removes all checkpoint sources (first run / start over)
"""
import json
import sys
from pathlib import Path

JOBS = Path(__file__).resolve().parents[1]
job, kind, *rest = sys.argv[1:]
meta_path = JOBS / job / "kernel-metadata.json"
meta = json.loads(meta_path.read_text())
base_dataset = "dk0009/brainad-processed"
if kind == "self":
    meta["kernel_sources"] = sorted(set(meta["kernel_sources"]) | {meta["id"]})
elif kind == "dataset":
    meta["dataset_sources"] = sorted(set(meta["dataset_sources"]) | {rest[0]})
elif kind == "clear":
    meta["kernel_sources"] = []
    meta["dataset_sources"] = [base_dataset]
else:
    sys.exit(__doc__)
meta_path.write_text(json.dumps(meta, indent=2))
print(json.dumps({k: meta[k] for k in ("id", "dataset_sources", "kernel_sources")}, indent=2))

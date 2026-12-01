"""Exercise the resume/discovery helpers exactly as they appear in the generated notebooks."""
import json, shutil, sys, tempfile, hashlib
from pathlib import Path
import torch

repo = Path(sys.argv[1])
def cell_containing(nb_path, marker):
    nb = json.load(open(nb_path, encoding="utf-8"))
    return next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"]))

failures = []
def expect(name, cond):
    print(("ok   " if cond else "FAIL ") + name); (None if cond else failures.append(name))

def make_run(root, run, stage, epoch, finished_entries=None, extra=None):
    d = Path(root) / "runs" / run; d.mkdir(parents=True, exist_ok=True)
    state = {"epoch": epoch, "model": {"w": torch.zeros(2)}}
    if stage != "train":
        state["stage"] = stage
    torch.save(state, d / "last.pt")
    (d / "model.pt").write_bytes(f"{run}-{stage}-{epoch}".encode())
    if finished_entries:
        (d / "history.json").write_text(json.dumps([{}] * finished_entries))
    (d / "train.log").write_text(f"log {stage} {epoch}\n")
    if extra: (d / "status.json").write_text(json.dumps(extra))
    return d

# ---------------- training-job resume helpers ----------------
for model, run, expected in [("vae", "vae_128_s42", 100), ("fanogan", "fanogan_128_s43", 150)]:
    nbp = repo / f"kaggle/jobs/brainad-train-{model}-s{run[-2:]}/brainad-train-{model}-s{run[-2:]}.ipynb"
    g = {"torch": torch, "json": json, "shutil": shutil, "Path": Path, "EXPECTED_ENTRIES": expected}
    exec(cell_containing(nbp, "def restore_previous"), g)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); inp = t / "input"; work = t / "working" / "runs" / run; work.mkdir(parents=True)
        expect(f"{model}: nothing attached -> start from scratch", g["restore_previous"](inp, run, work) is None)
        if model == "vae":
            make_run(inp / "ckpt-dataset", run, "train", 40)
            make_run(inp / "own-output", run, "train", 55)
            r = g["restore_previous"](inp, run, work)
            expect("vae: most advanced copy wins (55 over 40)", r and r["progress"][1:] == (0, 55) and "own-output" in r["source"])
            expect("vae: files copied into working run dir", g["progress"](work / "last.pt")[1] == 55 and (work / "train.log").read_text() == "log train 55\n")
            r2 = g["restore_previous"](inp, run, work)
            expect("vae: re-running restore does not overwrite an equal local copy", r2["copied"] is False)
            make_run(inp / "finished", run, "train", 100, finished_entries=100)
            make_run(inp / "weird", run, "train", 120)  # higher epoch but unfinished: finished copy must win
            r3 = g["restore_previous"](inp, run, work)
            expect("vae: a finished run wins over any unfinished copy", r3["progress"][0] is True and g["is_finished"](work))
            make_run(inp / "other-run", "vae_128_s43", "train", 99)
            expect("vae: other seeds' checkpoints are never picked", "other-run" not in g["restore_previous"](inp, run, work)["source"])
        else:
            make_run(inp / "a", run, "gan", 100)
            make_run(inp / "b", run, "encoder", 3)
            r = g["restore_previous"](inp, run, work)
            expect("fanogan: encoder epoch 3 beats GAN epoch 100", r["progress"][1:] == (1, 3) and "/b/" in r["source"].replace("\\", "/"))
            expect("fanogan: not finished at encoder 3", not g["is_finished"](work))
        # Flat checkpoint dataset (option B): files at the dataset root, identified only by run.json.
        with tempfile.TemporaryDirectory() as t2:
            t2 = Path(t2); inp2 = t2 / "input"; work2 = t2 / "working" / "runs" / run; work2.mkdir(parents=True)
            flat = inp2 / "datasets" / "dk0009" / "brainad-ckpt"; flat.mkdir(parents=True)
            torch.save({"epoch": 7, "stage": "encoder"} if model == "fanogan" else {"epoch": 7}, flat / "last.pt")
            (flat / "run.json").write_text(json.dumps({"run": run}))
            other = inp2 / "datasets" / "dk0009" / "other-ckpt"; other.mkdir(parents=True)
            torch.save({"epoch": 90}, other / "last.pt"); (other / "run.json").write_text(json.dumps({"run": "ae_128_s44"}))
            r = g["restore_previous"](inp2, run, work2)
            expect(f"{model}: flat checkpoint dataset recognised by run.json", r is not None and r["progress"][2] == 7)
            expect(f"{model}: flat dataset of another run ignored", "other-ckpt" not in r["source"])

# ---------------- evaluation-job discovery helpers ----------------
nbp = repo / "kaggle/jobs/brainad-eval-final/brainad-eval-final.ipynb"
g = {"json": json, "Path": Path}
exec(cell_containing(nbp, "def find_finished_run"), g)
with tempfile.TemporaryDirectory() as t:
    inp = Path(t)
    make_run(inp / "k1", "ae_128_s42", "train", 100, finished_entries=100, extra={"state": "complete"})
    make_run(inp / "k2", "vae_128_s42", "train", 37, extra={"state": "paused"})
    d, why = g["find_finished_run"](inp, "ae_128_s42"); expect("eval: complete run found", d is not None and why is None)
    d, why = g["find_finished_run"](inp, "vae_128_s42"); expect("eval: paused run skipped with reason", d is None and "paused" in why)
    d, why = g["find_finished_run"](inp, "fanogan_128_s42"); expect("eval: missing run reported", d is None and why == "not attached")
    res = inp / "prev" / "results" / "ae_128_s42"; res.mkdir(parents=True)
    (res / "metrics.json").write_text("{}"); (res / "provenance.json").write_text(json.dumps({"model_pt_sha256": "abc"}))
    expect("eval: earlier result reused for the same model.pt", g["reusable_result"](inp, "ae_128_s42", "abc") == res)
    expect("eval: earlier result NOT reused for a different model.pt", g["reusable_result"](inp, "ae_128_s42", "xyz") is None)

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)

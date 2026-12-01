import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from guard import GUARD

root = Path(sys.argv[1])

def notebook(cells):
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    return nb

def write(slug, cells):
    d = root / slug
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.ipynb").write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"dk0009/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}, indent=2), encoding="utf-8")
    print("wrote", d)

SETUP = r'''
import time
from pathlib import Path
T0 = time.time()
DEADLINE_MIN = 1.5
OUT = Path("/kaggle/working/tt"); OUT.mkdir(parents=True, exist_ok=True)
report = {"test": "internal deadline"}
'''

CHILDREN = r'''
# A stand-in for train.py: a child that runs forever and itself starts a grandchild; both write heartbeats.
(OUT / "grandchild.py").write_text(
    "import time\nwhile True:\n    open(%r, 'a').write(str(time.time()) + '\\n'); time.sleep(1)\n" % str(OUT / "hb_grandchild.txt"))
(OUT / "child.py").write_text(
    "import subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, %r])\n" % str(OUT / "grandchild.py") +
    "open(%r, 'w').write(str(g.pid))\n" % str(OUT / "grandchild_pid.txt") +
    "while True:\n    open(%r, 'a').write(str(time.time()) + '\\n'); time.sleep(1)\n" % str(OUT / "hb_child.txt"))
with stage("long-running child (should be stopped by the deadline)"):
    run([sys.executable, OUT / "child.py"], OUT / "child.log")
with stage("deliberate error (must not stop the notebook)"):
    raise ValueError("boom")
'''

VERIFY = r'''
import psutil
time.sleep(5)
def last_beat(f):
    lines = (OUT / f).read_text().split()
    return float(lines[-1]) if lines else None
gpid = int((OUT / "grandchild_pid.txt").read_text())
alive = psutil.pid_exists(gpid) and psutil.Process(gpid).status() != psutil.STATUS_ZOMBIE
report["verify"] = {
    "stopped_by_deadline": any("deadline reached" in s for s in report["skipped"]),
    "stopped_at_min": report["killed"][0]["at_min"] if report["killed"] else None,
    "child_heartbeat_age_s": round(time.time() - last_beat("hb_child.txt"), 1),
    "grandchild_heartbeat_age_s": round(time.time() - last_beat("hb_grandchild.txt"), 1),
    "grandchild_alive": alive,
    "error_recorded_and_notebook_continued": "deliberate error (must not stop the notebook)" in report["errors"],
}
report["notebook_completed"] = True
save_report()
print(json.dumps(report["verify"], indent=2))
'''
write("brainad-timeout-test-internal", [
    ("markdown", "# Timeout test A: the notebook's own deadline kills child process groups and still finishes normally"),
    ("code", SETUP), ("code", GUARD), ("code", CHILDREN), ("code", VERIFY)])

EXTERNAL = r'''
import os, sys, time, json, subprocess
from pathlib import Path
T0 = time.time()
OUT = Path("/kaggle/working/tt"); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "written_at_start.txt").write_text(f"started {time.time()}\n")
(OUT / "child.py").write_text(
    "import time\nwhile True:\n    open(%r, 'a').write(str(time.time()) + '\\n'); time.sleep(1)\n" % str(OUT / "hb_child.txt"))
subprocess.Popen([sys.executable, str(OUT / "child.py")])
# No deadline here on purpose: the run should be cut off by Kaggle's --timeout (pushed with -t 120).
for i in range(180):
    (OUT / "progress.json").write_text(json.dumps({"t0": T0, "seconds": round(time.time() - T0)}))
    time.sleep(5)
(OUT / "reached_end.txt").write_text("the timeout did NOT stop this run\n")
'''
write("brainad-timeout-test-external", [
    ("markdown", "# Timeout test B: what Kaggle's own --timeout does to a running notebook and its outputs"),
    ("code", EXTERNAL)])

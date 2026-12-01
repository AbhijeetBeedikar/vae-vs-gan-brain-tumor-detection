# Shared deadline guard, inserted verbatim into the smoke-test notebook and the timeout-test notebook.
GUARD = r'''
import os, sys, time, json, signal, subprocess, threading, traceback
from contextlib import contextmanager
from pathlib import Path

class DeadlineHit(Exception):
    pass

class Skip(Exception):
    pass

DEADLINE = T0 + 60 * DEADLINE_MIN       # the notebook stops its own work here, well before Kaggle's hard limit
report.setdefault("errors", {}); report.setdefault("skipped", []); report.setdefault("killed", [])

def remaining():
    return DEADLINE - time.time()

def save_report():
    report["minutes_elapsed"] = round((time.time() - T0) / 60, 2)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=str))

def kill_group(p, why):
    # SIGKILL the child's whole process group (the child and anything it started), then reap it.
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    report["killed"].append({"pid": p.pid, "why": why, "at_min": round((time.time() - T0) / 60, 2)})
    save_report()
    print(f"\n!! killed process group {p.pid}: {why}", flush=True)

def start(args, log_path, cwd=None, env=None):
    # Start a child in its own process group (start_new_session) with output going to a log file.
    lf = open(log_path, "a", encoding="utf-8")
    p = subprocess.Popen(list(map(str, args)), cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    p._log = lf
    return p

def run(args, log_path, cwd=None, env=None, min_needed_s=0):
    # Run a child, echoing its log live; kill its group if the notebook deadline arrives first.
    if remaining() < min_needed_s:
        raise Skip(f"needs ~{min_needed_s:.0f}s, only {remaining():.0f}s left before the deadline")
    print("\n$ " + " ".join(map(str, args)), flush=True)
    t = time.time()
    pos = Path(log_path).stat().st_size if Path(log_path).exists() else 0
    p = start(args, log_path, cwd, env)
    done = threading.Event()
    def _tail():
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            fh.seek(pos)
            while not done.is_set():
                line = fh.readline()
                if line:
                    print(line, end="", flush=True)
                else:
                    time.sleep(0.5)
            print(fh.read(), end="", flush=True)
    threading.Thread(target=_tail, daemon=True).start()
    try:
        rc = p.wait(timeout=max(1.0, remaining()))
    except subprocess.TimeoutExpired:
        kill_group(p, "notebook deadline")
        raise DeadlineHit(f"deadline reached after {time.time() - t:.0f}s: {' '.join(map(str, args))}")
    finally:
        done.set(); time.sleep(0.6); p._log.close()
    if rc != 0:
        raise RuntimeError(f"exit {rc}: {' '.join(map(str, args))} (log: {log_path})")
    return time.time() - t

@contextmanager
def stage(name):
    # Any failure is recorded and the notebook carries on, so the final cells always run and outputs are saved.
    print(f"\n===== {name} ({(time.time() - T0) / 60:.1f} min elapsed, {remaining() / 60:.1f} min to deadline) =====", flush=True)
    try:
        yield
    except (DeadlineHit, Skip) as e:
        report["skipped"].append(f"{name}: {e}"); print(f"-- skipped/stopped: {e}", flush=True)
    except Exception as e:
        report["errors"][name] = traceback.format_exc()[-3000:]; print(f"-- ERROR in {name}: {e!r}", flush=True)
    finally:
        save_report()
'''

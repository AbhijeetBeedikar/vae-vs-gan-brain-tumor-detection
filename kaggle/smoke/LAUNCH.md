# Kaggle smoke test: how to launch and collect

Private kernel `dk0009/brainad-smoke-test`, GPU T4, dataset `dk0009/brainad-processed` (private).
Outputs go to `/kaggle/working/smoke/` only. No credentials are used inside the notebook.

## Launch (from the repo root, after `py -3.14 -P -m kaggle auth login`)

    py -3.14 -P -m kaggle kernels push -p kaggle/smoke --accelerator NvidiaTeslaT4 -t 2100

* The notebook stops its own work at DEADLINE_MIN = 30 min (kills the running child process group,
  skips later stages, still runs the wrap-up cell) and then ends normally, so Kaggle saves outputs
  and releases the GPU by itself.
* `-t` is a PER-CELL timeout (nbclient), not a total limit. 2100 s (35 min) > DEADLINE_MIN, so it
  only fires if a cell hangs. Verified 2026-11-30: even then, files already written are saved.
* Change the deadline: `py -3.14 -P kaggle/smoke/tools/make_smoke_nb.py kaggle/smoke <minutes>`,
  then push with `-t` = (minutes + 5) * 60.

## Monitor and collect

    py -3.14 -P -m kaggle kernels status dk0009/brainad-smoke-test
    py -3.14 -P -m kaggle kernels output dk0009/brainad-smoke-test -p kaggle/smoke/output

`kaggle/smoke/output/smoke/report.json` has every check, timings, errors, skips and the full-run estimate.
Emergency stop: kaggle.com > Your Work > brainad-smoke-test > the running version > Cancel run.

## Timeout verification (2026-11-30, CPU-only private test kernels)

* internal deadline: child + grandchild killed at 1.50 min, error in one stage recorded, notebook COMPLETE,
  outputs saved (`timeout_test_results/internal_deadline_report.json`).
* Kaggle `-t 120`: cell timed out at 120 s, run CANCEL_ACKNOWLEDGED, child stopped at 119 s, files written
  before the cutoff were saved (`timeout_test_results/external_timeout_progress.json`).

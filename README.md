# METIS

METIS estimates how a quantum processor's noise is changing from past error-correction data, and uses that estimate to decode surface codes. v0.1 is a simulation study of whether this helps.

- [Results](reports/v0.1.md)
- [Literature review and proposed paper question](reports/literature-review.md)
- [Distance test of the tracking-accuracy rule](reports/distance-rule.md)
- [Low-data check](experiments/low_data_headroom.md)
- [Design](docs/superpowers/specs/2026-12-24-metis-v0.1-design.md)
- [Implementation plan](docs/superpowers/plans/2026-12-24-metis-v0.1.md)

## Set up

Needs Python 3.11 or later; tested on 3.11, Windows 11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Use `.\.venv\Scripts\python.exe -m metis <command>`, in this order:

| Command | What it does |
|---|---|
| `tune` | Chooses settings on tuning seeds and writes `configs/frozen.toml` |
| `calibrate` | Checks that the filter's 90% intervals cover the truth |
| `headroom` | Measures the most any noise estimate could gain, per scenario |
| `validate` | Runs every method on validation seeds |
| `test` | Runs the locked test once; refuses to run again while `results/test.json` exists |
| `report` | Writes `reports/v0.1.md` and its figures |

`--workers` sets how many trajectories run at once (default 8). It does not change the results.

Run the tests with `.\.venv\Scripts\python.exe -m pytest`.

## Layout

| File | Role |
|---|---|
| `metis/circuits.py` | Surface-code circuits with a noise rate per qubit |
| `metis/scenarios.py` | The seven noise scenarios, S1 to S7 |
| `metis/observations.py` | Syndrome statistics and how they respond to noise |
| `metis/estimators.py` | Sliding window and the METIS filter |
| `metis/decoding.py` | Matching decoders and the fallback gate |
| `metis/runner.py` | Runs all methods on the same shots |
| `metis/tuning.py` | Tuning and calibration checks |
| `metis/evaluation.py`, `metis/report.py` | Statistics, figures and the report |
| `configs/v0.1.toml` | Study design, including the pass criteria |

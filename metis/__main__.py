"""Command line: python -m metis tune | calibrate | headroom | validate | test | report"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tomllib
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from .decoding import GateParams
from .estimators import FilterParams
from .runner import Settings, Task, run_all

STUDY, FROZEN, RESULTS = Path("configs/v0.1.toml"), Path("configs/frozen.toml"), Path("results")


def load_settings(study: dict) -> Settings:
    s = Settings(**{k: study[k] for k in ("root_seed", "epochs", "shots", "base_p")})
    if FROZEN.exists():
        t = tomllib.loads(FROZEN.read_text(encoding="utf-8"))
        s = replace(s, window=t["window"], window_prior_sd=t["window_prior_sd"],
                    filter=FilterParams(**t["filter"]), gate=GateParams(**t["gate"]))
    return s


def write_frozen(s: Settings) -> None:
    lines = ["# Written by `python -m metis tune`. Do not edit after the test run.",
             f"window = {s.window}", f"window_prior_sd = {s.window_prior_sd}"]
    for name in ("filter", "gate"):
        lines += ["", f"[{name}]"] + [f"{k} = {v}" for k, v in asdict(getattr(s, name)).items()]
    FROZEN.write_text("\n".join(lines) + "\n", encoding="utf-8")


def progress(done, total):
    if done % max(1, total // 10) == 0 or done == total:
        print(f"  {done}/{total} trajectories", flush=True)


def run(name: str, tasks: list[Task], s: Settings, workers: int, study: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    start = time.time()
    results = run_all(tasks, s, workers, progress)
    packages = {p: version(p) for p in ("stim", "pymatching", "numpy", "scipy")}
    (RESULTS / f"{name}.json").write_text(json.dumps({
        "study": study, "settings": asdict(s), "packages": packages,
        "python": platform.python_version(), "seconds": round(time.time() - start, 1),
        "results": results}, indent=1), encoding="utf-8")
    print(f"wrote results/{name}.json in {time.time() - start:.0f}s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="metis")
    ap.add_argument("command", choices=("tune", "calibrate", "headroom", "validate", "test", "report"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    study = tomllib.loads(STUDY.read_text(encoding="utf-8"))
    s = load_settings(study)
    locked = RESULTS / "test.json"

    def tasks(split, count, **kw):
        return [Task(split, sc, d, i, **kw) for d in study["distances"]
                for sc in study["scenarios"] for i in range(count)]

    n = study["trajectories"]
    if args.command == "tune":
        if locked.exists():
            print("Refused: the locked test has run, so settings must not change.")
            return 1
        from .tuning import tune
        write_frozen(tune(s, args.workers))
    elif args.command == "calibrate":
        from .tuning import check_coverage
        table = check_coverage(s, args.workers)
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "calibration.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
        for k, (ahead, after) in table.items():
            print(f"{k:8s} forecast {ahead:.3f}  filtered {after:.3f}")
    elif args.command == "headroom":
        run("headroom", tasks("validation", n["headroom"], headroom_only=True), s, args.workers, study)
    elif args.command == "validate":
        run("validation", tasks("validation", n["validation"]), s, args.workers, study)
        run("validation_z", [replace(t, basis="z") for t in tasks("validation", 4)
                             if t.scenario in ("S1", "S6")], s, args.workers, study)
    elif args.command == "test":
        if locked.exists():
            print("Refused: results/test.json exists. The locked test runs once.")
            return 1
        if not FROZEN.exists():
            print("Refused: run `python -m metis tune` first.")
            return 1
        run("test", tasks("test", n["test"]), s, args.workers, study)
    else:
        from .report import write_report
        print("wrote", write_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

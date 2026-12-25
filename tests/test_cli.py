import shutil
from pathlib import Path

from metis.__main__ import main

ROOT = Path(__file__).parent.parent


def test_locked_test_runs_once_and_blocks_retuning(tmp_path, monkeypatch, capsys):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/test.json").write_text("{}")
    assert main(["test"]) == 1 and main(["tune"]) == 1
    assert capsys.readouterr().out.count("Refused") == 2
    assert (tmp_path / "results/test.json").read_text() == "{}"

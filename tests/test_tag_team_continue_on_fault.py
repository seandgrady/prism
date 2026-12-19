"""Review runs: a worker's `verdict: FAULT` is a finding, and `continue_on_fault` lets later stages run.

The default (halt dependent stages on any failed worker, FAULT included) is unchanged.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

from prism.tag_team import TagTeamPlan, TagTeamWorkerPlan, main, run_tag_team


def _worker(wid: str, stage: int, path: str) -> TagTeamWorkerPlan:
    return TagTeamWorkerPlan(
        worker_id=wid,
        role="Audit",
        axis="model",
        stage=stage,
        depends_on=[],
        owned_paths=[path],
        steer_azimuth_deg=0.0,
        steer_elevation_deg=0.0,
        vbap_power_pct=100.0,
        raw_tokens=10,
        brief_tokens=10,
        compression_ratio=1.0,
        savings_pct=0.0,
        imd_risk=0.0,
        imd_severity="low",
        brief_text=f"review {path}",
    )


def _plan(root: Path) -> TagTeamPlan:
    workers = [
        _worker("w1-foo", 1, "acme/foo.py"),
        _worker("w2-bar", 2, "acme/bar.py"),
        _worker("w3-baz", 3, "acme/baz.py"),
    ]
    return TagTeamPlan(
        run_id="r-acme",
        root=str(root),
        task="find inputs that make foo raise",
        total_files=3,
        workers_requested=1,
        delay_lines_required=3,
        budget_per_worker=1000,
        raw_tokens_total=30,
        brief_tokens_total=30,
        compression_ratio=1.0,
        savings_pct=0.0,
        imd_splits_applied=2,
        repo_ir={},
        bformat_summary={},
        workers=workers,
    )


_FAULT_CMD = f"{sys.executable} -c \"import sys; sys.stdin.read(); print('verdict: FAULT'); print('foo(None) raises')\""
_CRASH_CMD = f"{sys.executable} -c \"import sys; sys.stdin.read(); sys.exit(2)\""


def test_fault_halts_later_stages_by_default(tmp_path: Path) -> None:
    res = run_tag_team(_plan(tmp_path), runner="cmd", cmd_template=_FAULT_CMD, execute=True,
                       state_dir=tmp_path / "st", readonly=True)
    assert res["halted_stage"] == 1
    assert res["completed_workers"] == ["w1-foo"]


def test_continue_on_fault_runs_every_stage(tmp_path: Path) -> None:
    res = run_tag_team(_plan(tmp_path), runner="cmd", cmd_template=_FAULT_CMD, execute=True,
                       state_dir=tmp_path / "st", readonly=True, continue_on_fault=True)
    assert res["completed_workers"] == ["w1-foo", "w2-bar", "w3-baz"]
    assert res["halted_stage"] is None
    assert all(r["verdict"] == "FAULT" and r["ok"] is False for r in res["results"])
    assert res["ok"] is False  # findings still make the run not-ok


def test_continue_on_fault_still_halts_on_a_crash(tmp_path: Path) -> None:
    res = run_tag_team(_plan(tmp_path), runner="cmd", cmd_template=_CRASH_CMD, execute=True,
                       state_dir=tmp_path / "st", readonly=True, continue_on_fault=True)
    assert res["halted_stage"] == 1
    assert res["completed_workers"] == ["w1-foo"]


def test_run_help_documents_opt_in_target_workers_and_runner_fallback(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "--continue-on-fault" in out
    assert "target" in out and "IMD" in out
    assert "codex" in out and "--runner claude" in out

"""Worker FAULT verdict detection in every markdown form, and `tag-team relay` exit codes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from prism._tag_team_runners import _WORKER_FAULT_RE
from prism.tag_team import main as tag_team_main


@pytest.mark.parametrize(
    "line",
    [
        "verdict: FAULT",
        "- verdict: FAULT",
        "* verdict = FAULT",
        "- verdict: **FAULT**",
        "- **verdict:** FAULT",
        "**verdict:** FAULT",
        "- **verdict**: FAULT",
        "- __verdict:__ FAULT",
        "- `verdict`: `FAULT`",
        "+ verdict: FAULT",
        "3. **verdict:** FAULT",
        "## Verdict: FAULT",
        "> - **verdict:** FAULT",
        "verdict(FAULT)",
        "| **verdict** | FAULT |",
        "  - **Verdict:** **FAULT** (foo() drops the last row)",
    ],
)
def test_fault_verdict_seen_in_every_markdown_form(line: str) -> None:
    text = f"- branch: fix/foo\n- head_sha: abc123\n{line}\n"
    assert _WORKER_FAULT_RE.search(text), line


@pytest.mark.parametrize(
    "line",
    [
        "verdict: HOLDS",
        "- **verdict:** HOLDS",
        "- verdict(HOLDS|FAULT)",
        "end with verdict(HOLDS|FAULT).",
        "no FAULT found; verdict: HOLDS",
        "- **verdict:** FAULTLESS",
        "- verdicts: FAULT_TOLERANT",
        "the acme.foo verdict: FAULT was considered and rejected",
    ],
)
def test_holds_and_prose_are_not_faults(line: str) -> None:
    assert not _WORKER_FAULT_RE.search(line), line


def _done(wid: str, ok: bool, changed: list[str] | None = None, owned: list[str] | None = None) -> dict:
    return {
        "event": "worker_done",
        "worker_id": wid,
        "stage": 1,
        "ok": ok,
        "exit_code": 0,
        "duration_s": 1.0,
        "owned_paths": owned or [f"acme/{wid}.py"],
        "changed_files": changed if changed is not None else [],
    }


def _board(sdir: Path, events: list[dict]) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "board.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return sdir


def _plan(n: int) -> dict:
    return {"event": "plan", "run_id": "acme-run", "workers": n, "readonly": True}


def test_relay_exit_clean_is_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sdir = _board(tmp_path / "s", [_plan(2), _done("w1", True), _done("w2", True)])
    assert tag_team_main(["relay", "--state-dir", str(sdir)]) == 0
    assert (sdir / "baton.md").is_file()
    assert capsys.readouterr().err == ""


def test_relay_worker_failure_is_one_and_names_the_baton(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sdir = _board(tmp_path / "s", [_plan(2), _done("w1", True), _done("w2", False)])
    assert tag_team_main(["relay", "--state-dir", str(sdir)]) == 1
    captured = capsys.readouterr()
    assert "PRISM TAG-TEAM RELAY BATON" in captured.out
    assert (sdir / "baton.md").is_file()
    # The non-zero exit must not read as "no baton": stderr says it was built and why it is non-zero.
    assert "baton built" in captured.err and str(sdir / "baton.md") in captured.err
    assert "w2" in captured.err


def test_relay_lost_worker_is_one(tmp_path: Path) -> None:
    sdir = _board(tmp_path / "s", [_plan(3), _done("w1", False)])
    assert tag_team_main(["relay", "--state-dir", str(sdir)]) == 1


def test_relay_write_integrity_breach_is_three(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sdir = _board(
        tmp_path / "s",
        [_plan(2), _done("w1", True, changed=["acme/w1.py", "acme/shared.py"]), _done("w2", True, changed=["acme/shared.py"])],
    )
    assert tag_team_main(["relay", "--state-dir", str(sdir)]) == 3
    assert "baton built" in capsys.readouterr().err
    # Integrity outranks worker failures.
    sdir2 = _board(
        tmp_path / "s2",
        [_plan(2), _done("w1", False, changed=["acme/other.py"]), _done("w2", True)],
    )
    assert tag_team_main(["relay", "--state-dir", str(sdir2)]) == 3


def test_relay_no_board_is_two(tmp_path: Path) -> None:
    assert tag_team_main(["relay", "--state-dir", str(tmp_path / "missing")]) == 2


def test_relay_ok_if_built_opt_in(tmp_path: Path) -> None:
    sdir = _board(tmp_path / "s", [_plan(2), _done("w1", True), _done("w2", False)])
    assert tag_team_main(["relay", "--state-dir", str(sdir), "--ok-if-built"]) == 0
    assert tag_team_main(["relay", "--state-dir", str(tmp_path / "missing"), "--ok-if-built"]) == 2


def test_relay_json_output_is_unchanged_by_exit_note(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sdir = _board(tmp_path / "s", [_plan(2), _done("w1", True), _done("w2", False)])
    assert tag_team_main(["relay", "--state-dir", str(sdir), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["workers"][1]["worker_id"] == "w2"

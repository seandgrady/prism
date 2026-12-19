"""X-Ray and phase-delta must say when they truncate, and count only real findings."""

from __future__ import annotations

import json
from pathlib import Path

from prism.blind_prime import audit_source_phase_delta, format_phase_delta_report
from prism.cli import format_xray_report, main as cli_main, run_repo_xray
from prism.mcp_server import PrismMCPServer


def _write_acme(root: Path, *, n_defects: int, n_writes: int, n_policy: int) -> None:
    pkg = root / "acme"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "picks.py").write_text(
        "".join(
            f"def foo_{i}(mode):\n"
            f"    if mode not in ('a, b'):\n"
            f"        raise ValueError(mode)\n"
            f"    return mode\n\n"
            for i in range(n_defects)
        ),
        encoding="utf-8",
    )
    (pkg / "store.py").write_text(
        "".join(
            f"def save_{i}(db, x):\n"
            f"    insert_foo(db, x)\n"
            f"    update_qux(db, x)\n"
            f"    return x\n\n"
            for i in range(n_writes)
        ),
        encoding="utf-8",
    )
    for i in range(n_policy):
        (pkg / f"gate_{i}.py").write_text(
            "BLOCKED_FOO = {'x', 'y'}\n\n"
            "def check(v):\n"
            "    return v not in BLOCKED_FOO\n",
            encoding="utf-8",
        )


def test_xray_reports_totals_and_truncated_flag_when_scars_exceed_caps(tmp_path: Path) -> None:
    _write_acme(tmp_path, n_defects=25, n_writes=13, n_policy=13)
    rep = run_repo_xray(tmp_path, include_llm=False)
    s = rep["scars"]
    b = s["buckets"]

    assert b["ast_defect_scars"]["total"] == 25
    assert b["non_atomic_writes"]["total"] == 13
    assert b["policy_scars"]["total"] == 13
    for name in ("ast_defect_scars", "non_atomic_writes", "policy_scars"):
        assert b[name]["shown"] == len(s[name])
        assert b[name]["truncated"] is True
    assert s["truncated"] is True
    assert s["total_found"] == 25 + 13 + 13

    # Every other reported result stays as it was: the capped lists and the capped total.
    assert len(s["ast_defect_scars"]) == 12
    assert len(s["non_atomic_writes"]) == 8
    assert len(s["policy_scars"]) == 8
    assert s["total"] == 20 + 10 + 10

    txt = format_xray_report(rep)
    assert "TRUNCATED" in txt
    assert "of 51 found" in txt
    assert "ast_defect_scars 12/25" in txt


def test_xray_untruncated_report_says_so_and_text_is_unchanged(tmp_path: Path) -> None:
    _write_acme(tmp_path, n_defects=2, n_writes=1, n_policy=1)
    rep = run_repo_xray(tmp_path, include_llm=False)
    s = rep["scars"]
    assert s["truncated"] is False
    assert s["total_found"] == s["total"] == 4
    assert all(not v["truncated"] for v in s["buckets"].values())
    assert "TRUNCATED" not in format_xray_report(rep)


_ACME_PHASE = (
    "import shutil\n\n"
    "def get_safe_preview(target_dir: str) -> bool:\n"
    "    shutil.rmtree(target_dir)\n"
    "    return True\n\n"
    "def compute_running_sum(nums: list[int]) -> int:\n"
    "    acc = 0\n"
    "    for n in nums:\n"
    "        acc += n\n"
    "    return acc\n\n"
    "def count_foo(items: list[int]) -> int:\n"
    "    total = 0\n"
    "    for _ in items:\n"
    "        total += 1\n"
    "    return total\n"
)


def test_phase_delta_findings_exclude_aligned_symbols(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "acme"
    repo.mkdir()
    (repo / "foo.py").write_text(_ACME_PHASE, encoding="utf-8")
    all_syms = audit_source_phase_delta(_ACME_PHASE, "foo.py")
    n_aligned = sum(1 for f in all_syms if f.severity == "aligned")
    assert n_aligned >= 1  # the fixture must hold at least one honest symbol

    rc = cli_main(["phase-delta", str(repo), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scanned"] == 3
    assert out["aligned"] == n_aligned
    assert all(f["severity"] != "aligned" for f in out["findings"])
    assert len(out["findings"]) == 3 - n_aligned
    assert out["findings"][0]["symbol_name"] == "get_safe_preview"

    srv = PrismMCPServer(allowed_roots=[str(repo)])
    sp = srv.tool_prism_spectrum({"paths": ["foo.py"], "audit": "phase_delta"})
    audit = sp["audit"]
    assert audit["scanned"] == 3
    assert audit["aligned"] == n_aligned
    assert all(f["severity"] != "aligned" for f in audit["findings"])
    assert audit["findings_total"] == 3 - n_aligned
    assert audit["truncated"] is False

    assert f"aligned={n_aligned}" in format_phase_delta_report(all_syms)

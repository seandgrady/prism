"""The `max_files` cap on the code graph must never drop test files ahead of source files.

Keeping the alphabetical head of the file list put a `tests/` directory past the cut on any
repository with more source files than the cap, and `scan_open_triads` then reported a tested
hub as untested. A truncated graph must also say how many files the cap left out.
"""
from __future__ import annotations

from pathlib import Path

from prism.autocomplete import scan_open_triads
from prism.eidophone import build_code_graph


def _acme_repo(root: Path, n_callers: int) -> None:
    """`acme/foo.py` is a hub imported by many `acme/m*.py`; `tests/test_foo.py` covers it.
    `acme/baz.py` is a hub no test reaches. `acme/` sorts before `tests/`, so an alphabetical
    cut drops `tests/test_foo.py` first."""
    pkg = root / "acme"
    pkg.mkdir()
    (pkg / "foo.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    (pkg / "baz.py").write_text("def baz():\n    return 2\n", encoding="utf-8")  # an untested hub
    for i in range(n_callers):
        (pkg / f"m{i:02d}.py").write_text(
            "from acme import baz, foo\n\ndef bar():\n    return foo.foo() + baz.baz()\n", encoding="utf-8"
        )
    # A test that sorts first and covers nothing, so the old cut still left the graph one test.
    (pkg / "a_test.py").write_text("import os\n", encoding="utf-8")
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_foo.py").write_text(
        "from acme import foo\n\ndef test_foo():\n    assert foo.foo() == 1\n", encoding="utf-8"
    )


def test_cap_keeps_test_files_and_reports_truncation(tmp_path: Path) -> None:
    _acme_repo(tmp_path, n_callers=30)
    g = build_code_graph(tmp_path, max_files=20)
    assert "tests/test_foo.py" in g.test_nodes
    assert len(g.nodes) + len(g.test_nodes) == 20
    assert g.files_dropped == 34 - 20


def test_uncapped_graph_reports_no_truncation(tmp_path: Path) -> None:
    _acme_repo(tmp_path, n_callers=6)
    g = build_code_graph(tmp_path, max_files=2000)
    assert g.files_dropped == 0
    assert "tests/test_foo.py" in g.test_nodes


def test_open_triads_does_not_call_a_tested_hub_untested_when_capped(tmp_path: Path) -> None:
    _acme_repo(tmp_path, n_callers=30)
    uncapped = scan_open_triads(tmp_path, min_degree=4)
    assert [r["file"] for r in uncapped] == ["acme/baz.py"]
    assert "graph_files_dropped" not in uncapped[0]
    capped = scan_open_triads(tmp_path, min_degree=4, max_files=20)
    assert [r["file"] for r in capped] == ["acme/baz.py"], capped
    assert capped[0]["graph_files_dropped"] == 14

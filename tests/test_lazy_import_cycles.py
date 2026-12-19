"""Function-local (lazy) imports break import-time cycles, so they must not be counted as cycle edges."""

from __future__ import annotations

from pathlib import Path

from prism.eidophone import (
    build_code_graph,
    build_code_graph_from_sources,
    compute_graph_spectrum,
    find_rootless_cycles,
)
from prism.skeleton import extract_skeleton

_FOO = "from acme import bar\n\n\ndef foo():\n    return bar.baz() + 1\n"
_BAR_LAZY = "def baz():\n    from acme import foo  # lazy: foo imports this module\n    return 1 if foo else 0\n"
_BAR_EAGER = "from acme import foo\n\n\ndef baz():\n    return 1 if foo else 0\n"


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, txt in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")


def test_lazy_back_edge_is_a_low_severity_loop_not_a_cycle(tmp_path: Path) -> None:
    _write(tmp_path, {"acme/__init__.py": "", "acme/foo.py": _FOO, "acme/bar.py": _BAR_LAZY})
    g = build_code_graph(tmp_path)
    cyc = find_rootless_cycles(g)
    assert cyc["cycle_count"] == 0, cyc
    assert cyc["cycle_nodes"] == 0
    assert cyc["asymmetry_ratio"] == 1.0
    assert cyc["lazy_cycle_count"] == 1
    loop = cyc["lazy_cycles"][0]
    assert loop["files"] == ["acme/bar.py", "acme/foo.py"]
    assert loop["severity"] == "low"
    assert loop["lazy_edges"] == [{"src": "acme/bar.py", "dst": "acme/foo.py"}]
    # The lazy edge stays in the graph for every other measure.
    pairs = {(g.nodes[u], g.nodes[v]) for u, v, _ in g.directed_edges}
    assert ("acme/bar.py", "acme/foo.py") in pairs

    # Opt back in to the old behaviour: every import is a cycle edge.
    old = find_rootless_cycles(g, include_lazy=True)
    assert old["cycle_count"] == 1
    assert old["lazy_cycle_count"] == 0


def test_module_level_back_edge_is_still_a_cycle(tmp_path: Path) -> None:
    _write(tmp_path, {"acme/__init__.py": "", "acme/foo.py": _FOO, "acme/bar.py": _BAR_EAGER})
    cyc = find_rootless_cycles(build_code_graph(tmp_path))
    assert cyc["cycle_count"] == 1
    assert cyc["cycles"][0]["severity"] == "medium"
    assert cyc["lazy_cycle_count"] == 0


def test_mixed_lazy_and_module_level_import_counts_as_module_level(tmp_path: Path) -> None:
    both = "from acme import foo\n\n\ndef baz():\n    from acme import foo as f2\n    return f2 is foo\n"
    _write(tmp_path, {"acme/__init__.py": "", "acme/foo.py": _FOO, "acme/bar.py": both})
    cyc = find_rootless_cycles(build_code_graph(tmp_path))
    assert cyc["cycle_count"] == 1
    assert cyc["lazy_cycle_count"] == 0


def test_imports_under_module_level_try_if_and_class_bodies_run_at_import_time(tmp_path: Path) -> None:
    variants = {
        "try": "try:\n    from acme import foo\nexcept ImportError:\n    foo = None\n",
        "if": "import sys\nif sys:\n    from acme import foo\n",
        "class": "class Baz:\n    from acme import foo\n",
    }
    for name, bar_src in variants.items():
        root = tmp_path / name
        _write(root, {"acme/__init__.py": "", "acme/foo.py": _FOO, "acme/bar.py": bar_src})
        cyc = find_rootless_cycles(build_code_graph(root))
        assert cyc["cycle_count"] == 1, (name, cyc)


def test_in_memory_graph_with_symbol_edges_treats_lazy_back_edge_as_lazy() -> None:
    sources = {"acme/__init__.py": "", "acme/foo.py": _FOO, "acme/bar.py": _BAR_LAZY}
    events = {k: extract_skeleton(v, k) for k, v in sources.items()}
    for g in (
        build_code_graph_from_sources(sources),
        build_code_graph_from_sources(sources, events_by_path=events),
    ):
        cyc = find_rootless_cycles(g)
        assert cyc["cycle_count"] == 0, cyc
        assert cyc["lazy_cycle_count"] == 1
    spec = compute_graph_spectrum(sources, events)
    assert spec["dependency_cycles_count"] == 0


def test_xray_report_counts_only_import_time_cycles(tmp_path: Path) -> None:
    from prism.llm_anatomy import audit_triad_repo_spectral

    _write(tmp_path, {"acme/__init__.py": "", "acme/foo.py": _FOO, "acme/bar.py": _BAR_LAZY})
    rc = audit_triad_repo_spectral(tmp_path)["rootless_cycles"]
    assert rc["cycle_count"] == 0
    assert rc["lazy_cycle_count"] == 1

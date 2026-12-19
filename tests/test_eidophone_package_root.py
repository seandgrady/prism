"""build_code_graph pointed at a package directory must still resolve the package's
absolute self-imports (`from acme.foo import x` scanned from inside `acme/`)."""
from __future__ import annotations

from pathlib import Path

from prism.eidophone import build_code_graph


def _edge_names(g) -> set[tuple[str, str]]:
    return {(g.nodes[u], g.nodes[v]) for u, v, _ in g.directed_edges}


def _mk_acme(base: Path) -> Path:
    pkg = base / "acme"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "foo.py").write_text("from acme import bar\nfrom acme.sub.baz import qux\n\ndef foo():\n    return bar.bar() + qux()\n")
    (pkg / "bar.py").write_text("import acme.sub.baz\n\ndef bar():\n    return acme.sub.baz.qux()\n")
    (pkg / "sub" / "__init__.py").write_text("")
    (pkg / "sub" / "baz.py").write_text("from .. import foo\n\ndef qux():\n    return 1\n")
    tests = pkg / "tests"
    tests.mkdir()
    (tests / "test_foo.py").write_text("from acme.foo import foo\n\ndef test_foo():\n    assert foo()\n")
    return pkg


EXPECTED = {
    ("foo.py", "bar.py"),
    ("foo.py", "sub/baz.py"),
    ("bar.py", "sub/baz.py"),
    ("sub/baz.py", "foo.py"),
}


def test_package_dir_scan_resolves_absolute_self_imports(tmp_path: Path) -> None:
    pkg = _mk_acme(tmp_path)
    g = build_code_graph(pkg)
    assert EXPECTED <= _edge_names(g)
    assert g.test_to_src.get("tests/test_foo.py") == ("foo.py",)
    # Only the empty __init__.py files stand alone.
    assert {g.nodes[i] for i in g.isolated_indices} == {"__init__.py", "sub/__init__.py"}


def test_package_dir_scan_matches_repo_root_scan(tmp_path: Path) -> None:
    pkg = _mk_acme(tmp_path)
    from_root = {(a.removeprefix("acme/"), b.removeprefix("acme/")) for a, b in _edge_names(build_code_graph(tmp_path))}
    assert _edge_names(build_code_graph(pkg)) == from_root


def test_nested_package_dir_scan_uses_dotted_prefix(tmp_path: Path) -> None:
    pkg = _mk_acme(tmp_path)
    g = build_code_graph(pkg / "sub")
    # sub/baz.py only imports outside the scanned dir: nothing to link, nothing invented.
    assert g.directed_edges == ()
    (pkg / "sub" / "zed.py").write_text("from acme.sub import baz\n")
    g = build_code_graph(pkg / "sub")
    assert _edge_names(g) == {("zed.py", "baz.py")}


def test_plain_dir_named_like_an_import_is_not_aliased(tmp_path: Path) -> None:
    # No __init__.py: `acme` is not a package, so `acme.foo` must not resolve to ./foo.py.
    d = tmp_path / "acme"
    d.mkdir()
    (d / "foo.py").write_text("def foo():\n    return 1\n")
    (d / "main.py").write_text("from acme.foo import foo\n")
    assert build_code_graph(d).directed_edges == ()


def test_root_relative_name_wins_a_prefixed_collision(tmp_path: Path) -> None:
    # acme/acme/foo.py is `acme.foo` root-relative; acme/foo.py must not take that name.
    pkg = tmp_path / "acme"
    (pkg / "acme").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "foo.py").write_text("from .acme import foo\n")
    (pkg / "acme" / "__init__.py").write_text("")
    (pkg / "acme" / "foo.py").write_text("def foo():\n    return 1\n")
    (pkg / "main.py").write_text("from acme.foo import foo\nfrom . import bar\n")
    (pkg / "bar.py").write_text("")
    edges = _edge_names(build_code_graph(pkg))
    assert ("main.py", "acme/foo.py") in edges
    assert ("main.py", "foo.py") not in edges
    assert ("main.py", "bar.py") in edges
    assert ("foo.py", "acme/foo.py") in edges

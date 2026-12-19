"""Code Eidophone — Discrete Spectral Graph Partitioning & Nodal-Line Analyzer (zero external deps).

Treats a codebase dependency graph G = (V, E, W) like Margaret Watts-Hughes's Eidophone
(the vocal/membrane cousin of Chladni plates):

    L_sym = I - D^{-1/2} A D^{-1/2},      L_sym * u_k = lambda_k * u_k

Sweeping resonant frequencies 0 = lambda_0 <= lambda_1 <= lambda_2 <= ... <= lambda_K:
  - Vibrating lobes (psi_k >> 0 vs psi_k << 0) reveal the codebase's TRUE decoupled subsystems
    regardless of folder names (Cheeger's inequality).
  - Nodal lines (|psi_k| ~ 0) pinpoint the EXACT load-bearing bridge/interface files where
    edits trigger global rebuilds (Wave 0 Interface Freeze for `prism/build_planner.py`).
  - Edge tension w_ij * (psi_k(i) - psi_k(j))^2 ranks the exact 1-3 import/call edges to cut
    to decouple a monolith cleanly.
  - Eigengap Delta_k = lambda_{k+1} - lambda_k identifies the natural subsystem count K*.
  - Dual-Laplacian Modal Mismatch compares static code coupling (L_code) against git commit
    co-change coupling (L_git) to surface invisible implicit contracts (files edited together
    with zero static import edge).

100% pure Python standard library (zero numpy/scipy dependencies):
  - Small components (n <= 64): exact dense symmetric Jacobi eigensolver.
  - Large components (n > 64): full-reorthogonalized Sparse Lanczos on M = 2I - L_sym
    orthogonal to the exact DC mode v_0 = D^{1/2} 1 / ||D^{1/2} 1||, plus Jacobi on T_m.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import pathlib
import re
import subprocess
from typing import Any, Mapping, Sequence

from ._js_paths import JsPathConfigFinder, alias_candidates

__all__ = [
    "CodeGraph",
    "build_code_graph",
    "build_code_graph_from_sources",
    "compute_graph_spectrum",
    "find_rootless_cycles",
    "find_fiedler_hinge_scissors",
    "tokenize_unicode_morphemes",
    "blind_laplacian_poles",
    "solve_laplacian_modes",
    "sweep_eidophone",
    "analyze_modal_mismatch",
]

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "target",
        "dist",
        "build",
        "output",
        "data",
        "scratch",
        "scratchpad",
        "test_artifacts",
        ".prism_hub",
    }
)

_JS_IMPORT_RX = re.compile(
    r"""(?:(?:import|export)\s+(?:[^'"]+\s+from\s+)?|require\s*\(\s*)['"](\.[^'"]+)['"]"""
)
_JS_IMPORT_STMT_HEAD = (
    r"""(?:(?:^|[;\n])[ \t]*(?P<kw>import|export)\s+(?P<clause>[^'";=]+?)\s+from\s+|"""
    r"""(?:^|[;\n])[ \t]*import\s+|require\s*\(\s*)"""
)
_JS_IMPORT_STMT_RX = re.compile(_JS_IMPORT_STMT_HEAD + r"""['"](?P<spec>\.[^'"]+)['"]""")
# Bare (non-relative, non-absolute) specifiers; only read where a tsconfig/jsconfig gives aliases.
_JS_BARE_IMPORT_STMT_RX = re.compile(_JS_IMPORT_STMT_HEAD + r"""['"](?P<spec>[^'"./\s][^'"\s]*)['"]""")
_JS_TYPE_PREFIX_RX = re.compile(r"^type(?:\s|\{|\*)")
_JS_INLINE_TYPE_SPEC_RX = re.compile(r"^type\s+[A-Za-z_$]")
_CPP_INCLUDE_RX = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_RUST_MOD_RX = re.compile(r"^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.MULTILINE)
_RUST_USE_RX = re.compile(r"\buse\s+(?:crate|super)::([A-Za-z0-9_:]+)")
_SWIFT_DECL_RX = re.compile(
    r"^(?:(?:@[A-Za-z_][A-Za-z0-9_]*(?:\([^)\n]*\))?\s+)*)"
    r"(?:(?P<vis>public|private|fileprivate|internal|open)\s+)?"
    r"(?:(?:final|indirect|nonisolated|convenience|required|override)\s+)*"
    r"(?:struct|class|enum|protocol|actor|typealias)\s+([A-Z][A-Za-z0-9_]{2,63})\b",
    re.MULTILINE,
)
_SWIFT_IDENT_RX = re.compile(r"\b([A-Z][A-Za-z0-9_]{2,63})\b")
_SWIFT_LINE_COMMENT_RX = re.compile(r"//[^\n]*")
_SWIFT_STOP_TYPES: frozenset[str] = frozenset(
    {
        "View", "App", "Scene", "Body", "Error", "Result", "State", "Binding",
        "Config", "Data", "Item", "Node", "Keys", "CodingKeys", "Coordinator",
        "Preview", "Previews", "Builder", "Factory", "Helper", "Utils", "Types",
        "Model", "Models", "Style", "Theme", "Color", "Font", "Text", "Image",
        "String", "Int", "Double", "Float", "Bool", "Array", "Dictionary", "Set",
        "Date", "URL", "UUID", "Task", "Actor", "MainActor", "Codable", "Hashable",
        "Equatable", "Identifiable", "Sendable", "ObservableObject",
    }
)

_SUPPORTED_GRAPH_EXTS: frozenset[str] = frozenset(
    {".py", ".mjs", ".cjs", ".js", ".jsx", ".ts", ".tsx", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".rs", ".swift"}
)


@dataclass(frozen=True)
class CodeGraph:
    """Directed & undirected module dependency graph plus test-to-source edges."""

    root: str
    nodes: tuple[str, ...]  # non-test source files (relative POSIX paths)
    test_nodes: tuple[str, ...]  # test files (relative POSIX paths)
    directed_edges: tuple[tuple[int, int, float], ...]  # (src_idx -> dep_idx, weight)
    undirected_adj: tuple[tuple[tuple[int, float], ...], ...]  # adj[u] = ((v, w), ...)
    test_to_src: Mapping[str, tuple[str, ...]]  # test_rel -> directly imported/referenced src_rels
    components: tuple[tuple[int, ...], ...]  # connected components of `nodes` sorted desc by size
    isolated_indices: tuple[int, ...]  # zero-degree source nodes
    files_dropped: int = 0  # graph-eligible files the `max_files` cap left out (0 = complete)
    # (src_idx, dep_idx) pairs whose only Python imports are function-local (lazy): they do not run at import time
    lazy_edges: frozenset[tuple[int, int]] = frozenset()


def _is_test_rel(rel: str) -> bool:
    raw_parts = rel.replace("\\", "/").split("/")
    parts = [p.lower() for p in raw_parts]
    raw_name = raw_parts[-1]
    name = parts[-1]
    if any(p in ("test", "tests", "__tests__", "spec") for p in parts[:-1]):
        return True
    if any(rp.endswith("Tests") for rp in raw_parts[:-1]):
        return True
    if (
        name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", "_test.rs"))
        or name.endswith(
            (
                ".test.mjs",
                ".test.cjs",
                ".test.js",
                ".test.jsx",
                ".test.ts",
                ".test.tsx",
                ".spec.mjs",
                ".spec.cjs",
                ".spec.js",
                ".spec.jsx",
                ".spec.ts",
                ".spec.tsx",
            )
        )
        or raw_name.endswith(("Tests.swift", "Test.swift"))
    ):
        return True
    return False


def _is_type_only_js_clause(clause: str) -> bool:
    c = clause.strip()
    if not c:
        return False
    if _JS_TYPE_PREFIX_RX.match(c):
        return True
    if c.startswith("{") and c.endswith("}"):
        inner = c[1:-1].strip()
        if not inner:
            return True
        specs = [s.strip() for s in inner.split(",") if s.strip()]
        if specs and all(_JS_INLINE_TYPE_SPEC_RX.match(s) for s in specs):
            return True
    return False


def _extract_js_imports_split(
    txt: str, rx: re.Pattern[str] = _JS_IMPORT_STMT_RX
) -> tuple[list[str], list[str], set[str]]:
    """Split JS/TS relative imports into `(runtime_specs, type_only_specs, type_only_symbols)`."""
    runtime_specs: list[str] = []
    type_only_specs: list[str] = []
    type_only_syms: set[str] = set()
    for m in rx.finditer(txt):
        clause = m.group("clause")
        spec = m.group("spec")
        if clause is not None and _is_type_only_js_clause(clause):
            type_only_specs.append(spec)
            for ident in _SYM_WORD_RX.findall(clause):
                if ident not in ("type", "from"):
                    type_only_syms.add(ident)
            continue
        runtime_specs.append(spec)
    return runtime_specs, type_only_specs, type_only_syms


def _extract_js_runtime_imports(txt: str) -> list[str]:
    """Extract relative JS/TS import/export/require specifiers, skipping pure `import type` / `export type` edges."""
    runtime_specs, _, _ = _extract_js_imports_split(txt)
    return runtime_specs


def _strip_js_type_only_imports(txt: str) -> str:
    """Remove pure `import type` / `export type` statements so type-only clauses do not pollute symbol scans."""
    def _repl(m: re.Match[str]) -> str:
        clause = m.group("clause")
        if clause is not None and _is_type_only_js_clause(clause):
            return ""
        return m.group(0)

    return _JS_IMPORT_STMT_RX.sub(_repl, txt)


def _extract_swift_declared_types(txt: str, stem: str) -> set[str]:
    """Extract top-level non-private Swift type/symbol names for cross-file module edge indexing."""
    syms: set[str] = set()
    for m in _SWIFT_DECL_RX.finditer(txt):
        vis = m.group("vis")
        if vis in ("private", "fileprivate"):
            continue
        name = m.group(2)
        if name not in _SWIFT_STOP_TYPES:
            syms.add(name)
    if len(stem) >= 4 and stem[0].isupper() and stem not in _SWIFT_STOP_TYPES:
        syms.add(stem)
    return syms


def _cap_repo_files(root: pathlib.Path, found: list[pathlib.Path], max_files: int) -> list[pathlib.Path]:
    """Keep at most `max_files` of the sorted `found`, test files first: a test dropped by the cap
    turns every hub it covers into a false 'untested' finding, while a dropped source file only
    leaves the graph smaller. Within each group the alphabetical order still decides."""
    if len(found) <= max_files:
        return found
    is_test = [_is_test_rel(p.relative_to(root).as_posix()) for p in found]
    tests = [i for i, t in enumerate(is_test) if t]
    srcs = [i for i, t in enumerate(is_test) if not t]
    keep = sorted((tests + srcs)[:max_files])
    return [found[i] for i in keep]


def _find_repo_files(
    root: pathlib.Path,
    include_subdirs: Sequence[str] | None,
) -> list[pathlib.Path]:
    bases = [root / s for s in include_subdirs] if include_subdirs else [root]
    found: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for base in bases:
        if not base.exists():
            continue
        for fp in base.rglob("*"):
            if not fp.is_file() or fp.is_symlink():
                continue
            rel_parts = fp.relative_to(root).parts
            if any(pt in _SKIP_DIRS or pt.startswith(".") for pt in rel_parts[:-1]):
                continue
            if fp.suffix.lower() not in _SUPPORTED_GRAPH_EXTS:
                continue
            res = fp.resolve()
            if res in seen:
                continue
            seen.add(res)
            found.append(fp)
    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found


def _py_mod_name(rel_posix: str) -> str:
    p = pathlib.PurePosixPath(rel_posix).with_suffix("")
    parts = list(p.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


_PY_FUNC_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef)
# Import statements only ever sit in these statement lists (match cases and except handlers hold `body`).
_PY_STMT_FIELDS = ("body", "orelse", "finalbody", "handlers", "cases")


def _extract_py_imports_scoped(txt: str, rel_posix: str, pkg_prefix: str = "") -> list[tuple[str, tuple[str, ...], bool]]:
    """Return `(base_mod, (sub_candidates...), lazy)` tuples so `from pkg import submod` links
    directly to `pkg/submod.py` without creating artificial star edges to `pkg/__init__.py`;
    `lazy` is True when the import sits inside a function body (run on call, not at import time).

    `pkg_prefix` is the dotted package name of the scan root (see `_py_package_prefix`): relative
    imports are resolved under it, then named root-relative again, so `from . import b` in a
    root-level module of a package still names `b`."""
    try:
        tree = ast.parse(txt)
    except (SyntaxError, ValueError):
        return []
    prefix_parts = pkg_prefix.split(".") if pkg_prefix else []
    cur_parts = prefix_parts + list(pathlib.PurePosixPath(rel_posix).with_suffix("").parts)

    def _rootrel(name: str) -> str:
        return name[len(pkg_prefix) + 1 :] if prefix_parts and name.startswith(pkg_prefix + ".") else name
    out: list[tuple[str, tuple[str, ...], bool]] = []
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, lazy = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    out.append((alias.name, (), lazy))
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0:
                pkg = cur_parts[: -node.level] if node.level <= len(cur_parts) else []
                base = ".".join(pkg + ([base] if base else []))
                if base:
                    subs = tuple(
                        _rootrel(f"{base}.{alias.name}")
                        for alias in node.names
                        if alias.name and alias.name != "*"
                    )
                    out.append((_rootrel(base), subs, lazy))
                continue
            if base:
                subs = tuple(
                    f"{base}.{alias.name}"
                    for alias in node.names
                    if alias.name and alias.name != "*"
                )
                out.append((base, subs, lazy))
        else:
            child_lazy = lazy or isinstance(node, _PY_FUNC_SCOPES)
            for field in _PY_STMT_FIELDS:
                children = getattr(node, field, None)
                if isinstance(children, list):
                    stack.extend((child, child_lazy) for child in children)
    return out


def _py_package_prefix(root: pathlib.Path) -> str:
    """Dotted import name of `root` when it is itself a Python package (`<repo>/acme/sub` with
    `__init__.py` in both -> `acme.sub`), else ''. Lets a scan rooted inside a package resolve
    the package's own absolute imports."""
    names: list[str] = []
    cur = root
    while (cur / "__init__.py").is_file() and cur.name.isidentifier():
        names.append(cur.name)
        if cur.parent == cur:
            break
        cur = cur.parent
    return ".".join(reversed(names))


def _extract_py_imports(txt: str, rel_posix: str, pkg_prefix: str = "") -> list[tuple[str, tuple[str, ...]]]:
    """Return `(base_mod, (sub_candidates...))` tuples so `from pkg import submod` links
    directly to `pkg/submod.py` without creating artificial star edges to `pkg/__init__.py`."""
    return [(base, subs) for base, subs, _ in _extract_py_imports_scoped(txt, rel_posix, pkg_prefix)]


def _py_import_targets(
    txt: str,
    rel_posix: str,
    mod_to_idx: Mapping[str, int],
    self_idx: int | None,
    hits: Counter[int],
    pkg_prefix: str = "",
) -> set[int]:
    """Add one hit per resolved Python import to `hits`; return the targets reached only by lazy imports."""
    eager: set[int] = set()
    lazy: set[int] = set()
    for base, subs, is_lazy in _extract_py_imports_scoped(txt, rel_posix, pkg_prefix):
        targets: list[int | None]
        if not subs:
            targets = [_resolve_py_target(base, mod_to_idx)]
        else:
            # Prefer exact submodule match; fall back to `base` only if `sub` is a symbol inside `base`.
            targets = [mod_to_idx.get(sub) for sub in subs]
            targets = [j if j is not None else _resolve_py_target(base, mod_to_idx) for j in targets]
        for j in targets:
            if j is not None and j != self_idx:
                hits[j] += 1
                (lazy if is_lazy else eager).add(j)
    return lazy - eager


def _resolve_py_target(target: str, mod_to_idx: Mapping[str, int]) -> int | None:
    parts = target.split(".")
    for L in range(len(parts), 0, -1):
        cand = ".".join(parts[:L])
        if cand in mod_to_idx:
            return mod_to_idx[cand]
    return None


def _resolve_rel_js(src_fp: pathlib.Path, raw_imp: str, by_res: Mapping[pathlib.Path, int]) -> int | None:
    return _resolve_js_base(src_fp.parent / raw_imp, by_res)


def _resolve_js_base(base: pathlib.Path, by_res: Mapping[pathlib.Path, int]) -> int | None:
    cand_base = base.resolve()
    candidates = [cand_base]
    if not cand_base.suffix:
        for ext in (".mjs", ".js", ".ts", ".tsx", ".jsx", ".cjs"):
            candidates.append(cand_base.with_suffix(ext))
            candidates.append(cand_base / f"index{ext}")
    for c in candidates:
        if c in by_res:
            return by_res[c]
    return None


def build_code_graph(
    root: str | pathlib.Path,
    *,
    include_subdirs: Sequence[str] | None = None,
    test_subdirs: Sequence[str] | None = None,
    max_files: int = 2000,
) -> CodeGraph:
    """Build directed + undirected dependency graph across Python, JS/TS/MJS, C/C++, and Rust."""
    root_p = pathlib.Path(root).resolve()
    found_main = _find_repo_files(root_p, include_subdirs)
    eligible = {p.resolve() for p in found_main}
    all_fps = _cap_repo_files(root_p, found_main, max_files)
    if test_subdirs:
        found_tests = _find_repo_files(root_p, test_subdirs)
        eligible.update(p.resolve() for p in found_tests)
        extra_tests = _cap_repo_files(root_p, found_tests, max_files)
        seen_all = {p.resolve() for p in all_fps}
        for fp in extra_tests:
            if fp.resolve() not in seen_all:
                all_fps.append(fp)
                seen_all.add(fp.resolve())
        all_fps.sort(key=lambda p: p.relative_to(root_p).as_posix())

    src_fps: list[pathlib.Path] = []
    test_fps: list[pathlib.Path] = []
    for fp in all_fps:
        rel = fp.relative_to(root_p).as_posix()
        if _is_test_rel(rel):
            test_fps.append(fp)
        else:
            src_fps.append(fp)

    nodes = tuple(fp.relative_to(root_p).as_posix() for fp in src_fps)
    test_nodes = tuple(fp.relative_to(root_p).as_posix() for fp in test_fps)
    n = len(nodes)

    # Lookup indices for multi-language resolution
    mod_to_idx: dict[str, int] = {}
    by_res: dict[pathlib.Path, int] = {}
    by_basename: dict[str, list[int]] = defaultdict(list)
    rust_stem_to_idx: dict[str, int] = {}
    swift_sym_owners: dict[str, set[int]] = defaultdict(set)
    swift_sources_cache: dict[int, str] = {}

    for i, fp in enumerate(src_fps):
        rel = nodes[i]
        by_res[fp.resolve()] = i
        by_basename[fp.name].append(i)
        suf = fp.suffix.lower()
        if suf == ".py":
            mod = _py_mod_name(rel)
            if mod:
                mod_to_idx[mod] = i
        elif suf == ".rs":
            rust_stem_to_idx[fp.stem] = i
        elif suf == ".swift":
            try:
                stxt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                stxt = ""
            swift_sources_cache[i] = stxt
            for sym in _extract_swift_declared_types(stxt, fp.stem):
                swift_sym_owners[sym].add(i)

    # Scanning a package by its own folder: also index each module under its full dotted
    # name so `from acme.foo import x` resolves. Root-relative names win any collision.
    py_prefix = _py_package_prefix(root_p)
    if py_prefix:
        for i, fp in enumerate(src_fps):
            if fp.suffix.lower() == ".py":
                mod = _py_mod_name(nodes[i])
                mod_to_idx.setdefault(f"{py_prefix}.{mod}" if mod else py_prefix, i)

    swift_sym_to_idx: dict[str, int] = {
        sym: next(iter(owners)) for sym, owners in swift_sym_owners.items() if len(owners) == 1
    }

    js_cfg_finder = JsPathConfigFinder(root_p)
    lazy_pairs: set[tuple[int, int]] = set()

    def _find_targets_for_file(fp: pathlib.Path, rel: str, self_idx: int | None) -> Counter[int]:
        hits: Counter[int] = Counter()
        if self_idx is not None and self_idx in swift_sources_cache:
            txt = swift_sources_cache[self_idx]
        else:
            try:
                txt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return hits
        suf = fp.suffix.lower()
        if suf == ".py":
            lazy_only = _py_import_targets(txt, rel, mod_to_idx, self_idx, hits, py_prefix)
            if self_idx is not None:
                lazy_pairs.update((self_idx, j) for j in lazy_only)
        elif suf in (".mjs", ".cjs", ".js", ".jsx", ".ts", ".tsx"):
            for raw_imp in _extract_js_runtime_imports(txt):
                j = _resolve_rel_js(fp, raw_imp, by_res)
                if j is not None and j != self_idx:
                    hits[j] += 1
            js_cfg = js_cfg_finder.for_file(fp)
            if js_cfg is not None:
                for raw_imp in _extract_js_imports_split(txt, _JS_BARE_IMPORT_STMT_RX)[0]:
                    for cand in alias_candidates(raw_imp, js_cfg):
                        j = _resolve_js_base(cand, by_res)
                        if j is not None:
                            if j != self_idx:
                                hits[j] += 1
                            break
        elif suf in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
            for m in _CPP_INCLUDE_RX.finditer(txt):
                inc = m.group(1)
                cand = (fp.parent / inc).resolve()
                if cand in by_res and by_res[cand] != self_idx:
                    hits[by_res[cand]] += 1
                else:
                    bname = pathlib.PurePosixPath(inc).name
                    matches = [j for j in by_basename.get(bname, ()) if j != self_idx]
                    if len(matches) == 1:
                        hits[matches[0]] += 1
        elif suf == ".rs":
            for m in _RUST_MOD_RX.finditer(txt):
                j = rust_stem_to_idx.get(m.group(1))
                if j is not None and j != self_idx:
                    hits[j] += 1
            for m in _RUST_USE_RX.finditer(txt):
                top = m.group(1).split("::", 1)[0]
                j = rust_stem_to_idx.get(top)
                if j is not None and j != self_idx:
                    hits[j] += 1
        elif suf == ".swift" and swift_sym_to_idx:
            clean = _SWIFT_LINE_COMMENT_RX.sub("", txt)
            for sym in set(_SWIFT_IDENT_RX.findall(clean)):
                j = swift_sym_to_idx.get(sym)
                if j is not None and j != self_idx:
                    hits[j] += 1
        return hits

    dir_weights: dict[tuple[int, int], float] = defaultdict(float)
    undir_weights: dict[tuple[int, int], float] = defaultdict(float)

    for i, fp in enumerate(src_fps):
        hits = _find_targets_for_file(fp, nodes[i], i)
        for j, cnt in hits.items():
            w = float(cnt)
            dir_weights[(i, j)] += w
            a, b = (i, j) if i < j else (j, i)
            undir_weights[(a, b)] += w

    directed_edges = tuple(sorted((u, v, w) for (u, v), w in dir_weights.items()))
    adj_lists: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), w in sorted(undir_weights.items()):
        adj_lists[a].append((b, w))
        adj_lists[b].append((a, w))
    undirected_adj = tuple(tuple(row) for row in adj_lists)

    # Connected components & isolated zero-edge source islands
    visited = [False] * n
    comps: list[tuple[int, ...]] = []
    isolated: list[int] = []
    for i in range(n):
        if not adj_lists[i]:
            isolated.append(i)
            continue
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _ in adj_lists[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(tuple(sorted(comp)))
    comps.sort(key=lambda c: (-len(c), c[0]))

    # Map every test file to the source files it imports/references
    test_to_src: dict[str, tuple[str, ...]] = {}
    for fp, trel in zip(test_fps, test_nodes):
        hits = _find_targets_for_file(fp, trel, None)
        # Fallback name match (e.g. test_foo.py -> foo.py, foo.test.mjs -> foo.mjs) when no explicit import matched
        if not hits:
            stem = fp.stem
            if stem.startswith("test_"):
                stem = stem[5:]
            elif stem.endswith("_test"):
                stem = stem[:-5]
            elif stem.endswith(".test") or stem.endswith(".spec"):
                stem = stem[:-5]
            elif stem.endswith("Tests"):
                stem = stem[:-5]
            elif stem.endswith("Test"):
                stem = stem[:-4]
            for cand_ext in (".py", ".mjs", ".js", ".ts", ".rs", ".swift", ".cpp", ".c"):
                cands = by_basename.get(stem + cand_ext, ())
                if len(cands) == 1:
                    hits[cands[0]] += 1
                    break
        test_to_src[trel] = tuple(sorted(nodes[j] for j in hits))

    return CodeGraph(
        root=str(root_p),
        nodes=nodes,
        test_nodes=test_nodes,
        directed_edges=directed_edges,
        undirected_adj=undirected_adj,
        test_to_src=test_to_src,
        components=tuple(comps),
        isolated_indices=tuple(isolated),
        files_dropped=len(eligible) - len(all_fps),
        lazy_edges=frozenset(p for p in lazy_pairs if p in dir_weights),
    )


# =============================================================================
# Pure-Stdlib Linear Algebra: Dense Jacobi + Full-Reorthogonalized Sparse Lanczos
# =============================================================================


def _jacobi_eigh(mat: list[list[float]], *, max_sweeps: int = 80, tol: float = 1e-10) -> tuple[list[float], list[list[float]]]:
    """Symmetric eigendecomposition (eigenvalues ascending, eigenvectors as columns) in pure Python."""
    n = len(mat)
    if n == 0:
        return [], []
    if n == 1:
        return [mat[0][0]], [[1.0]]
    A = [row[:] for row in mat]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            row_p = A[p]
            for q in range(p + 1, n):
                val = abs(row_p[q])
                if val > max_off:
                    max_off = val
        if max_off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) <= tol * 0.1:
                    continue
                app = A[p][p]
                aqq = A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c

                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = 0.0
                A[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = A[r][p]
                        arq = A[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        A[r][p] = nrp
                        A[p][r] = nrp
                        A[r][q] = nrq
                        A[q][r] = nrq
                    vrp = V[r][p]
                    vrq = V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq

    order = sorted(range(n), key=lambda i: A[i][i])
    evals = [A[i][i] for i in order]
    evecs = [[V[r][i] for i in order] for r in range(n)]
    return evals, evecs


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(max(0.0, _dot(v, v)))


def solve_laplacian_modes(
    adj: Sequence[Sequence[tuple[int, float]]],
    *,
    num_modes: int = 10,
    lanczos_steps: int | None = None,
) -> tuple[list[float], list[list[float]], list[float]]:
    """Compute the smallest `num_modes` nonzero eigenpairs of L_sym = I - D^{-1/2} A D^{-1/2}
    on a connected graph with positive degrees.

    Returns `(eigenvalues, rw_eigenvectors, residuals)` where each eigenvector is in random-walk
    coordinates `psi_k = D^{-1/2} u_k`, scaled so `max(|psi_k|) == 1.0`.
    """
    n = len(adj)
    if n < 2:
        return [], [], []
    k_want = min(num_modes, n - 1)
    deg = [math.fsum(w for _, w in row) for row in adj]
    inv_sqrt = [1.0 / math.sqrt(d) if d > 0.0 else 0.0 for d in deg]

    def _apply_lsym(x: Sequence[float]) -> list[float]:
        out = [0.0] * n
        for i in range(n):
            is_i = inv_sqrt[i]
            s = 0.0
            for j, w in adj[i]:
                s += w * inv_sqrt[j] * x[j]
            out[i] = x[i] - is_i * s
        return out

    # Exact dense Jacobi for small/medium components (n <= 64)
    if n <= 64:
        L = [[0.0] * n for _ in range(n)]
        for i in range(n):
            L[i][i] = 1.0
            is_i = inv_sqrt[i]
            for j, w in adj[i]:
                L[i][j] -= is_i * w * inv_sqrt[j]
        evals_all, V = _jacobi_eigh(L)
        evals: list[float] = []
        psis: list[list[float]] = []
        resids: list[float] = []
        for idx in range(1, 1 + k_want):
            lam = max(0.0, evals_all[idx])
            u = [V[r][idx] for r in range(n)]
            lu = _apply_lsym(u)
            res = _norm([lu[r] - lam * u[r] for r in range(n)])
            psi = [inv_sqrt[r] * u[r] for r in range(n)]
            mx = max((abs(v) for v in psi), default=1.0) or 1.0
            # Deterministic sign convention: largest magnitude component positive
            peak_i = max(range(n), key=lambda r: abs(psi[r]))
            sgn = -1.0 if psi[peak_i] < 0 else 1.0
            psis.append([sgn * v / mx for v in psi])
            evals.append(lam)
            resids.append(res)
        return evals, psis, resids

    # Large components (n > 64): Full-Reorthogonalized Sparse Lanczos on M = 2I - L_sym
    # Largest eigenvalues mu = 2 - lambda of M give smallest nonzero frequencies lambda of L_sym!
    total_d = math.fsum(deg) or 1.0
    v0 = [math.sqrt(d / total_d) for d in deg]  # exact DC mode (lambda_0 = 0, mu_0 = 2)

    def _apply_M(x: Sequence[float]) -> list[float]:
        out = [0.0] * n
        for i in range(n):
            is_i = inv_sqrt[i]
            s = 0.0
            for j, w in adj[i]:
                s += w * inv_sqrt[j] * x[j]
            out[i] = x[i] + is_i * s
        return out

    # Deterministic smooth non-degenerate seed orthogonal to v0
    q = [math.sin(1.61803398875 * (i + 1)) + 0.37 * math.cos(2.718281828 * (i + 1)) for i in range(n)]
    c0 = _dot(q, v0)
    q = [q[i] - c0 * v0[i] for i in range(n)]
    qn = _norm(q) or 1.0
    q = [x / qn for x in q]

    m_steps = lanczos_steps if lanczos_steps is not None else min(n - 1, max(96, 8 * k_want + 32))
    Q: list[list[float]] = []
    alphas: list[float] = []
    betas: list[float] = []

    for step in range(m_steps):
        Q.append(q)
        w = _apply_M(q)
        # Reorthogonalize against v0 first
        c0 = _dot(w, v0)
        if abs(c0) > 1e-15:
            w = [w[i] - c0 * v0[i] for i in range(n)]
        if step > 0:
            prev_q = Q[step - 1]
            pb = betas[-1]
            w = [w[i] - pb * prev_q[i] for i in range(n)]
        alpha = _dot(w, q)
        alphas.append(alpha)
        w = [w[i] - alpha * q[i] for i in range(n)]
        # Full modified Gram-Schmidt reorthogonalization (prevents Lanczos ghost modes)
        for prev in Q:
            proj = _dot(w, prev)
            if abs(proj) > 1e-14:
                w = [w[i] - proj * prev[i] for i in range(n)]
        c0 = _dot(w, v0)
        if abs(c0) > 1e-14:
            w = [w[i] - c0 * v0[i] for i in range(n)]
        beta = _norm(w)
        if beta < 1e-11 or step == m_steps - 1:
            break
        betas.append(beta)
        q = [x / beta for x in w]

    m = len(Q)
    T = [[0.0] * m for _ in range(m)]
    for i in range(m):
        T[i][i] = alphas[i]
        if i < len(betas):
            T[i][i + 1] = betas[i]
            T[i + 1][i] = betas[i]

    mu_all, Y = _jacobi_eigh(T)
    # Largest mu values sit at the END of ascending `mu_all`
    evals = []
    psis = []
    resids = []
    for idx in range(m - 1, max(-1, m - 1 - k_want), -1):
        mu = mu_all[idx]
        lam = max(0.0, 2.0 - mu)
        u = [0.0] * n
        for r in range(m):
            yr = Y[r][idx]
            qr = Q[r]
            for i in range(n):
                u[i] += yr * qr[i]
        un = _norm(u) or 1.0
        u = [x / un for x in u]
        lu = _apply_lsym(u)
        res = _norm([lu[i] - lam * u[i] for i in range(n)])
        psi = [inv_sqrt[i] * u[i] for i in range(n)]
        mx = max((abs(v) for v in psi), default=1.0) or 1.0
        peak_i = max(range(n), key=lambda r: abs(psi[r]))
        sgn = -1.0 if psi[peak_i] < 0 else 1.0
        psis.append([sgn * v / mx for v in psi])
        evals.append(lam)
        resids.append(res)

    return evals, psis, resids


# =============================================================================
# Eidophone Sweep, Resonant Cells & Dual-Laplacian Git Modal Mismatch
# =============================================================================


def _pkg_bucket(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) >= 2:
        return "/".join(parts[:2])
    return parts[0]


def _tarjan_sccs(n: int, adj: Sequence[Sequence[tuple[int, float]]]) -> list[list[int]]:
    """Strongly connected components of size >= 2, each sorted, largest first."""
    # Iterative Tarjan SCC (immune to Python recursion limits on huge repos)
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: list[int] = []
    raw_sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            v, edge_pos = call_stack[-1]
            if edge_pos < len(adj[v]):
                call_stack[-1] = (v, edge_pos + 1)
                w, _ = adj[v][edge_pos]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) >= 2:
                        raw_sccs.append(sorted(comp))

    raw_sccs.sort(key=lambda c: (-len(c), c[0]))
    return raw_sccs


def find_rootless_cycles(graph: CodeGraph, *, include_lazy: bool = False) -> dict[str, Any]:
    """Tarjan SCC detector for symmetric ("rootless") dependency cycles in `graph.directed_edges`.

    An acyclic DAG has an unambiguous root (Wave 0 -> Wave 1 -> Wave 2) and `asymmetry_ratio == 1.0`.
    Strongly connected components of size >= 2 are rootless cycles that fuse modules into a single
    coupled build clump; each cycle also names its lowest-weight feedback edge to cut.

    Edges in `graph.lazy_edges` (reached only by function-local Python imports) do not run at import
    time, so by default they do not form `cycles`; loops that close only through them are reported
    apart as `lazy_cycles` at severity "low". `include_lazy=True` counts every edge as before.
    """
    n = len(graph.nodes)
    if n == 0:
        return {
            "cycle_count": 0, "asymmetry_ratio": 1.0, "cycles": [],
            "lazy_cycle_count": 0, "lazy_cycles": [],
        }

    lazy = frozenset() if include_lazy else graph.lazy_edges
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in graph.directed_edges:
        if (u, v) not in lazy:
            adj[u].append((v, w))

    cycle_edge_count = 0
    cycles_out: list[dict[str, Any]] = []
    for comp in _tarjan_sccs(n, adj):
        cset = set(comp)
        internal_edges = [
            (w, graph.nodes[u], graph.nodes[v])
            for u in comp
            for v, w in adj[u]
            if v in cset
        ]
        cycle_edge_count += len(internal_edges)
        internal_edges.sort(key=lambda t: (t[0], t[1], t[2]))
        weakest = internal_edges[0] if internal_edges else None
        cycles_out.append(
            {
                "size": len(comp),
                "files": [graph.nodes[i] for i in comp],
                "internal_edges": len(internal_edges),
                "weakest_feedback_edge": (
                    {"src": weakest[1], "dst": weakest[2], "weight": weakest[0]} if weakest else None
                ),
                "severity": "medium",
            }
        )

    lazy_out: list[dict[str, Any]] = []
    if lazy:
        full_adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for u, v, w in graph.directed_edges:
            full_adj[u].append((v, w))
        eager_sets = {frozenset(c["files"]) for c in cycles_out}
        for comp in _tarjan_sccs(n, full_adj):
            files = [graph.nodes[i] for i in comp]
            if frozenset(files) in eager_sets:
                continue
            cset = set(comp)
            lazy_in = sorted(
                (graph.nodes[u], graph.nodes[v]) for u in comp for v, _ in full_adj[u] if v in cset and (u, v) in lazy
            )
            lazy_out.append(
                {
                    "size": len(comp),
                    "files": files,
                    "lazy_edges": [{"src": a, "dst": b} for a, b in lazy_in],
                    "severity": "low",
                }
            )

    total_dir = len(graph.directed_edges)
    asymmetry_ratio = round(1.0 - (cycle_edge_count / total_dir), 4) if total_dir > 0 else 1.0
    return {
        "cycle_count": len(cycles_out),
        "cycle_nodes": sum(c["size"] for c in cycles_out),
        "asymmetry_ratio": max(0.0, asymmetry_ratio),
        "cycles": cycles_out,
        "lazy_cycle_count": len(lazy_out),
        "lazy_cycles": lazy_out,
    }


def sweep_eidophone(
    graph: CodeGraph,
    *,
    max_modes: int = 10,
    nodal_threshold: float = 0.15,
    lobe_threshold: float = 0.25,
) -> dict[str, Any]:
    """Vibrate the largest connected component of `graph` across resonant modes lambda_1..lambda_K."""
    cycles_info = find_rootless_cycles(graph)
    if not graph.components:
        return {
            "root": graph.root,
            "nodes_count": len(graph.nodes),
            "test_nodes_count": len(graph.test_nodes),
            "lcc_size": 0,
            "connected_components": [],
            "isolated_islands": [graph.nodes[i] for i in graph.isolated_indices],
            "resonant_frequencies": [],
            "eigengap_k": 1,
            "modes": [],
            "global_nodal_spine": [],
            "spectral_cells": {},
            "rootless_cycles": cycles_info,
        }

    lcc = graph.components[0]
    lcc_map = {orig: local for local, orig in enumerate(lcc)}
    lcc_names = [graph.nodes[orig] for orig in lcc]
    n_lcc = len(lcc)

    local_adj: list[list[tuple[int, float]]] = [[] for _ in range(n_lcc)]
    local_deg: list[float] = [0.0] * n_lcc
    for local_i, orig_i in enumerate(lcc):
        for orig_j, w in graph.undirected_adj[orig_i]:
            if orig_j in lcc_map:
                local_adj[local_i].append((lcc_map[orig_j], w))
                local_deg[local_i] += w

    evals, psis, resids = solve_laplacian_modes(local_adj, num_modes=max_modes)

    # Strongest eigengap Delta_k = lambda_{k+1} - lambda_k -> natural subsystem count K*
    gaps: list[tuple[float, int, float]] = []
    for k in range(len(evals) - 1):
        # k=0 is lambda_1 (2 parts); gap after lambda_{k+1} suggests K = k + 2 parts
        gaps.append((round(evals[k + 1] - evals[k], 5), k + 2, round(evals[k], 5)))
    best_gap = max(gaps, key=lambda t: t[0]) if gaps else (0.0, 2, 0.0)

    modes_out: list[dict[str, Any]] = []
    nodal_hits: Counter[int] = Counter()

    for m_idx, (lam, psi, res) in enumerate(zip(evals, psis, resids), start=1):
        pos = sorted(((psi[i], lcc_names[i]) for i in range(n_lcc) if psi[i] > lobe_threshold), reverse=True)
        neg = sorted(((psi[i], lcc_names[i]) for i in range(n_lcc) if psi[i] < -lobe_threshold))
        nodal = sorted(
            ((local_deg[i], abs(psi[i]), lcc_names[i], i) for i in range(n_lcc) if abs(psi[i]) <= nodal_threshold),
            key=lambda t: (-t[0], t[1]),
        )
        if m_idx <= min(4, len(evals)):
            for _, _, _, li in nodal:
                nodal_hits[li] += 1

        # Dominant lobe package breakdown
        lobe_nodes = [fn for _, fn in pos] + [fn for _, fn in neg]
        pkg_counts = Counter(_pkg_bucket(fn) for fn in lobe_nodes).most_common(4)

        # Edge tension across nodal sign crossing
        cut_edges: list[dict[str, Any]] = []
        for i in range(n_lcc):
            for j, w in local_adj[i]:
                if j <= i:
                    continue
                if psi[i] * psi[j] <= 0.0:
                    tension = w * (psi[i] - psi[j]) ** 2
                    cut_edges.append(
                        {
                            "tension": round(tension, 4),
                            "src": lcc_names[i],
                            "dst": lcc_names[j],
                            "weight": w,
                        }
                    )
        cut_edges.sort(key=lambda r: (-r["tension"], r["src"], r["dst"]))

        modes_out.append(
            {
                "mode": m_idx,
                "lambda": round(lam, 5),
                "residual": round(res, 6),
                "pole_pos_count": len(pos),
                "pole_neg_count": len(neg),
                "nodal_count": len(nodal),
                "pole_pos_top": [{"file": fn, "psi": round(val, 4)} for val, fn in pos[:8]],
                "pole_neg_top": [{"file": fn, "psi": round(val, 4)} for val, fn in neg[:8]],
                "nodal_bridge_top": [
                    {"file": fn, "degree": int(deg_v), "abs_psi": round(ap, 4)}
                    for deg_v, ap, fn, _ in nodal[:6]
                ],
                "resonant_domains": [{"domain": dom, "count": cnt} for dom, cnt in pkg_counts],
                "top_cut_edges": cut_edges[:5],
            }
        )

    # Global Nodal Spine: highest-degree nodes sitting near psi ~ 0 across the lowest resonant modes
    n_low = max(1, min(4, len(evals)))
    spine_cands = [
        {
            "file": lcc_names[li],
            "degree": int(local_deg[li]),
            "nodal_modes": nodal_hits[li],
            "spine_score": round(local_deg[li] * (nodal_hits[li] / n_low), 2),
        }
        for li in range(n_lcc)
        if nodal_hits[li] >= max(1, n_low - 1) and local_deg[li] >= 3
    ]
    spine_cands.sort(key=lambda r: (-r["spine_score"], -r["degree"], r["file"]))

    # Assign each LCC node to its dominant resonant cell (peak |psi_m| across low modes, or "nodal-spine")
    spectral_cells: dict[str, str] = {}
    for orig in graph.isolated_indices:
        spectral_cells[graph.nodes[orig]] = f"island:{_pkg_bucket(graph.nodes[orig])}"
    for c_idx, comp in enumerate(graph.components[1:], start=1):
        dom = Counter(_pkg_bucket(graph.nodes[o]) for o in comp).most_common(1)[0][0]
        for o in comp:
            spectral_cells[graph.nodes[o]] = f"comp-{c_idx}:{dom}"
    k_assign = min(len(psis), max(2, min(8, best_gap[1])))
    for li, fn in enumerate(lcc_names):
        if k_assign == 0:
            spectral_cells[fn] = "core"
            continue
        best_m = 0
        best_val = 0.0
        for m in range(k_assign):
            v = psis[m][li]
            if abs(v) > abs(best_val):
                best_val = v
                best_m = m + 1
        if abs(best_val) <= nodal_threshold:
            spectral_cells[fn] = "nodal-spine"
        else:
            sign_lbl = "+" if best_val > 0 else "-"
            spectral_cells[fn] = f"mode-{best_m}{sign_lbl}"

    return {
        "root": graph.root,
        "nodes_count": len(graph.nodes),
        "test_nodes_count": len(graph.test_nodes),
        "lcc_size": n_lcc,
        "connected_components": [
            {
                "index": idx,
                "size": len(comp),
                "top_domain": Counter(_pkg_bucket(graph.nodes[o]) for o in comp).most_common(1)[0][0],
                "sample": [graph.nodes[o] for o in comp[:4]],
            }
            for idx, comp in enumerate(graph.components[:10])
        ],
        "isolated_islands_count": len(graph.isolated_indices),
        "isolated_islands_sample": [graph.nodes[i] for i in graph.isolated_indices[:10]],
        "resonant_frequencies": [round(x, 5) for x in evals],
        "fiedler_residual": round(resids[0], 6) if resids else 0.0,
        "fiedler_converged": (resids[0] <= 1e-3) if resids else True,
        "eigengap_k": best_gap[1],
        "eigengap_delta": best_gap[0],
        "modes": modes_out,
        "global_nodal_spine": spine_cands[:12],
        "spectral_cells": spectral_cells,
        "rootless_cycles": cycles_info,
    }


def analyze_modal_mismatch(
    root: str | pathlib.Path,
    graph: CodeGraph,
    eidophone_result: Mapping[str, Any] | None = None,
    *,
    max_commits: int = 250,
    min_cochanges: int = 3,
    max_files_per_commit: int = 18,
    top_n: int = 15,
) -> dict[str, Any]:
    """Dual-Laplacian Modal Mismatch: compare git co-change coupling (L_git) against static code
    imports (L_code) to detect invisible implicit contracts (co-edited files with 0 static edge)."""
    root_p = pathlib.Path(root).resolve()
    node_set = set(graph.nodes)
    node_idx = {fn: i for i, fn in enumerate(graph.nodes)}

    # Precompute 1-hop static neighbors
    static_edges: set[tuple[int, int]] = set()
    for u, nbrs in enumerate(graph.undirected_adj):
        for v, _ in nbrs:
            if u < v:
                static_edges.add((u, v))

    try:
        proc = subprocess.run(
            ["git", "log", f"-n{max_commits}", "--name-only", "--pretty=format:===COMMIT==="],
            cwd=str(root_p),
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commits_scanned": 0, "hidden_contracts": [], "error": "git log unavailable"}

    if proc.returncode != 0:
        return {"commits_scanned": 0, "hidden_contracts": [], "error": proc.stderr.strip()[:160]}

    file_commits: Counter[str] = Counter()
    pair_cochanges: Counter[tuple[str, str]] = Counter()
    commits_scanned = 0
    cur_files: list[str] = []

    def _flush(files: list[str]) -> None:
        nonlocal commits_scanned
        uniq = sorted({f for f in files if f in node_set})
        if not uniq or len(uniq) > max_files_per_commit:
            return
        commits_scanned += 1
        for f in uniq:
            file_commits[f] += 1
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pair_cochanges[(uniq[i], uniq[j])] += 1

    for line in proc.stdout.splitlines():
        if line.strip() == "===COMMIT===":
            _flush(cur_files)
            cur_files = []
        elif line.strip():
            cur_files.append(line.strip())
    _flush(cur_files)

    cells = (eidophone_result or {}).get("spectral_cells", {})
    hidden: list[dict[str, Any]] = []
    for (fa, fb), co in pair_cochanges.items():
        if co < min_cochanges:
            continue
        ia, ib = node_idx[fa], node_idx[fb]
        pair_key = (ia, ib) if ia < ib else (ib, ia)
        if pair_key in static_edges:
            continue
        # Jaccard co-change coupling in L_git
        denom = file_commits[fa] + file_commits[fb] - co
        jaccard = co / max(1, denom)
        ca, cb = cells.get(fa, "?"), cells.get(fb, "?")
        cross_cell = ca != cb
        score = round(co * jaccard * (1.35 if cross_cell else 1.0), 3)
        hidden.append(
            {
                "file_a": fa,
                "file_b": fb,
                "cochanges": co,
                "git_jaccard": round(jaccard, 3),
                "cell_a": ca,
                "cell_b": cb,
                "cross_cell": cross_cell,
                "mismatch_score": score,
            }
        )
    hidden.sort(key=lambda r: (-r["mismatch_score"], -r["cochanges"], r["file_a"]))
    return {
        "commits_scanned": commits_scanned,
        "hidden_contracts": hidden[:top_n],
    }


_SYM_WORD_RX = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,63}\b")
_GENERIC_SYM_STOP: frozenset[str] = frozenset(
    {
        "main", "init", "close", "open", "read", "write", "reset", "clear", "copy", "free",
        "size", "length", "count", "index", "start", "stop", "next", "prev", "head", "tail",
        "data", "info", "type", "name", "value", "error", "status", "state", "mode", "flag",
        "flags", "config", "options", "context", "handle", "buffer", "result", "return",
        "true", "false", "null", "none", "self", "this", "super", "class", "struct", "func",
        "string", "bytes", "append", "delete", "update", "create", "check", "parse", "format",
        "load", "save", "send", "recv", "push", "pull", "lock", "unlock", "wait", "notify",
        "imports", "__doc__", "__main__", "__file__", "__init__", "extern_c",
        "anonymous_namespace", "_fields", "static_assert", "using",
    }
)


def _finalize_code_graph(
    root_label: str,
    nodes: tuple[str, ...],
    test_nodes: tuple[str, ...],
    dir_weights: Mapping[tuple[int, int], float],
    test_to_src: dict[str, tuple[str, ...]],
    lazy_pairs: set[tuple[int, int]] | None = None,
) -> CodeGraph:
    n = len(nodes)
    undir_weights: dict[tuple[int, int], float] = defaultdict(float)
    for (u, v), w in dir_weights.items():
        if u == v or w <= 0.0:
            continue
        a, b = (u, v) if u < v else (v, u)
        undir_weights[(a, b)] += w

    directed_edges = tuple(sorted((u, v, w) for (u, v), w in dir_weights.items() if u != v and w > 0.0))
    adj_lists: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), w in sorted(undir_weights.items()):
        adj_lists[a].append((b, w))
        adj_lists[b].append((a, w))
    undirected_adj = tuple(tuple(row) for row in adj_lists)

    visited = [False] * n
    comps: list[tuple[int, ...]] = []
    isolated: list[int] = []
    for i in range(n):
        if not adj_lists[i]:
            isolated.append(i)
            continue
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _ in adj_lists[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(tuple(sorted(comp)))
    comps.sort(key=lambda c: (-len(c), c[0]))

    return CodeGraph(
        root=root_label,
        nodes=nodes,
        test_nodes=test_nodes,
        directed_edges=directed_edges,
        undirected_adj=undirected_adj,
        test_to_src=test_to_src,
        components=tuple(comps),
        isolated_indices=tuple(isolated),
        lazy_edges=frozenset(p for p in (lazy_pairs or ()) if dir_weights.get(p, 0.0) > 0.0 and p[0] != p[1]),
    )


def build_code_graph_from_sources(
    sources_by_path: Mapping[str, str],
    *,
    events_by_path: Mapping[str, Sequence[Any]] | None = None,
    root: str = "<memory>",
) -> CodeGraph:
    """Build directed + undirected dependency graph strictly from in-memory sources.

    Combines static import/include edges (Python, JS/TS, C/C++, Rust) with directed
    cross-file symbol-reference edges across any skeleton-supported language (Go, C/C++,
    Rust, Java, Python, TS, etc.) without touching the filesystem outside ``sources_by_path``.
    """
    all_keys = sorted(sources_by_path.keys())
    src_keys = [k for k in all_keys if not _is_test_rel(k)]
    test_keys = [k for k in all_keys if _is_test_rel(k)]
    if not src_keys and test_keys:
        src_keys, test_keys = test_keys, []

    nodes = tuple(src_keys)
    test_nodes = tuple(test_keys)
    n = len(nodes)
    node_idx = {k: i for i, k in enumerate(nodes)}

    mod_to_idx: dict[str, int] = {}
    by_posix: dict[str, int] = {}
    by_basename: dict[str, list[int]] = defaultdict(list)
    rust_stem_to_idx: dict[str, int] = {}
    swift_sym_owners: dict[str, set[int]] = defaultdict(set)

    for i, rel in enumerate(nodes):
        pp = pathlib.PurePosixPath(rel.replace("\\", "/"))
        by_posix[pp.as_posix()] = i
        by_basename[pp.name].append(i)
        suf = pp.suffix.lower()
        if suf == ".py":
            mod = _py_mod_name(pp.as_posix())
            if mod:
                mod_to_idx[mod] = i
        elif suf == ".rs":
            rust_stem_to_idx[pp.stem] = i
        elif suf == ".swift":
            for sym in _extract_swift_declared_types(sources_by_path.get(rel, ""), pp.stem):
                swift_sym_owners[sym].add(i)

    swift_sym_to_idx: dict[str, int] = {
        sym: next(iter(owners)) for sym, owners in swift_sym_owners.items() if len(owners) == 1
    }

    # Build distinctive symbol -> defining file index map for cross-language directed edges
    sym_owners: dict[str, set[int]] = defaultdict(set)
    if events_by_path:
        for i, rel in enumerate(nodes):
            for ev in events_by_path.get(rel, ()):
                kind = getattr(ev, "kind", "")
                eid = getattr(ev, "event_id", "")
                if kind in ("doc", "imports", "block") or "::" not in eid:
                    continue
                raw_sym = eid.rsplit("::", 1)[1].split("@", 1)[0]
                short_sym = raw_sym.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
                for cand in (raw_sym, short_sym):
                    if len(cand) >= 4 and cand.lower() not in _GENERIC_SYM_STOP and _SYM_WORD_RX.fullmatch(cand):
                        sym_owners[cand].add(i)
    # Only keep symbols uniquely (or cleanly) owned by 1-2 source files to avoid noise
    unique_sym_owners: dict[str, tuple[int, ...]] = {
        sym: tuple(sorted(owners))
        for sym, owners in sym_owners.items()
        if 1 <= len(owners) <= 2
    }

    lazy_pairs: set[tuple[int, int]] = set()

    def _find_targets_in_memory(rel: str, txt: str, self_idx: int | None) -> Counter[int]:
        hits: Counter[int] = Counter()
        pp = pathlib.PurePosixPath(rel.replace("\\", "/"))
        suf = pp.suffix.lower()
        type_only_js_targets: set[int] = set()
        runtime_js_targets: set[int] = set()
        type_only_js_syms: set[str] = set()
        if suf == ".py":
            lazy_only = _py_import_targets(txt, pp.as_posix(), mod_to_idx, self_idx, hits)
            if self_idx is not None:
                lazy_pairs.update((self_idx, j) for j in lazy_only)
        elif suf in (".mjs", ".cjs", ".js", ".jsx", ".ts", ".tsx"):
            def _resolve_in_mem_js(raw_imp: str) -> int | None:
                cand_base = str(pp.parent.joinpath(raw_imp))
                norm_parts: list[str] = []
                for part in cand_base.replace("\\", "/").split("/"):
                    if not part or part == ".":
                        continue
                    if part == ".." and norm_parts:
                        norm_parts.pop()
                    else:
                        norm_parts.append(part)
                norm_base = "/".join(norm_parts)
                for ext in ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", "/index.ts", "/index.js"):
                    j = by_posix.get(norm_base + ext)
                    if j is not None and j != self_idx:
                        return j
                return None

            rt_specs, type_specs, type_only_js_syms = _extract_js_imports_split(txt)
            for raw_imp in rt_specs:
                j = _resolve_in_mem_js(raw_imp)
                if j is not None:
                    hits[j] += 1
                    runtime_js_targets.add(j)
            for raw_imp in type_specs:
                j = _resolve_in_mem_js(raw_imp)
                if j is not None:
                    type_only_js_targets.add(j)
        elif suf in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
            for m in _CPP_INCLUDE_RX.finditer(txt):
                inc = m.group(1)
                bname = pathlib.PurePosixPath(inc).name
                matches = [j for j in by_basename.get(bname, ()) if j != self_idx]
                if len(matches) == 1:
                    hits[matches[0]] += 1
        elif suf == ".rs":
            for m in _RUST_MOD_RX.finditer(txt):
                j = rust_stem_to_idx.get(m.group(1))
                if j is not None and j != self_idx:
                    hits[j] += 1
            for m in _RUST_USE_RX.finditer(txt):
                top = m.group(1).split("::", 1)[0]
                j = rust_stem_to_idx.get(top)
                if j is not None and j != self_idx:
                    hits[j] += 1
        elif suf == ".swift" and swift_sym_to_idx:
            clean = _SWIFT_LINE_COMMENT_RX.sub("", txt)
            for sym in set(_SWIFT_IDENT_RX.findall(clean)):
                j = swift_sym_to_idx.get(sym)
                if j is not None and j != self_idx:
                    hits[j] += 1

        # Directed cross-file symbol references (covers Go, C/C++, Java, Rust, Swift, TS->Rust/WASM, Py->C, etc.)
        # Strip pure TS `import type` / `export type` clauses and their type-only targets/symbols so type-only
        # barrels stay zero-weight while preserving genuine cross-language runtime symbol calls.
        if unique_sym_owners:
            sym_scan_txt = _strip_js_type_only_imports(txt) if suf in (".mjs", ".cjs", ".js", ".jsx", ".ts", ".tsx") else txt
            skip_targets = type_only_js_targets - runtime_js_targets
            words = set(_SYM_WORD_RX.findall(sym_scan_txt)) - type_only_js_syms
            for w in words:
                owners = unique_sym_owners.get(w)
                if not owners:
                    continue
                for j in owners:
                    if j != self_idx and j not in skip_targets:
                        hits[j] += 1
        return hits

    dir_weights: dict[tuple[int, int], float] = defaultdict(float)
    for i, rel in enumerate(nodes):
        hits = _find_targets_in_memory(rel, sources_by_path[rel], i)
        for j, cnt in hits.items():
            # Cap per-pair symbol weight so one noisy pair doesn't drown import structure
            dir_weights[(i, j)] += min(12.0, float(cnt))

    test_to_src: dict[str, tuple[str, ...]] = {}
    for trel in test_nodes:
        hits = _find_targets_in_memory(trel, sources_by_path[trel], None)
        if not hits:
            stem = pathlib.PurePosixPath(trel).stem
            for pref in ("test_",):
                if stem.startswith(pref):
                    stem = stem[len(pref):]
            for suff in ("_test", ".test", ".spec", "Tests", "Test"):
                if stem.endswith(suff):
                    stem = stem[: -len(suff)]
            for cand_ext in (".py", ".mjs", ".js", ".ts", ".rs", ".swift", ".go", ".cpp", ".cc", ".c"):
                cands = by_basename.get(stem + cand_ext, ())
                if len(cands) == 1:
                    hits[cands[0]] += 1
                    break
        test_to_src[trel] = tuple(sorted(nodes[j] for j in hits))

    return _finalize_code_graph(root, nodes, test_nodes, dir_weights, test_to_src, lazy_pairs)


def _build_symbol_graph(
    sources_by_path: Mapping[str, str],
    events_by_path: Mapping[str, Sequence[Any]],
    *,
    max_symbols: int = 80,
) -> CodeGraph:
    """Directed intra-corpus symbol call graph for single-file or disconnected sparse slices."""
    code_evs: list[tuple[str, Any]] = []
    for p in sorted(events_by_path.keys()):
        for ev in events_by_path.get(p, ()):
            if getattr(ev, "kind", "") in ("func", "async_func", "method", "class", "type") and "::" in getattr(ev, "event_id", ""):
                code_evs.append((p, ev))
    if len(code_evs) > max_symbols:
        code_evs.sort(key=lambda pe: (-getattr(pe[1], "raw_tokens", 0), pe[1].event_id))
        code_evs = sorted(code_evs[:max_symbols], key=lambda pe: (pe[0], pe[1].start_line))

    nodes = tuple(ev.event_id for _, ev in code_evs)
    sym_to_idxs: dict[str, list[int]] = defaultdict(list)
    short_names: list[str] = []
    for i, (_, ev) in enumerate(code_evs):
        raw_sym = ev.event_id.rsplit("::", 1)[1].split("@", 1)[0]
        short = raw_sym.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        short_names.append(short)
        if len(short) >= 3 and short.lower() not in _GENERIC_SYM_STOP:
            sym_to_idxs[short].append(i)

    dir_weights: dict[tuple[int, int], float] = defaultdict(float)
    lines_cache = {p: txt.splitlines() for p, txt in sources_by_path.items()}
    for i, (p, ev) in enumerate(code_evs):
        src_lines = lines_cache.get(p, ())
        body = "\n".join(src_lines[max(0, ev.start_line - 1) : ev.end_line])
        own = short_names[i]
        for w in set(_SYM_WORD_RX.findall(body)):
            if w == own:
                continue
            targets = sym_to_idxs.get(w)
            if not targets or len(targets) > 3:
                continue
            for j in targets:
                if j != i:
                    dir_weights[(i, j)] += 1.0

    return _finalize_code_graph("<symbols>", nodes, (), dir_weights, {})


def compute_graph_spectrum(
    sources_by_path: Mapping[str, str],
    events_by_path: Mapping[str, Sequence[Any]] | None = None,
    *,
    max_modes: int = 6,
) -> dict[str, Any]:
    """Compute compact Eidophone graph spectrum (Fiedler lambda_1, eigengap K*, cycles, untested hubs).

    Uses file-level dependency/call graph when ``lcc_size >= 2``; automatically falls back
    to the intra-corpus symbol call graph (tagged ``graph_basis="symbols"``) for single-file
    or disconnected sparse slices so Fiedler/eigengap metrics are never silently empty.
    """
    file_graph = build_code_graph_from_sources(sources_by_path, events_by_path=events_by_path)
    file_eido = sweep_eidophone(file_graph, max_modes=max_modes)
    graph_basis = "files"
    active_graph = file_graph
    active_eido = file_eido

    # Always compute symbol-graph spectrum when events exist so cross-repo Fiedler values
    # have an apples-to-apples basis even when sparse file counts differ (2 files vs 5 files).
    sym_graph: CodeGraph | None = None
    sym_eido: dict[str, Any] | None = None
    if events_by_path:
        sym_graph = _build_symbol_graph(sources_by_path, events_by_path)
        sym_eido = sweep_eidophone(sym_graph, max_modes=max_modes)

    # A 2-node file LCC (K2) always has trivial normalized Laplacian eigenvalue lambda_1=2.0;
    # fall back to the intra-corpus symbol call graph whenever file LCC has <= 2 nodes.
    if file_eido["lcc_size"] <= 2 and sym_graph is not None and sym_eido is not None and sym_eido["lcc_size"] >= 3:
        graph_basis = "symbols"
        active_graph = sym_graph
        active_eido = sym_eido

    # Compute per-file degree centrality + test reachability on the file graph
    file_deg: dict[str, int] = {
        file_graph.nodes[i]: len(file_graph.undirected_adj[i])
        for i in range(len(file_graph.nodes))
    }
    tested_files: set[str] = set()
    for srcs in file_graph.test_to_src.values():
        tested_files.update(srcs)

    untested_hubs = [
        {"file": fn, "degree": deg}
        for fn, deg in sorted(file_deg.items(), key=lambda kv: (-kv[1], kv[0]))
        if deg >= 2 and fn not in tested_files
    ][:8]

    freqs = active_eido.get("resonant_frequencies", [])
    fiedler = freqs[0] if freqs else 0.0
    cycles_raw = active_eido.get("rootless_cycles", {})
    cycles_compact = [
        {
            "size": c.get("size", 0),
            "members": c.get("files", [])[:6],
            "weakest_cut": c.get("weakest_feedback_edge"),
        }
        for c in cycles_raw.get("cycles", [])[:5]
    ]

    # Always compute per-file symbol degree from sym_graph so primary_oscillator breaks
    # file-degree ties in favor of high-centrality core files (not OS glue shims) and
    # never reports symbol_degree=0 when symbol_lcc_size > 0.
    sym_file_deg: Counter[str] = Counter()
    if sym_graph is not None:
        for i, eid in enumerate(sym_graph.nodes):
            fpath = eid.split("::", 1)[0]
            sym_file_deg[fpath] += len(sym_graph.undirected_adj[i])

    osc_cands = sorted(
        file_graph.nodes,
        key=lambda fn: (-file_deg.get(fn, 0), -sym_file_deg.get(fn, 0), -len(sources_by_path.get(fn, "")), fn),
    )
    primary_osc = (
        {
            "path": osc_cands[0],
            "file_degree": file_deg.get(osc_cands[0], 0),
            "symbol_degree": sym_file_deg.get(osc_cands[0], 0),
        }
        if osc_cands
        else None
    )

    hinge_scissors: list[dict[str, Any]] = []
    if events_by_path and sym_eido is not None and sym_eido.get("lcc_size", 0) >= 3:
        hinge_scissors = find_fiedler_hinge_scissors(sources_by_path, events_by_path, top_k=4).get("hinge_scissors", [])

    sym_freqs = sym_eido.get("resonant_frequencies", []) if sym_eido else []
    out: dict[str, Any] = {
        "graph_basis": graph_basis,
        "nodes_count": active_eido.get("nodes_count", 0),
        "file_nodes_count": len(file_graph.nodes),
        "test_nodes_count": len(file_graph.test_nodes),
        "lcc_size": active_eido.get("lcc_size", 0),
        "isolated_islands_count": active_eido.get("isolated_islands_count", 0),
        "fiedler_lambda_1": fiedler,
        "eigengap_k": active_eido.get("eigengap_k", 1),
        "eigengap_delta": active_eido.get("eigengap_delta", 0.0),
        "symbol_fiedler_lambda_1": sym_freqs[0] if sym_freqs else 0.0,
        "symbol_eigengap_k": sym_eido.get("eigengap_k", 1) if sym_eido else 1,
        "symbol_lcc_size": sym_eido.get("lcc_size", 0) if sym_eido else 0,
        "resonant_frequencies": freqs[:5],
        "dependency_cycles_count": cycles_raw.get("cycle_count", len(cycles_compact)),
        "dependency_cycles": cycles_compact,
        "untested_hubs": untested_hubs,
        "primary_oscillator": primary_osc,
        "hinge_scissors": hinge_scissors,
    }
    if len(file_graph.test_nodes) == 0 and untested_hubs:
        out["untested_hubs_note"] = "no test files were included in paths; hubs reflect degree >= 2 with 0 test coverage in slice"
    return out


# ---------------------------------------------------------------------------
# Bio-Borrowed Spectral Primitives (Pure Leaf — Zero prism.* Imports)
# ---------------------------------------------------------------------------

_UNI_MORPHEME_RX = re.compile(
    r"[A-Za-z_\u00C0-\u024F][A-Za-z0-9_\u00C0-\u024F]*"
    r"|\d+(?:\.\d+)?"
    r"|[\u4E00-\u9FFF]+"        # Kanji/Hanzi content stems
    r"|[\u3040-\u309F]"         # Hiragana single-char grammatical particles (は/が/を/に/の/と/で)
    r"|[\u30A0-\u30FF]+"        # Katakana loanwords
    r"|<=|>=|!=|==|->|::"
    r"|[{}()\[\]:;,=<>!+\-*/|&?。「」、，；：（）【】]"
)


def tokenize_unicode_morphemes(text: str) -> list[str]:
    """Pure-stdlib Unicode morpheme tokenizer separating CJK stems, Kana particles, Latin, and operators."""
    if not text:
        return []
    out: list[str] = []
    for tok in _UNI_MORPHEME_RX.findall(text):
        out.append(tok.lower() if tok[0].isascii() or ("\u00c0" <= tok[0] <= "\u024f") else tok)
    return out


def blind_laplacian_poles(
    text: str,
    *,
    window: int = 2,
    max_vocab: int = 64,
) -> dict[str, Any]:
    """Zero-dictionary structural vs. payload separation via Graph Laplacian (Prism H-13 fix)."""
    toks = tokenize_unicode_morphemes(text)
    if len(toks) < 8:
        return {
            "total_morphemes": len(toks),
            "vocab_size": len(set(toks)),
            "fiedler_lambda": 0.0,
            "blind_bnd_pct": 0.0,
            "blind_ent_pct": 100.0 if toks else 0.0,
            "structural_tokens": [],
            "payload_tokens": [],
            "script_profile": "short",
        }

    non_ascii = sum(1 for t in toks if not t.isascii())
    has_cjk = any("\u3040" <= ch <= "\u9fff" for t in toks for ch in t)
    script = "cjk_mixed" if has_cjk else ("non_ascii_latin" if non_ascii > 0 else "ascii")

    counts = Counter(toks)
    vocab = [t for t, _ in counts.most_common(max_vocab)]
    v2i = {t: i for i, t in enumerate(vocab)}
    v_n = len(vocab)

    edge_w: dict[tuple[int, int], float] = defaultdict(float)
    neighbors: list[set[int]] = [set() for _ in range(v_n)]
    n_toks = len(toks)
    for i, t1 in enumerate(toks):
        u = v2i.get(t1)
        if u is None:
            continue
        hi = min(n_toks, i + window + 1)
        for j in range(i + 1, hi):
            v = v2i.get(toks[j])
            if v is not None and v != u:
                a, b = (u, v) if u < v else (v, u)
                edge_w[(a, b)] += 1.0 / (j - i)
                neighbors[u].add(v)
                neighbors[v].add(u)

    adj: list[list[tuple[int, float]]] = [[] for _ in range(v_n)]
    for (a, b), w in edge_w.items():
        adj[a].append((b, w))
        adj[b].append((a, w))

    seen: set[int] = set()
    best_comp: list[int] = []
    for start in range(v_n):
        if start in seen or not adj[start]:
            continue
        comp: list[int] = []
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb, _ in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp

    best_comp.sort()
    lam2 = 0.0
    fiedler_map: dict[int, float] = {}
    if len(best_comp) >= 3:
        remap = {orig: idx for idx, orig in enumerate(best_comp)}
        sub_adj = [
            tuple((remap[nb], w) for nb, w in adj[orig] if nb in remap)
            for orig in best_comp
        ]
        evals, evecs, _ = solve_laplacian_modes(sub_adj, num_modes=3)
        if evals:
            lam2 = round(float(evals[0]), 4)
            vec = evecs[0]
            for idx, orig in enumerate(best_comp):
                fiedler_map[orig] = float(vec[idx])

    max_f = max((abs(v) for v in fiedler_map.values()), default=1.0) or 1.0
    max_deg = max((len(nb) for nb in neighbors), default=1) or 1
    struct_scores: list[tuple[float, str, int, int, float]] = []
    for i, tok in enumerate(vocab):
        deg = len(neighbors[i])
        freq = counts[tok]
        f_val = fiedler_map.get(i, max_f)
        centrality = 1.0 - min(1.0, abs(f_val) / max_f)
        breadth = deg / max_deg
        score = (0.60 * breadth + 0.40 * centrality) if freq >= 2 else 0.0
        struct_scores.append((score, tok, freq, deg, round(f_val, 4)))

    struct_scores.sort(key=lambda r: (-r[0], -r[2], r[1]))

    struct_set: set[str] = set()
    for sc, tok, freq, deg, _ in struct_scores:
        if freq >= 2 and (sc >= 0.52 or (len(tok) == 1 and not tok.isalnum() and deg >= 2)):
            struct_set.add(tok)

    bnd_occ = sum(counts[t] for t in struct_set)
    blind_bnd_pct = round(100.0 * bnd_occ / max(1, n_toks), 2)
    payload_list = [
        {"token": tok, "freq": freq, "fiedler": fv}
        for _, tok, freq, _, fv in struct_scores
        if tok not in struct_set
    ]
    struct_list = [
        {"token": tok, "freq": freq, "deg": deg, "score": round(sc, 3), "fiedler": fv}
        for sc, tok, freq, deg, fv in struct_scores
        if tok in struct_set
    ]

    return {
        "total_morphemes": n_toks,
        "vocab_size": len(counts),
        "fiedler_lambda": lam2,
        "blind_bnd_pct": blind_bnd_pct,
        "blind_ent_pct": round(100.0 - blind_bnd_pct, 2),
        "structural_tokens": struct_list[:12],
        "payload_tokens": payload_list[:12],
        "script_profile": script,
    }


def find_fiedler_hinge_scissors(
    sources_by_path: Mapping[str, str],
    events_by_path: Mapping[str, Sequence[Any]],
    *,
    top_k: int = 6,
) -> dict[str, Any]:
    """Blindly detect active-site hinge functions bridging the two Fiedler halves of a codebase."""
    sym_graph = _build_symbol_graph(sources_by_path, events_by_path)
    n_nodes = len(sym_graph.nodes)
    if n_nodes < 3 or not sym_graph.components:
        return {"fiedler_lambda": 0.0, "lcc_size": 0, "hinge_scissors": [], "lobe_counts": [0, 0]}

    lcc = sorted(sym_graph.components[0])
    if len(lcc) < 3:
        return {"fiedler_lambda": 0.0, "lcc_size": len(lcc), "hinge_scissors": [], "lobe_counts": [len(lcc), 0]}

    remap = {orig: i for i, orig in enumerate(lcc)}
    sub_adj = [
        tuple((remap[v], w) for v, w in sym_graph.undirected_adj[orig] if v in remap)
        for orig in lcc
    ]
    evals, evecs, _ = solve_laplacian_modes(sub_adj, num_modes=2)
    if not evals:
        return {"fiedler_lambda": 0.0, "lcc_size": len(lcc), "hinge_scissors": [], "lobe_counts": [len(lcc), 0]}

    lam2 = round(float(evals[0]), 4)
    fiedler = evecs[0]
    neg_cnt = sum(1 for v in fiedler if v < 0.0)
    pos_cnt = len(fiedler) - neg_cnt

    cross_deg: Counter[int] = Counter()
    cross_span: dict[int, float] = defaultdict(float)
    cross_partners: dict[int, list[str]] = defaultdict(list)

    for u_sub, nbrs in enumerate(sub_adj):
        fu = fiedler[u_sub]
        for v_sub, w in nbrs:
            fv = fiedler[v_sub]
            if (fu < 0.0 and fv >= 0.0) or (fu >= 0.0 and fv < 0.0):
                cross_deg[u_sub] += 1
                cross_span[u_sub] += w * abs(fu - fv)
                if len(cross_partners[u_sub]) < 4:
                    cross_partners[u_sub].append(sym_graph.nodes[lcc[v_sub]])

    scissors: list[dict[str, Any]] = []
    for u_sub, cdeg in cross_deg.items():
        orig = lcc[u_sub]
        eid = sym_graph.nodes[orig]
        fu = fiedler[u_sub]
        hinge_score = round(cdeg * (1.0 + cross_span[u_sub]) / (0.15 + abs(fu)), 3)
        scissors.append(
            {
                "event_id": eid,
                "file": eid.split("::", 1)[0],
                "fiedler": round(fu, 4),
                "lobe": "neg" if fu < 0.0 else "pos",
                "cross_lobe_edges": cdeg,
                "hinge_score": hinge_score,
                "bridges_to": cross_partners[u_sub],
            }
        )

    scissors.sort(key=lambda r: (-r["hinge_score"], -r["cross_lobe_edges"], r["event_id"]))
    return {
        "fiedler_lambda": lam2,
        "lcc_size": len(lcc),
        "lobe_counts": [neg_cnt, pos_cnt],
        "hinge_scissors": scissors[:top_k],
    }

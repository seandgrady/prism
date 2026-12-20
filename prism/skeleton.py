"""Prism token skeletons: a compact, addressed map of code and Markdown files.

1. Extract (`extract_skeleton`, `extract_python_skeleton`, `extract_markdown_skeleton`,
   `extract_ts_skeleton`, `extract_rust_skeleton`, `extract_sql_skeleton`, `extract_cpp_skeleton`).
   Every top-level statement of a Python file becomes one entry with its exact line range:
   the module docstring, each block of imports, each constant, function and class, and each
   method of a class (`Class.method`). Decorators and the comment lines directly above a
   definition belong to it. Markdown sections (`#` to `###`, skipping fenced code), plus
   TypeScript/JavaScript, Rust, SQL DDL, and C/C++ declarations follow the same exact-span contract.
2. Rank (`assign_relative_tiers`). Entries are ranked high/mid/low against each other by
   lexical novelty. Given a task, the entries that share its words (in their name,
   signature or source lines) come first instead.
3. Compress (`compress_skeleton`). Each of the twelve bands (`prism.bands`) gets its own
   token budget, and inside it each entry is shown in full, as a one-line stub, or as its
   address only. Sidechain keys are always full and push everything else down to stubs and
   addresses (while 1-hop `neighbor_ids` stay at stub); focus entries are full too.
4. Render (`render_skeleton`) & KV-Cache Frozen Prefix (`FrozenPrefixSession`).
   `render_skeleton` produces text whose header counts that exact text; `FrozenPrefixSession`
   locks Turn-1 bytes `0..len(prefix)` and appends deduplicated `+HYDRATE` / `+FOCUS_CUE` /
   `+DELTA_NOTE` deltas strictly to the tail so provider prompt caches stay warm.
   To see an entry's exact source, read its line range from the file (`hydrate_spans`
   does the same in Python).

Tokens are estimated as UTF-8 bytes / 4 (`estimate_tokens`). Zero external dependencies
(Python standard library only). Run it from a shell with
`python -m prism <files or folders> [--task "..."]`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import math
import os
import re
import stat
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

from prism._comments import language_of, without_comments_and_strings
from prism._plain_names import _any_word_rx, calls_in_one_case, has_signed_names, in_one_case, name_in_code, names_in, names_with_signs
from prism._safe_io import _first_names, _is_missing_path_error, _utf8_output, ends_quietly, files_below, on_disk, read_text_file, real_path
from prism.bands import DEFAULT_MULTIBAND_RACK, BandCompressorSpec, multiband_compress_bands
from prism.radiation import measure_event_radiation
from prism.skeleton_types import (
    SkeletonEvent,
    _COMMON_STOP,
    _IDENT_PARTS_RX,
    _IDENT_RX,
    _SIG_MAX,
    _SUFFIXES,
    _TASK_STOP,
    _WORD_RX,
    _clip,
    _make_event,
    _novelty_crest,
    _path_has,
    _render_head,
    _split_lines_lf,
    _stem,
    _terms,
    estimate_tokens,
    infer_se_band,
    register_core_extractor,
    split_source_lines,
)

from prism._plain_names import extract_with_plain_names
from prism.lang_builtin import (
    _CPP_SUFFIXES,
    _GO_MASK_RX,
    _ZIG_MASK_RX,
    _mask_code,
    extract_cpp_skeleton,
    extract_go_skeleton,
    extract_markdown_skeleton,
    extract_rust_skeleton,
    extract_sql_skeleton,
    extract_ts_skeleton,
    extract_zig_skeleton,
)
from prism.lang_registry import (
    LANG_WRAPPERS,
    SUPPORTED_SKELETON_FILENAMES,
    SUPPORTED_SKELETON_SUFFIXES,
    make_lazy_extractor,
    resolve_extractor_name,
)

_CORE_EXPORTS: list[str] = [
    'SUPPORTED_SKELETON_SUFFIXES',
    'SUPPORTED_SKELETON_FILENAMES',
    'MAX_SOURCE_BYTES',
    'SkeletonEvent',
    'CompressedEvent',
    'CompressedSkeleton',
    'HydratedSpan',
    'PrefixTurnResult',
    'FrozenPrefixSession',
    'estimate_tokens',
    'infer_se_band',
    'extract_skeleton',
    'extract_file_skeleton',
    'extract_python_skeleton',
    'extract_markdown_skeleton',
    'extract_ts_skeleton',
    'extract_rust_skeleton',
    'extract_sql_skeleton',
    'extract_cpp_skeleton',
    'extract_go_skeleton',
    'extract_zig_skeleton',
    'extract_call_edges',
    'assign_relative_tiers',
    'score_task_relevance',
    'compress_skeleton',
    'render_skeleton',
    'collapse_elided_gap_runs',
    'hydrate_spans',
    'main',
]

__all__ = [*_CORE_EXPORTS, *LANG_WRAPPERS.keys()]

MAX_SOURCE_BYTES = 2_000_000  # 2 MB safety ceiling per walked file (guards against minified bundles/DoS)
_SENSITIVE_NAMES = frozenset({".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"})
_SENSITIVE_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx"})

_TASK_FULL = 5  # with a task, the most entries shown in full for it
_NOVEL_FULL_KINDS = frozenset({"func", "async_func", "method", "class", "heading"})
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".prism_hub", "build", "dist", "target"})


@dataclass(frozen=True)
class CompressedEvent:
    """A skeleton entry with the mode it is shown in."""

    event: SkeletonEvent
    mode: str              # "full" | "stub" | "addr"
    tokens_used: int       # tokens of its rendered form in that mode
    reason: str            # "sidechain_key" | "focus" | "neighbor_guard" | "task" | "multiband_fit" | "multiband_limit" | "sidechain_ducked"


@dataclass(frozen=True)
class CompressedSkeleton:
    """The entries with their modes, and the token budget they were fitted to.

    `raw_total_tokens` counts the entries' source lines; `compressed_total_tokens` counts their
    rendered forms. `render_skeleton` reports the exact count of the text it returns.
    """

    events: tuple[CompressedEvent, ...]
    raw_total_tokens: int
    compressed_total_tokens: int
    compression_ratio: float
    per_band_raw: Mapping[str, int]
    per_band_compressed: Mapping[str, int]
    sidechain_active: bool


@dataclass(frozen=True)
class HydratedSpan:
    """The exact source lines of one entry."""

    event_id: str
    path: str
    start_line: int
    end_line: int
    source: str
    tokens: int


# ------------------------------------------------------------------ extraction


def _first_line(node: ast.stmt, lines: Sequence[str]) -> str:
    first = lines[node.lineno - 1].strip()
    more = node.end_lineno is not None and node.end_lineno > node.lineno
    return _clip(first + (" ..." if more else ""))


def _first_doc_line(node: ast.AST) -> str:
    doc = ast.get_docstring(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) else None
    if not doc or not doc.strip():
        return ""
    first = doc.strip().splitlines()[0].strip()
    return first[:96] + ("..." if len(first) > 96 else "")


def _span_start(node: ast.stmt, lines: Sequence[str], floor: int = 0) -> int:
    """First line of a statement: its decorators, then the comment lines directly above it.

    It never reaches line `floor` (the end of the statement before), so spans never overlap.
    """
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", ())])
    # Multiline parenthesized decorators (`@(\n...\n)`): Python sets decorator.lineno to line 2; include opening `@` line.
    if getattr(node, "decorator_list", ()):
        while start - 1 > floor and not lines[start - 1].lstrip().startswith("@"):
            prev = lines[start - 2].lstrip()
            if prev.startswith("@") or prev.endswith(("(", "\\")):
                start -= 1
                if prev.startswith("@"):
                    break
            else:
                break
    while start - 1 > floor and lines[start - 2].strip().startswith("#"):
        start -= 1
    return start


def _safe_unparse(node: ast.AST) -> str:
    """`ast.unparse(node)`, falling back to `'...'` when a deep expression hits Python's recursion limit."""
    try:
        return ast.unparse(node)
    except (RecursionError, MemoryError):
        return "..."


def _is_main_guard(test: ast.expr) -> bool:
    """O(1) check for `if __name__ == '__main__':` without walking arbitrarily deep `if` conditions."""
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _def_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    decs = " ".join(f"@{_safe_unparse(d)}" for d in node.decorator_list)
    ret = f" -> {_safe_unparse(node.returns)}" if node.returns else ""
    sig = f"{decs + ' ' if decs else ''}{'async ' if isinstance(node, ast.AsyncFunctionDef) else ''}def {node.name}({_safe_unparse(node.args)}){ret}"
    doc = _first_doc_line(node)
    return sig + (f"  # {doc}" if doc else "")


def _class_signature(node: ast.ClassDef) -> str:
    decs = " ".join(f"@{_safe_unparse(d)}" for d in node.decorator_list)
    bases = [_safe_unparse(b) for b in node.bases] + [_safe_unparse(k) for k in node.keywords]
    sig = f"{decs + ' ' if decs else ''}class {node.name}" + (f"({', '.join(bases)})" if bases else "")
    doc = _first_doc_line(node)
    return sig + (f"  # {doc}" if doc else "")


def _is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _statement_events(
    body: Sequence[ast.stmt], path: str, lines: Sequence[str], band: str | None, prefix: str = "", floor: int = 0,
) -> list[SkeletonEvent]:
    """One entry per statement of `body` (imports grouped); a class adds one entry per member."""
    events: list[SkeletonEvent] = []
    seen: set[str] = set()

    def add(name: str, kind: str, start: int, end: int, sig: str) -> str:
        eid = f"{path}::{prefix}{name}"
        if eid in seen:
            eid = f"{eid}@L{start}"
        seen.add(eid)
        events.append(_make_event(path, eid, kind, start, end, sig, lines, band))
        return eid

    i = 0
    while i < len(body):
        node = body[i]
        start, end = _span_start(node, lines, floor), int(node.end_lineno or node.lineno)
        if start <= floor:
            if end <= floor:
                i += 1
                continue
            start = floor + 1
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            j = i
            while j + 1 < len(body) and isinstance(body[j + 1], (ast.Import, ast.ImportFrom)):
                j += 1
            mods: list[str] = []
            for imp in body[i : j + 1]:
                if isinstance(imp, ast.Import):
                    mods.extend(a.name for a in imp.names)
                else:
                    mods.append("." * imp.level + (imp.module or ""))
            floor = int(body[j].end_lineno or body[j].lineno)
            add("imports", "imports", start, floor, _clip("imports: " + ", ".join(dict.fromkeys(mods))))
            i = j + 1
            continue
        i += 1
        floor = end
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "method" if prefix else ("async_func" if isinstance(node, ast.AsyncFunctionDef) else "func")
            add(node.name, kind, start, end, _def_signature(node))
        elif isinstance(node, ast.ClassDef):
            members = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            head_end, first, member_floor = end, 0, node.lineno
            if members:
                first = node.body.index(members[0])
                if first:
                    member_floor = int(node.body[first - 1].end_lineno or node.body[first - 1].lineno)
                head_end = max(start, _span_start(members[0], lines, member_floor) - 1)
                while head_end > start and not lines[head_end - 1].strip():
                    head_end -= 1
                member_floor = max(member_floor, head_end)
            cls_id = add(node.name, "class", start, head_end, _class_signature(node))
            if members:
                name = cls_id.split("::", 1)[1]
                events.extend(_statement_events(node.body[first:], path, lines, band, prefix=f"{name}.", floor=member_floor))
        elif not prefix and node is body[0] and _is_docstring(node):
            doc = ast.get_docstring(ast.Module(body=[node], type_ignores=[])) or ""
            add("__doc__", "doc", start, end, _clip(doc.strip().splitlines()[0] if doc.strip() else '"""'))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
            # Coalesce semicolon-separated same-line assignments (`A = 1; B = 2`) into one disjoint span
            while i < len(body) and isinstance(body[i], (ast.Assign, ast.AnnAssign, ast.AugAssign)) and body[i].lineno <= end:
                nxt = body[i]
                targets.extend(nxt.targets if isinstance(nxt, ast.Assign) else [nxt.target])
                end = max(end, int(nxt.end_lineno or nxt.lineno))
                i += 1
            floor = end
            add(", ".join(_safe_unparse(t).strip("()") for t in targets), "const", start, end, _first_line(node, lines))
        elif isinstance(node, ast.If) and _is_main_guard(node.test):
            add("__main__", "block", start, end, _first_line(node, lines))
        else:
            add(f"{type(node).__name__.lower()}@L{node.lineno}", "block", start, end, _first_line(node, lines))
    return events


def extract_python_skeleton(source: str, path: str, *, band: str | None = None) -> tuple[SkeletonEvent, ...]:
    """One entry per top-level statement of a Python file, plus one per method of each class.

    A file that does not parse becomes a single `path::__file__` entry covering all of it.
    """
    lines = _split_lines_lf(source)
    if not lines:
        return ()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        msg = getattr(exc, "msg", None) or str(exc)
        lineno = getattr(exc, "lineno", None)
        sig = f"(not parsed: {msg} at line {lineno})" if lineno else f"(not parsed: {msg})"
        return (_make_event(path, f"{path}::__file__", "file", 1, len(lines), sig, lines, band),)
    evs = tuple(_statement_events(tree.body, path, lines, band))
    if not evs:
        nonblank = [idx for idx, ln in enumerate(lines) if ln.strip()]
        if nonblank:
            first_ln = lines[nonblank[0]].strip()
            return (_make_event(path, f"{path}::__comments__", "doc", nonblank[0] + 1, nonblank[-1] + 1, _clip(first_ln), lines, band),)
    return evs



# Bind all 1,246 lazy polyglot extractors directly into module scope
# (preserves dir(), hasattr(), direct imports, and monkeypatch.setattr).
_MOD_GLOBALS = globals()
for _export_name, (_mod_name, _fn_name) in LANG_WRAPPERS.items():
    _MOD_GLOBALS[_export_name] = make_lazy_extractor(_export_name, _mod_name, _fn_name)
del _export_name, _mod_name, _fn_name


# These read letters outside A to Z themselves, some of them in their keywords
KNOWS_OTHER_LETTERS = frozenset({
    "extract_bsl_onescript_skeleton",
    "extract_catala_concerto_ergo_skeleton",
    "extract_dhall_skeleton",
    "extract_fennel_skeleton",
    "extract_python_skeleton",
    "extract_wenyan_nadeshiko_kumir_skeleton",
})


def extract_skeleton(source: str, path: str, *, band: str | None = None) -> tuple[SkeletonEvent, ...]:
    """Entries of a supported source or Markdown file, by its suffix; other files have none."""
    if source.startswith("\ufeff"):
        source = source.lstrip("\ufeff")
    fn_name = resolve_extractor_name(path, source)
    if fn_name is None:
        return ()
    fn = _MOD_GLOBALS.get(fn_name)
    if fn is None:
        return ()
    if source.isascii() or fn_name in KNOWS_OTHER_LETTERS:
        return fn(source, path, band=band)
    return extract_with_plain_names(fn, source, path, band)



extract_file_skeleton = extract_skeleton


_CALL_EDGE_DECL_RX = re.compile(
    r"^\s*(?:(?:export|pub|async|static|inline)\s+)*(?:def|class|function|fn|struct)\s+([^\W\d]\w*)"
)


_FILE_IDENT_RX = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
_CALLABLE_IN_ANY_CASE: Mapping[str, tuple[str, ...]] = MappingProxyType({"powershell": ("func",), "vb": ("func", "function", "method")})
_PATH_PART_SPLIT_RX = re.compile(r"[-.]+")


def _strip_line_comments_for_edges(
    line: str, is_py: bool, in_block_comment: bool = False
) -> tuple[str, bool]:
    """Strip `#` (Python) or `//` / `/* ... */` (C-like) comments outside string literals."""
    if is_py:
        s = line.lstrip()
        if not s or s.startswith("#"):
            return "", False
        out: list[str] = []
        quote: str | None = None
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if quote is not None:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(line[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
                out.append(ch)
                i += 1
                continue
            if ch == "#":
                break
            out.append(ch)
            i += 1
        return "".join(out), False

    out = []
    i = 0
    n = len(line)
    quote = None
    in_blk = in_block_comment
    while i < n:
        if in_blk:
            end_blk = line.find("*/", i)
            if end_blk == -1:
                return "".join(out), True
            in_blk = False
            out.append(" ")
            i = end_blk + 2
            continue
        ch = line[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = line[i + 1]
            if nxt == "/":
                break
            if nxt == "*":
                in_blk = True
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out), in_blk


def extract_call_edges(
    events: Sequence[SkeletonEvent],
    sources_by_path: Mapping[str, str],
    *,
    directed: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Build intra-slice 1-hop reference/caller graph (`event_id -> connected event_ids`) without an LLM.

    When ``directed=False`` (default), returns the symmetric 1-hop neighbor graph used by
    reverb halos and backward demand passes. When ``directed=True``, emits strictly directed
    caller -> callee reference edges (``ev.event_id -> referenced_target``) for causal
    group-delay ordering and acoustic waveguide polarity.
    """
    # O(1)-indexed lookup buckets keep extraction strictly linear O(N) even when thousands
    # of classes across files share a method name (e.g. `to_dict`, `render`, `hit`).
    sym_nonmethods: dict[str, list[tuple[str, str, bool]]] = {}
    sym_by_path_nonmethod: dict[tuple[str, str], list[tuple[str, str, bool]]] = {}
    sym_methods_all: dict[str, list[tuple[str, str, str, bool]]] = {}
    sym_by_path_cls: dict[tuple[str, str, str], list[tuple[str, str, str, bool]]] = {}
    sym_by_path_methods: dict[tuple[str, str], list[tuple[str, str, str, bool]]] = {}
    sym_by_cls_leaf: dict[tuple[str, str], list[tuple[str, str, str, bool]]] = {}
    all_syms: set[str] = set()

    for ev in events:
        if "::" not in ev.event_id or ev.kind in ("doc", "imports", "block"):
            continue
        raw_sym = name_in_code(ev)
        if raw_sym == "module.exports" and ev.kind != "method":  # each CommonJS file writes it, and none calls another's
            continue
        short_sym = raw_sym.rsplit(".", 1)[-1]
        owner_cls = raw_sym.rsplit(".", 1)[0] if "." in raw_sym else ""
        # Treat Python single-underscore AND name-mangled `__x` (non-dunder) as private
        is_private = short_sym.startswith("_") and not (
            short_sym.startswith("__") and short_sym.endswith("__")
        )
        for sym in {raw_sym, short_sym}:
            if len(sym) >= (3 if sym.isascii() else 2) and sym not in (
                "imports", "__all__", "__doc__", "__main__", "__file__", "__init__",
                "extern_c", "anonymous_namespace", "_fields", "static_assert", "using",
            ):
                all_syms.add(sym)
                if owner_cls and sym == short_sym:
                    m_entry = (ev.event_id, ev.path, owner_cls, is_private)
                    sym_methods_all.setdefault(sym, []).append(m_entry)
                    sym_by_path_cls.setdefault((sym, ev.path, owner_cls), []).append(m_entry)
                    sym_by_path_methods.setdefault((sym, ev.path), []).append(m_entry)
                    cls_leaf = owner_cls.rsplit(".", 1)[-1]
                    sym_by_cls_leaf.setdefault((sym, cls_leaf), []).append(m_entry)
                    if owner_cls != cls_leaf:
                        sym_by_cls_leaf.setdefault((sym, owner_cls), []).append(m_entry)
                else:
                    nm_entry = (ev.event_id, ev.path, is_private)
                    sym_nonmethods.setdefault(sym, []).append(nm_entry)
                    sym_by_path_nonmethod.setdefault((sym, ev.path), []).append(nm_entry)

    if not all_syms:
        return {}
    with_signs = names_with_signs(all_syms)
    # To PowerShell and VB `get-total` is `Get-Total`: how the functions of each are spelled, and which lines call one in whatever case
    no_case = {path: lang for path, src in sources_by_path.items() if src and (lang := language_of(path, src)) in _CALLABLE_IN_ANY_CASE}
    spellings: dict[tuple[str, str], set[str]] = defaultdict(set)
    for ev in events:
        if ev.kind in _CALLABLE_IN_ANY_CASE.get(no_case.get(ev.path, ""), ()):
            sym = name_in_code(ev).rsplit(".", 1)[-1]
            if sym in all_syms:
                spellings[no_case[ev.path], in_one_case(sym)].add(sym)
    calls_at: dict[str, list[tuple[int, str, bool]]] = {}
    for path, lang in no_case.items():
        code = without_comments_and_strings(sources_by_path[path], path, string=" ", keep_interpolated=(lang == "powershell"))
        calls_at[path] = [(line, name, qualified) for line, name, qualified in calls_in_one_case(code or "", lang) if (lang, name) in spellings]

    lines_by_path: dict[str, list[str]] = {
        path: split_source_lines(src) for path, src in sources_by_path.items() if src
    }
    file_idents_by_path: dict[str, set[str]] = {}
    for path, src in sources_by_path.items():
        if not src:
            continue
        idents = names_in(src, _FILE_IDENT_RX)
        if not src.isascii() and path.lower().endswith((".py", ".pyi", ".pyw")):
            from unicodedata import normalize
            file_idents_by_path[path] = {t if t.isascii() else normalize("NFKC", t) for t in idents}
        else:
            file_idents_by_path[path] = set(idents)
    # Derive importable module reference keys (supports pkg/__init__.py, pkg/index.ts, io.py, date-utils.ts)
    mod_keys_by_path: dict[str, tuple[str, ...]] = {}
    for path in sources_by_path:
        p_obj = Path(path.replace("\\", "/"))
        stem = p_obj.stem
        keys: list[str] = []
        if stem in ("__init__", "index", "mod") and p_obj.parent.name:
            keys.append(p_obj.parent.name)
        elif stem:
            keys.append(stem)
            for part in _PATH_PART_SPLIT_RX.split(stem):
                if len(part) >= 2 and part not in keys:
                    keys.append(part)
        mod_keys_by_path[path] = tuple(keys)

    def _private_allowed(t_path: str, ev_path: str, caller_file_idents: set[str]) -> bool:
        if t_path == ev_path:
            return True
        keys = mod_keys_by_path.get(t_path, ())
        return bool(keys) and any(k in caller_file_idents for k in keys)

    adj: dict[str, set[str]] = {ev.event_id: set() for ev in events}
    for ev in events:
        file_lines = lines_by_path.get(ev.path)
        if not file_lines:
            continue
        own_raw = name_in_code(ev)
        own_short = own_raw.rsplit(".", 1)[-1]
        if own_short == "__all__" or own_raw.startswith("__all__"):
            continue
        own_cls = own_raw.rsplit(".", 1)[0] if "." in own_raw else ""
        own_syms = {s for s in (own_raw, own_short) if s}
        # `Write-Log` or `Function:LastRow` in another file is another function. A class can be in two: `Partial Class Form1`
        own_is_itself = own_short in with_signs or (ev.kind != "class" and f":{own_raw}" in ev.event_id.rsplit("::", 1)[-1])
        ev_lines = file_lines[ev.start_line - 1 : ev.end_line]
        is_py_ev = ev.path.lower().endswith((".py", ".pyi", ".pyw"))
        ev_with_signs = with_signs if (with_signs and has_signed_names(ev.path)) else ()
        # Strip own declared symbol from its declaration line(s) and strip comments so
        # two unrelated `def main()` functions or `// hit();` comments never fabricate call edges.
        tokens: set[str] = set()
        in_blk = False
        for ln in ev_lines:
            code_ln, in_blk = _strip_line_comments_for_edges(ln, is_py_ev, in_blk)
            if not code_ln:
                continue
            raw_toks = names_in(code_ln, _WORD_RX, ev_with_signs)
            if is_py_ev and not code_ln.isascii():
                from unicodedata import normalize
                ln_toks = {t if t.isascii() else normalize("NFKC", t) for t in raw_toks}
            else:
                ln_toks = set(raw_toks)
            if own_short and own_short in ln_toks:
                m_decl = _CALL_EDGE_DECL_RX.match(code_ln)
                # An accent of its own, as in `e` + U+0301, ends `\w`: read the full word at the declaration site
                declared = False
                if m_decl is not None:
                    decl_name = m_decl.group(1)
                    if is_py_ev and not decl_name.isascii():  # to Python `ｆｏｏ` is `foo`
                        from unicodedata import normalize
                        decl_name = normalize("NFKC", decl_name)
                    if decl_name == own_short:
                        declared = True
                    elif not own_short.isascii():
                        m_full = _any_word_rx().match(code_ln, m_decl.start(1))
                        if m_full is not None:
                            full_name = m_full.group(0)
                            if is_py_ev and not full_name.isascii():
                                from unicodedata import normalize
                                full_name = normalize("NFKC", full_name)
                            declared = full_name == own_short
                if declared or own_is_itself:
                    ln_toks -= own_syms
            tokens |= ln_toks
        calls = calls_at.get(ev.path, [])
        span_calls = calls[bisect_left(calls, (ev.start_line, "", False)) : bisect_left(calls, (ev.end_line + 1, "", False))]
        unqualified = {name for _line, name, qualified in span_calls if not qualified}
        qualified_names = {name for _line, name, qualified in span_calls if qualified}
        for called in unqualified:
            spelled = spellings[no_case[ev.path], called]
            here = {s for s in spelled if (s, ev.path) in sym_by_path_nonmethod or (s, ev.path) in sym_by_path_methods}
            tokens -= spelled
            if called != in_one_case(own_short):  # otherwise it calls itself
                tokens |= here or spelled
        for called in qualified_names:
            spelled = spellings[no_case[ev.path], called]
            here = {s for s in spelled if (s, ev.path) in sym_by_path_nonmethod or (s, ev.path) in sym_by_path_methods}
            other = spelled - here
            tokens |= other or spelled
        caller_file_idents = file_idents_by_path.get(ev.path, set())

        for tok in tokens:
            if tok not in all_syms:
                continue

            # 1) Same-class method resolution FIRST (so `def run()` never shadows `self.run()` inside `Foo`)
            matched_same_cls = False
            if own_cls:
                cls_hits = [
                    m for m in sym_by_path_cls.get((tok, ev.path, own_cls), ())
                    if m[0] != ev.event_id
                ]
                if cls_hits:
                    matched_same_cls = True
                    for tid, _tp, _tc, _tpriv in cls_hits:
                        adj[ev.event_id].add(tid)
                        if not directed:
                            adj[tid].add(ev.event_id)

            # 2) Non-method targets (same-file defs excluding self shadow cross-file defs)
            if not matched_same_cls:
                same_nm = [
                    t for t in sym_by_path_nonmethod.get((tok, ev.path), ())
                    if t[0] != ev.event_id
                ]
                nm_cands = same_nm if same_nm else sym_nonmethods.get(tok, ())
                for tid, t_path, t_priv in nm_cands:
                    if tid == ev.event_id:
                        continue
                    if t_priv and not _private_allowed(t_path, ev.path, caller_file_idents):
                        continue
                    adj[ev.event_id].add(tid)
                    if not directed:
                        adj[tid].add(ev.event_id)

            # 3) Method targets via O(1) class-indexed lookup (strictly O(N), zero O(N^2) scans!)
            all_meth = sym_methods_all.get(tok)
            if not all_meth:
                continue
            if len(all_meth) == 1:
                tid, t_path, _tc, t_priv = all_meth[0]
                if tid != ev.event_id and (not t_priv or _private_allowed(t_path, ev.path, caller_file_idents)):
                    adj[ev.event_id].add(tid)
                    if not directed:
                        adj[tid].add(ev.event_id)
                continue

            # Multiple classes define method `tok`: resolve ONLY via explicitly referenced classes
            # (or same-file unique method when no external class defining `tok` is mentioned).
            explicit_hits: list[tuple[str, str, str, bool]] = []
            for t_word in tokens:
                hits = sym_by_cls_leaf.get((tok, t_word))
                if hits:
                    explicit_hits.extend(hits)
            if explicit_hits:
                for tid, t_path, _tc, t_priv in explicit_hits:
                    if tid == ev.event_id:
                        continue
                    if t_priv and not _private_allowed(t_path, ev.path, caller_file_idents):
                        continue
                    adj[ev.event_id].add(tid)
                    if not directed:
                        adj[tid].add(ev.event_id)
            elif not matched_same_cls:
                local_meth = [
                    m for m in sym_by_path_methods.get((tok, ev.path), ())
                    if m[0] != ev.event_id
                ]
                if len(local_meth) == 1:
                    tid, t_path, _tc, t_priv = local_meth[0]
                    if not t_priv or _private_allowed(t_path, ev.path, caller_file_idents):
                        adj[ev.event_id].add(tid)
                        if not directed:
                            adj[tid].add(ev.event_id)

    return {k: tuple(sorted(v)) for k, v in adj.items() if v}


_AT_LINE_RX = re.compile(r"@L\d+")
_SEAM_LANG_FAMILIES: Mapping[str, str] = MappingProxyType(
    {
        ".py": "python", ".pyi": "python", ".pyw": "python",
        ".js": "js_ts", ".jsx": "js_ts", ".mjs": "js_ts", ".cjs": "js_ts",
        ".ts": "js_ts", ".tsx": "js_ts", ".mts": "js_ts", ".cts": "js_ts",
        ".c": "c_cpp", ".h": "c_cpp", ".cc": "c_cpp", ".cpp": "c_cpp", ".cxx": "c_cpp", ".hh": "c_cpp", ".hpp": "c_cpp",
        ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin", ".swift": "swift", ".rb": "ruby", ".cs": "csharp",
    }
)


def _seam_short_name(ev: Any) -> str:
    eid = str(ev.event_id)
    fp = str(getattr(ev, "path", "") or "")
    if fp and eid.startswith(f"{fp}#"):
        return _AT_LINE_RX.sub("", eid[len(fp) + 1 :])
    if "::" in eid:
        return _AT_LINE_RX.sub("", eid.rsplit("::", 1)[1])
    return _AT_LINE_RX.sub("", eid.rsplit("#", 1)[-1])  # a Markdown heading: README.md#install


def _seam_lang_family(path: str) -> str:
    ext = Path(path).suffix.lower()
    return _SEAM_LANG_FAMILIES.get(ext, ext)


def _resolve_py_rel_module(caller_path: str, module: str | None, level: int) -> str:
    """Resolve a Python import module name (relative or absolute) cleanly for both relative and absolute paths."""
    mod = module or ""
    if level <= 0:
        return mod.replace(".", "/")
    parent = PurePosixPath(caller_path.replace("\\", "/")).parent
    up = max(0, level - 1)
    for _ in range(up):
        parent = parent.parent
    if mod:
        target = parent.joinpath(*mod.split("."))
    else:
        target = parent
    s = target.as_posix()
    return "" if s == "." else s


def _match_py_corpus_path(
    rel_prefix: str,
    sorted_known_paths: Sequence[str],
    known_paths_set: set[str],
    *,
    is_relative: bool = False,
    top_root: str = "",
) -> str | None:
    """Resolve a module prefix against corpus paths with Python package (`__init__.py`) precedence."""
    if not rel_prefix:
        return None
    # Python gives packages (`pkg/__init__.py`) precedence over sibling module files (`pkg.py`), and `.py` over `.pyw`!
    cand_init = rel_prefix + "/__init__.py"
    cand_py = rel_prefix + ".py"
    cands = (cand_init, cand_init + "w", cand_py, cand_py + "w")
    for cand in cands:
        if cand in known_paths_set:
            return cand
    # Only fall back to suffix matching when non-stdlib (prevents `import json` matching `vendor/json.py`)
    if not is_relative and top_root and top_root in sys.stdlib_module_names:
        return None
    if cand_py.startswith("/"):
        return None
    for cand in cands:
        for kp in sorted_known_paths:
            if kp.endswith("/" + cand) or kp == cand:
                return kp
    return None


def _apply_py_import_node(
    nd: ast.Import | ast.ImportFrom,
    caller_path: str,
    sorted_known_paths: Sequence[str],
    known_paths_set: set[str],
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, tuple[str, str]],
    ext_mods: dict[str, str],
    ext_syms: dict[str, str],
    shadowed: set[str] | None = None,
) -> None:
    """Apply a single Python Import/ImportFrom statement in forward execution order."""
    if isinstance(nd, ast.Import):
        for alias in nd.names:
            top_root = alias.name.split(".", 1)[0]
            local_key = alias.asname if alias.asname else alias.name
            bound_root = alias.asname if alias.asname else top_root
            if shadowed is not None:
                shadowed.discard(bound_root)
                shadowed.discard(local_key)
            matched = _match_py_corpus_path(
                alias.name.replace(".", "/"),
                sorted_known_paths,
                known_paths_set,
                is_relative=False,
                top_root=top_root,
            )
            mod_aliases.pop(local_key, None)
            sym_aliases.pop(local_key, None)
            ext_mods.pop(local_key, None)
            ext_syms.pop(local_key, None)
            if matched:
                mod_aliases[local_key] = matched
            else:
                ext_mods[local_key] = alias.name
    elif isinstance(nd, ast.ImportFrom):
        is_rel = nd.level > 0
        top_root = (nd.module or "").split(".", 1)[0] if not is_rel else ""
        prefix = _resolve_py_rel_module(caller_path, nd.module, nd.level)
        mod_path = _match_py_corpus_path(
            prefix, sorted_known_paths, known_paths_set, is_relative=is_rel, top_root=top_root
        )
        ext_base = nd.module or ("." * nd.level)
        for alias in nd.names:
            if alias.name == "*":
                continue
            local_name = alias.asname or alias.name
            if shadowed is not None:
                shadowed.discard(local_name)
            mod_aliases.pop(local_name, None)
            sym_aliases.pop(local_name, None)
            ext_mods.pop(local_name, None)
            ext_syms.pop(local_name, None)
            sub_prefix = f"{prefix}/{alias.name}" if prefix else alias.name
            sub_root = top_root or alias.name
            sub_mod = _match_py_corpus_path(
                sub_prefix, sorted_known_paths, known_paths_set, is_relative=is_rel, top_root=sub_root
            )
            if sub_mod:
                mod_aliases[local_name] = sub_mod
            if mod_path:
                # Keep symbol alias too when `pkg/__init__.py` defines `hit` alongside `pkg/hit.py`!
                sym_aliases[local_name] = (mod_path, alias.name)
            if not sub_mod and not mod_path:
                ext_target = f"{ext_base}.{alias.name}" if ext_base and not ext_base.endswith(".") else f"{ext_base}{alias.name}"
                ext_syms[local_name] = ext_target
                ext_mods[local_name] = ext_target


def _collect_py_block_imports(stmts: Sequence[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    """Collect module/class-level Import/ImportFrom nodes in forward order across If/Try/With blocks,
    never descending into FunctionDef, AsyncFunctionDef, or ClassDef."""
    out: list[ast.Import | ast.ImportFrom] = []
    stk: list[ast.stmt] = list(reversed(stmts))
    while stk:
        st = stk.pop()
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            out.append(st)
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        elif isinstance(st, ast.If):
            stk.extend(reversed(st.orelse))
            stk.extend(reversed(st.body))
        elif isinstance(st, ast.Try):
            stk.extend(reversed(st.finalbody))
            stk.extend(reversed(st.orelse))
            for h in reversed(st.handlers):
                stk.extend(reversed(h.body))
            stk.extend(reversed(st.body))
        elif isinstance(st, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
            stk.extend(reversed(st.body))
            if hasattr(st, "orelse") and st.orelse:
                stk.extend(reversed(st.orelse))
    return out


def _extract_py_imports_from_nodes(
    nodes: Sequence[ast.AST],
    caller_path: str,
    sorted_known_paths: Sequence[str],
    known_paths_set: set[str],
) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Collect module aliases (including dotted `import pkg.b`) and imported symbol aliases deterministically."""
    mod_aliases: dict[str, str] = {}
    sym_aliases: dict[str, tuple[str, str]] = {}
    ext_mods: dict[str, str] = {}
    ext_syms: dict[str, str] = {}
    for nd in nodes:
        if isinstance(nd, (ast.Import, ast.ImportFrom)):
            _apply_py_import_node(
                nd, caller_path, sorted_known_paths, known_paths_set,
                mod_aliases, sym_aliases, ext_mods, ext_syms,
            )
    return mod_aliases, sym_aliases


def _attr_chain(node: ast.AST) -> list[str] | None:
    """Extract dotted identifier chain `[a, b, c]` from `a.b.c`, or None if non-identifier receiver."""
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _fn_param_names(fn_node: ast.AST) -> set[str]:
    if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return set()
    args = fn_node.args
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _extract_store_names(target: ast.AST) -> set[str]:
    """Extract all identifier names bound by an assignment / comprehension / with target."""
    out: set[str] = set()
    stk: list[ast.AST] = [target]
    while stk:
        nd = stk.pop()
        if isinstance(nd, ast.Name):
            out.add(nd.id)
        elif isinstance(nd, (ast.Tuple, ast.List)):
            stk.extend(nd.elts)
        elif isinstance(nd, ast.Starred):
            stk.append(nd.value)
    return out


def _norm_seam_path(p: str) -> str:
    """Normalize Windows separators, leading `./`, and Windows drive-letter case for seam lookup."""
    s = p.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if len(s) >= 2 and s[1] == ":" and s[0].isascii() and s[0].isalpha():
        s = s[0].lower() + s[1:]
    return s


def extract_ast_seam_edges(
    events: Sequence[SkeletonEvent],
    sources_by_path: Mapping[str, str],
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    """Build exact forward-scoped AST call edges for Python files (supporting `async_func`,
    `class`, dotted `import a.b`, lazy local imports, sequential rebinds, absolute paths,
    package precedence, method-scope isolation, and parameter/local/lambda/comprehension
    shadowing) and same-language-family fallback via hardened `extract_call_edges` for
    non-Python files. Returns `(out_edges, in_edges)`."""
    # An import is looked up with `/`, so `pkg\\helper.pyw` counts as `pkg/helper.pyw` here
    known_paths_set = {_norm_seam_path(p) for p in sources_by_path}
    sorted_known_paths = sorted(known_paths_set)
    by_path_name: dict[tuple[str, str], str] = {}
    py_events_by_path: dict[str, list[SkeletonEvent]] = defaultdict(list)
    non_py_events: list[SkeletonEvent] = []
    ev_by_id: dict[str, SkeletonEvent] = {e.event_id: e for e in events}

    callable_kinds = frozenset({"func", "async_func", "function", "method", "async_method", "class"})

    # Bind last definition in ascending line order (matches Python's runtime module binding!)
    for ev in sorted(events, key=lambda e: (e.path, e.start_line, e.event_id)):
        if ev.kind in callable_kinds:
            by_path_name[(_norm_seam_path(ev.path), _seam_short_name(ev))] = ev.event_id
        if Path(ev.path).suffix.lower() in (".py", ".pyw", ".pyi"):
            py_events_by_path[ev.path].append(ev)
        else:
            non_py_events.append(ev)

    out_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
    in_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)

    def _add_edge(src_id: str, dst_id: str, reason: str, seen: set[str]) -> None:
        if dst_id == src_id or dst_id in seen:
            return
        seen.add(dst_id)
        out_edges[src_id].append((dst_id, reason))
        in_edges[dst_id].append((src_id, f"caller:{src_id.rsplit('::', 1)[-1]}"))

    # 1) Exact AST parse ONCE per Python file
    fallback_py_events: list[SkeletonEvent] = []
    for path, p_evs in sorted(((_norm_seam_path(p), evs) for p, evs in py_events_by_path.items()), key=lambda item: item[0]):
        src = sources_by_path.get(p_evs[0].path, "")
        try:
            tree = ast.parse(src)
        except (SyntaxError, RecursionError, ValueError, MemoryError):
            fallback_py_events.extend(p_evs)
            continue

        top_mods: dict[str, str] = {}
        top_syms: dict[str, tuple[str, str]] = {}
        top_ext_mods: dict[str, str] = {}
        top_ext_syms: dict[str, str] = {}
        for imp_nd in _collect_py_block_imports(tree.body):
            _apply_py_import_node(
                imp_nd, path, sorted_known_paths, known_paths_set,
                top_mods, top_syms, top_ext_mods, top_ext_syms,
            )

        # Index all AST FunctionDef / AsyncFunctionDef / ClassDef by (lineno, qname, owner_cls, node)
        ast_defs: list[tuple[int, str, str, ast.AST]] = []
        stk: list[tuple[str, ast.AST]] = [("", tree)]
        while stk:
            cls_prefix, cur = stk.pop()
            for child in ast.iter_child_nodes(cur):
                if isinstance(child, ast.ClassDef):
                    next_p = f"{cls_prefix}.{child.name}" if cls_prefix else child.name
                    ast_defs.append((child.lineno, next_p, cls_prefix, child))
                    stk.append((next_p, child))
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{cls_prefix}.{child.name}" if cls_prefix else child.name
                    ast_defs.append((child.lineno, qname, cls_prefix, child))
                    stk.append((qname, child))

        def _walk_scope_stmts(
            stmts: Sequence[ast.stmt],
            *,
            src_id: str,
            cls_target: str,
            cur_mods: dict[str, str],
            cur_syms: dict[str, tuple[str, str]],
            cur_ext_mods: dict[str, str],
            cur_ext_syms: dict[str, str],
            cur_shadowed: set[str],
            seen: set[str],
        ) -> None:
            """Walk statements in forward source order, updating imports & local shadows incrementally."""

            def _resolve_call(
                cnode: ast.Call,
                sh: set[str],
            ) -> None:
                fn = cnode.func
                if isinstance(fn, ast.Name):
                    fname = fn.id
                    if fname in sh or fname in cur_ext_syms:
                        return
                    if fname in cur_syms:
                        t_path, orig = cur_syms[fname]
                        tid = by_path_name.get((t_path, orig))
                        if tid:
                            _add_edge(src_id, tid, f"import_call:{orig}", seen)
                    else:
                        tid = by_path_name.get((path, fname))
                        if tid:
                            _add_edge(src_id, tid, f"local_call:{fname}", seen)
                elif isinstance(fn, ast.Attribute):
                    chain = _attr_chain(fn)
                    if not chain or len(chain) < 2:
                        return
                    root_ident = chain[0]
                    if root_ident in sh and root_ident not in ("self", "cls"):
                        return
                    mod_key = ".".join(chain[:-1])
                    attr = chain[-1]
                    if mod_key in cur_ext_mods:
                        return
                    if mod_key in cur_mods:
                        t_path = cur_mods[mod_key]
                        tid = by_path_name.get((t_path, attr))
                        if tid:
                            _add_edge(src_id, tid, f"mod_call:{mod_key}.{attr}", seen)
                    elif len(chain) == 2 and root_ident in ("self", "cls") and cls_target:
                        tid = by_path_name.get((path, f"{cls_target}.{attr}"))
                        if tid:
                            _add_edge(src_id, tid, f"self_call:{attr}", seen)

            def _walk_expr(expr: ast.AST | None, sh: set[str]) -> None:
                if expr is None:
                    return
                if isinstance(expr, ast.Lambda):
                    _walk_expr(expr.body, sh | _fn_param_names(expr))
                    return
                if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    comp_sh = set(sh)
                    for gen in expr.generators:
                        _walk_expr(gen.iter, comp_sh)
                        comp_sh |= _extract_store_names(gen.target)
                        for if_cl in gen.ifs:
                            _walk_expr(if_cl, comp_sh)
                    if isinstance(expr, ast.DictComp):
                        _walk_expr(expr.key, comp_sh)
                        _walk_expr(expr.value, comp_sh)
                    else:
                        _walk_expr(expr.elt, comp_sh)
                    return
                if isinstance(expr, ast.NamedExpr):
                    _walk_expr(expr.value, sh)
                    sh.add(expr.target.id)
                    return
                if isinstance(expr, ast.Call):
                    _resolve_call(expr, sh)
                    _walk_expr(expr.func, sh)
                    for a in expr.args:
                        _walk_expr(a, sh)
                    for kw in expr.keywords:
                        _walk_expr(kw.value, sh)
                    return
                if isinstance(expr, ast.Dict):
                    for k, v in zip(expr.keys, expr.values):
                        _walk_expr(k, sh)
                        _walk_expr(v, sh)
                    return
                for ch in ast.iter_child_nodes(expr):
                    _walk_expr(ch, sh)

            def _shadow_names(names: set[str]) -> None:
                for nm in names:
                    cur_shadowed.add(nm)
                    cur_mods.pop(nm, None)
                    cur_syms.pop(nm, None)
                    cur_ext_mods.pop(nm, None)
                    cur_ext_syms.pop(nm, None)

            def _walk_stmt_list(sl: Sequence[ast.stmt]) -> None:
                for st in sl:
                    if isinstance(st, (ast.Import, ast.ImportFrom)):
                        _apply_py_import_node(
                            st, path, sorted_known_paths, known_paths_set,
                            cur_mods, cur_syms, cur_ext_mods, cur_ext_syms, cur_shadowed,
                        )
                    elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        # Nested def/class name shadows outer bindings; never leak nested body imports!
                        _shadow_names({st.name})
                    elif isinstance(st, ast.Assign):
                        _walk_expr(st.value, cur_shadowed)
                        for tgt in st.targets:
                            _shadow_names(_extract_store_names(tgt))
                    elif isinstance(st, ast.AnnAssign):
                        _walk_expr(st.value, cur_shadowed)
                        _shadow_names(_extract_store_names(st.target))
                    elif isinstance(st, ast.AugAssign):
                        _walk_expr(st.value, cur_shadowed)
                        _shadow_names(_extract_store_names(st.target))
                    elif isinstance(st, (ast.For, ast.AsyncFor)):
                        _walk_expr(st.iter, cur_shadowed)
                        _shadow_names(_extract_store_names(st.target))
                        _walk_stmt_list(st.body)
                        _walk_stmt_list(st.orelse)
                    elif isinstance(st, (ast.With, ast.AsyncWith)):
                        for item in st.items:
                            _walk_expr(item.context_expr, cur_shadowed)
                            if item.optional_vars is not None:
                                _shadow_names(_extract_store_names(item.optional_vars))
                        _walk_stmt_list(st.body)
                    elif isinstance(st, ast.If):
                        _walk_expr(st.test, cur_shadowed)
                        if not st.orelse:
                            _walk_stmt_list(st.body)
                        else:
                            b_mods, b_syms = dict(cur_mods), dict(cur_syms)
                            b_em, b_es, b_sh = dict(cur_ext_mods), dict(cur_ext_syms), set(cur_shadowed)
                            e_mods, e_syms = dict(cur_mods), dict(cur_syms)
                            e_em, e_es, e_sh = dict(cur_ext_mods), dict(cur_ext_syms), set(cur_shadowed)
                            _walk_scope_stmts(
                                st.body, src_id=src_id, cls_target=cls_target,
                                cur_mods=b_mods, cur_syms=b_syms, cur_ext_mods=b_em,
                                cur_ext_syms=b_es, cur_shadowed=b_sh, seen=seen,
                            )
                            _walk_scope_stmts(
                                st.orelse, src_id=src_id, cls_target=cls_target,
                                cur_mods=e_mods, cur_syms=e_syms, cur_ext_mods=e_em,
                                cur_ext_syms=e_es, cur_shadowed=e_sh, seen=seen,
                            )
                            # Merge branches: preserve imports bound in either branch; only shadow if shadowed in both!
                            cur_mods.clear(); cur_mods.update({**e_mods, **b_mods})
                            cur_syms.clear(); cur_syms.update({**e_syms, **b_syms})
                            cur_ext_mods.clear(); cur_ext_mods.update({**e_em, **b_em})
                            cur_ext_syms.clear(); cur_ext_syms.update({**e_es, **b_es})
                            cur_shadowed.clear(); cur_shadowed.update(b_sh & e_sh)
                    elif isinstance(st, ast.While):
                        _walk_expr(st.test, cur_shadowed)
                        _walk_stmt_list(st.body)
                        _walk_stmt_list(st.orelse)
                    elif isinstance(st, ast.Try):
                        b_mods, b_syms = dict(cur_mods), dict(cur_syms)
                        b_em, b_es, b_sh = dict(cur_ext_mods), dict(cur_ext_syms), set(cur_shadowed)
                        _walk_scope_stmts(
                            st.body, src_id=src_id, cls_target=cls_target,
                            cur_mods=b_mods, cur_syms=b_syms, cur_ext_mods=b_em,
                            cur_ext_syms=b_es, cur_shadowed=b_sh, seen=seen,
                        )
                        _walk_scope_stmts(
                            st.orelse, src_id=src_id, cls_target=cls_target,
                            cur_mods=b_mods, cur_syms=b_syms, cur_ext_mods=b_em,
                            cur_ext_syms=b_es, cur_shadowed=b_sh, seen=seen,
                        )
                        merged_sh = set(b_sh)
                        for h in st.handlers:
                            h_mods, h_syms = dict(cur_mods), dict(cur_syms)
                            h_em, h_es, h_sh = dict(cur_ext_mods), dict(cur_ext_syms), set(cur_shadowed)
                            if h.name:
                                h_sh.add(h.name)
                            _walk_scope_stmts(
                                h.body, src_id=src_id, cls_target=cls_target,
                                cur_mods=h_mods, cur_syms=h_syms, cur_ext_mods=h_em,
                                cur_ext_syms=h_es, cur_shadowed=h_sh, seen=seen,
                            )
                            b_mods = {**h_mods, **b_mods}
                            b_syms = {**h_syms, **b_syms}
                            b_em = {**h_em, **b_em}
                            b_es = {**h_es, **b_es}
                            merged_sh &= h_sh
                        cur_mods.clear(); cur_mods.update(b_mods)
                        cur_syms.clear(); cur_syms.update(b_syms)
                        cur_ext_mods.clear(); cur_ext_mods.update(b_em)
                        cur_ext_syms.clear(); cur_ext_syms.update(b_es)
                        cur_shadowed.clear(); cur_shadowed.update(merged_sh)
                        _walk_stmt_list(st.finalbody)
                    else:
                        for ch in ast.iter_child_nodes(st):
                            _walk_expr(ch, cur_shadowed)

            _walk_stmt_list(stmts)

        for ev in p_evs:
            if ev.kind not in callable_kinds:
                continue
            ev_short = _seam_short_name(ev)
            ev_leaf = ev_short.rsplit(".", 1)[-1]
            # Match AST def across full [ev.start_line, ev.end_line] (handles arbitrary decorator counts!)
            matched_node: tuple[str, ast.AST] | None = None
            for ln, qname, owner_cls, node in ast_defs:
                if ev.start_line <= ln <= ev.end_line and (qname == ev_short or qname.rsplit(".", 1)[-1] == ev_leaf):
                    if (ev.kind == "class") == isinstance(node, ast.ClassDef):
                        matched_node = (owner_cls, node)
                        break
            if matched_node is None:
                continue
            owner_cls, def_node = matched_node
            is_class_ev = isinstance(def_node, ast.ClassDef)
            seen: set[str] = set()

            def _walk_scope(stmts: Sequence[ast.stmt], **scope: Any) -> None:
                try:
                    _walk_scope_stmts(stmts, **scope)
                except (RecursionError, MemoryError):  # nested too deeply: the calls in its text count
                    fallback_py_events.append(ev)

            if is_class_ev:
                # 1) Resolve base classes strictly in module scope (NEVER polluted by method-body imports!)
                for base in def_node.bases:
                    chain = _attr_chain(base)
                    if chain and len(chain) == 1:
                        bname = chain[0]
                        if bname in top_ext_syms:
                            continue
                        if bname in top_syms:
                            t_path, orig = top_syms[bname]
                            tid = by_path_name.get((t_path, orig))
                            if tid:
                                _add_edge(ev.event_id, tid, f"base_class:{orig}", seen)
                        else:
                            tid = by_path_name.get((path, bname))
                            if tid:
                                _add_edge(ev.event_id, tid, f"base_class:{bname}", seen)
                    elif chain and len(chain) >= 2:
                        bmod_key = ".".join(chain[:-1])
                        battr = chain[-1]
                        if bmod_key in top_mods:
                            t_path = top_mods[bmod_key]
                            tid = by_path_name.get((t_path, battr))
                            if tid:
                                _add_edge(ev.event_id, tid, f"base_class:{bmod_key}.{battr}", seen)

                # 2) Walk class-body statements, then EACH direct method in its OWN isolated scope!
                cls_mods = dict(top_mods)
                cls_syms = dict(top_syms)
                cls_ext_mods = dict(top_ext_mods)
                cls_ext_syms = dict(top_ext_syms)
                cls_non_method_stmts = [
                    s for s in def_node.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                _walk_scope(
                    cls_non_method_stmts,
                    src_id=ev.event_id,
                    cls_target=ev_short,
                    cur_mods=cls_mods,
                    cur_syms=cls_syms,
                    cur_ext_mods=cls_ext_mods,
                    cur_ext_syms=cls_ext_syms,
                    cur_shadowed=set(),
                    seen=seen,
                )
                for m_node in def_node.body:
                    if isinstance(m_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _walk_scope(
                            m_node.body,
                            src_id=ev.event_id,
                            cls_target=ev_short,
                            cur_mods=dict(top_mods),
                            cur_syms=dict(top_syms),
                            cur_ext_mods=dict(top_ext_mods),
                            cur_ext_syms=dict(top_ext_syms),
                            cur_shadowed=_fn_param_names(m_node),
                            seen=seen,
                        )
            else:
                assert isinstance(def_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                _walk_scope(
                    def_node.body,
                    src_id=ev.event_id,
                    cls_target=owner_cls,
                    cur_mods=dict(top_mods),
                    cur_syms=dict(top_syms),
                    cur_ext_mods=dict(top_ext_mods),
                    cur_ext_syms=dict(top_ext_syms),
                    cur_shadowed=_fn_param_names(def_node),
                    seen=seen,
                )

    # 2) Non-Python or unparseable files fall back to hardened `extract_call_edges` scoped by language family!
    fb_events = non_py_events + fallback_py_events
    if fb_events:
        fb_edges = extract_call_edges(events, sources_by_path, directed=True)
        fb_ids = {e.event_id for e in fb_events}
        for src_id in sorted(fb_ids):
            src_ev = ev_by_id.get(src_id)
            if src_ev is None:
                continue
            src_fam = _seam_lang_family(src_ev.path)
            seen_fb: set[str] = {d for d, _ in out_edges.get(src_id, ())}
            for dst_id in fb_edges.get(src_id, ()):
                dst_ev = ev_by_id.get(dst_id)
                if dst_ev is None:
                    continue
                if _seam_lang_family(dst_ev.path) != src_fam:
                    continue
                _add_edge(src_id, dst_id, "ref_call", seen_fb)

    return out_edges, in_edges


# ------------------------------------------------------------------ ranking and compression


def assign_relative_tiers(events: Sequence[SkeletonEvent]) -> tuple[SkeletonEvent, ...]:
    """Rank events against each other into high/mid/low thirds by novelty (no fixed thresholds)."""
    if not events:
        return ()
    order = sorted(range(len(events)), key=lambda i: events[i].novelty_crest)
    n = len(events)
    tier_by_idx: dict[int, str] = {}
    for rank, idx in enumerate(order):
        frac = (rank + 1) / n
        tier_by_idx[idx] = "low" if frac <= 1 / 3 else "mid" if frac <= 2 / 3 else "high"
    return tuple(replace(e, relative_tier=tier_by_idx[i]) for i, e in enumerate(events))


def _named(eid: str, ids: set[str]) -> bool:
    """`eid` is one of `ids`, or a member of a class that is."""
    return eid in ids or any(eid.startswith(k + ".") for k in ids)


def _event_terms(ev: SkeletonEvent) -> set[str]:
    name = ev.event_id.split("::", 1)[1] if "::" in ev.event_id else ev.event_id.split("#", 1)[-1]
    return _terms(name.replace("-", " ") + " " + ev.signature)


def score_task_relevance(
    events: Sequence[SkeletonEvent],
    task: str,
    *,
    include_path_terms: bool = False,
) -> list[float]:
    """IDF-weighted relevance of each event to ``task`` (name/signature 1.0x, body 0.5x, optional path stem 0.35x)."""
    task_terms = _terms(task)
    if not task_terms or not events:
        return [0.0 for _ in events]
    in_name = [task_terms & _event_terms(e) for e in events]
    in_body = [(task_terms & e.body_terms) - n for e, n in zip(events, in_name)]
    if include_path_terms:
        in_path = [
            (task_terms & _terms(Path(e.path).stem.replace("-", " "))) - n - b
            for e, n, b in zip(events, in_name, in_body)
        ]
    else:
        in_path = [set() for _ in events]
    shared_by = Counter(t for n, b, p in zip(in_name, in_body, in_path) for t in n | b | p)
    weight = {t: math.log(1 + len(events) / c) for t, c in shared_by.items()}
    return [
        sum(weight[t] for t in n) + 0.5 * sum(weight[t] for t in b) + 0.35 * sum(weight[t] for t in p)
        for n, b, p in zip(in_name, in_body, in_path)
    ]


def compress_skeleton(
    events: Sequence[SkeletonEvent],
    *,
    rack: Mapping[str, BandCompressorSpec] = DEFAULT_MULTIBAND_RACK,
    sidechain_key_ids: Sequence[str] = (),
    focus_ids: Sequence[str] = (),
    neighbor_ids: Sequence[str] = (),
    task: str = "",
) -> CompressedSkeleton:
    """Fit the entries to per-band budgets: each is shown full, as a stub, or as an address.

    - Each band's budget comes from `multiband_compress_bands` over the band's raw tokens.
    - `sidechain_key_ids` are always full; while any is given, every other entry is a stub
      at most (and `neighbor_ids` — 1-hop callers/callees — are protected at stub so
      signature changes do not blindside callers).
    - `focus_ids` are always full.
    - A key or focus id that names a class covers its methods too.
    - Without a task, the definitions and sections in the top third by novelty are full if
      their band's ratio is under 8 and the budget allows.
    - With a task, each entry scores the task's words that its name and signature share
      (words only in its source lines count half), a rare word counting more than a common
      one. The five best-scoring entries are full if the budget allows; other matches come
      before the rest for stubs. A task that matches nothing is ignored.
    """
    ranked = assign_relative_tiers(events)
    keys, focus, neighbors = set(sidechain_key_ids), set(focus_ids), set(neighbor_ids)
    sidechain_active = bool(keys)
    task_terms = _terms(task)
    relevance = score_task_relevance(ranked, task) if task_terms else [0.0 for _ in ranked]
    best = max(relevance, default=0.0)
    if task_terms and best == 0:  # the task matches nothing here: rank as if there were none
        task_terms = set()
    task_fulls = 0
    is_key = [_named(e.event_id, keys) for e in ranked]
    is_focus = [_named(e.event_id, focus) for e in ranked]
    is_neighbor = [_named(e.event_id, neighbors) for e in ranked]

    raw_by_band: dict[str, int] = {}
    for e in ranked:
        raw_by_band[e.band] = raw_by_band.get(e.band, 0) + e.raw_tokens
    remaining = dict(multiband_compress_bands(raw_by_band, rack=rack).per_band_compressed)

    tier_pri = {"high": 0, "mid": 1, "low": 2}
    order = sorted(
        range(len(ranked)),
        key=lambda i: (
            0 if is_key[i] else 1 if is_focus[i] else 2 if is_neighbor[i] else 3,
            -relevance[i],
            tier_pri.get(ranked[i].relative_tier, 1),
            -ranked[i].novelty_crest,
        ),
    )

    def take(i: int, mode: str, reason: str) -> None:
        ev = ranked[i]
        cost = {"full": ev.full_tokens, "stub": ev.stub_tokens, "addr": ev.addr_tokens}[mode]
        chosen[i] = CompressedEvent(ev, mode, cost, reason)
        remaining[ev.band] = max(0, remaining.get(ev.band, 0) - cost)

    chosen: dict[int, CompressedEvent] = {}
    for i in order:
        ev = ranked[i]
        rem = remaining.get(ev.band, 0)
        if is_key[i]:
            take(i, "full", "sidechain_key")
            continue
        if is_focus[i]:
            take(i, "full", "focus")
            continue
        detail = relevance[i] > 0 if task_terms else ev.relative_tier == "high"
        if sidechain_active:
            if is_neighbor[i]:
                take(i, "stub", "neighbor_guard")
            else:
                take(i, "stub" if detail and rem >= ev.stub_tokens else "addr", "sidechain_ducked")
            continue
        spec = rack.get(ev.band, BandCompressorSpec(4_000, 3.0, 12_000))
        if task_terms:
            if relevance[i] > 0 and task_fulls < _TASK_FULL and rem >= ev.full_tokens:
                take(i, "full", "task")
                task_fulls += 1
                continue
        else:
            # Explicitly boosted knobs (ratio <= 1.10 / <= 1.02) open mid/low tiers full up to ceiling.
            tier_allowed = (
                ev.relative_tier == "high"
                or (spec.ratio <= 1.10 and ev.relative_tier == "mid")
                or spec.ratio <= 1.02
            )
            if spec.ratio < 8.0 and tier_allowed and ev.kind in _NOVEL_FULL_KINDS and rem >= ev.full_tokens:
                take(i, "full", "multiband_fit")
                continue
        if rem >= ev.stub_tokens:
            take(i, "stub", "multiband_limit")
        else:
            take(i, "addr", "multiband_limit")

    ordered = tuple(chosen[i] for i in range(len(ranked)))
    comp_by_band: dict[str, int] = {}
    for ce in ordered:
        comp_by_band[ce.event.band] = comp_by_band.get(ce.event.band, 0) + ce.tokens_used
    raw_total = sum(raw_by_band.values())
    comp_total = sum(comp_by_band.values())
    return CompressedSkeleton(
        events=ordered,
        raw_total_tokens=raw_total,
        compressed_total_tokens=comp_total,
        compression_ratio=round(raw_total / max(1, comp_total), 2),
        per_band_raw=raw_by_band,
        per_band_compressed=comp_by_band,
        sidechain_active=sidechain_active,
    )


# ------------------------------------------------------------------ rendering, hydration & KV-cache prefix


def _render_entry(
    ce: CompressedEvent,
    sources_by_path: Mapping[str, str],
    position_independent: bool = False,
    radiation_badges: bool = False,
    lines_by_path: Mapping[str, Sequence[str]] | None = None,
) -> str:
    ev = ce.event
    if ce.mode == "full" and ev.path in sources_by_path:
        src_lines = lines_by_path[ev.path] if (lines_by_path is not None and ev.path in lines_by_path) else split_source_lines(sources_by_path[ev.path])
        body = "\n".join(src_lines[ev.start_line - 1 : ev.end_line])
        return f"\n{_render_head(ev, 'full')}\n{body}"
    entry = _render_head(ev, ce.mode, position_independent)
    if radiation_badges and ce.mode in ("stub", "addr") and ev.path in sources_by_path:
        pre_lines = lines_by_path.get(ev.path) if lines_by_path is not None else None
        rad = measure_event_radiation(ev, sources_by_path[ev.path], lines=pre_lines)
        if rad.badges:
            entry += " " + rad.format_badge()
    return entry


def collapse_elided_gap_runs(
    events: Sequence[SkeletonEvent | CompressedEvent],
    all_events_by_path: Mapping[str, Sequence[SkeletonEvent | CompressedEvent]],
) -> dict[str, list[tuple[int, int, int]]]:
    """Contiguous runs of elided entries per file, as `(start_line, end_line, count)` in line order.

    `events` are the entries that stay visible; every entry of `all_events_by_path` that is not
    among them (by `event_id`) is elided. Neighbouring elided entries with no visible entry
    starting between them form one run. Files without elided entries are left out.
    """
    kept_ids = {(e.event if isinstance(e, CompressedEvent) else e).event_id for e in events}
    runs: dict[str, list[tuple[int, int, int]]] = {}
    for path, all_evs in all_events_by_path.items():
        plain = [e.event if isinstance(e, CompressedEvent) else e for e in all_evs]
        plain.sort(key=lambda e: (e.start_line, e.end_line))
        out: list[tuple[int, int, int]] = []
        cur: list[int] | None = None
        seen: set[str] = set()
        for ev in plain:
            if ev.event_id in seen:
                continue
            seen.add(ev.event_id)
            if ev.event_id in kept_ids:
                if cur is not None:
                    out.append((cur[0], cur[1], cur[2]))
                    cur = None
                continue
            if cur is None:
                cur = [ev.start_line, ev.end_line, 1]
            else:
                cur[1] = max(cur[1], ev.end_line)
                cur[2] += 1
        if cur is not None:
            out.append((cur[0], cur[1], cur[2]))
        if out:
            runs[path] = out
    return runs


def _gap_marker(run: tuple[int, int, int]) -> str:
    start, end, count = run
    return f"# [-{max(1, end - start + 1)}L: L{start}-L{end}, {count} elided]"


def _render_collapsed_body(
    compressed: CompressedSkeleton,
    sources_by_path: Mapping[str, str],
    *,
    collapse_gaps: bool,
    suppress_repeat_headers: bool,
    all_events_by_path: Mapping[str, Sequence[SkeletonEvent | CompressedEvent]] | None,
    position_independent: bool = False,
    radiation_badges: bool = False,
    lines_by_path: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Body lines for the opt-in compact rendering (gap markers and/or one path header per file run)."""
    by_path: dict[str, list[CompressedEvent]] = {}
    for ce in compressed.events:
        by_path.setdefault(ce.event.path, []).append(ce)

    # What stays a visible entry: everything, unless gaps collapse -- then `addr` entries are elided
    # (a lone `addr` between visible entries is cheaper than its marker and stays as it is).
    visible: set[str] = {ce.event.event_id for ce in compressed.events}
    lead: dict[str, list[str]] = {}            # path -> markers before its first rendered entry
    trail: dict[str, list[str]] = {}           # event_id -> markers right after that entry
    orphan: list[tuple[str, list[str]]] = []   # files with nothing left but markers
    if collapse_gaps:
        universe: dict[str, list[SkeletonEvent | CompressedEvent]] = {p: list(v) for p, v in by_path.items()}
        for p, evs in (all_events_by_path or {}).items():
            universe.setdefault(p, []).extend(evs)
        present_addr = {ce.event.event_id: ce for ce in compressed.events if ce.mode == "addr"}
        kept = [ce for ce in compressed.events if ce.mode != "addr"]
        runs = collapse_elided_gap_runs(kept, universe)
        for p, p_runs in runs.items():
            plain = {(e.event if isinstance(e, CompressedEvent) else e).event_id: (e.event if isinstance(e, CompressedEvent) else e) for e in universe[p]}
            kept_p = sorted((ce.event for ce in kept if ce.event.path == p), key=lambda e: (e.start_line, e.end_line))
            markers: list[tuple[int, str]] = []
            for run in p_runs:
                if run[2] == 1:
                    lone = next(
                        (e for e in plain.values() if e.event_id in present_addr and (e.start_line, e.end_line) == run[:2]),
                        None,
                    )
                    if lone is not None:
                        continue  # stays a plain `[addr]` line
                marker_txt = _gap_marker(run)
                gap_badges: list[str] = []
                for e in plain.values():
                    if run[0] <= e.start_line and e.end_line <= run[1]:
                        if e.event_id in present_addr:
                            visible.discard(e.event_id)
                        if radiation_badges and p in sources_by_path:
                            pre_l = lines_by_path.get(p) if lines_by_path is not None else None
                            rad_e = measure_event_radiation(e, sources_by_path[p], lines=pre_l)
                            for b in rad_e.badges:
                                if b not in gap_badges:
                                    gap_badges.append(b)
                if gap_badges:
                    gap_badges.sort(key=lambda b: (0 if b.startswith("γ:") else 1, b))
                    marker_txt += " [" + " ".join(gap_badges[:4]) + "]"
                markers.append((run[0], marker_txt))
            for start, marker in markers:
                before = [e for e in kept_p if e.start_line <= start]
                still_shown = [ce for ce in by_path.get(p, []) if ce.event.event_id in visible]
                if before:
                    trail.setdefault(before[-1].event_id, []).append(marker)
                elif still_shown:
                    lead.setdefault(p, []).append(marker)
                else:
                    if not orphan or orphan[-1][0] != p:
                        orphan.append((p, []))
                    orphan[-1][1].append(marker)

    out: list[str] = []
    last_path: str | None = None

    def head_for(path: str) -> None:
        nonlocal last_path
        if suppress_repeat_headers and path != last_path:
            out.append(f"## {path}")
        last_path = path

    def tag(marker: str, path: str) -> str:
        return marker if suppress_repeat_headers else f"{marker} {path}"

    led: set[str] = set()
    for ce in compressed.events:
        ev = ce.event
        if ev.event_id not in visible:
            continue
        head_for(ev.path)
        if ev.path not in led:
            led.add(ev.path)
            out.extend(tag(m, ev.path) for m in lead.get(ev.path, ()))
        entry = _render_entry(ce, sources_by_path, position_independent, radiation_badges, lines_by_path)
        if suppress_repeat_headers and ev.event_id.startswith(ev.path) and len(ev.event_id) > len(ev.path):
            if position_independent and ce.mode in ("stub", "addr"):
                entry = entry.replace(f"] {ev.event_id}", f"] {ev.event_id[len(ev.path):]}", 1)
            else:
                entry = entry.replace(f"] {ev.event_id} (L", f"] {ev.event_id[len(ev.path):]} (L", 1)
        out.append(entry)
        out.extend(tag(m, ev.path) for m in trail.get(ev.event_id, ()))
    for p, markers in orphan:
        head_for(p)
        out.extend(tag(m, p) for m in markers)
    return "\n".join(out)


def render_skeleton(
    compressed: CompressedSkeleton,
    sources_by_path: Mapping[str, str],
    *,
    collapse_gaps: bool = False,
    suppress_repeat_headers: bool = True,
    all_events_by_path: Mapping[str, Sequence[SkeletonEvent | CompressedEvent]] | None = None,
    position_independent: bool = False,
    blind: bool = False,
    blind_path_order: Sequence[str] | None = None,
    radiation_badges: bool = False,
) -> str:
    """The skeleton as text. Its header gives the files' tokens and the tokens of this text.

    `radiation_badges` appends boundary radiation badges to visible stub and addr lines
    when source is available. Blind rendering ignores this option.

    `suppress_repeat_headers` (on by default): a `## path` line opens each contiguous run of
    entries of one file and the entries under it drop the repeated path (`::Class.method`
    instead of `path::Class.method`), eliminating 11-26% repeated-path token overhead with zero
    semantic loss. Pass `suppress_repeat_headers=False` for flat per-line paths.

    `blind` (off by default): address-only alpha-normalized rendering (`## @F0 (.ext)`,
    `[BAND:addr] L1-L12`, and user identifiers stripped to `f0`, `v0`, `v1`, ... while keeping
    keywords, types, operators, and OS/IO/DB/crypto primitives intact) for unbiased security
    auditing and identifier-noise-free structural compression measurement.

    `position_independent` (off by default; 7-Zip BCJ style): `[BAND:stub]` / `[BAND:addr]` lines omit
    their volatile `(Lstart-Lend)`, so inserting lines near the top of a file leaves the rendered line
    of every untouched symbol below byte-identical. `full` entries keep their line range.

    `collapse_gaps` (opt-in, off by default): each contiguous run of elided entries (two or more
    `addr` entries, plus any entry of `all_events_by_path` that was gated out of `compressed`)
    becomes one marker `# [-{n_lines}L: L{s}-L{e}, {count} elided]`.
    """
    if blind:
        from prism.blind_prime import render_blind_skeleton

        return render_blind_skeleton(
            compressed,
            sources_by_path,
            position_independent=position_independent,
            path_order=blind_path_order,
        ).text
    lines_by_path: dict[str, tuple[str, ...]] = (
        {p: split_source_lines(s) for p, s in sources_by_path.items()}
        if (radiation_badges or any(ce.mode == "full" for ce in compressed.events))
        else {}
    )
    if collapse_gaps or suppress_repeat_headers:
        body = _render_collapsed_body(
            compressed,
            sources_by_path,
            collapse_gaps=collapse_gaps,
            suppress_repeat_headers=suppress_repeat_headers,
            all_events_by_path=all_events_by_path,
            position_independent=position_independent,
            radiation_badges=radiation_badges,
            lines_by_path=lines_by_path,
        )
    else:
        body = "\n".join(
            _render_entry(ce, sources_by_path, position_independent, radiation_badges, lines_by_path)
            for ce in compressed.events
        )
    paths = dict.fromkeys(ce.event.path for ce in compressed.events)
    if collapse_gaps and all_events_by_path:
        for p in all_events_by_path:
            paths.setdefault(p, None)
    raw = sum(estimate_tokens(sources_by_path[p]) for p in paths if p in sources_by_path) or compressed.raw_total_tokens
    shown = estimate_tokens(body)
    text = ""
    for _ in range(10):  # the header holds its own count; settle it (a digit more or less)
        header = (
            f"# PRISM SKELETON: {raw:,} tok in the files -> {shown:,} tok here ({raw / max(1, shown):.1f}x)"
            f" | sidechain {'on' if compressed.sidechain_active else 'off'}"
        )
        text = f"{header}\n{body}\n"
        counted = estimate_tokens(text)
        if counted == shown:
            break
        shown = counted
    return text


def hydrate_spans(
    events: Sequence[SkeletonEvent],
    sources_by_path: Mapping[str, str],
    requested_ids: Sequence[str],
) -> tuple[HydratedSpan, ...]:
    """The exact source lines of the requested entries, in request order; unknown ids are skipped.

    Accepts canonical full IDs (`path::symbol` / `path#heading`), and also resolves unambiguous
    short suffix IDs (`::symbol` / `#heading`) emitted under `## path` file headers (failing
    closed if a short suffix matches more than one file).

    A class comes back whole: its own lines and all its members'.
    """
    by_id = {e.event_id: e for e in events}
    suffix_matches: dict[str, list[SkeletonEvent]] = {}
    for e in events:
        if e.event_id.startswith(e.path):
            suf = e.event_id[len(e.path):]
            if suf:
                suffix_matches.setdefault(suf, []).append(e)
    out: list[HydratedSpan] = []
    for eid in requested_ids:
        ev = by_id.get(eid)
        if ev is None and eid in suffix_matches and len(suffix_matches[eid]) == 1:
            ev = suffix_matches[eid][0]
        if ev is None or ev.path not in sources_by_path:
            continue
        full_eid = ev.event_id
        end = ev.end_line
        if ev.kind == "class" or ev.container_end_line > end:
            end = max(
                [end, ev.container_end_line]
                + [m.end_line for m in events if m.path == ev.path and m.event_id.startswith(full_eid + ".")]
            )
        raw = "\n".join(split_source_lines(sources_by_path[ev.path])[ev.start_line - 1 : end])
        out.append(HydratedSpan(ev.event_id, ev.path, ev.start_line, end, raw, estimate_tokens(raw)))
    return tuple(out)


@dataclass(frozen=True)
class PrefixTurnResult:
    """KV-cache-aware turn output comparing append-only prefix stability vs. naive top re-renders."""

    turn_index: int
    prefix_sha256: str
    prefix_intact: bool
    cached_prefix_tokens: int
    appended_delta_tokens: int
    total_prompt_tokens: int
    effective_cached_cost: float
    naive_rerender_cost: float
    cache_savings_ratio: float
    prompt_text: str


class FrozenPrefixSession:
    """Append-only skeleton session that keeps KV prompt caches warm across intra-phase turns.

    - Turn 1 renders a deterministic base skeleton sorted by `(path, start_line, event_id)`
      and freezes its exact byte prefix (`prefix_sha256`).
    - Subsequent turns never rewrite bytes `0..len(prefix)`; hydrations, positional focus
      cues, and notes append strictly to the tail (deduplicated).
    - Call `reset_prefix(...)` only when crossing a phase or model-family switch where a KV
      cache does not transfer anyway.
    """

    def __init__(
        self,
        events: Sequence[SkeletonEvent],
        sources_by_path: Mapping[str, str],
        *,
        rack: Mapping[str, BandCompressorSpec] = DEFAULT_MULTIBAND_RACK,
        sidechain_key_ids: Sequence[str] = (),
        focus_ids: Sequence[str] = (),
        task: str = "",
        include_neighbors: bool = True,
        cache_read_weight: float = 0.10,
        cache_write_weight: float = 1.25,
    ) -> None:
        self.events = tuple(sorted(events, key=lambda e: (e.path, e.start_line, e.event_id)))
        self.sources_by_path = dict(sources_by_path)
        self.cache_read_weight = float(cache_read_weight)
        self.cache_write_weight = float(cache_write_weight)
        self.call_edges = extract_call_edges(self.events, self.sources_by_path) if include_neighbors else {}
        self.turn_index = 0
        self.prefix_busts = 0
        self.cache_hits = 0
        self._deltas: list[str] = []
        self._hydrated_seen: set[str] = set()
        self.frozen_prefix = ""
        self.prefix_sha256 = ""
        self.frozen_prefix_tokens = 0
        self._build_frozen_prefix(rack=rack, sidechain_key_ids=sidechain_key_ids, focus_ids=focus_ids, task=task)

    def _neighbors_for(self, key_ids: Sequence[str]) -> tuple[str, ...]:
        nb: set[str] = set()
        for kid in key_ids:
            nb.update(self.call_edges.get(kid, ()))
        return tuple(sorted(nb))

    def _build_frozen_prefix(
        self,
        *,
        rack: Mapping[str, BandCompressorSpec],
        sidechain_key_ids: Sequence[str],
        focus_ids: Sequence[str],
        task: str = "",
    ) -> None:
        comp = compress_skeleton(
            self.events,
            rack=rack,
            sidechain_key_ids=sidechain_key_ids,
            focus_ids=focus_ids,
            neighbor_ids=self._neighbors_for(sidechain_key_ids),
            task=task,
        )
        self.frozen_prefix = render_skeleton(comp, self.sources_by_path)
        self.prefix_sha256 = hashlib.sha256(self.frozen_prefix.encode("utf-8")).hexdigest()[:16]
        self.frozen_prefix_tokens = estimate_tokens(self.frozen_prefix)
        self._deltas = []
        full_ids = {ce.event.event_id for ce in comp.events if ce.mode == "full"}
        # A container (`class`, `struct`, `namespace`, `impl`) rendered `[full]` only emits its
        # header span when its methods/members were split into child events; do not mark it seen
        # unless every child member is also `[full]`, so whole-container hydration still works.
        self._hydrated_seen = {
            ce.event.event_id
            for ce in comp.events
            if ce.mode == "full"
            and not (
                ce.event.kind in ("class", "struct", "namespace", "impl", "module")
                and any(
                    other.event.event_id.startswith(ce.event.event_id + ".")
                    and other.event.event_id not in full_ids
                    for other in comp.events
                )
            )
        }

    def turn_one(self) -> PrefixTurnResult:
        """Emit Turn 1 (initial cache write of the frozen base skeleton)."""
        self.turn_index = 1
        cost = round(self.frozen_prefix_tokens * self.cache_write_weight, 1)
        return PrefixTurnResult(
            turn_index=1,
            prefix_sha256=self.prefix_sha256,
            prefix_intact=True,
            cached_prefix_tokens=0,
            appended_delta_tokens=self.frozen_prefix_tokens,
            total_prompt_tokens=self.frozen_prefix_tokens,
            effective_cached_cost=cost,
            naive_rerender_cost=cost,
            cache_savings_ratio=1.0,
            prompt_text=self.frozen_prefix,
        )

    def append_delta(
        self,
        *,
        hydrate_ids: Sequence[str] = (),
        focus_cue_ids: Sequence[str] = (),
        note: str = "",
    ) -> PrefixTurnResult:
        """Append tail-only deltas while keeping bytes `0..len(frozen_prefix)` 100% cache-intact."""
        if self.turn_index == 0:
            self.turn_one()

        prior_prompt = self.frozen_prefix + "".join(self._deltas)
        prior_tokens = estimate_tokens(prior_prompt)

        new_chunks: list[str] = []
        to_pull = [eid for eid in (*focus_cue_ids, *hydrate_ids) if eid not in self._hydrated_seen]
        if focus_cue_ids:
            nb = [n for n in self._neighbors_for(focus_cue_ids) if n not in self._hydrated_seen]
            cue_hdr = f"\n# +FOCUS_CUE (bias-free pointer): {', '.join(focus_cue_ids)}"
            if nb:
                cue_hdr += f" | 1-hop neighbors: {', '.join(nb[:6])}"
            new_chunks.append(cue_hdr + "\n")
        if to_pull:
            spans = hydrate_spans(self.events, self.sources_by_path, to_pull)
            for sp in spans:
                self._hydrated_seen.add(sp.event_id)
                new_chunks.append(f"\n# +HYDRATE {sp.event_id} (L{sp.start_line}-L{sp.end_line})\n{sp.source}\n")
        if note.strip():
            new_chunks.append(f"\n# +DELTA_NOTE\n{note.strip()}\n")

        delta_block = "".join(new_chunks)
        if delta_block:
            self._deltas.append(delta_block)

        self.turn_index += 1
        self.cache_hits += 1
        full_prompt = self.frozen_prefix + "".join(self._deltas)
        assert full_prompt.startswith(self.frozen_prefix)
        delta_tok = estimate_tokens(delta_block) if delta_block else 0
        total_tok = estimate_tokens(full_prompt)
        eff_cost = round(prior_tokens * self.cache_read_weight + delta_tok * 1.0, 1)
        naive_cost = round(total_tok * self.cache_write_weight, 1)
        savings = round(naive_cost / max(0.1, eff_cost), 2)
        return PrefixTurnResult(
            turn_index=self.turn_index,
            prefix_sha256=self.prefix_sha256,
            prefix_intact=True,
            cached_prefix_tokens=prior_tokens,
            appended_delta_tokens=delta_tok,
            total_prompt_tokens=total_tok,
            effective_cached_cost=eff_cost,
            naive_rerender_cost=naive_cost,
            cache_savings_ratio=savings,
            prompt_text=full_prompt,
        )

    def reset_prefix(
        self,
        *,
        rack: Mapping[str, BandCompressorSpec] = DEFAULT_MULTIBAND_RACK,
        sidechain_key_ids: Sequence[str] = (),
        focus_ids: Sequence[str] = (),
        task: str = "",
    ) -> PrefixTurnResult:
        """Intentionally rebuild the frozen prefix (use across phase/model switches)."""
        self.prefix_busts += 1
        self._build_frozen_prefix(rack=rack, sidechain_key_ids=sidechain_key_ids, focus_ids=focus_ids, task=task)
        self.turn_index += 1
        cost = round(self.frozen_prefix_tokens * self.cache_write_weight, 1)
        return PrefixTurnResult(
            turn_index=self.turn_index,
            prefix_sha256=self.prefix_sha256,
            prefix_intact=False,
            cached_prefix_tokens=0,
            appended_delta_tokens=self.frozen_prefix_tokens,
            total_prompt_tokens=self.frozen_prefix_tokens,
            effective_cached_cost=cost,
            naive_rerender_cost=cost,
            cache_savings_ratio=1.0,
            prompt_text=self.frozen_prefix,
        )


# ------------------------------------------------------------------ command line


def _is_sensitive_file(path: Path) -> bool:
    for part in path.parts:
        low = part.lower()
        if (
            low in _SENSITIVE_NAMES
            or low.startswith(".env.")
            or Path(low).suffix in _SENSITIVE_SUFFIXES
        ):
            return True
    return False


def _is_blocked_path(path: Path) -> bool:
    from prism.security_gate import _matches_deny_list

    return _is_sensitive_file(path) or _matches_deny_list(str(path))


def _walk(path: Path, skipped: Callable[[str, OSError | str], object] = lambda name, why: None) -> Iterator[Path]:
    """Yield supported non-sensitive files strictly inside `path` (refusing escaping/sensitive symlinks and >2 MB files).

    `skipped` gets the name of what is too large or can't be read, with the reason.
    """
    def _shut(exc: OSError) -> None:
        if exc.filename:
            p = Path(os.fsdecode(exc.filename))
            if not _is_blocked_path(p):
                s = p.as_posix()
                skipped(s if s.endswith("/") else f"{s}/", exc)

    if _is_blocked_path(path):
        return
    too_large = f"over {MAX_SOURCE_BYTES // 1_000_000} MB"
    try:
        st_path = Path(on_disk(path)).stat()
        root_res = real_path(path)
        if stat.S_ISREG(st_path.st_mode):
            if not _is_blocked_path(root_res):
                if st_path.st_size <= MAX_SOURCE_BYTES:
                    yield path
                else:
                    skipped(path.as_posix(), too_large)
            return
        candidates = sorted(
            p
            for p in files_below(path, lambda name: name in _SKIP_DIRS or name.startswith("."), _shut)
            if p.suffix.lower() in SUPPORTED_SKELETON_SUFFIXES or p.name in SUPPORTED_SKELETON_FILENAMES
        )
    except OSError as exc:
        skipped(path.as_posix(), exc)
        return
    for p in candidates:
        if _is_blocked_path(p):
            continue
        try:
            st_p = Path(on_disk(p)).stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            skipped(p.as_posix(), exc)
            continue
        if not stat.S_ISREG(st_p.st_mode):
            continue
        try:
            resolved = real_path(p)
            if not resolved.is_relative_to(root_res) or _is_blocked_path(resolved):
                continue
            if st_p.st_size > MAX_SOURCE_BYTES:
                skipped(p.as_posix(), too_large)
                continue
        except OSError as exc:
            skipped(p.as_posix(), exc)
            continue
        yield p


@ends_quietly
def main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    parser = argparse.ArgumentParser(
        prog="python -m prism",
        description="Print a token skeleton of code and Markdown files: one line per entry, with its line range.",
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Files, or folders to walk for supported code and Markdown files.")
    parser.add_argument("--task", default="", help="What you are about to do; the entries that match it best are shown in full.")
    parser.add_argument("--key", action="append", default=[], help="An entry id to show in full while everything else shrinks (repeatable).")
    parser.add_argument("--focus", action="append", default=[], help="An entry id to show in full (repeatable).")
    parser.add_argument("--blind", action="store_true", help="Address-only alpha-normalized mode (strip user names & paths).")
    parser.add_argument("--radiation", action="store_true", default=False, help="Show radiation badges on stub and addr lines.")
    parser.add_argument("--flat", action="store_true", help="Emit flat per-line paths instead of grouped `## path` file headers.")
    args = parser.parse_args(argv)

    sources: dict[str, str] = {}
    left_out: dict[str, set[str]] = {}

    def skipped(name: str, why: OSError | str) -> None:
        left_out.setdefault(str(getattr(why, "strerror", None) or why), set()).add(name)

    for root in args.paths:
        try:
            Path(on_disk(root)).stat()
        except OSError as exc:
            if _is_missing_path_error(exc):
                parser.error(f"no such file or folder: {root}")
            if not _is_blocked_path(root):
                skipped(root.as_posix(), exc)
            continue
        for f in _walk(root, skipped):
            try:
                sources[f.as_posix()] = read_text_file(f)
            except OSError as exc:
                skipped(f.as_posix(), exc)
    for why, names in left_out.items():
        print(f"Skipped {_first_names(sorted(names))}: {why}", file=sys.stderr)
    events = [ev for rel, src in sources.items() for ev in extract_skeleton(src, rel)]
    if not events:
        print("No supported code or Markdown entries found.", file=sys.stderr)
        return 1
    comp = compress_skeleton(events, sidechain_key_ids=args.key, focus_ids=args.focus, task=args.task)
    sys.stdout.write(render_skeleton(
        comp, sources, suppress_repeat_headers=not args.flat, blind=args.blind, radiation_badges=args.radiation,
    ))
    return 0


register_core_extractor("python", extract_python_skeleton)
register_core_extractor("ts", extract_ts_skeleton)
register_core_extractor("cpp", extract_cpp_skeleton)
register_core_extractor("compress", compress_skeleton)
register_core_extractor("extract", extract_skeleton)


if __name__ == "__main__":
    raise SystemExit(main())

"""tsconfig/jsconfig ``compilerOptions.baseUrl`` + ``paths`` alias resolution for the JS/TS import graph.

Reads the nearest ``tsconfig.json`` (else ``jsconfig.json``) at or above a source file, bounded by the
scan root, as JSON with comments and trailing commas (the dialect ``tsc`` accepts). A relative
``extends`` is followed one level. Turns a bare specifier such as ``@/lib/x`` into the ordered
candidate base paths ``tsc`` would try; the caller maps those onto files with its own extension and
``index`` rules. Package specifiers that match no alias and no file under ``baseUrl`` resolve to nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib

from ._safe_io import safe_read_regular_file

__all__ = ["JsPathConfig", "JsPathConfigFinder", "alias_candidates", "parse_jsonc"]

_CONFIG_NAMES: tuple[str, ...] = ("tsconfig.json", "jsconfig.json")
_MAX_CONFIG_BYTES: int = 1024 * 1024


@dataclass(frozen=True)
class JsPathConfig:
    """Effective aliases: ``base_url`` (absolute or None) and ``paths`` as ``(pattern, targets)`` with
    every target already made absolute (it may still hold one ``*``)."""

    base_url: pathlib.Path | None
    paths: tuple[tuple[str, tuple[str, ...]], ...]


def _strip_comments(text: str) -> str:
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        elif c == "/" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _strip_trailing_commas(text: str) -> str:
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(c)
        i += 1
    return "".join(out)


def parse_jsonc(text: str) -> object:
    """Parse JSON that may carry ``//`` and ``/* */`` comments, trailing commas and a BOM."""
    return json.loads(_strip_trailing_commas(_strip_comments(text.lstrip("\ufeff"))))


def _load_options(fp: pathlib.Path) -> tuple[dict, list[str]] | None:
    """Return ``(compilerOptions, extends_list)`` or None when unreadable or malformed."""
    text, _, _ = safe_read_regular_file(fp, max_bytes=_MAX_CONFIG_BYTES)
    if text is None:
        return None
    try:
        data = parse_jsonc(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    opts = data.get("compilerOptions")
    opts = opts if isinstance(opts, dict) else {}
    ext = data.get("extends")
    extends = [ext] if isinstance(ext, str) else [e for e in ext if isinstance(e, str)] if isinstance(ext, list) else []
    return opts, extends


def _within(p: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        p.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_extends(cfg_dir: pathlib.Path, spec: str, root: pathlib.Path) -> pathlib.Path | None:
    if not spec.startswith("."):
        return None  # package-hosted bases (node_modules) are outside the scanned tree
    p = (cfg_dir / spec).resolve()
    if not p.is_file() and p.suffix != ".json":
        p = p.with_name(p.name + ".json")
    if not p.is_file() or not _within(p, root):
        return None
    return p


def load_js_path_config(cfg_path: pathlib.Path, root: pathlib.Path) -> JsPathConfig | None:
    """Load one config and the configs it ``extends`` (one level; later bases win, the config itself wins last)."""
    own = _load_options(cfg_path)
    if own is None:
        return None
    opts, extends = own
    layers: list[tuple[pathlib.Path, dict]] = []
    for spec in extends:
        base_fp = _resolve_extends(cfg_path.parent, spec, root)
        loaded = _load_options(base_fp) if base_fp is not None else None
        if loaded is not None:
            layers.append((base_fp.parent, loaded[0]))
    layers.append((cfg_path.parent, opts))

    base_url: pathlib.Path | None = None
    paths: dict | None = None
    paths_dir: pathlib.Path | None = None
    for layer_dir, layer_opts in layers:
        bu = layer_opts.get("baseUrl")
        if isinstance(bu, str):
            base_url = (layer_dir / bu).resolve()
        ps = layer_opts.get("paths")
        if isinstance(ps, dict):
            paths, paths_dir = ps, layer_dir
    if base_url is None and paths is None:
        return None
    norm: list[tuple[str, tuple[str, ...]]] = []
    if paths is not None:
        target_base = base_url if base_url is not None else paths_dir
        for pat, targets in paths.items():
            if not isinstance(pat, str) or pat.count("*") > 1 or not isinstance(targets, list):
                continue
            tgts = tuple(
                str(target_base / t) for t in targets if isinstance(t, str) and t.count("*") <= 1
            )
            if tgts:
                norm.append((pat, tgts))
    return JsPathConfig(base_url=base_url, paths=tuple(norm))


def alias_candidates(spec: str, cfg: JsPathConfig) -> list[pathlib.Path]:
    """Candidate base paths for a bare ``spec``: the best-matching ``paths`` pattern's targets in order
    (exact pattern first, else the longest ``*`` prefix), then ``baseUrl/spec``."""
    out: list[pathlib.Path] = []
    best: tuple[str, ...] | None = None
    star_hit = ""
    best_prefix = -1
    for pat, targets in cfg.paths:
        if "*" not in pat:
            if pat == spec:
                best, star_hit = targets, ""
                best_prefix = len(pat) + 1  # an exact match beats every wildcard
            continue
        pre, suf = pat.split("*", 1)
        if len(spec) >= len(pre) + len(suf) and spec.startswith(pre) and spec.endswith(suf) and len(pre) > best_prefix:
            best, best_prefix = targets, len(pre)
            star_hit = spec[len(pre) : len(spec) - len(suf)]
    if best is not None:
        out.extend(pathlib.Path(t.replace("*", star_hit, 1)) for t in best)
    if cfg.base_url is not None:
        out.append(cfg.base_url / spec)
    return out


class JsPathConfigFinder:
    """Nearest-config lookup per directory, cached; never looks above ``root``."""

    def __init__(self, root: pathlib.Path) -> None:
        self._root = root
        self._by_dir: dict[pathlib.Path, JsPathConfig | None] = {}

    def for_file(self, fp: pathlib.Path) -> JsPathConfig | None:
        d = fp.parent
        walked: list[pathlib.Path] = []
        found: JsPathConfig | None = None
        while True:
            if d in self._by_dir:
                found = self._by_dir[d]
                break
            walked.append(d)
            cfg_fp = next((d / nm for nm in _CONFIG_NAMES if (d / nm).is_file()), None)
            if cfg_fp is not None:
                found = load_js_path_config(cfg_fp, self._root)
                break
            if d == self._root or d.parent == d or not _within(d, self._root):
                break
            d = d.parent
        for w in walked:
            self._by_dir[w] = found
        return found

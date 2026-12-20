"""N-Lambdaphone Pluggable Task-Focusing Array for Prism (100% pure Python stdlib).

Generalizes Prism's Code Eidophone (`prism/eidophone.py`) from a single static graph
Laplacian into an extensible array of pluggable higher-order operator transducers
(`LambdaphoneSpec`) that focus cold task queries onto the exact top-K files BEFORE
skeleton compression (`prism.compress_skeleton`).

Default 4-Lambdaphone Array (`DEFAULT_LAMBDAPHONES`), selected via Tag-Team Skeptic
controlled ablation on real multi-file commits (all 4 channels validated; raw churn,
branch-density entropy, unnormalized binary 1-hop imports, and fake complex phase on
non-negative scalar scores were empirically pruned):

  1. `bm25_lexical` (`algebraic_sketch`, w=1.00):
     Full-file Okapi BM25 (k1=1.5, b=0.75, zero truncation) with 3x path-field weighting
     (note: boosted path tokens also contribute to document length) and polyglot
     snake_case + CamelCase + acronym/digit tokenization.
  2. `norm_adj_d12` (`topological_graph`, w=0.30, requires_graph=True):
     Symmetric degree-normalized adjacency propagation `D^{-1/2} A D^{-1/2}` from BM25-
     weighted seeds across both static imports and `test_to_src` edges, preventing high-
     degree hub files from flooding Top-K.
  3. `test_sibling` (`morphological`, w=0.35):
     Strict production <-> test stem pairing across supported languages (filtering generic
     stems and ambiguous multi-target stems).
  4. `cosine_cochange` (`topological_graph`, w=0.25):
     Cosine-normalized git co-change propagation `co(u, v) / sqrt(c(u) * c(v))` from
     BM25-weighted seeds (gracefully inactive when git history is absent).

Extensible by design: pass custom `LambdaphoneSpec` transducers via `extra_channels=(...)`
or replace `channels=(...)` without modifying Prism internals. Zero external dependencies;
strict one-way import from `prism.eidophone` (zero package dependency cycles).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import functools
import math
import pathlib
import re
import subprocess
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from prism._safe_io import on_disk, real_path, text_of
from prism.eidophone import (
    _SUPPORTED_GRAPH_EXTS,
    CodeGraph,
    _is_test_rel,
    _iter_repo_files,
    build_code_graph,
    build_code_graph_from_sources,
)
from prism.lang_registry import PROGRAM_SUFFIXES
from prism.skeleton_types import _LOWER, _PAIRED_RX, _UPPER, _script_mark_class, plain_words

__all__ = [
    "CochangeHistory",
    "FocusContext",
    "LambdaphoneSpec",
    "FocusHit",
    "FocusResult",
    "DEFAULT_LAMBDAPHONES",
    "tokenize_code_terms",
    "build_git_cochange",
    "score_bm25_lexical",
    "score_norm_adj_d12",
    "score_test_sibling",
    "score_cosine_cochange",
    "focus_lambdaphones",
    "focus_repo",
]

#: Maximum bytes read per file by `focus_repo` to keep source text reading bounded.
_MAX_REPO_FILE_BYTES = 1_048_576
#: Maximum cumulative source bytes read across a repository by `focus_repo`.
_MAX_REPO_TOTAL_BYTES = 32_000_000

_WORD_RX = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|[A-Za-z][A-Za-z0-9-]{2,}")
_CAMEL_SPLIT_RX = re.compile(rf"[{_UPPER}]+(?=[{_UPPER}][{_LOWER}]|[0-9]|\b)|[{_UPPER}]?[{_LOWER}]+|[0-9]+")


@functools.lru_cache(maxsize=1)
def _any_word_rx() -> re.Pattern[str]:
    marks = _script_mark_class()
    return re.compile(rf"[^\W\d][\w{marks}]+|[^\W\d_][\w{marks}-]{{2,}}")
_HEX_BYTES: frozenset[int] = frozenset(b"0123456789abcdefABCDEF")

_LANG_FAMILY_BY_SUFFIX: Mapping[str, str] = MappingProxyType(
    {
        ".py": "python",
        ".pyw": "python",
        ".js": "js_ts",
        ".jsx": "js_ts",
        ".ts": "js_ts",
        ".tsx": "js_ts",
        ".mjs": "js_ts",
        ".cjs": "js_ts",
        ".swift": "swift",
        ".go": "go",
        ".rs": "rust",
        ".c": "c_cpp",
        ".cc": "c_cpp",
        ".cpp": "c_cpp",
        ".cxx": "c_cpp",
        ".h": "c_cpp",
        ".hpp": "c_cpp",
    }
)


def _lang_family(rel_posix: str) -> str:
    suf = pathlib.PurePosixPath(rel_posix).suffix.lower()
    return _LANG_FAMILY_BY_SUFFIX.get(suf, suf)

_STOP_TERMS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "from", "into", "not", "this", "when",
        "are", "was", "were", "has", "have", "had", "but", "all", "can", "will",
        "def", "class", "return", "none", "true", "false", "self", "cls", "import",
        "pass", "raise", "except", "try", "elif", "else", "while", "async", "await",
        "yield", "lambda", "null", "void", "const", "let", "var", "pub", "fn", "struct",
        "enum", "impl", "trait", "type", "interface", "export", "default", "static",
        "public", "private", "protected", "include", "define", "ifdef", "endif",
        "fix", "add", "update", "use", "only", "new", "still", "one", "its", "run",
    }
)

_GENERIC_STEMS: frozenset[str] = frozenset(
    {
        "__init__", "__main__", "init", "main", "index", "mod", "lib",
        "utils", "util", "helpers", "helper", "common", "shared", "base",
        "types", "models", "model", "routes", "router", "config", "settings",
        "constants", "errors", "exceptions", "conftest", "tests", "test",
    }
)


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def tokenize_code_terms(text: str) -> Counter[str]:
    """Tokenize source code or task text into normalized identifier terms with counts.

    Splits `snake_case`, `kebab-case`, and `CamelCase` (including acronym+digit sequences
    like `HTTP2Server` -> `http2server`, `http`, `server`) across polyglot conventions.
    """
    counts: Counter[str] = Counter()
    if not text:
        return counts
    text = plain_words(text)
    for raw in (_WORD_RX if text.isascii() else _any_word_rx()).findall(text):
        low = raw.lower()
        if (len(low) >= 3 or _PAIRED_RX.match(low)) and low not in _STOP_TERMS:
            counts[low] += 1
        subparts = re.split(r"[_-]+", raw)
        if len(subparts) > 1:
            for sp in subparts:
                sp_low = sp.lower()
                if len(sp_low) >= 3 and sp_low != low and sp_low not in _STOP_TERMS:
                    counts[sp_low] += 1
        for sp in subparts:
            if not sp or sp.islower() or (sp.isupper() and sp.isalpha()):
                continue
            camel_parts = _CAMEL_SPLIT_RX.findall(sp)
            if len(camel_parts) > 1:
                for cp in camel_parts:
                    cp_low = cp.lower()
                    if len(cp_low) >= 3 and cp_low != low and cp_low not in _STOP_TERMS:
                        counts[cp_low] += 1
    return counts


def _normalize_stem(rel_posix: str) -> str:
    """Strip common polyglot test prefixes/suffixes to recover the paired module stem.

    Aligned with `prism.eidophone._is_test_rel` across Python, JS/TS/MJS/CJS, Go, Rust, and Swift.
    """
    name = pathlib.PurePosixPath(rel_posix).name
    low = name.lower()
    for dbl in (
        ".test.ts", ".test.tsx", ".test.js", ".test.jsx", ".test.mjs", ".test.cjs",
        ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx", ".spec.mjs", ".spec.cjs",
        ".tests.ps1",
    ):
        if low.endswith(dbl) and len(low) > len(dbl):
            return low[: -len(dbl)]
    raw_stem = pathlib.PurePosixPath(rel_posix).stem
    low_stem = raw_stem.lower()
    if low_stem.startswith("test_") and len(low_stem) > 5:
        return low_stem[5:]
    if low_stem.endswith("_test") and len(low_stem) > 5:
        return low_stem[:-5]
    if raw_stem.endswith("Tests"):
        stripped = raw_stem[:-5].rstrip(".")
        if stripped:
            return stripped.lower()
    if raw_stem.endswith("Test"):
        stripped = raw_stem[:-4].rstrip(".")
        if stripped:
            return stripped.lower()
    return low_stem


def _validate_git_rev(rev: str) -> None:
    """Reject empty, option-like (`-...`), whitespace, or control-char git revisions."""
    if not isinstance(rev, str) or not rev:
        raise ValueError("git rev must be a non-empty string")
    if rev.startswith("-"):
        raise ValueError(f"git rev must not start with '-' (option injection guard): {rev!r}")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in rev):
        raise ValueError(f"git rev contains illegal whitespace or control characters: {rev!r}")


def _is_commit_header_token(tok: bytes) -> bool:
    """Match unambiguous `\\x1e<40-or-64-hex>\\x1e` commit headers emitted by `--pretty=tformat:%x1e%H%x1e`."""
    return (
        len(tok) in (42, 66)
        and tok[0] == 0x1E
        and tok[-1] == 0x1E
        and all(b in _HEX_BYTES for b in tok[1:-1])
    )


@dataclass(frozen=True)
class CochangeHistory:
    """Validated, read-only git commit co-change statistics."""

    file_commits: Mapping[str, int]
    pair_cochanges: Mapping[str, Mapping[str, int]]
    commits_scanned: int
    error: str | None = None

    def __post_init__(self) -> None:
        if not _is_nonneg_int(self.commits_scanned):
            raise ValueError(f"commits_scanned must be a non-negative int, got {self.commits_scanned!r}")
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError(f"error must be str or None, got {type(self.error).__name__}")

        clean_commits: dict[str, int] = {}
        for path, cnt in self.file_commits.items():
            if not isinstance(path, str) or not path:
                raise ValueError(f"file_commits key must be a non-empty str, got {path!r}")
            if not _is_nonneg_int(cnt) or cnt <= 0:
                raise ValueError(f"file_commits[{path!r}] must be a positive int, got {cnt!r}")
            clean_commits[path] = cnt

        clean_pairs: dict[str, Mapping[str, int]] = {}
        for a, nbrs in self.pair_cochanges.items():
            if not isinstance(a, str) or not a:
                raise ValueError(f"pair_cochanges key must be a non-empty str, got {a!r}")
            ca = clean_commits.get(a)
            if ca is None:
                raise ValueError(f"pair_cochanges references unknown file {a!r} absent from file_commits")
            inner: dict[str, int] = {}
            for b, co in nbrs.items():
                if not isinstance(b, str) or not b:
                    raise ValueError(f"pair_cochanges[{a!r}] neighbor must be a non-empty str, got {b!r}")
                if b == a:
                    raise ValueError(f"pair_cochanges must not contain self-loop for {a!r}")
                cb = clean_commits.get(b)
                if cb is None:
                    raise ValueError(f"pair_cochanges[{a!r}] references unknown file {b!r} absent from file_commits")
                if not _is_nonneg_int(co) or co <= 0:
                    raise ValueError(f"pair_cochanges[{a!r}][{b!r}] must be a positive int, got {co!r}")
                if co > ca or co > cb:
                    raise ValueError(
                        f"pair_cochanges[{a!r}][{b!r}]={co} exceeds file commit count (min({ca}, {cb}))"
                    )
                inner[b] = co
            clean_pairs[a] = MappingProxyType(inner)

        # Verify symmetry so co-change cosine is direction-invariant
        for a, nbrs in clean_pairs.items():
            for b, co in nbrs.items():
                rev_co = clean_pairs.get(b, {}).get(a)
                if rev_co != co:
                    raise ValueError(
                        f"pair_cochanges must be symmetric: ({a!r}, {b!r})={co} != ({b!r}, {a!r})={rev_co}"
                    )

        object.__setattr__(self, "file_commits", MappingProxyType(clean_commits))
        object.__setattr__(self, "pair_cochanges", MappingProxyType(clean_pairs))


def build_git_cochange(
    root: str | pathlib.Path,
    *,
    rev: str = "HEAD",
    max_commits: int = 250,
    max_files_per_commit: int = 18,
    allowed_paths: Sequence[str] | frozenset[str] | None = None,
    timeout_s: float = 15.0,
) -> CochangeHistory:
    """Extract first-parent git co-change counts up to `rev` (never leaks commits after `rev`).

    Security & parsing invariants:
      - Rejects option-like (`-...`) or control-char `rev` values and passes `--` after `rev`.
      - Parses raw `-z` NUL-delimited bytes with unambiguous `\\x1e<hash>\\x1e` headers so
        spaces, quotes, and special characters in filenames never corrupt boundaries.
      - Enforces `max_files_per_commit` on the commit's TOTAL touched file count BEFORE
        applying `allowed_paths`, so mega-commits touching a few allowed files are skipped.
      - Returns an honest empty `CochangeHistory` with `error` populated if `git` fails.
    """
    _validate_git_rev(rev)
    if not _is_nonneg_int(max_commits):
        raise ValueError(f"max_commits must be a non-negative int, got {max_commits!r}")
    if not _is_nonneg_int(max_files_per_commit):
        raise ValueError(f"max_files_per_commit must be a non-negative int, got {max_files_per_commit!r}")
    if max_commits == 0 or max_files_per_commit == 0:
        return CochangeHistory({}, {}, 0)

    root_p = pathlib.Path(root).resolve()
    allow_set = frozenset(p.replace("\\", "/") for p in allowed_paths) if allowed_paths is not None else None

    # Resolve `rev` strictly to a commit SHA first (eliminates option injection like `--output=...` or `--all`)
    try:
        rev_proc = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}"],
            cwd=str(root_p),
            capture_output=True,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        if not root_p.exists():
            return CochangeHistory({}, {}, 0, error=f"git rev-parse unavailable: {exc}")
        return CochangeHistory({}, {}, 0, error="git is not installed, or not on the PATH")
    except (OSError, subprocess.SubprocessError) as exc:
        return CochangeHistory({}, {}, 0, error=f"git rev-parse unavailable: {exc}")

    if rev_proc.returncode != 0:
        err = rev_proc.stderr.decode("utf-8", errors="replace").strip()[:160]
        return CochangeHistory({}, {}, 0, error=err or f"git rev-parse failed for {rev!r}")
    resolved_sha = rev_proc.stdout.decode("ascii", errors="ignore").strip()
    if len(resolved_sha) not in (40, 64) or any(b not in _HEX_BYTES for b in resolved_sha.encode("ascii")):
        return CochangeHistory({}, {}, 0, error=f"unexpected rev-parse output for {rev!r}")

    try:
        proc = subprocess.run(
            [
                "git",
                "-c",
                "core.quotepath=false",
                "log",
                "--no-show-signature",
                "--first-parent",
                "--diff-merges=first-parent",
                "--relative",
                f"-n{max_commits}",
                "--name-only",
                "-z",
                "--pretty=tformat:%x1e%H%x1e",
                resolved_sha,
                "--",
            ],
            cwd=str(root_p),
            capture_output=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CochangeHistory({}, {}, 0, error=f"git log unavailable: {exc}")

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[:160]
        return CochangeHistory({}, {}, 0, error=err or f"git log exited {proc.returncode}")

    file_commits: Counter[str] = Counter()
    pair_cochanges: dict[str, Counter[str]] = defaultdict(Counter)
    commits_scanned = 0

    def _flush_commit(raw_paths: list[str]) -> None:
        nonlocal commits_scanned
        all_uniq = sorted(set(raw_paths))
        # Mega-commit gate runs BEFORE allowlisting so a 500-file mass refactor touching 2
        # allowed files never contaminates co-change coupling!
        if not all_uniq or len(all_uniq) > max_files_per_commit:
            return
        kept = [p for p in all_uniq if allow_set is None or p in allow_set]
        if not kept:
            return
        commits_scanned += 1
        for f in kept:
            file_commits[f] += 1
        for i in range(len(kept)):
            a = kept[i]
            for j in range(i + 1, len(kept)):
                b = kept[j]
                pair_cochanges[a][b] += 1
                pair_cochanges[b][a] += 1

    # Exact NUL-framed binary parsing of `git log --name-only -z --pretty=tformat:%x1e%H%x1e`
    current_paths: list[str] = []
    expect_first_path = False
    in_commit = False

    for tok in proc.stdout.split(b"\x00"):
        if not tok:
            continue
        if _is_commit_header_token(tok):
            if in_commit:
                _flush_commit(current_paths)
            current_paths = []
            in_commit = True
            expect_first_path = True
            continue
        if not in_commit:
            continue
        # Git inserts a single `\n` before the first filename of a non-empty commit under `-z`
        if expect_first_path:
            expect_first_path = False
            if tok.startswith(b"\n"):
                tok = tok[1:]
                if not tok:
                    continue
        try:
            rel_path = tok.decode("utf-8")
        except UnicodeDecodeError:
            rel_path = tok.decode("utf-8", errors="surrogateescape")
        current_paths.append(rel_path)

    if in_commit:
        _flush_commit(current_paths)

    frozen_pairs: dict[str, dict[str, int]] = {k: dict(v) for k, v in pair_cochanges.items()}
    return CochangeHistory(
        file_commits=dict(file_commits),
        pair_cochanges=frozen_pairs,
        commits_scanned=commits_scanned,
    )


@dataclass(frozen=True)
class FocusContext:
    """Shared read-only state handed to every pluggable Lambdaphone transducer."""

    task: str
    query_tokens: frozenset[str]
    files: tuple[str, ...]
    sources_by_path: Mapping[str, str]
    graph: CodeGraph | None
    cochange: CochangeHistory | None
    bm25_scores: Mapping[str, float]
    seed_weights: Mapping[str, float]
    adj: Mapping[str, frozenset[str]]


LambdaphoneFn = Callable[[FocusContext], Mapping[str, float]]


@dataclass(frozen=True)
class LambdaphoneSpec:
    """Declarative plugin descriptor for a single focusing transducer.

    Set `requires_graph=True` on any custom transducer that reads `ctx.graph` or `ctx.adj`
    so `focus_lambdaphones` builds the in-memory `CodeGraph` automatically when needed.
    """

    name: str
    family: str
    weight: float
    scorer: LambdaphoneFn
    peak_normalize: bool = True
    min_peak: float = 0.0
    requires_graph: bool = False

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("LambdaphoneSpec.name must be a non-empty string")
        if not self.family or not isinstance(self.family, str):
            raise ValueError("LambdaphoneSpec.family must be a non-empty string")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise ValueError(f"LambdaphoneSpec.weight must be numeric, got {self.weight!r}")
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"LambdaphoneSpec.weight must be finite and >= 0, got {self.weight!r}")
        if isinstance(self.min_peak, bool) or not isinstance(self.min_peak, (int, float)):
            raise ValueError(f"LambdaphoneSpec.min_peak must be numeric, got {self.min_peak!r}")
        if not math.isfinite(self.min_peak) or self.min_peak < 0.0:
            raise ValueError(f"LambdaphoneSpec.min_peak must be finite and >= 0, got {self.min_peak!r}")
        if not isinstance(self.peak_normalize, bool):
            raise TypeError(f"LambdaphoneSpec.peak_normalize must be bool, got {type(self.peak_normalize).__name__}")
        if not isinstance(self.requires_graph, bool):
            raise TypeError(f"LambdaphoneSpec.requires_graph must be bool, got {type(self.requires_graph).__name__}")
        if not callable(self.scorer):
            raise TypeError(f"LambdaphoneSpec.scorer must be callable, got {type(self.scorer).__name__}")


@dataclass(frozen=True)
class FocusHit:
    """One ranked file returned by `focus_lambdaphones` with read-only channel attribution."""

    path: str
    score: float
    rank: int
    channel_scores: Mapping[str, float]
    is_test: bool


@dataclass(frozen=True)
class FocusResult:
    """Structured output of `focus_lambdaphones` / `focus_repo`."""

    task: str
    top_k: int
    total_files: int
    hits: tuple[FocusHit, ...]
    channels_used: tuple[str, ...]
    active_channels: tuple[str, ...]
    seeds: tuple[str, ...]
    cochange_commits_scanned: int
    cochange_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task": self.task,
            "top_k": self.top_k,
            "total_files": self.total_files,
            "channels_used": list(self.channels_used),
            "active_channels": list(self.active_channels),
            "seeds": list(self.seeds),
            "cochange_commits_scanned": self.cochange_commits_scanned,
            "hits": [
                {
                    "rank": h.rank,
                    "path": h.path,
                    "score": round(h.score, 6),
                    "is_test": h.is_test,
                    "channels": {k: round(v, 6) for k, v in h.channel_scores.items()},
                }
                for h in self.hits
            ],
        }
        if self.cochange_error is not None:
            out["cochange_error"] = self.cochange_error
        return out


# ---------------------------------------------------------------------------
# Built-in Skeptic-Validated Lambdaphones (4 Orthogonal Channels)
# ---------------------------------------------------------------------------


def _compute_bm25(
    query_tokens: frozenset[str],
    files: Sequence[str],
    sources_by_path: Mapping[str, str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    path_boost: int = 3,
) -> dict[str, float]:
    """Deterministic full-file Okapi BM25 with `path_boost`x path-field weighting.

    Note: boosted path terms are added into both term frequency and document length `dl`,
    matching standard field-replicated Okapi BM25. Terms are accumulated in sorted order
    via `math.fsum` so floating-point totals are invariant across `PYTHONHASHSEED` runs.
    """
    n_docs = len(files)
    if n_docs == 0 or not query_tokens:
        return {}

    # Store ONLY query-term counts + document lengths (avoids holding full token Counters
    # for every non-query word across thousands of files -> ~50x lower peak RAM!)
    q_tf_by_file: dict[str, dict[str, int]] = {}
    doc_lens: dict[str, int] = {}
    df: Counter[str] = Counter()

    for f in files:
        p_counts = tokenize_code_terms(f.replace("/", " ").replace("\\", " "))
        b_counts = tokenize_code_terms(sources_by_path.get(f, ""))
        if path_boost > 0:
            for t, c in p_counts.items():
                b_counts[t] += path_boost * c
        doc_lens[f] = sum(b_counts.values())
        matched: dict[str, int] = {}
        for t in query_tokens:
            cnt = b_counts.get(t, 0)
            if cnt > 0:
                matched[t] = cnt
                df[t] += 1
        if matched:
            q_tf_by_file[f] = matched

    avgdl = sum(doc_lens.values()) / max(1, n_docs)
    if avgdl <= 0.0:
        return {}

    idf_items: list[tuple[str, float]] = []
    for t in sorted(query_tokens):
        df_t = df.get(t, 0)
        if df_t > 0:
            idf_items.append((t, math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))))
    if not idf_items:
        return {}

    scores: dict[str, float] = {}
    for f, tf_map in q_tf_by_file.items():
        dl = doc_lens[f]
        denom_base = k1 * (1.0 - b + b * dl / avgdl)
        contribs = [
            idf_t * (tf_v * (k1 + 1.0)) / (tf_v + denom_base)
            for t, idf_t in idf_items
            if (tf_v := tf_map.get(t, 0)) > 0
        ]
        if contribs:
            total = math.fsum(contribs)
            if total > 0.0:
                scores[f] = total
    return scores


def score_bm25_lexical(ctx: FocusContext) -> Mapping[str, float]:
    """Channel 1 (`algebraic_sketch`): full-file Okapi BM25 scores precomputed on `ctx`."""
    return ctx.bm25_scores


def score_norm_adj_d12(ctx: FocusContext) -> Mapping[str, float]:
    """Channel 2 (`topological_graph`): symmetric degree-normalized adjacency `D^{-1/2} A D^{-1/2}`
    propagation from BM25-weighted seeds across static imports and `test_to_src` links."""
    if not ctx.seed_weights or not ctx.adj:
        return {}
    out: dict[str, list[float]] = defaultdict(list)
    for seed, sw in ctx.seed_weights.items():
        nbrs = ctx.adj.get(seed)
        if not nbrs:
            continue
        ds = len(nbrs)
        for nb in sorted(nbrs):
            dn = len(ctx.adj.get(nb, ()))
            if dn <= 0:
                continue
            out[nb].append(sw / math.sqrt(ds * dn))
    return {k: math.fsum(vals) for k, vals in out.items()}


def score_test_sibling(ctx: FocusContext) -> Mapping[str, float]:
    """Channel 3 (`morphological`): strict same-language production <-> test stem pairing.

    Only pairs production seeds to test files (and vice versa) within the SAME language
    family (`python`, `js_ts`, `swift`, `go`, `rust`, `c_cpp`), skipping generic stems
    (`utils`, `models`, `__init__`, etc.) and ambiguous stems (>3 targets).
    """
    if not ctx.seed_weights:
        return {}
    prod_by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    test_by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for f in ctx.files:
        stem = _normalize_stem(f)
        if len(stem) < 3 or stem in _GENERIC_STEMS:
            continue
        key = (_lang_family(f), stem)
        if _is_test_rel(f):
            test_by_key[key].append(f)
        else:
            prod_by_key[key].append(f)

    out: dict[str, float] = {}
    for seed, sw in ctx.seed_weights.items():
        stem = _normalize_stem(seed)
        if len(stem) < 3 or stem in _GENERIC_STEMS:
            continue
        key = (_lang_family(seed), stem)
        targets = prod_by_key.get(key, ()) if _is_test_rel(seed) else test_by_key.get(key, ())
        if 1 <= len(targets) <= 3:
            for tgt in targets:
                if tgt != seed:
                    prev = out.get(tgt, 0.0)
                    if sw > prev:
                        out[tgt] = sw
    return out


def score_cosine_cochange(ctx: FocusContext, *, shrinkage: float = 2.0) -> Mapping[str, float]:
    """Channel 4 (`topological_graph`): shrinkage-stabilized cosine git co-change propagation
    `co(u, v) / sqrt((c(u) + shrinkage) * (c(v) + shrinkage))` from BM25-weighted seeds.

    Bayesian shrinkage (`shrinkage=2.0`) prevents single-commit coincidences (`1 / sqrt(1*1) = 1.0`)
    from outranking sustained co-edit pairs (e.g. `10 / sqrt(20*20) = 0.50`).
    """
    if not ctx.seed_weights or ctx.cochange is None or not ctx.cochange.pair_cochanges:
        return {}
    file_set = set(ctx.files)
    commits = ctx.cochange.file_commits
    pairs = ctx.cochange.pair_cochanges
    out: dict[str, list[float]] = defaultdict(list)
    for seed, sw in ctx.seed_weights.items():
        cs = commits.get(seed, 0)
        if cs <= 0:
            continue
        nbr_counts = pairs.get(seed)
        if not nbr_counts:
            continue
        for nb in sorted(nbr_counts.keys()):
            co = nbr_counts[nb]
            if nb == seed or nb not in file_set or co <= 0:
                continue
            cn = commits.get(nb, 0)
            if cn <= 0:
                continue
            out[nb].append(sw * (co / math.sqrt((cs + shrinkage) * (cn + shrinkage))))
    return {k: math.fsum(vals) for k, vals in out.items()}


DEFAULT_LAMBDAPHONES: tuple[LambdaphoneSpec, ...] = (
    LambdaphoneSpec(
        name="bm25_lexical",
        family="algebraic_sketch",
        weight=1.00,
        scorer=score_bm25_lexical,
        peak_normalize=True,
        min_peak=0.0,
        requires_graph=False,
    ),
    LambdaphoneSpec(
        name="norm_adj_d12",
        family="topological_graph",
        weight=0.30,
        scorer=score_norm_adj_d12,
        peak_normalize=True,
        min_peak=0.15,
        requires_graph=True,
    ),
    LambdaphoneSpec(
        name="test_sibling",
        family="morphological",
        weight=0.35,
        scorer=score_test_sibling,
        peak_normalize=False,
        min_peak=0.0,
        requires_graph=False,
    ),
    LambdaphoneSpec(
        name="cosine_cochange",
        family="topological_graph",
        weight=0.25,
        scorer=score_cosine_cochange,
        peak_normalize=True,
        min_peak=0.15,
        requires_graph=False,
    ),
)


# ---------------------------------------------------------------------------
# Unified Graph Adjacency & Focusing Array Engine
# ---------------------------------------------------------------------------


def _build_unified_adj(graph: CodeGraph | None, file_set: set[str]) -> Mapping[str, frozenset[str]]:
    """Build read-only undirected adjacency over `file_set` combining imports + `test_to_src`."""
    if graph is None:
        return MappingProxyType({})
    mutable: dict[str, set[str]] = defaultdict(set)
    nodes = tuple(n.replace("\\", "/") for n in graph.nodes)
    for u_idx, nbrs in enumerate(graph.undirected_adj):
        u_path = nodes[u_idx]
        if u_path not in file_set:
            continue
        for v_idx, _w in nbrs:
            v_path = nodes[v_idx]
            if v_path != u_path and v_path in file_set:
                mutable[u_path].add(v_path)
                mutable[v_path].add(u_path)
    for raw_test_rel, srcs in graph.test_to_src.items():
        test_rel = raw_test_rel.replace("\\", "/")
        if test_rel not in file_set:
            continue
        for raw_src_rel in srcs:
            src_rel = raw_src_rel.replace("\\", "/")
            if src_rel != test_rel and src_rel in file_set:
                mutable[test_rel].add(src_rel)
                mutable[src_rel].add(test_rel)
    return MappingProxyType({k: frozenset(v) for k, v in mutable.items()})


def focus_lambdaphones(
    task: str,
    sources_by_path: Mapping[str, str],
    *,
    graph: CodeGraph | None = None,
    cochange: CochangeHistory | None = None,
    channels: Sequence[LambdaphoneSpec] = DEFAULT_LAMBDAPHONES,
    extra_channels: Sequence[LambdaphoneSpec] = (),
    top_k: int = 10,
    seed_count: int = 5,
    include_zero_scores: bool = False,
) -> FocusResult:
    """Focus a task query onto the top-K files using pluggable N-Lambdaphone transducers.

    Args:
        task: Task description, bug report, or search prompt.
        sources_by_path: Mapping of relative POSIX path -> file text (source + test files).
            Duplicate keys after Windows backslash normalization raise `ValueError`.
        graph: Optional prebuilt `CodeGraph`. When None, built in memory if any active
            channel declares `requires_graph=True`.
        cochange: Optional `CochangeHistory` from `build_git_cochange`.
        channels: Base sequence of `LambdaphoneSpec` transducers (defaults to the 4 validated
            channels in `DEFAULT_LAMBDAPHONES`).
        extra_channels: Additional custom `LambdaphoneSpec` transducers appended cleanly without
            replacing `channels`.
        top_k: Maximum number of ranked `FocusHit` entries to return (must be >= 0).
        seed_count: Number of top BM25 seed files used by graph/sibling/co-change propagators.
        include_zero_scores: When False (default), omits files with total score <= 0.0.
    """
    if not _is_nonneg_int(top_k):
        raise ValueError(f"top_k must be a non-negative int, got {top_k!r}")
    if not _is_nonneg_int(seed_count):
        raise ValueError(f"seed_count must be a non-negative int, got {seed_count!r}")
    if cochange is not None and not isinstance(cochange, CochangeHistory):
        raise TypeError(f"cochange must be CochangeHistory or None, got {type(cochange).__name__}")

    all_specs = tuple(channels) + tuple(extra_channels)
    seen_names: set[str] = set()
    for spec in all_specs:
        if not isinstance(spec, LambdaphoneSpec):
            raise TypeError(f"Expected LambdaphoneSpec, got {type(spec).__name__}")
        if spec.name in seen_names:
            raise ValueError(f"Duplicate LambdaphoneSpec channel name: {spec.name!r}")
        seen_names.add(spec.name)

    # Normalize paths to POSIX keys and reject normalization collisions loudly!
    norm_sources: dict[str, str] = {}
    for raw_path, text in sources_by_path.items():
        key = raw_path.replace("\\", "/")
        if key in norm_sources:
            raise ValueError(f"Path normalization collision for {raw_path!r} -> {key!r}")
        norm_sources[key] = text

    files = tuple(sorted(norm_sources.keys()))
    file_set = set(files)
    commits_scanned = cochange.commits_scanned if cochange is not None else 0
    cochange_error = cochange.error if cochange is not None else None

    if not files or top_k == 0 or not all_specs:
        return FocusResult(
            task=task,
            top_k=top_k,
            total_files=len(files),
            hits=(),
            channels_used=tuple(s.name for s in all_specs),
            active_channels=(),
            seeds=(),
            cochange_commits_scanned=commits_scanned,
            cochange_error=cochange_error,
        )

    q_tokens = frozenset(tokenize_code_terms(task).keys())
    bm25_scores = _compute_bm25(q_tokens, files, norm_sources)

    max_bm25 = max(bm25_scores.values(), default=0.0)
    seeds_ranked = sorted(bm25_scores.keys(), key=lambda f: (-bm25_scores[f], f))[:seed_count]
    seed_weights: dict[str, float] = (
        {s: bm25_scores[s] / max_bm25 for s in seeds_ranked} if max_bm25 > 0.0 else {}
    )

    active_graph = graph
    if active_graph is None and any(s.requires_graph and s.weight > 0.0 for s in all_specs):
        active_graph = build_code_graph_from_sources(norm_sources)
    adj = _build_unified_adj(active_graph, file_set)

    ctx = FocusContext(
        task=task,
        query_tokens=q_tokens,
        files=files,
        sources_by_path=MappingProxyType(norm_sources),
        graph=active_graph,
        cochange=cochange,
        bm25_scores=MappingProxyType(bm25_scores),
        seed_weights=MappingProxyType(seed_weights),
        adj=adj,
    )

    totals: dict[str, float] = {f: 0.0 for f in files}
    per_file_channels: dict[str, dict[str, float]] = {f: {} for f in files}
    active_channels: list[str] = []

    for spec in all_specs:
        if spec.weight == 0.0:
            continue
        raw_map = spec.scorer(ctx)
        cleaned: dict[str, float] = {}
        for path, val in raw_map.items():
            if path not in file_set:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"Lambdaphone {spec.name!r} returned non-numeric score {val!r} for {path!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Lambdaphone {spec.name!r} returned non-finite score {val!r} for {path!r}")
            if fval < 0.0:
                raise ValueError(f"Lambdaphone {spec.name!r} returned negative score {val!r} for {path!r}")
            if fval > 0.0:
                cleaned[path] = fval
        if not cleaned:
            continue
        active_channels.append(spec.name)
        denom = max(max(cleaned.values()), spec.min_peak) if spec.peak_normalize else 1.0
        if denom <= 0.0:
            continue
        for path, fval in cleaned.items():
            contrib = spec.weight * (fval / denom)
            new_total = totals[path] + contrib
            if not math.isfinite(contrib) or not math.isfinite(new_total):
                raise OverflowError(
                    f"Lambdaphone {spec.name!r} score overflowed float range for {path!r}"
                )
            totals[path] = new_total
            per_file_channels[path][spec.name] = contrib

    # Only use BM25 as secondary tie-breaker when a BM25 lexical channel is actually active;
    # custom-only channel sets remain completely free of hidden lexical tie-breaking!
    use_bm25_tiebreak = "bm25_lexical" in active_channels
    candidates = [f for f in files if include_zero_scores or totals[f] > 0.0]
    if use_bm25_tiebreak:
        candidates.sort(key=lambda f: (-totals[f], -bm25_scores.get(f, 0.0), f))
    else:
        candidates.sort(key=lambda f: (-totals[f], f))

    hits = tuple(
        FocusHit(
            path=f,
            score=totals[f],
            rank=rank_i,
            channel_scores=MappingProxyType(per_file_channels[f]),
            is_test=_is_test_rel(f),
        )
        for rank_i, f in enumerate(candidates[:top_k], start=1)
    )

    return FocusResult(
        task=task,
        top_k=top_k,
        total_files=len(files),
        hits=hits,
        channels_used=tuple(s.name for s in all_specs),
        active_channels=tuple(active_channels),
        seeds=tuple(seeds_ranked),
        cochange_commits_scanned=commits_scanned,
        cochange_error=cochange_error,
    )


def focus_repo(
    root: str | pathlib.Path,
    task: str,
    *,
    include_subdirs: Sequence[str] | None = None,
    test_subdirs: Sequence[str] | None = None,
    max_files: int = 2000,
    max_total_bytes: int = _MAX_REPO_TOTAL_BYTES,
    use_git_cochange: bool = True,
    max_commits: int = 250,
    git_rev: str = "HEAD",
    channels: Sequence[LambdaphoneSpec] = DEFAULT_LAMBDAPHONES,
    extra_channels: Sequence[LambdaphoneSpec] = (),
    top_k: int = 10,
    seed_count: int = 5,
    include_zero_scores: bool = False,
    left_out: dict[str, Any] | None = None,
) -> FocusResult:
    """One-call repository focusing: builds `CodeGraph`, reads bounded in-root text sources,
    runs git co-change (when available), and returns the top-K `FocusResult`. `left_out` gets
    how many files are over the limits, and the names of those that can't be read.

    Safety guards:
      - Rejects symlinked or escaping `include_subdirs` / `test_subdirs` paths outside `root`.
      - Skips binary files containing NUL bytes and caps both per-file (1 MiB) and cumulative
        (`max_total_bytes`, default 32 MiB) bytes read.
      - Passes `git_rev` through strict `rev-parse --verify --end-of-options` validation.
    """
    root_p = real_path(root)

    def _safe_subdirs(subdirs: Sequence[str] | None) -> list[str] | None:
        if subdirs is None:
            return None
        safe: list[str] = []
        for sub in subdirs:
            cand = root_p / sub
            if pathlib.Path(on_disk(cand)).is_symlink():
                raise ValueError(f"Subdirectory must not be a symlink: {sub!r}")
            resolved = real_path(cand)
            if not resolved.is_relative_to(root_p):
                raise ValueError(f"Subdirectory escapes repository root: {sub!r}")
            safe.append(sub)
        return safe

    safe_inc = _safe_subdirs(include_subdirs)
    safe_tests = _safe_subdirs(test_subdirs)

    left: dict[str, set[str]] = {"over_the_limit": set(), "unreadable": set()}
    graph = build_code_graph(
        root_p,
        include_subdirs=safe_inc,
        test_subdirs=safe_tests,
        max_files=max_files,
        left_out=left,
    )
    all_rels = list(graph.nodes + graph.test_nodes)
    seen_rels = set(all_rels)
    # The graph follows the imports of a few languages. A file's words and its git history count in every one.
    extra_suffixes = PROGRAM_SUFFIXES - _SUPPORTED_GRAPH_EXTS
    extra_scans = (
        [(safe_inc, max(0, max_files - len(graph.nodes))), (safe_tests, max(0, max_files - len(graph.test_nodes)))]
        if safe_tests
        else [(safe_inc, max(0, max_files - len(all_rels)))]
    )
    for subdirs, rem in extra_scans:
        for fp in _iter_repo_files(root_p, subdirs, rem, extra_suffixes, left):
            rel = fp.relative_to(root_p).as_posix()
            if rel not in seen_rels:
                seen_rels.add(rel)
                all_rels.append(rel)
    sources: dict[str, str] = {}
    total_bytes = 0
    for i, rel in enumerate(all_rels):
        if total_bytes >= max_total_bytes:
            left["over_the_limit"].update(all_rels[i:])
            break
        fp = root_p / rel
        try:
            if pathlib.Path(on_disk(fp)).is_symlink():
                left["over_the_limit"].discard(rel)
                continue
            resolved = real_path(fp)
            if not resolved.is_relative_to(root_p):
                left["over_the_limit"].discard(rel)
                continue
            budget = min(_MAX_REPO_FILE_BYTES, max_total_bytes - total_bytes)
            with open(on_disk(resolved), "rb") as fh:
                raw = fh.read(budget)
            total_bytes += len(raw)
            text = text_of(raw)
            if text is None:
                left["over_the_limit"].discard(rel)
                continue  # skip binary files (e.g. MPEG .ts streams)
            sources[rel] = text
        except OSError:
            left["unreadable"].add(rel)
    if left_out is not None:
        left_out["over_the_limit"] = len(left["over_the_limit"].difference(sources, left["unreadable"]))
        left_out["unreadable"] = sorted(left["unreadable"])

    cochange: CochangeHistory | None = None
    if use_git_cochange and sources:
        cochange = build_git_cochange(
            root_p,
            rev=git_rev,
            max_commits=max_commits,
            allowed_paths=frozenset(sources.keys()),
        )

    return focus_lambdaphones(
        task,
        sources,
        graph=graph,
        cochange=cochange,
        channels=channels,
        extra_channels=extra_channels,
        top_k=top_k,
        seed_count=seed_count,
        include_zero_scores=include_zero_scores,
    )

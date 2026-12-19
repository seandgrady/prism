"""Blind / Address-Only Prime Normalization & Name-vs-Prime Phase Delta.

Separates a function's *label* (human-chosen name / cache-warmup prior) from its
*prime* (irreducible operational structure at its line address):

1. **Blind / Alpha-Normalized Mode (`alpha_normalize_source`, `render_blind_skeleton`):**
   Replaces user-chosen file paths, symbol names, parameters, local variables, and
   prose comments with canonical addresses (`@F0`, `L227-L238`, `f0`, `v0`, `v1`, ...)
   while strictly preserving language keywords, primitive/stdlib types, operators,
   literals, and OS/IO/DB/crypto sinks. Eliminates name-priming bias during security
   audits and removes identifier-length noise from structural compression benchmarks.

2. **Name-vs-Prime Phase Delta (`analyze_name_prime_delta`, `audit_source_phase_delta`):**
   Computes the angular phase mismatch `delta in [0.0, 1.0]` (units of `pi/2`: 0° =
   aligned, 90° = orthogonal) between the operational facet vector implied by a
   symbol's *name* and the operational facet vector measured on its *alpha-normalized
   blind body* — catching lying, stale, or drifted names (e.g. a `get_*` / `print_*`
   hiding destructive I/O, or a `validate_jwt_*` containing zero auth/crypto ops).

Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
import textwrap
import tokenize
from typing import Any, Mapping, Sequence

from prism.platonic_hz import analyze_source_fft
from prism.skeleton_types import (
    SkeletonEvent,
    estimate_tokens,
    get_core_extractor,
    infer_se_band,
    split_source_lines,
)

__all__ = [
    "FACET_KEYS",
    "BlindNormalization",
    "BlindSkeletonResult",
    "PhaseDeltaFinding",
    "alpha_normalize_source",
    "alpha_normalize_signature",
    "render_blind_skeleton",
    "analyze_name_prime_delta",
    "audit_source_phase_delta",
    "format_phase_delta_report",
    "DATA_HOMONYMS",
    "PHASE_DELTA_SKIP_BANDS",
]

FACET_KEYS: tuple[str, ...] = (
    "AUTH_CRYPTO",
    "IO_NET",
    "DB_STORE",
    "DESTRUCTIVE",
    "READ_PURE",
    "MATH_ALGO",
    "PARSE_TEXT",
    "CONTROL_ORCH",
)

# ------------------------------------------------------------------ Keyword & Primitive Tables

_KEYWORDS: frozenset[str] = frozenset(
    {
        # Python
        "False", "None", "True", "and", "as", "assert", "async", "await", "break",
        "class", "continue", "def", "del", "elif", "else", "except", "finally", "for",
        "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or",
        "pass", "raise", "return", "try", "while", "with", "yield", "match", "case",
        # C / C++
        "alignas", "alignof", "auto", "bool", "char", "char8_t", "char16_t", "char32_t",
        "const", "consteval", "constexpr", "constinit", "const_cast", "decltype",
        "default", "delete", "do", "double", "dynamic_cast", "enum", "explicit",
        "export", "extern", "false", "float", "friend", "goto", "inline", "int", "long",
        "mutable", "namespace", "new", "noexcept", "nullptr", "operator", "private",
        "protected", "public", "register", "reinterpret_cast", "requires", "short",
        "signed", "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
        "template", "this", "thread_local", "throw", "true", "typedef", "typeid",
        "typename", "union", "unsigned", "using", "virtual", "void", "volatile",
        "wchar_t", "include", "define", "ifdef", "ifndef", "endif", "pragma",
        # TypeScript / JavaScript
        "function", "var", "let", "interface", "type", "extends", "implements", "typeof",
        "instanceof", "readonly", "abstract", "declare", "module", "of", "super", "null",
        "undefined", "number", "string", "boolean", "bigint", "symbol", "any", "unknown",
        "never", "object",
        # Rust / Go / Java
        "fn", "pub", "mut", "impl", "trait", "mod", "use", "crate", "ref", "move",
        "where", "unsafe", "loop", "func", "package", "chan", "defer", "go", "select",
        "fallthrough", "final", "synchronized", "throws",
    }
)

#: Builtin types, containers, math/SIMD intrinsics, and OS/IO/DB/crypto/parsing primitives
#: preserved during blind normalization because they constitute the operational *prime*.
_OPERATIONAL_PRIMITIVES: frozenset[str] = frozenset(
    {
        # Python builtins & typing
        "int", "float", "str", "bytes", "bytearray", "memoryview", "list", "dict", "set",
        "frozenset", "tuple", "object", "type", "len", "range", "enumerate", "zip", "map",
        "filter", "min", "max", "sum", "abs", "round", "pow", "divmod", "sorted", "reversed",
        "any", "all", "next", "iter", "slice", "chr", "ord", "hex", "bin", "oct", "hash",
        "id", "repr", "format", "isinstance", "issubclass", "hasattr", "getattr", "setattr",
        "delattr", "callable", "print", "input", "open", "eval", "exec", "compile",
        "Exception", "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
        "IOError", "AssertionError", "IndexError", "AttributeError", "StopIteration",
        "Sequence", "Mapping", "Iterable", "Iterator", "Callable", "Optional", "Any",
        "dataclass", "staticmethod", "classmethod", "property", "self", "cls",
        # C/C++ std & fixed-width types / algorithms / NEON SIMD
        "std", "vector", "array", "string", "string_view", "span", "pair", "tuple",
        "unordered_map", "unordered_set", "deque", "queue", "stack", "priority_queue",
        "unique_ptr", "shared_ptr", "optional", "variant", "complex", "chrono", "steady_clock",
        "duration", "milli", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t",
        "int16_t", "int32_t", "int64_t", "size_t", "ssize_t", "ptrdiff_t", "uintptr_t",
        "fill", "fill_n", "swap", "copy", "copy_n", "move", "sort", "stable_sort",
        "nth_element", "lower_bound", "upper_bound", "binary_search", "partition",
        "data", "size", "empty", "begin", "end", "push_back", "emplace_back", "pop_back",
        "reserve", "resize", "clear", "front", "back", "insert", "erase", "find",
        "memcpy", "memmove", "memset", "memcmp", "malloc", "calloc", "realloc", "free",
        "printf", "fprintf", "sprintf", "snprintf", "puts", "fopen", "fclose", "fread",
        "fwrite", "cout", "cerr", "cin", "endl", "system", "popen", "execv", "execve",
        "uint32x4_t", "uint32x4x2_t", "vminq_u32", "vmaxq_u32", "vld1q_u32", "vst1q_u32",
        "vrev64q_u32", "vextq_u32", "vtrnq_u32", "vtrn1q_u32", "vcombine_u32",
        "vget_low_u32", "vget_high_u32", "sqrt", "sin", "cos", "atan2", "log", "log2",
        "log1p", "exp", "fabs", "floor", "ceil", "polar", "conj", "norm",
        # Rust / JS / TS containers & primitives
        "Vec", "Option", "Result", "Some", "Ok", "Err", "Box", "Arc", "Rc", "Mutex",
        "RwLock", "HashMap", "HashSet", "BTreeMap", "BTreeSet", "String",
        "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128",
        "isize", "f32", "f64", "Promise", "Array", "Object", "Map", "Set", "Math", "JSON",
        "RegExp", "Date", "Buffer", "Uint8Array", "Uint32Array", "Float64Array", "Error",
        "console", "fetch", "Response", "Request", "URL", "URLSearchParams",
        # OS / FS / Process / Destructive sinks
        "os", "sys", "pathlib", "Path", "shutil", "subprocess", "tempfile", "glob",
        "unlink", "remove", "removedirs", "rmdir", "rmtree", "mkdir", "makedirs",
        "rename", "replace", "chmod", "chown", "kill", "Popen", "check_output",
        "check_call", "read_text", "write_text", "read_bytes", "write_bytes", "read",
        "write", "readline", "readlines", "writelines", "flush", "close", "fs",
        "unlinkSync", "rmSync", "writeFileSync", "readFileSync",
        # Network / HTTP / RPC
        "http", "https", "urllib", "requests", "httpx", "aiohttp", "socket", "websockets",
        "urlopen", "Request", "HTTPConnection", "HTTPSConnection", "connect", "send",
        "sendall", "recv", "listen", "bind", "accept", "post", "put", "patch", "delete",
        "axios", "curl", "grpc",
        # DB / SQL / Storage
        "sqlite3", "psycopg", "psycopg2", "sqlalchemy", "pymysql", "redis", "cursor",
        "execute", "executemany", "executescript", "fetchone", "fetchall", "fetchmany",
        "commit", "rollback", "SELECT", "INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE",
        "ALTER", "CREATE", "TABLE", "FROM", "WHERE", "JOIN",
        # Auth / Crypto / Security
        "hashlib", "hmac", "secrets", "ssl", "cryptography", "bcrypt", "argon2", "jwt",
        "pyjwt", "oauth", "sha256", "sha512", "sha1", "md5", "blake2b", "blake2s",
        "pbkdf2_hmac", "scrypt", "compare_digest", "token_hex", "token_urlsafe",
        "token_bytes", "urandom", "digest", "hexdigest", "new", "sign", "verify",
        "encrypt", "decrypt", "encode", "decode", "RSA", "ECDSA", "AES", "Fernet",
        # Parsing / Text / Serialization / Compression / Math
        "re", "ast", "tokenize", "json", "xml", "csv", "yaml", "tomllib", "html",
        "zlib", "gzip", "bz2", "lzma", "zipfile", "tarfile", "struct", "base64",
        "math", "cmath", "statistics", "random", "decimal", "fractions", "itertools",
        "functools", "collections", "Counter", "defaultdict", "deque", "heapq", "bisect",
        "loads", "dumps", "load", "dump", "parse", "search", "findall", "finditer",
        "sub", "split", "rsplit", "splitlines", "strip", "lstrip", "rstrip", "join",
        "startswith", "endswith", "lower", "upper", "isdigit", "isalpha", "isalnum",
        "compress", "decompress", "append", "extend", "pop", "get", "setdefault",
        "items", "keys", "values", "update", "add", "discard", "count", "index",
        # Concurrency / Orchestration
        "asyncio", "threading", "multiprocessing", "concurrent", "futures", "Thread",
        "Process", "Lock", "RLock", "Semaphore", "Event", "Condition", "Queue", "Pool",
        "ThreadPoolExecutor", "ProcessPoolExecutor", "Future", "Task", "gather",
        "create_task", "sleep", "wait", "wait_for", "spawn", "acquire", "release",
        # Logging / stdout
        "logging", "logger", "log", "info", "warning", "error", "debug", "stdout", "stderr",
    }
)

#: Method / member / C-call primitives that should be preserved on member access
#: (`obj.values()`, `v->size()`, `std::copy`) or direct calls (`read(fd, ...)`),
#: while still alpha-normalizing when used as bare local variable / parameter names
#: (e.g. `def f(values: list[int]):` -> `def f0(v0: list[int]):`).
_MEMBER_OR_CALL_PRIMITIVES: frozenset[str] = frozenset(
    {
        "data", "size", "empty", "begin", "end", "push_back", "emplace_back", "pop_back",
        "reserve", "resize", "clear", "front", "back", "insert", "erase", "find",
        "copy", "replace", "read", "write", "readline", "readlines", "writelines",
        "flush", "close", "connect", "send", "sendall", "recv", "listen", "bind",
        "accept", "post", "put", "patch", "execute", "executemany", "executescript",
        "fetchone", "fetchall", "fetchmany", "commit", "rollback", "digest", "hexdigest",
        "new", "sign", "verify", "encrypt", "decrypt", "encode", "decode",
        "loads", "dumps", "load", "dump", "parse", "search", "findall", "finditer",
        "sub", "split", "rsplit", "splitlines", "strip", "lstrip", "rstrip", "join",
        "startswith", "endswith", "lower", "upper", "isdigit", "isalpha", "isalnum",
        "compress", "decompress", "append", "extend", "pop", "get", "setdefault",
        "items", "keys", "values", "update", "add", "discard", "count", "index",
        "sleep", "wait", "wait_for", "spawn", "acquire", "release",
        "log", "info", "warning", "error", "debug",
    }
)

_ALWAYS_PRESERVED_TOKENS: frozenset[str] = _KEYWORDS | (_OPERATIONAL_PRIMITIVES - _MEMBER_OR_CALL_PRIMITIVES)
_PRESERVED_TOKENS: frozenset[str] = _KEYWORDS | _OPERATIONAL_PRIMITIVES

# Language-aware single-pass lexers for non-Python and Python-fallback blind normalization.
# 1. C/C++/Rust/Go/Zig/Java/C#: C++14 digit separators (1'000) in number, strict char literals (never swallow Rust 'a lifetimes or prose apostrophes)
_CHAR_LIT_RX = r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'"
_NUM_LIT_RX = r"0[xXbBoO][0-9a-fA-F_']+[uUlLfF]*|\d+(?:'\d+)*(?:\.\d+(?:'\d+)*)?(?:[eE][+-]?\d+)?[uUlLfF]*"

_GENERIC_LEX_RX = re.compile(
    r"(?P<block_comment>/\*[\s\S]*?\*/)"
    r"|(?P<line_comment>//[^\n]*)"
    r"|(?P<string>\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`|" + _CHAR_LIT_RX + r")"
    r"|(?P<number>" + _NUM_LIT_RX + r")"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<other>[^A-Za-z0-9_\"'`/]+|/)"
)

# 2. JS/TS/SQL/Shell/Ruby: single-quoted strings allowed on single line (still avoids multi-line swallowing)
_JS_LEX_RX = re.compile(
    r"(?P<block_comment>/\*[\s\S]*?\*/)"
    r"|(?P<line_comment>//[^\n]*)"
    r"|(?P<string>\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)"
    r"|(?P<number>" + _NUM_LIT_RX + r")"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<other>[^A-Za-z0-9_\"'`/]+|/)"
)

# 3. Prose / Markdown: do NOT treat apostrophes or backticks as opaque strings so backticked code symbols normalize
_PROSE_LEX_RX = re.compile(
    r"(?P<block_comment><!--[\s\S]*?-->)"
    r"|(?P<string>\"(?:\\.|[^\"\\\n])*\")"
    r"|(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<other>[^A-Za-z0-9_\"<]+|<)"
)

# 4. Python fallback (for truncated mid-block grains where tokenize raises IndentationError/TokenError)
_PY_FALLBACK_LEX_RX = re.compile(
    r"(?P<line_comment>#[^\n]*)"
    r"|(?P<docstring>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?''')"
    r"|(?P<string>[rRuUbBfF]{0,2}(?:\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|(?P<number>" + _NUM_LIT_RX + r")"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<other>[^A-Za-z0-9_\"'#]+|#)"
)

_PY_SUFFIXES: frozenset[str] = frozenset({".py", ".pyi", ".pyw"})
_JS_LIKE_SUFFIXES: frozenset[str] = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".sql", ".sh", ".bash", ".zsh", ".rb", ".php"})
_PROSE_SUFFIXES: frozenset[str] = frozenset({".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc"})

# ------------------------------------------------------------------ Data Models


@dataclass(frozen=True)
class BlindNormalization:
    """Alpha-normalized code plus reversible mapping back to original identifiers."""

    blind_source: str
    ident_map: Mapping[str, str]       # blind_name -> original_name (e.g. "f0" -> "exact_binning_sort")
    reverse_map: Mapping[str, str]     # original_name -> blind_name
    raw_tokens: int
    blind_tokens: int
    identifiers_stripped: int
    comments_stripped: int


@dataclass(frozen=True)
class BlindSkeletonResult:
    """Blind address-only skeleton plus reversible path & address maps."""

    text: str
    file_map: Mapping[str, str]        # "@F0" -> "src/pricing.py"
    symbol_map: Mapping[str, str]      # "@F0:L227-L238" -> "src/pricing.py::exact_binning_sort"
    raw_tokens: int
    blind_tokens: int


@dataclass(frozen=True)
class PhaseDeltaFinding:
    """Name-vs-Prime Phase Delta measurement for a single symbol."""

    event_id: str
    path: str
    symbol_name: str
    start_line: int
    end_line: int
    phase_delta: float                 # 0.0 (in phase / 0°) -> 1.0 (orthogonal / 90° lie)
    phase_degrees: float               # 0.0° -> 90.0°
    severity: str                      # "aligned" | "drift" | "mismatch" | "critical_lie"
    prior_strength: float              # 0.0 if generic name (e.g. `run`, `main`, `a`), else (0, 1]
    name_facets: Mapping[str, float]
    prime_facets: Mapping[str, float]
    name_top_facet: str
    prime_top_facet: str
    contradictions: tuple[str, ...]
    blind_tokens: int
    fft_centroid_hz: float
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "path": self.path,
            "symbol_name": self.symbol_name,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "phase_delta": self.phase_delta,
            "phase_degrees": self.phase_degrees,
            "severity": self.severity,
            "prior_strength": self.prior_strength,
            "name_facets": dict(self.name_facets),
            "prime_facets": dict(self.prime_facets),
            "name_top_facet": self.name_top_facet,
            "prime_top_facet": self.prime_top_facet,
            "contradictions": list(self.contradictions),
            "blind_tokens": self.blind_tokens,
            "fft_centroid_hz": self.fft_centroid_hz,
            "explanation": self.explanation,
        }


# ------------------------------------------------------------------ 1. Alpha-Normalization (Blind Mode)


def _is_python_path(path: str) -> bool:
    return Path(path).suffix.lower() in _PY_SUFFIXES


def _alpha_normalize_python(
    source: str,
    *,
    defined_names: frozenset[str],
    strip_comments: bool,
    strip_docstrings: bool,
    fn_start_index: int = 0,
) -> tuple[str, dict[str, str], dict[str, str], int]:
    """Token-exact Python alpha-normalizer using stdlib `tokenize`."""
    reverse: dict[str, str] = {}
    forward: dict[str, str] = {}
    f_counter = fn_start_index
    v_counter = 0
    comments_stripped = 0

    def rename(tok_str: str, is_def_slot: bool, is_member_access: bool, is_call: bool) -> str:
        nonlocal f_counter, v_counter
        if tok_str.startswith("__") and tok_str.endswith("__"):
            return tok_str
        if not is_def_slot:
            if tok_str in _ALWAYS_PRESERVED_TOKENS:
                return tok_str
            # Preserve member access (`obj.read()`) as operational primitive,
            # but honor established local bindings / defined_names on bare calls (`def read(x): return read(x-1)`).
            if is_member_access and tok_str in _MEMBER_OR_CALL_PRIMITIVES:
                return tok_str
            if not is_member_access and (tok_str in reverse or tok_str in defined_names):
                existing_local = reverse.get(tok_str)
                if existing_local is not None:
                    return existing_local
                alias = f"f{f_counter}"
                f_counter += 1
                reverse[tok_str] = alias
                forward[alias] = tok_str
                return alias
            if is_call and tok_str in _MEMBER_OR_CALL_PRIMITIVES:
                return tok_str
        existing = reverse.get(tok_str)
        if existing is not None:
            return existing
        if is_def_slot or tok_str in defined_names:
            alias = f"f{f_counter}"
            f_counter += 1
        else:
            alias = f"v{v_counter}"
            v_counter += 1
        reverse[tok_str] = alias
        forward[alias] = tok_str
        return alias

    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    lines = source.splitlines(keepends=True)
    if not lines:
        return "", forward, reverse, 0

    # Identify docstring string tokens: standalone STRING statement (including implicitly
    # concatenated or parenthesized strings) at module start, right after INDENT, or
    # single-line suite right after `:` (`def f(): """doc"""`).
    docstring_indices: set[int] = set()
    if strip_docstrings:
        prev_sig = tokenize.INDENT  # start of module behaves like start of block
        prev_str = ""
        n_t = len(tokens)
        idx = 0
        while idx < n_t:
            tok = tokens[idx]
            ttype, tstr = tok.type, tok.string
            if ttype in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.ENCODING):
                idx += 1
                continue
            at_doc_pos = (prev_sig == tokenize.INDENT) or (prev_sig == tokenize.OP and prev_str == ":")
            if at_doc_pos and (ttype == tokenize.STRING or (ttype == tokenize.OP and tstr == "(")):
                j = idx
                str_hits: list[int] = []
                paren_depth = 0
                valid_doc = True
                while j < n_t:
                    tj = tokens[j]
                    if tj.type in (tokenize.NL, tokenize.COMMENT):
                        j += 1
                        continue
                    if tj.type == tokenize.STRING:
                        str_hits.append(j)
                        j += 1
                        continue
                    if tj.type == tokenize.OP and tj.string == "(":
                        paren_depth += 1
                        j += 1
                        continue
                    if tj.type == tokenize.OP and tj.string == ")" and paren_depth > 0:
                        paren_depth -= 1
                        j += 1
                        continue
                    if paren_depth == 0 and tj.type in (tokenize.NEWLINE, tokenize.ENDMARKER, tokenize.DEDENT):
                        break
                    valid_doc = False
                    break
                if valid_doc and str_hits and paren_depth == 0:
                    docstring_indices.update(str_hits)
                    prev_sig = tokenize.STRING
                    prev_str = ""
                    idx = j
                    continue
            prev_sig = ttype
            prev_str = tstr
            idx += 1

    # Build character-offset replacements line by line to preserve exact indentation & formatting.
    # Map (row 1-based, col 0-based) -> replacement edits per line.
    # Multi-line docstrings / tokens span start_row..end_row.
    line_offsets: list[int] = []
    acc = 0
    for ln in lines:
        line_offsets.append(acc)
        acc += len(ln)

    def to_offset(pos: tuple[int, int]) -> int:
        row, col = pos
        if row <= 0:
            return 0
        if row > len(line_offsets):
            return len(source)
        return line_offsets[row - 1] + col

    _fstr_prefix_rx = re.compile(r"^[rRuUbBfF]*[fF][rRuUbBfF]*['\"]")
    _fstr_expr_rx = re.compile(r"(?<!\{)\{([^{}]+)\}(?!\})")
    _fstr_ident_rx = re.compile(r"(?P<dot>\.)?(?P<id>[A-Za-z_][A-Za-z0-9_]*)(?P<call>\s*\()?")

    def _blind_fstring(raw_lit: str) -> str:
        if not _fstr_prefix_rx.match(raw_lit):
            return raw_lit

        def _rep_expr(m: re.Match[str]) -> str:
            inner = m.group(1)
            # Split optional format spec (`:02d`) or conversion (`!r`) cleanly at top level
            expr_part = inner
            suffix = ""
            for sep_idx, ch in enumerate(inner):
                if ch in ("!", ":"):
                    expr_part = inner[:sep_idx]
                    suffix = inner[sep_idx:]
                    break

            def _rep_id(im: re.Match[str]) -> str:
                dot = im.group("dot") or ""
                ident = im.group("id")
                call = im.group("call") or ""
                aliased = rename(ident, False, bool(dot), bool(call))
                return f"{dot}{aliased}{call}"

            return "{" + _fstr_ident_rx.sub(_rep_id, expr_part) + suffix + "}"

        return _fstr_expr_rx.sub(_rep_expr, raw_lit)

    edits: list[tuple[int, int, str]] = []
    expect_def_name = False
    prev_op = ""
    n_toks = len(tokens)
    for idx, tok in enumerate(tokens):
        ttype, tstr, start, end, _ = tok
        if ttype == tokenize.COMMENT:
            if strip_comments:
                edits.append((to_offset(start), to_offset(end), ""))
                comments_stripped += 1
            continue
        if idx in docstring_indices:
            edits.append((to_offset(start), to_offset(end), '""'))
            comments_stripped += 1
            continue
        if ttype == tokenize.STRING:
            blinded_lit = _blind_fstring(tstr)
            if blinded_lit != tstr:
                edits.append((to_offset(start), to_offset(end), blinded_lit))
            expect_def_name = False
            prev_op = ""
            continue
        if ttype == tokenize.NAME:
            if tstr in ("def", "class"):
                expect_def_name = True
                prev_op = ""
                continue
            # Python 3.12+ PEP 701 f-string conversion specifiers (`!r`, `!s`, `!a`) must stay literal
            if prev_op == "!" and tstr in ("r", "s", "a"):
                expect_def_name = False
                prev_op = ""
                continue
            next_is_call = (idx + 1 < n_toks and tokens[idx + 1].type == tokenize.OP and tokens[idx + 1].string == "(")
            is_member = prev_op == "."
            alias = rename(tstr, expect_def_name, is_member, next_is_call)
            expect_def_name = False
            prev_op = ""
            if alias != tstr:
                edits.append((to_offset(start), to_offset(end), alias))
        elif ttype == tokenize.OP:
            expect_def_name = False
            prev_op = tstr
        elif ttype not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            expect_def_name = False
            prev_op = ""

    if not edits:
        out = source
    else:
        edits.sort(key=lambda e: e[0])
        chunks: list[str] = []
        cursor = 0
        for s_off, e_off, rep in edits:
            if s_off < cursor:
                continue
            chunks.append(source[cursor:s_off])
            chunks.append(rep)
            cursor = e_off
        chunks.append(source[cursor:])
        out = "".join(chunks)

    if strip_comments:
        # Remove empty comment-only lines cleanly without collapsing code layout.
        cleaned_lines = [ln.rstrip() for ln in out.splitlines()]
        out = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip("\n")

    return out, forward, reverse, comments_stripped


def _alpha_normalize_generic(
    source: str,
    *,
    defined_names: frozenset[str],
    strip_comments: bool,
    fn_start_index: int = 0,
    path: str = "",
    python_fallback: bool = False,
) -> tuple[str, dict[str, str], dict[str, str], int]:
    """Single-pass string- and comment-aware alpha-normalizer for C/C++/TS/JS/Rust/Go/Java/MD/Py-fallback."""
    reverse: dict[str, str] = {}
    forward: dict[str, str] = {}
    f_counter = fn_start_index
    v_counter = 0
    comments_stripped = 0

    def rename(ident: str, is_def_slot: bool, is_member_access: bool, is_call: bool) -> str:
        nonlocal f_counter, v_counter
        if not is_def_slot:
            if ident in _ALWAYS_PRESERVED_TOKENS:
                return ident
            if is_member_access and ident in _MEMBER_OR_CALL_PRIMITIVES:
                return ident
            if not is_member_access and (ident in reverse or ident in defined_names):
                existing_local = reverse.get(ident)
                if existing_local is not None:
                    return existing_local
                alias = f"f{f_counter}"
                f_counter += 1
                reverse[ident] = alias
                forward[alias] = ident
                return alias
            if is_call and ident in _MEMBER_OR_CALL_PRIMITIVES:
                return ident
        existing = reverse.get(ident)
        if existing is not None:
            return existing
        if is_def_slot or ident in defined_names:
            alias = f"f{f_counter}"
            f_counter += 1
        else:
            alias = f"v{v_counter}"
            v_counter += 1
        reverse[ident] = alias
        forward[alias] = ident
        return alias

    ext = Path(path).suffix.lower() if path else ""
    if python_fallback:
        lex_rx = _PY_FALLBACK_LEX_RX
    elif ext in _PROSE_SUFFIXES:
        lex_rx = _PROSE_LEX_RX
    elif ext in _JS_LIKE_SUFFIXES:
        lex_rx = _JS_LEX_RX
    else:
        lex_rx = _GENERIC_LEX_RX

    def_keywords = ("def", "fn", "func", "function", "class", "struct", "enum", "trait", "interface")
    out_parts: list[str] = []
    matches = list(lex_rx.finditer(source))
    n_m = len(matches)
    prev_ident = ""
    prev_punct = ""
    for m_idx, m in enumerate(matches):
        kind = m.lastgroup
        tok = m.group(0)
        if kind in ("block_comment", "line_comment"):
            if strip_comments:
                comments_stripped += 1
                if kind == "block_comment" and "\n" in tok:
                    out_parts.append("\n")
                continue
            out_parts.append(tok)
            continue
        if kind == "docstring":
            if strip_comments:
                comments_stripped += 1
                out_parts.append('""')
                continue
            out_parts.append(tok)
            continue
        if kind == "ident":
            is_def = prev_ident in def_keywords
            next_is_call = False
            if m_idx + 1 < n_m:
                nxt_tok = matches[m_idx + 1].group(0).lstrip()
                next_is_call = nxt_tok.startswith("(")
            # Exclude `..` (Rust ranges) and `...` (JS/TS spread/rest) from member-access detection
            is_member = (
                prev_punct == "."
                or prev_punct.endswith(("->", "::"))
                or (prev_punct.endswith(".") and not prev_punct.endswith(".."))
            )
            out_parts.append(rename(tok, is_def, is_member, next_is_call))
            prev_ident = tok
            prev_punct = ""
        else:
            out_parts.append(tok)
            st = tok.strip()
            if st:
                prev_ident = ""
                prev_punct = st

    out = "".join(out_parts)
    if strip_comments:
        cleaned = [ln.rstrip() for ln in out.splitlines()]
        out = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip("\n")
    return out, forward, reverse, comments_stripped


def alpha_normalize_source(
    source: str,
    path: str = "module.py",
    *,
    defined_names: Sequence[str] = (),
    strip_comments: bool = True,
    strip_docstrings: bool = True,
    fn_start_index: int = 0,
) -> BlindNormalization:
    """Strip user-chosen identifiers & comments into canonical addresses (`f0`, `v0`, `v1`, ...).

    Keywords, primitive/stdlib types, operators, literals, and OS/IO/DB/crypto sinks stay
    intact so the operational *prime* remains 100% readable without name-priming bias.
    """
    expanded_defs: list[str] = []
    for n in defined_names:
        if not n:
            continue
        expanded_defs.append(n)
        bare = n.rsplit(".", 1)[-1].rsplit("::", 1)[-1].split("@L", 1)[0]
        if bare and bare != n:
            expanded_defs.append(bare)
    def_set = frozenset(expanded_defs)
    raw_tok = estimate_tokens(source)
    if _is_python_path(path):
        try:
            blind_src, fwd, rev, n_comm = _alpha_normalize_python(
                source,
                defined_names=def_set,
                strip_comments=strip_comments,
                strip_docstrings=strip_docstrings,
                fn_start_index=fn_start_index,
            )
        except (tokenize.TokenError, IndentationError):
            dedented = textwrap.dedent(source)
            try:
                blind_src, fwd, rev, n_comm = _alpha_normalize_python(
                    dedented,
                    defined_names=def_set,
                    strip_comments=strip_comments,
                    strip_docstrings=strip_docstrings,
                    fn_start_index=fn_start_index,
                )
            except (tokenize.TokenError, IndentationError):
                blind_src, fwd, rev, n_comm = _alpha_normalize_generic(
                    source,
                    defined_names=def_set,
                    strip_comments=strip_comments,
                    fn_start_index=fn_start_index,
                    path=path,
                    python_fallback=True,
                )
    else:
        blind_src, fwd, rev, n_comm = _alpha_normalize_generic(
            source,
            defined_names=def_set,
            strip_comments=strip_comments,
            fn_start_index=fn_start_index,
            path=path,
        )
    return BlindNormalization(
        blind_source=blind_src,
        ident_map=fwd,
        reverse_map=rev,
        raw_tokens=raw_tok,
        blind_tokens=estimate_tokens(blind_src),
        identifiers_stripped=len(fwd),
        comments_stripped=n_comm,
    )


def _symbol_leaf_name(event_id: str) -> str:
    """Extract the bare symbol leaf name (`exact_binning_sort` from `a/b.cpp::ns.exact_binning_sort`)."""
    tail = event_id.split("::", 1)[1] if "::" in event_id else (event_id.split("#", 1)[1] if "#" in event_id else event_id)
    tail = tail.split("@L", 1)[0]
    if "." in tail:
        tail = tail.rsplit(".", 1)[1]
    return tail


def alpha_normalize_signature(
    signature: str,
    path: str = "module.py",
    *,
    symbol_name: str = "",
    fn_start_index: int = 0,
) -> str:
    """Alpha-normalize a single-line signature stub, keeping types/arity and stripping names."""
    # Quote-aware comment stripping happens inside alpha_normalize_source (never regex-chop inside string defaults).
    sig = signature.strip()
    defined = (symbol_name,) if symbol_name else ()
    norm = alpha_normalize_source(
        sig,
        path=path,
        defined_names=defined,
        strip_comments=True,
        strip_docstrings=False,
        fn_start_index=fn_start_index,
    )
    return " ".join(norm.blind_source.splitlines()).strip()


def render_blind_skeleton(
    compressed: Any,
    sources_by_path: Mapping[str, str],
    *,
    position_independent: bool = False,
    path_order: Sequence[str] | None = None,
) -> BlindSkeletonResult:
    """Render a blind, address-only skeleton with zero path/symbol name leakage.

    - Files become `## @F0 (.ext)`
    - `[BAND:addr]` becomes `[BAND:addr] L{start}-L{end}` (pure address, ~5 tok)
    - `[BAND:stub]` becomes `[BAND:stub] L{start}-L{end}: <alpha-normalized type/arity sig>`
    - `[BAND:full]` becomes `[BAND:full] L{start}-L{end}` + alpha-normalized body
    """
    path_to_alias: dict[str, str] = {}
    file_map: dict[str, str] = {}
    symbol_map: dict[str, str] = {}

    def alias_for(path: str) -> str:
        existing = path_to_alias.get(path)
        if existing is not None:
            return existing
        al = f"@F{len(path_to_alias)}"
        path_to_alias[path] = al
        file_map[al] = path
        return al

    if path_order:
        for p_ord in path_order:
            alias_for(p_ord)

    out: list[str] = []
    last_path: str | None = None
    per_file_fn_idx: dict[str, int] = {}
    for ce in compressed.events:
        ev = ce.event
        al = alias_for(ev.path)
        if ev.path != last_path:
            ext = Path(ev.path).suffix.lower() or "text"
            out.append(f"## {al} ({ext})")
            last_path = ev.path

        loc = f"L{ev.start_line}-L{ev.end_line}"
        symbol_map[f"{al}:{loc}"] = ev.event_id
        leaf = _symbol_leaf_name(ev.event_id)
        fn_idx = per_file_fn_idx.get(ev.path, 0)
        if ev.kind in ("func", "async_func", "method", "class"):
            per_file_fn_idx[ev.path] = fn_idx + 1

        if ce.mode == "full" and ev.path in sources_by_path:
            raw_body = "\n".join(split_source_lines(sources_by_path[ev.path])[ev.start_line - 1 : ev.end_line])
            norm = alpha_normalize_source(raw_body, path=ev.path, defined_names=(leaf,), fn_start_index=fn_idx)
            out.append(f"\n[{ev.band}:full] {loc}\n{norm.blind_source}")
        elif ce.mode == "stub":
            blind_sig = alpha_normalize_signature(ev.signature, path=ev.path, symbol_name=leaf, fn_start_index=fn_idx)
            if position_independent:
                out.append(f"[{ev.band}:stub]: {blind_sig}")
            else:
                out.append(f"[{ev.band}:stub] {loc}: {blind_sig}")
        else:
            if position_independent:
                out.append(f"[{ev.band}:addr]")
            else:
                out.append(f"[{ev.band}:addr] {loc}")

    body = "\n".join(out)
    in_files = sum(estimate_tokens(t) for t in sources_by_path.values())
    sc = "sidechain on" if compressed.sidechain_active else "sidechain off"
    shown = estimate_tokens(body)
    header = ""
    for _ in range(3):
        ratio = in_files / max(1, shown)
        header = f"# PRISM SKELETON (BLIND): {in_files:,} tok in the files -> {shown:,} tok here ({ratio:.1f}x) | {sc} | addresses only"
        total = estimate_tokens(f"{header}\n{body}\n")
        if total == shown:
            break
        shown = total
    text = f"{header}\n{body}\n"
    return BlindSkeletonResult(
        text=text,
        file_map=file_map,
        symbol_map=symbol_map,
        raw_tokens=in_files,
        blind_tokens=estimate_tokens(text),
    )


# ------------------------------------------------------------------ 2. Name-vs-Prime Phase Delta


_NAME_MORPHEME_FACETS: Mapping[str, tuple[str, float]] = {
    # AUTH_CRYPTO
    "auth": ("AUTH_CRYPTO", 1.0),
    "authenticate": ("AUTH_CRYPTO", 1.0),
    "authorize": ("AUTH_CRYPTO", 1.0),
    "jwt": ("AUTH_CRYPTO", 1.2),
    "oauth": ("AUTH_CRYPTO", 1.2),
    "oidc": ("AUTH_CRYPTO", 1.2),
    "hmac": ("AUTH_CRYPTO", 1.2),
    "bcrypt": ("AUTH_CRYPTO", 1.2),
    "argon": ("AUTH_CRYPTO", 1.1),
    "password": ("AUTH_CRYPTO", 1.1),
    "passwd": ("AUTH_CRYPTO", 1.1),
    "secret": ("AUTH_CRYPTO", 1.0),
    "credential": ("AUTH_CRYPTO", 1.0),
    "credentials": ("AUTH_CRYPTO", 1.0),
    "encrypt": ("AUTH_CRYPTO", 1.1),
    "decrypt": ("AUTH_CRYPTO", 1.1),
    "cipher": ("AUTH_CRYPTO", 1.1),
    "signature": ("AUTH_CRYPTO", 0.9),
    "sign": ("AUTH_CRYPTO", 0.7),
    "csrf": ("AUTH_CRYPTO", 1.1),
    "rbac": ("AUTH_CRYPTO", 1.0),
    "permission": ("AUTH_CRYPTO", 0.9),
    "permissions": ("AUTH_CRYPTO", 0.9),
    "login": ("AUTH_CRYPTO", 1.0),
    "logout": ("AUTH_CRYPTO", 0.9),
    "session": ("AUTH_CRYPTO", 0.5),
    "token": ("AUTH_CRYPTO", 0.5),
    "validate": ("AUTH_CRYPTO", 0.35),
    "verify": ("AUTH_CRYPTO", 0.35),
    # IO_NET
    "http": ("IO_NET", 1.1),
    "https": ("IO_NET", 1.1),
    "fetch": ("IO_NET", 1.0),
    "request": ("IO_NET", 0.9),
    "webhook": ("IO_NET", 1.1),
    "socket": ("IO_NET", 1.1),
    "download": ("IO_NET", 1.0),
    "upload": ("IO_NET", 1.0),
    "remote": ("IO_NET", 0.8),
    "endpoint": ("IO_NET", 0.9),
    "client": ("IO_NET", 0.6),
    "server": ("IO_NET", 0.7),
    "serve": ("IO_NET", 0.8),
    "send": ("IO_NET", 0.7),
    "recv": ("IO_NET", 0.9),
    "connect": ("IO_NET", 0.8),
    # DB_STORE
    "sql": ("DB_STORE", 1.2),
    "query": ("DB_STORE", 0.9),
    "database": ("DB_STORE", 1.1),
    "db": ("DB_STORE", 1.0),
    "table": ("DB_STORE", 0.7),
    "cursor": ("DB_STORE", 1.0),
    "migrate": ("DB_STORE", 1.0),
    "migration": ("DB_STORE", 1.0),
    "persist": ("DB_STORE", 1.0),
    "save": ("DB_STORE", 0.85),
    "write": ("DB_STORE", 0.75),
    "store": ("DB_STORE", 0.75),
    "insert": ("DB_STORE", 0.7),
    "upsert": ("DB_STORE", 1.0),
    "commit": ("DB_STORE", 0.85),
    # DESTRUCTIVE
    "delete": ("DESTRUCTIVE", 1.1),
    "remove": ("DESTRUCTIVE", 0.95),
    "drop": ("DESTRUCTIVE", 0.95),
    "purge": ("DESTRUCTIVE", 1.1),
    "wipe": ("DESTRUCTIVE", 1.1),
    "truncate": ("DESTRUCTIVE", 1.0),
    "destroy": ("DESTRUCTIVE", 1.1),
    "kill": ("DESTRUCTIVE", 1.0),
    "unlink": ("DESTRUCTIVE", 1.1),
    "rmtree": ("DESTRUCTIVE", 1.2),
    "exec": ("DESTRUCTIVE", 0.9),
    "shell": ("DESTRUCTIVE", 0.9),
    # READ_PURE
    "get": ("READ_PURE", 0.75),
    "is": ("READ_PURE", 0.85),
    "has": ("READ_PURE", 0.85),
    "can": ("READ_PURE", 0.65),
    "peek": ("READ_PURE", 1.0),
    "preview": ("READ_PURE", 1.0),
    "print": ("READ_PURE", 1.1),
    "hello": ("READ_PURE", 0.8),
    "world": ("READ_PURE", 0.4),
    "display": ("READ_PURE", 0.95),
    "format": ("READ_PURE", 0.85),
    "render": ("READ_PURE", 0.7),
    "describe": ("READ_PURE", 0.9),
    "summary": ("READ_PURE", 0.8),
    "summarize": ("READ_PURE", 0.8),
    "readonly": ("READ_PURE", 1.2),
    "dry": ("READ_PURE", 0.8),
    "noop": ("READ_PURE", 1.2),
    "show": ("READ_PURE", 0.8),
    "list": ("READ_PURE", 0.6),
    "count": ("READ_PURE", 0.6),
    # MATH_ALGO
    "sort": ("MATH_ALGO", 1.1),
    "bin": ("MATH_ALGO", 0.85),
    "binning": ("MATH_ALGO", 1.1),
    "radix": ("MATH_ALGO", 1.2),
    "cascade": ("MATH_ALGO", 0.9),
    "cascaded": ("MATH_ALGO", 0.9),
    "fft": ("MATH_ALGO", 1.2),
    "dft": ("MATH_ALGO", 1.2),
    "harmonic": ("MATH_ALGO", 1.1),
    "platonic": ("MATH_ALGO", 1.0),
    "laplacian": ("MATH_ALGO", 1.2),
    "eigen": ("MATH_ALGO", 1.1),
    "matrix": ("MATH_ALGO", 1.0),
    "vector": ("MATH_ALGO", 0.9),
    "simd": ("MATH_ALGO", 1.1),
    "neon": ("MATH_ALGO", 1.1),
    "smooth": ("MATH_ALGO", 0.9),
    "normalize": ("MATH_ALGO", 0.9),
    "envelope": ("MATH_ALGO", 0.85),
    "measure": ("MATH_ALGO", 0.8),
    "calc": ("MATH_ALGO", 0.9),
    "calculate": ("MATH_ALGO", 0.9),
    "compute": ("MATH_ALGO", 0.85),
    "compress": ("MATH_ALGO", 0.95),
    "decompress": ("MATH_ALGO", 0.95),
    "merge": ("MATH_ALGO", 0.85),
    "partition": ("MATH_ALGO", 0.9),
    "search": ("MATH_ALGO", 0.8),
    "histogram": ("MATH_ALGO", 1.0),
    "spectrometer": ("MATH_ALGO", 1.1),
    "circle": ("MATH_ALGO", 0.7),
    "minmax": ("MATH_ALGO", 1.0),
    "bitonic": ("MATH_ALGO", 1.1),
    "insertion": ("MATH_ALGO", 0.9),
    "msd": ("MATH_ALGO", 1.0),
    "lsd": ("MATH_ALGO", 1.0),
    "backhaul": ("MATH_ALGO", 0.8),
    "peaks": ("MATH_ALGO", 0.85),
    "rot": ("MATH_ALGO", 0.8),
    # PARSE_TEXT
    "parse": ("PARSE_TEXT", 1.1),
    "lex": ("PARSE_TEXT", 1.1),
    "tokenize": ("PARSE_TEXT", 1.1),
    "extract": ("PARSE_TEXT", 0.95),
    "scan": ("PARSE_TEXT", 0.85),
    "regex": ("PARSE_TEXT", 1.0),
    "strip": ("PARSE_TEXT", 0.8),
    "split": ("PARSE_TEXT", 0.8),
    "slug": ("PARSE_TEXT", 0.9),
    "ast": ("PARSE_TEXT", 1.0),
    "json": ("PARSE_TEXT", 0.85),
    "xml": ("PARSE_TEXT", 0.9),
    "yaml": ("PARSE_TEXT", 0.9),
    "csv": ("PARSE_TEXT", 0.9),
    "markdown": ("PARSE_TEXT", 0.9),
    "lint": ("PARSE_TEXT", 0.85),
    # CONTROL_ORCH
    "dispatch": ("CONTROL_ORCH", 1.0),
    "schedule": ("CONTROL_ORCH", 1.0),
    "queue": ("CONTROL_ORCH", 0.95),
    "worker": ("CONTROL_ORCH", 0.9),
    "retry": ("CONTROL_ORCH", 1.0),
    "timeout": ("CONTROL_ORCH", 0.9),
    "lock": ("CONTROL_ORCH", 0.9),
    "mutex": ("CONTROL_ORCH", 1.0),
    "async": ("CONTROL_ORCH", 0.9),
    "spawn": ("CONTROL_ORCH", 1.0),
    "poll": ("CONTROL_ORCH", 0.95),
    "watch": ("CONTROL_ORCH", 0.9),
    "orchestrate": ("CONTROL_ORCH", 1.0),
    "pipeline": ("CONTROL_ORCH", 0.85),
}

# Operational primitive regexes run STRICTLY on the ALPHA-NORMALIZED BLIND BODY!
_PRIME_PATTERNS: Mapping[str, tuple[tuple[re.Pattern[str], float], ...]] = {
    "AUTH_CRYPTO": (
        (re.compile(r"\b(?:hashlib|hmac|secrets|bcrypt|argon2|jwt|pyjwt|oauth|ssl|cryptography|Fernet|RSA|ECDSA|AES)\b"), 3.0),
        (re.compile(r"\b(?:sha256|sha512|sha1|blake2b|blake2s|pbkdf2_hmac|scrypt|compare_digest|token_hex|token_urlsafe|token_bytes|urandom|hexdigest)\b"), 2.5),
        (re.compile(r"['\"](?:Bearer\s|Authorization|Set-Cookie|X-API-Key|HS256|RS256)['\"]", re.IGNORECASE), 2.0),
    ),
    "IO_NET": (
        (re.compile(r"\b(?:urllib|requests|httpx|aiohttp|socket|websockets|HTTPConnection|HTTPSConnection|urlopen|axios|fetch|grpc)\b"), 3.0),
        (re.compile(r"\.(?:connect|sendall|recv|listen|bind|accept)\s*\("), 2.0),
        (re.compile(r"['\"]https?://"), 1.8),
    ),
    "DB_STORE": (
        (re.compile(r"\b(?:sqlite3|psycopg|psycopg2|sqlalchemy|pymysql|redis|executemany|executescript|fetchone|fetchall)\b"), 3.0),
        (re.compile(r"\b(?:cursor|execute|commit|rollback)\s*\("), 1.8),
        (re.compile(r"\b(?:SELECT|INSERT\s+INTO|UPDATE\s+\w+\s+SET|CREATE\s+TABLE|ALTER\s+TABLE)\b"), 2.5),
        (re.compile(r"\b(?:open|fopen|fwrite|fread|write_text|write_bytes|read_text|read_bytes|writeFileSync|readFileSync)\s*\("), 1.8),
    ),
    "DESTRUCTIVE": (
        (re.compile(r"\b(?:rmtree|unlink|unlinkSync|rmSync|removedirs|rmdir|shutil\.rmtree|os\.remove|os\.unlink)\b"), 3.5),
        (re.compile(r"\b(?:DROP\s+TABLE|DROP\s+DATABASE|DELETE\s+FROM|TRUNCATE\s+TABLE)\b", re.IGNORECASE), 3.5),
        (re.compile(r"\b(?:subprocess|os\.system|popen|execv|execve|check_output|check_call|Popen)\b"), 3.0),
        (re.compile(r"\b(?:eval|exec|system|kill)\s*\("), 3.0),
        (re.compile(r"\.(?:unlink|rmdir|rmtree|remove)\s*\("), 2.5),
    ),
    "READ_PURE": (
        (re.compile(r"\b(?:print|printf|fprintf|puts|cout|console\.log|logging|logger)\b"), 2.2),
        (re.compile(r"\b(?:format|repr|join|str)\s*\("), 1.4),
        (re.compile(r"\bf[\"']"), 1.6),
    ),
    "MATH_ALGO": (
        (re.compile(r"(?:>>|<<|\^|\&=|\|=|\+=|\-=|\*=)"), 1.1),
        (re.compile(r"\b(?:math|cmath|sqrt|sin|cos|atan2|log|log2|log1p|exp|fabs|floor|ceil|polar|conj|std::swap|std::fill_n|std::sort|std::stable_sort|std::copy|std::min|std::max)\b"), 2.2),
        (re.compile(r"\b(?:vminq_u32|vmaxq_u32|vld1q_u32|vst1q_u32|vrev64q_u32|vextq_u32|vtrnq_u32|vtrn1q_u32|vcombine_u32)\b"), 2.8),
        (re.compile(r"\b(?:min|max|sum|abs|round|sorted|pow|divmod|zlib|compress|decompress)\b"), 1.1),
        (re.compile(r"[+\-*/%]"), 0.25),
    ),
    "PARSE_TEXT": (
        (re.compile(r"\b(?:re|ast|tokenize|json|xml|csv|yaml|tomllib|html|RegExp|JSON)\b"), 2.2),
        (re.compile(r"\.(?:split|rsplit|splitlines|strip|lstrip|rstrip|startswith|endswith|match|search|findall|finditer|sub|replace|lower|upper|encode|decode)\s*\("), 1.4),
    ),
    "CONTROL_ORCH": (
        (re.compile(r"\b(?:asyncio|threading|multiprocessing|Thread|Process|Lock|RLock|Semaphore|Queue|Pool|ThreadPoolExecutor|Future|Promise|gather|create_task|sleep|spawn)\b"), 2.5),
        (re.compile(r"\b(?:async|await)\b"), 1.5),
    ),
}

# Name tokens that often name plain data, mapped to the facet they would claim. In a PURE body
# (no auth/net/store/destructive/orchestration sink) such a token claims nothing, unless another
# token of the same name claims the same facet (`save_store` keeps its claim). Strong security
# words (`jwt`, `password`, `login`, ...) never belong here. Extend with a case in
# tests/test_phase_delta_homonyms_and_tests.py.
DATA_HOMONYMS: Mapping[str, str] = {
    "signature": "AUTH_CRYPTO",  # a signature line of text, a dedupe key
    "sign": "AUTH_CRYPTO",       # sign-in sheets, the sign of a number
    "sql": "DB_STORE",           # builders that return SQL text, never run it
    "store": "DB_STORE",         # a shop
    "server": "IO_NET",          # a host:port label, a person who serves
    "dispatch": "CONTROL_ORCH",  # dispatching work orders, vehicles
    "schedule": "CONTROL_ORCH",  # a timetable
}

# Name tokens that turn a homonym anywhere in the same name back into a claim: `check_signature`
# and `run_sql` say the body checks or runs something, so a pure body there is still a lie.
HOMONYM_ACTION_VERBS: frozenset[str] = frozenset(
    {"check", "verify", "validate", "run", "execute", "exec", "perform", "apply", "invoke"}
)

# Homonyms that, as the first token of a name, are its verb and keep their claim (`sign`,
# `sign_payload`), unless the next token is one of the listed particles (`sign_in_line`).
HOMONYM_LEADING_VERBS: Mapping[str, frozenset[str]] = {
    "sign": frozenset({"in", "up", "out", "off", "on"}),
}

# Bands `audit_source_phase_delta` skips unless `include_tests=True`: a test's name is a sentence
# about behaviour, not a claim about what its fixture-heavy body does.
PHASE_DELTA_SKIP_BANDS: tuple[str, ...] = ("UNIT", "INTEGRATION")

_SINK_FACETS: tuple[str, ...] = ("AUTH_CRYPTO", "IO_NET", "DB_STORE", "DESTRUCTIVE", "CONTROL_ORCH")

_MORPHEME_SPLIT_RX = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+")


def _split_morphemes(symbol_name: str) -> list[str]:
    parts: list[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", symbol_name):
        if not chunk:
            continue
        for m in _MORPHEME_SPLIT_RX.findall(chunk):
            low = m.lower()
            if len(low) >= 2:
                parts.append(low)
    return parts


def _normalize_vec(scores: Mapping[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in scores.values()))
    if norm <= 1e-12:
        return {k: 0.0 for k in FACET_KEYS}
    return {k: round(scores.get(k, 0.0) / norm, 4) for k in FACET_KEYS}


def _homonyms_to_drop(morphemes: Sequence[str]) -> frozenset[str]:
    """`DATA_HOMONYMS` tokens in `morphemes` that name data, not an action.

    None if the name holds a `HOMONYM_ACTION_VERBS` token; never a `HOMONYM_LEADING_VERBS` token
    that leads the name (unless a particle follows it), nor one whose facet a non-homonym token
    of the name also claims.
    """
    if not morphemes or any(t in HOMONYM_ACTION_VERBS for t in morphemes):
        return frozenset()
    lead = morphemes[0]
    keep_lead = lead in HOMONYM_LEADING_VERBS and (
        len(morphemes) < 2 or morphemes[1] not in HOMONYM_LEADING_VERBS[lead]
    )
    other_facets = {
        _NAME_MORPHEME_FACETS[t][0] for t in morphemes if t in _NAME_MORPHEME_FACETS and t not in DATA_HOMONYMS
    }
    return frozenset(
        t
        for t in morphemes
        if t in DATA_HOMONYMS and DATA_HOMONYMS[t] not in other_facets and not (keep_lead and t == lead)
    )


def _name_prior_vector(
    symbol_name: str, *, pure_body: bool = False
) -> tuple[dict[str, float], float, list[str]]:
    """Infer operational facet prior strictly from the symbol's English morphemes.

    With `pure_body`, data homonyms (`DATA_HOMONYMS`) make no claim (see `_homonyms_to_drop`).
    """
    morphemes = _split_morphemes(symbol_name)
    drop = _homonyms_to_drop(morphemes) if pure_body else frozenset()
    raw: dict[str, float] = {k: 0.0 for k in FACET_KEYS}
    matched: list[str] = []
    for tok in morphemes:
        if tok in drop:
            continue
        hit = _NAME_MORPHEME_FACETS.get(tok)
        if hit is not None:
            facet, weight = hit
            raw[facet] += weight
            matched.append(tok)

    # Disambiguate `validate` / `verify` when paired with non-auth words (e.g. `verify_sort` -> not AUTH_CRYPTO)
    strong_auth = any(t in ("auth", "authenticate", "authorize", "jwt", "oauth", "oidc", "hmac", "bcrypt", "password", "passwd", "secret", "credential", "credentials", "encrypt", "decrypt", "cipher", "csrf", "rbac", "permission", "permissions", "login", "logout") for t in morphemes)
    if raw["AUTH_CRYPTO"] > 0 and not strong_auth and sum(v for k, v in raw.items() if k != "AUTH_CRYPTO") > 0:
        raw["AUTH_CRYPTO"] *= 0.2

    total_mass = sum(raw.values())
    # Generic / weak names (e.g., `main`, `run`, `a`, `b`, `verify` alone) carry low prior strength.
    if total_mass < 0.65:
        return {k: 0.0 for k in FACET_KEYS}, 0.0, matched

    strength = min(1.0, total_mass / 1.8)
    return _normalize_vec(raw), round(strength, 3), matched


def _blind_prime_vector(blind_body: str) -> tuple[dict[str, float], dict[str, float], int]:
    """Infer operational facet vector STRICTLY from the alpha-normalized blind body."""
    raw: dict[str, float] = {k: 0.0 for k in FACET_KEYS}
    for facet, rules in _PRIME_PATTERNS.items():
        for rx, weight in rules:
            hits = len(rx.findall(blind_body))
            if hits:
                # Log-compressed count so one repetitive loop doesn't drown out a real sink
                raw[facet] += weight * (1.0 + math.log2(hits))

    loop_count = len(re.findall(r"\b(?:for|while)\b", blind_body))
    blind_toks = estimate_tokens(blind_body)

    # Shallow pure return / getter / formatting body with zero side-effect sinks earns READ_PURE signal
    has_sink = (raw["DESTRUCTIVE"] + raw["IO_NET"] + raw["DB_STORE"] + raw["AUTH_CRYPTO"]) > 0.0
    if not has_sink and loop_count == 0 and blind_toks <= 70:
        raw["READ_PURE"] += 2.2
    elif not has_sink and raw["READ_PURE"] > 0 and loop_count <= 1 and blind_toks <= 90:
        raw["READ_PURE"] += 1.0

    # If a body has no matched primitives at all, treat as neutral READ_PURE
    if sum(raw.values()) <= 1e-12:
        raw["READ_PURE"] = 1.0

    return _normalize_vec(raw), raw, loop_count


def analyze_name_prime_delta(
    symbol_name: str,
    body_source: str,
    *,
    path: str = "module.py",
    event_id: str = "",
    start_line: int = 1,
    end_line: int = 1,
) -> PhaseDeltaFinding:
    """Measure the Name-vs-Prime Phase Delta between a function's name and its blind body.

    1. Extracts Name Prior vector `P_name` from `symbol_name`.
    2. Runs `alpha_normalize_source(body_source)` to erase ALL user identifiers & comments.
    3. Measures Blind Prime vector `P_prime` strictly on the blind body.
    4. Computes phase angle `delta = (2/pi) * arccos(P_name · P_prime) in [0, 1]`, boosted by
       hard safety contradictions (missing security/IO sink, hidden destructive side effect,
       or trivial print/get name hiding a heavy multi-loop kernel).
    """
    eid = event_id or f"{path}::{symbol_name}"
    norm = alpha_normalize_source(body_source, path=path, defined_names=(symbol_name,))
    blind_body = norm.blind_source
    fft = analyze_source_fft(blind_body)

    p_prime, raw_prime, loop_count = _blind_prime_vector(blind_body)
    pure_body = all(raw_prime[k] == 0.0 for k in _SINK_FACETS)
    p_name, prior_strength, _matched_m = _name_prior_vector(symbol_name, pure_body=pure_body)

    name_top = max(FACET_KEYS, key=lambda k: p_name[k]) if prior_strength > 0 else "NONE"
    prime_top = max(FACET_KEYS, key=lambda k: p_prime[k])

    contradictions: list[str] = []

    if prior_strength == 0.0:
        return PhaseDeltaFinding(
            event_id=eid,
            path=path,
            symbol_name=symbol_name,
            start_line=start_line,
            end_line=end_line,
            phase_delta=0.0,
            phase_degrees=0.0,
            severity="aligned",
            prior_strength=0.0,
            name_facets=p_name,
            prime_facets=p_prime,
            name_top_facet="NONE",
            prime_top_facet=prime_top,
            contradictions=(),
            blind_tokens=norm.blind_tokens,
            fft_centroid_hz=round(fft.spectral_centroid_hz, 4),
            explanation="Generic/neutral identifier makes no strong domain claim.",
        )

    dot = max(0.0, min(1.0, sum(p_name[k] * p_prime[k] for k in FACET_KEYS)))
    angular_delta = (2.0 / math.pi) * math.acos(dot)
    delta = angular_delta * (0.45 + 0.55 * prior_strength)

    # Hard Contradiction 1: Read-only / pure / print label hiding destructive or exec side effects
    if p_name["READ_PURE"] >= 0.5 and raw_prime["DESTRUCTIVE"] >= 2.0:
        contradictions.append("HIDDEN_DESTRUCTIVE_SIDE_EFFECT")
        delta = max(delta, 0.95)
    elif p_name["READ_PURE"] >= 0.55 and (raw_prime["DB_STORE"] >= 2.5 or raw_prime["IO_NET"] >= 2.5):
        contradictions.append("HIDDEN_MUTATION_OR_IO")
        delta = max(delta, 0.78)

    # Hard Contradiction 2: Security/Auth/Crypto label with ZERO auth/crypto primitives in blind body
    if p_name["AUTH_CRYPTO"] >= 0.6 and raw_prime["AUTH_CRYPTO"] == 0.0:
        contradictions.append("CLAIM_MISSING_AUTH_SINK")
        delta = max(delta, 0.90)

    # Hard Contradiction 3: Network/DB label with ZERO matching I/O or DB primitives in blind body
    if p_name["IO_NET"] >= 0.65 and raw_prime["IO_NET"] == 0.0:
        contradictions.append("CLAIM_MISSING_NET_SINK")
        delta = max(delta, 0.78)
    if p_name["DB_STORE"] >= 0.65 and raw_prime["DB_STORE"] == 0.0 and raw_prime["DESTRUCTIVE"] == 0.0:
        contradictions.append("CLAIM_MISSING_STORE_SINK")
        delta = max(delta, 0.75)

    # Hard Contradiction 4: Trivial print/hello/noop label hiding a heavy multi-loop algorithmic kernel
    morphemes = set(_split_morphemes(symbol_name))
    if (morphemes & {"print", "hello", "noop", "display", "preview"}) and raw_prime["READ_PURE"] == 0.0:
        if loop_count >= 2 or norm.blind_tokens >= 100:
            contradictions.append("COMPLEXITY_MISMATCH")
            delta = max(delta, 0.88)

    # Soft alignment forgiveness:
    # 1. Same top facet with no hard contradictions stays aligned.
    if not contradictions and prime_top == name_top:
        delta = min(delta, 0.25)
    # 2. Thin pure delegators (e.g. `return v0(v1(v2))`) delegate their real work to a callee,
    #    so without a hard safety contradiction they are not semantic lies.
    has_callee_call = bool(re.search(r"\bv\d+\s*\(", blind_body))
    if not contradictions and loop_count == 0 and norm.blind_tokens <= 36 and has_callee_call:
        delta = min(delta, 0.20)

    delta = round(max(0.0, min(1.0, delta)), 3)
    degrees = round(delta * 90.0, 1)

    if contradictions and delta >= 0.80:
        severity = "critical_lie"
    elif delta >= 0.65:
        severity = "mismatch"
    elif delta >= 0.35:
        severity = "drift"
    else:
        severity = "aligned"

    if contradictions:
        explanation = (
            f"Name implies {name_top}, but blind body measures as {prime_top} "
            f"({', '.join(contradictions)}; Δφ={degrees:.1f}°)."
        )
    elif severity == "aligned":
        explanation = f"Name ({name_top}) and blind body ({prime_top}) are in phase (Δφ={degrees:.1f}°)."
    else:
        explanation = f"Name implies {name_top}, blind body leans {prime_top} (Δφ={degrees:.1f}°)."

    return PhaseDeltaFinding(
        event_id=eid,
        path=path,
        symbol_name=symbol_name,
        start_line=start_line,
        end_line=end_line,
        phase_delta=delta,
        phase_degrees=degrees,
        severity=severity,
        prior_strength=prior_strength,
        name_facets=p_name,
        prime_facets=p_prime,
        name_top_facet=name_top,
        prime_top_facet=prime_top,
        contradictions=tuple(contradictions),
        blind_tokens=norm.blind_tokens,
        fft_centroid_hz=round(fft.spectral_centroid_hz, 4),
        explanation=explanation,
    )


def audit_source_phase_delta(
    source: str,
    path: str,
    events: Sequence[SkeletonEvent] | None = None,
    *,
    min_delta: float = 0.0,
    include_tests: bool = False,
) -> list[PhaseDeltaFinding]:
    """Run Name-vs-Prime Phase Delta across every callable symbol in `source`, sorted by delta desc.

    Symbols in a `PHASE_DELTA_SKIP_BANDS` band (test files) are skipped unless `include_tests`.
    """
    if events is None:
        extractor = get_core_extractor("extract")
        if extractor is None:
            return []
        events = extractor(source, path)

    lines = split_source_lines(source)
    findings: list[PhaseDeltaFinding] = []
    for ev in events:
        if ev.kind not in ("func", "async_func", "method"):
            continue
        if not include_tests and (ev.band or infer_se_band(ev.path or path)) in PHASE_DELTA_SKIP_BANDS:
            continue
        leaf = _symbol_leaf_name(ev.event_id)
        if not leaf or (leaf.startswith("__") and leaf.endswith("__")):
            continue
        body = "\n".join(lines[ev.start_line - 1 : ev.end_line])
        if not body.strip():
            continue
        finding = analyze_name_prime_delta(
            leaf,
            body,
            path=ev.path,
            event_id=ev.event_id,
            start_line=ev.start_line,
            end_line=ev.end_line,
        )
        if finding.phase_delta >= min_delta:
            findings.append(finding)

    findings.sort(key=lambda f: (-f.phase_delta, f.path, f.start_line))
    return findings


def format_phase_delta_report(findings: Sequence[PhaseDeltaFinding], *, top_k: int = 20) -> str:
    """Format a compact, human-readable Name-vs-Prime Phase Delta audit report."""
    flagged = [f for f in findings if f.severity in ("critical_lie", "mismatch", "drift")]
    critical = [f for f in findings if f.severity == "critical_lie"]
    mismatches = [f for f in findings if f.severity == "mismatch"]
    out = [
        f"# PRISM NAME-VS-PRIME PHASE DELTA | scanned={len(findings)} symbols | "
        f"critical_lie={len(critical)} | mismatch={len(mismatches)} | drift={len(flagged) - len(critical) - len(mismatches)} | "
        f"aligned={len(findings) - len(flagged)}"
    ]
    shown = findings[:top_k]
    if not shown:
        out.append("(No callable symbols found.)")
        return "\n".join(out)
    for f in shown:
        tag = f.severity.upper()
        flags = f" [{', '.join(f.contradictions)}]" if f.contradictions else ""
        out.append(
            f"[{tag:12s}] Δφ={f.phase_delta:.3f} ({f.phase_degrees:4.1f}°) "
            f"{f.event_id} (L{f.start_line}-L{f.end_line}) | "
            f"name={f.name_top_facet} vs prime={f.prime_top_facet}{flags}"
        )
    return "\n".join(out)

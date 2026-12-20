"""Zero-dependency Blue-Team-hardened MCP stdio server (JSON-RPC 2.0) for Prism.

Exposes 7 ultra-lean, strictly read-only tools (< 1,000 tokens total schema):
  1. ``prism_skeleton``  — Compress files into addressed token skeletons (Python, C/C++, TS/JS, Rust, SQL, Markdown).
  2. ``prism_hydrate``   — Lossless byte-exact hydration by event_ids, line ranges, or top-level constants.
  3. ``prism_session``   — Stateful KV-cache ``FrozenPrefixSession`` (start | delta | status | close, LRU-bounded).
  4. ``prism_spectrum``  — Measure tokens, BND%, Shannon entropy H, rework risk R, and skeleton compression ratio.
  5. ``prism_packet``    — Build a bounded multi-file context packet for a task under a token budget.
  6. ``prism_log``       — Compress verbose pytest/compiler/diff/bash logs 10x-40x keeping all errors & summaries.
  7. ``prism_binary``    — Binary Prism X-Ray (.wasm/.dylib/.so/.o): lane entropy & register-masked composites.

Run over stdio::

    python3 -m prism.mcp_server --root /path/to/repo
    # or via PRISM_ALLOWED_ROOTS=/path/a:/path/b (POSIX) or C:\a;D:\b (Windows, os.pathsep) prism-mcp

All JSON-RPC 2.0 frames are emitted as newline-delimited UTF-8 JSON to ``stdout``.
No diagnostics or logs are ever written to ``stdout`` (debug logs go strictly to ``stderr``).
Zero third-party dependencies (100% Python standard library + ``prism`` core).
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import functools
import hashlib
import importlib
import json
import math
import ntpath
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import threading
import time
import traceback
from typing import Any, Callable, Mapping, Sequence, TextIO

from prism._safe_io import _utf8_output, _utf8_stdio, decoded, ends_quietly, on_disk, real_path, walk_folders
from prism.audit_ledger import PrismAuditLedger
from prism.bands import (
    DEFAULT_MULTIBAND_RACK,
    SE_BIN_KEYS,
    BandCompressorSpec,
)
from prism.binary_xray import analyze_binary
from prism.demand_cache import (
    SummaryBlockCache,
    backward_demand_pass,
    compute_node_ids,
    diff_node_states,
    evaluate_gut_feeling,
)
from prism.dsp_fx import (
    KNOB_PRESETS,
    ambisonic_bformat_encode,
    apply_anti_alias_oversample,
    apply_cross_adaptive_unmask,
    apply_lookahead_soft_knee,
    apply_split_band_deesser,
    build_repo_ir,
    comb_notch_note,
    compute_frame_stats,
    compute_token_ledger,
    doppler_trajectory_shift,
    measure_event_slew,
    measure_imd_crosstalk,
    mid_side_encode,
    select_knob_preset,
    should_passthrough_cost_based,
    update_session_envelope,
    vocoder_cross_synth,
)
from prism.v3_cache import SingleFlightCoalescer, TypoCorrector
from prism.v4_primitives import BoundedSlackPacketCache, NegativeLookupCache
from prism.keys import (
    LEDGER_SUFFIXES,
    extract_ledger_skeleton,
    extract_process_skeleton,
    is_process_or_contract_doc,
)
from prism.security_gate import (
    SecurityError,
    _ALLOW_ENV_EXCEPTIONS,
    _DENY_EXACT_NAMES,
    _DENY_KEY_PREFIXES,
    _DENY_PATH_PAIRS,
    _DENY_SUFFIXES,
    _matches_deny_list,
    _split_components_lower,
)
from prism.autocomplete import scan_non_atomic_writes, scan_policy_scars
from prism.eidophone import compute_graph_spectrum
from prism.lambdaphone import build_git_cochange, focus_lambdaphones
from prism.llm_anatomy import (
    measure_compression_density,
    scan_dataset_pipeline_scars,
    scan_eval_grader_scars,
)
from prism.id_codec import pack_files, pack_ids, unpack_files
from prism.log_filter import compress_log
from prism.recursive import analyze_additive_duality, analyze_batch_synergy, recursive_prism
from prism.synth import (
    apply_reverb_halo,
    build_delay_tap_digest,
    extract_fm_modulator,
    format_delay_tap,
    granular_cloud,
    phaser_order_events,
)
from prism.harmonics import measure_group_delay
from prism.isomers import detect_structural_isomers
from prism.kinetics import analyze_catalysis_and_bottlenecks, compute_impulse_response
from prism.thermo import measure_landauer_erasure
from prism.radiation import measure_event_radiation
from prism.skeleton import (
    SUPPORTED_SKELETON_FILENAMES,
    SUPPORTED_SKELETON_SUFFIXES,
    CompressedEvent,
    CompressedSkeleton,
    FrozenPrefixSession,
    SkeletonEvent,
    compress_skeleton,
    estimate_tokens,
    extract_call_edges,
    extract_cpp_skeleton,
    extract_skeleton,
    hydrate_spans,
    infer_se_band,
    render_skeleton,
    score_task_relevance,
)

__all__ = [
    "SERVER_NAME",
    "SERVER_VERSION",
    "DEFAULT_PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "MAX_FILE_BYTES",
    "MAX_MD_FILE_BYTES",
    "MAX_BINARY_BYTES",
    "MAX_TOTAL_BYTES",
    "MAX_FILES_PER_CALL",
    "MAX_SESSIONS",
    "DEFAULT_SKELETON_MAX_TOKENS",
    "DEFAULT_PASSTHROUGH_BELOW_TOKENS",
    "LARGE_MD_TOC_TOKENS",
    "LARGE_CONTAINER_TOKENS",
    "TOOL_DEFINITIONS",
    "SecurityError",
    "PrismMCPServer",
    "serve_stdio",
    "main",
]

SERVER_NAME = "prism-mcp"
SERVER_VERSION = "0.19.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    {
        "2024-11-05",
        "2025-03-26",
        "2025-06-18",
        "2025-11-25",
    }
)

SERVER_INSTRUCTIONS = (
    "Prism MCP server (read-only). Map files with prism_skeleton/prism_packet "
    "(<=400 tok raw passthrough; multi-file batches engage shared-bus ducking), "
    "fetch exact spans/lines/constants with prism_hydrate before editing, hold "
    "KV-cache prefixes with prism_session, compress test/build output with prism_log, "
    "and inspect compiled .wasm/.dylib/.so/.o files with prism_binary. "
    "For reversible identifiers use prism_skeleton(pack='dense'), then prism_hydrate "
    "with path and packed_ids to list names or add event_ids for exact spans. "
    "Opt-in pack='lossless' includes source for small, unnamed or ambiguous files. "
    "Use path and packed_ids on fallback_files to recover the exact text or request lines."
)

# ---------------------------------------------------------------------------
# Blue-Team Security Limits & Unconditional Deny-List
# ---------------------------------------------------------------------------

MAX_FILE_BYTES = 1_000_000          # 1 MB per-file hard ceiling for source code
MAX_MD_FILE_BYTES = 2_500_000       # 2.5 MB ceiling for large Markdown TOCs (e.g. BACKLOG.md)
MAX_BINARY_BYTES = 20_000_000       # 20 MB ceiling for compiled binary X-Ray
MAX_LOG_TEXT_CHARS = 2_000_000      # 2M chars ceiling for inline prism_log text
MAX_TOTAL_BYTES = 4_000_000         # 4 MB aggregate per-call ceiling
MAX_FILES_PER_CALL = 64             # max files per tool invocation
MAX_SESSIONS = 16                   # LRU-bounded in-memory FrozenPrefixSession cap
MAX_SESSION_TURNS = 128             # cap per-session delta appends
MAX_NOTE_CHARS = 16_384             # cap note length on session delta
MAX_BUDGET_TOKENS = 128_000         # upper bound for packet/skeleton token caps
MIN_BUDGET_TOKENS = 128             # lower bound for prism_packet budget_tokens
MIN_MAX_TOKENS = 64                 # lower bound for prism_skeleton max_tokens
DEFAULT_PACKET_BUDGET = 4_000
DEFAULT_FOCUS_TOP_K = 8                 # N-Lambdaphone auto-focus ceiling when prism_packet receives a directory
MAX_FOCUS_SCAN_FILES = 600              # bounded directory scan ceiling before N-Lambdaphone top-K selection
MAX_COUNTED_LEFT_OUT = 2_000            # how far to count the files of a folder that are over a limit
MAX_FOCUS_SCAN_BYTES = 16_000_000       # 16 MB cumulative text read cap during N-Lambdaphone focusing
DEFAULT_SKELETON_MAX_TOKENS = 4_000     # safe inline default (< Claude Code tool-result spill cap)
DEFAULT_PASSTHROUGH_BELOW_TOKENS = 400  # GEX-5078 raw passthrough floor (p90 <1.0x = 414 tok)
LARGE_MD_TOC_TOKENS = 10_000            # large Markdown (>10k tok, no task) -> headings-only TOC
LARGE_CONTAINER_TOKENS = 3_000          # guard container hydration dumping whole files

_SESSION_ID_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_LINE_RANGE_RX = re.compile(r"^\s*[Ll]?(\d+)(?:\s*-\s*[Ll]?(\d+))?\s*$")
_BINARY_XRAY_SUFFIXES: frozenset[str] = frozenset({".wasm", ".dylib", ".so", ".o"})

_EXTRA_CPP_SUFFIXES: frozenset[str] = frozenset({".c", ".cxx", ".hh", ".hxx"})
_JSX_SUFFIXES: frozenset[str] = frozenset({".tsx", ".jsx"})
_MD_SUFFIXES: frozenset[str] = frozenset({".md", ".markdown", ".config"})
_DIR_EXPAND_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".tox",
        ".cache",
    }
)
_DIR_EXPAND_BUILD_OUT_DIRS: frozenset[str] = frozenset({"build", "dist", "target"})
_DIR_EXPAND_SOURCE_ANCESTORS: frozenset[str] = frozenset(
    {"src", "lib", "pkg", "java", "kotlin", "scala", "python", "packages", "crates"}
)
_DIR_EXPAND_SUFFIXES: frozenset[str] = SUPPORTED_SKELETON_SUFFIXES


def _is_within_root(real_path: str, real_root: str) -> bool:
    try:
        return os.path.commonpath([real_path, real_root]) == real_root
    except ValueError:
        return False


def _drive_path(path: str, *, windows: bool | None = None) -> str:
    r"""``path`` with its drive written ``C:``. Git Bash prints ``/c/repo``, and some programs ``\\?\C:\repo``."""
    use_windows = (os.name == "nt") if windows is None else windows
    if use_windows:
        if match := re.match(r"\\\\[?.]\\([a-z]:[\\/].*)", path, re.IGNORECASE):
            return match[1]
        if match := re.match(r"/([a-z])(?=/|$)(.*)", path, re.IGNORECASE):
            return f"{match[1]}:{match[2] or '/'}"
    return path


def _on_another_host(path: str, roots: Sequence[str], *, windows: bool | None = None) -> bool:
    r"""Whether ``path`` is a Windows network path on a share that holds none of ``roots``.

    Checked on the text alone: Windows contacts ``\\host\share`` as soon as a path on it is looked up.
    """
    use_windows = (os.name == "nt") if windows is None else windows
    text = path.replace("/", "\\").lower()
    if not use_windows or not text.startswith(("\\\\", "\\??\\")) or re.match(r"\\[\\?][.?]\\[a-z]:\\", text):
        return False  # not a network path, or one that spells out a drive of this PC, such as \\?\C:\
    share = ntpath.splitdrive(ntpath.normpath(text))[0]
    if not share:
        return True
    return share not in {ntpath.splitdrive(root)[0].lower() for root in roots}


def _resolve_roots(
    cli_roots: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Resolve allowed root directories via ``os.path.realpath``.

    Precedence: explicit ``cli_roots`` > ``PRISM_ALLOWED_ROOTS`` env var > current working directory.
    """
    raw_entries: list[str] = []
    if cli_roots:
        raw_entries = [str(r).strip() for r in cli_roots if str(r).strip()]
    else:
        env_map = env if env is not None else os.environ
        env_raw = env_map.get("PRISM_ALLOWED_ROOTS", "").strip()
        if env_raw:
            raw_entries = [p.strip() for p in env_raw.split(os.pathsep) if p.strip()]
        else:
            raw_entries = [os.getcwd()]

    roots: list[str] = []
    seen: set[str] = set()
    for entry in raw_entries:
        expanded = os.path.expanduser(_drive_path(entry))
        real = str(real_path(expanded))
        if not os.path.isdir(on_disk(real)):
            if cli_roots:
                raise ValueError(f"Allowed root does not exist or is not a directory: {entry!r}")
            continue
        if real not in seen:
            seen.add(real)
            roots.append(real)

    if not roots:
        raise ValueError("No valid allowed root directories configured.")
    return tuple(roots)


def _build_root_aliases(roots: Sequence[str]) -> dict[str, str]:
    """Assign collision-free short aliases for multi-root canonical labels (never leaking host paths)."""
    aliases: dict[str, str] = {}
    used: Counter[str] = Counter()
    for root in roots:
        base = os.path.basename(root.rstrip(os.sep)) or "root"
        used[base] += 1
        aliases[root] = base if used[base] == 1 else f"{base}_{used[base]}"
    return aliases


# ---------------------------------------------------------------------------
# Pure-Stdlib 12-Pole Spectrum & Entropy Engine (canonical home: prism.bands)
# ---------------------------------------------------------------------------

from prism.bands import (  # noqa: E402
    _FRONTEND_SUFFIXES,
    _POLES_12,
    _SEMANTIC_TOK_RX,
    _STDLIB_ANOMALY_WORDS,
    _STDLIB_POLE_LEXICONS,
    _TOK_RX,
    _compute_text_spectrum,
    _shannon_entropy,
    _stdlib_assess_spectrum,
    _stdlib_classify_pole,
)


# ---------------------------------------------------------------------------
# Band-Gain Rack & Budget-Capped Skeleton Rendering Helpers
# ---------------------------------------------------------------------------


def _build_gain_rack(
    band_gains: Mapping[str, Any] | None,
    base_rack: Mapping[str, BandCompressorSpec] = DEFAULT_MULTIBAND_RACK,
) -> dict[str, BandCompressorSpec]:
    """Compile optional per-band EQ gains (0.0..2.0) into a multiband compressor rack."""
    if not band_gains:
        return dict(base_rack)
    if not isinstance(band_gains, Mapping):
        raise ValueError("'band_gains' must be a JSON object mapping SE band names to numbers")

    valid_bands = set(SE_BIN_KEYS)
    gains: dict[str, float] = {}
    for raw_k, raw_v in band_gains.items():
        key = str(raw_k).strip().upper()
        if key not in valid_bands:
            raise ValueError(f"Unknown band {raw_k!r}; valid bands: {', '.join(SE_BIN_KEYS)}")
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
            raise ValueError(f"band_gains[{raw_k!r}] must be a finite number")
        gains[key] = max(0.0, min(2.0, float(raw_v)))

    out: dict[str, BandCompressorSpec] = {}
    for band in SE_BIN_KEYS:
        base = base_rack.get(band, BandCompressorSpec(4_000, 3.0, 12_000))
        gain = gains.get(band, 1.0)
        if gain == 1.0:
            out[band] = base
        elif gain <= 0.05:
            out[band] = BandCompressorSpec(threshold_tokens=1, ratio=16.0, ceiling_tokens=1)
        else:
            if gain >= 1.65:
                ratio = 1.0
            elif gain >= 1.45:
                ratio = 1.08
            elif gain > 1.0:
                ratio = max(1.15, round(base.ratio / gain, 2))
            elif gain < 0.85:
                ratio = min(14.0, round(base.ratio / max(0.35, gain), 2))
            else:
                ratio = base.ratio
            out[band] = BandCompressorSpec(
                threshold_tokens=max(64, int(round(base.threshold_tokens * gain))),
                ratio=ratio,
                ceiling_tokens=max(128, int(round(base.ceiling_tokens * gain))),
            )
    return out


def _extract_file_events(source: str, label: str) -> tuple[SkeletonEvent, ...]:
    """Extract skeleton events across Code, Process/Contract, and Ledger/Ops keys."""
    suf = Path(label).suffix.lower()
    if suf in LEDGER_SUFFIXES:
        ledger_evs = extract_ledger_skeleton(source, label)
        if ledger_evs:
            return ledger_evs
    if suf in _MD_SUFFIXES and is_process_or_contract_doc(source, label):
        proc_evs = extract_process_skeleton(source, label)
        if proc_evs:
            return proc_evs
    events = extract_skeleton(source, label)
    if events:
        return events
    if suf in _EXTRA_CPP_SUFFIXES:
        return extract_cpp_skeleton(source, label)
    return ()


def _format_raw_passthrough(label: str, text: str, raw_tokens: int, floor: int, *, reason: str = "") -> str:
    """Format a file at unity gain (1-line header + raw source, zero per-line prefix bloat)."""
    n_lines = len(text.splitlines())
    span = f"L1-L{n_lines}" if n_lines else "L0"
    why = reason or f"<= {floor:,} floor"
    body = text.rstrip("\n")
    hdr = f"# PRISM RAW PASSTHROUGH: {label} ({span}, {raw_tokens:,} tok, {why})"
    return f"{hdr}\n{body}" if body else hdr


def _has_truncated_tsx_span(events: Sequence[SkeletonEvent], text: str) -> bool:
    """Defensive guard: detect any single-line TSX/JSX function event ending with an unclosed `{`."""
    if not events:
        return False
    lines = text.splitlines()
    for ev in events:
        if ev.kind in ("func", "async_func") and ev.start_line == ev.end_line and 1 <= ev.start_line <= len(lines):
            ln = lines[ev.start_line - 1].rstrip()
            if ln.endswith("{") and "}" not in ln[ln.rfind("{") :]:
                return True
    return False


def _jsx_or_low_ratio_note(skeletonized_files: Sequence[str], ratio: float) -> str | None:
    """Return a concise safeguard note when skeletonizing `.tsx`/`.jsx` or low-compression files."""
    jsx_files = [p for p in skeletonized_files if Path(p).suffix.lower() in _JSX_SUFFIXES]
    low_ratio = bool(skeletonized_files) and ratio < 1.2
    if jsx_files and low_ratio:
        return (
            f"JSX/low-compression skeleton ({ratio:.2f}x on {', '.join(jsx_files[:3])}): "
            "call prism_hydrate or read directly before editing UI JSX."
        )
    if jsx_files:
        return (
            f"UI JSX skeleton ({', '.join(jsx_files[:3])}): "
            "call prism_hydrate or read directly before editing UI JSX."
        )
    if low_ratio:
        return (
            f"Low compression ratio ({ratio:.2f}x): "
            "call prism_hydrate or read directly before editing."
        )
    return None


def _rebuild_compressed(comp: CompressedSkeleton, curr: Sequence[CompressedEvent]) -> CompressedSkeleton:
    per_comp: dict[str, int] = {}
    for ce in curr:
        per_comp[ce.event.band] = per_comp.get(ce.event.band, 0) + ce.tokens_used
    comp_total = sum(per_comp.values())
    return CompressedSkeleton(
        events=tuple(curr),
        raw_total_tokens=comp.raw_total_tokens,
        compressed_total_tokens=comp_total,
        compression_ratio=round(comp.raw_total_tokens / max(1, comp_total), 2),
        per_band_raw=comp.per_band_raw,
        per_band_compressed=per_comp,
        sidechain_active=comp.sidechain_active,
    )


_BUS_SUBSTANTIVE_KINDS: frozenset[str] = frozenset({"func", "async_func", "method", "class", "heading"})
_BUS_MAX_TASK_KEYS = 5


def _select_task_bus_keys(
    events: Sequence[SkeletonEvent],
    task: str,
    *,
    max_keys: int = _BUS_MAX_TASK_KEYS,
) -> list[str]:
    """Select top task-relevant symbols to drive shared-bus sidechain ducking on multi-file batches.

    Prefers substantive declarations (functions, methods, headings, small classes, and TYPES-band
    schemas/contracts) over boilerplate (`imports`, `__all__`, module docstrings) and skips large
    container classes/namespaces (>= 4 nested members) so matching child symbols are keyed directly.
    """
    if not events or not task.strip():
        return []
    rel = score_task_relevance(events, task, include_path_terms=True)
    best = max(rel, default=0.0)
    if best <= 0.0:
        return []

    descendant_counts: Counter[str] = Counter()
    for ev in events:
        if "::" in ev.event_id:
            prefix, sym = ev.event_id.split("::", 1)
            if "." in sym:
                parts = sym.split(".")
                for depth in range(1, len(parts)):
                    descendant_counts[f"{prefix}::{'.'.join(parts[:depth])}"] += 1

    def _is_large_container(ev: SkeletonEvent) -> bool:
        return (ev.kind == "class" or ev.container_end_line > ev.end_line) and descendant_counts.get(ev.event_id, 0) >= 4

    def _is_substantive(ev: SkeletonEvent) -> bool:
        if ev.kind == "imports" or ev.event_id.endswith("::__all__"):
            return False
        if _is_large_container(ev):
            return False
        if ev.kind in _BUS_SUBSTANTIVE_KINDS:
            return True
        if ev.kind == "const" and ev.band == "TYPES":
            return True
        return False

    substantive = [(i, rel[i]) for i, ev in enumerate(events) if rel[i] > 0.0 and _is_substantive(ev)]
    if substantive:
        sub_best = max(score for _, score in substantive)
        cands: list[tuple[int, float, int]] = [
            (i, score, 1) for i, score in substantive if score >= 0.40 * sub_best
        ]
        for i, ev in enumerate(events):
            if (
                ev.kind == "const"
                and ev.band != "TYPES"
                and not ev.event_id.endswith("::__all__")
                and rel[i] >= 0.75 * best
            ):
                cands.append((i, rel[i], 0))
    else:
        cands = [
            (i, rel[i], 0)
            for i, ev in enumerate(events)
            if rel[i] >= 0.40 * best
            and ev.kind != "imports"
            and not ev.event_id.endswith("::__all__")
            and not _is_large_container(ev)
        ]
        if not cands:
            cands = [
                (i, rel[i], 0)
                for i, ev in enumerate(events)
                if rel[i] >= 0.40 * best and not _is_large_container(ev)
            ]

    cands.sort(key=lambda t: (-round(t[1], 4), -t[2], -events[t[0]].novelty_crest))
    return [events[i].event_id for i, _, _ in cands[:max_keys]]


def _select_crossfile_bus_keys(
    events: Sequence[SkeletonEvent],
    edges: Mapping[str, Sequence[str]],
    *,
    max_keys: int = 4,
) -> list[str]:
    """Select top cross-file call-graph hub symbols as shared-bus sidechain keys.

    Enables automatic shared-bus ducking on multi-file skeleton batches even when no
    explicit ``task`` query was supplied: symbols connected across >= 2 distinct files
    stay visible while off-hub helper siblings duck to ``[addr]``.
    """
    if not events or not edges:
        return []
    path_by_id = {ev.event_id: ev.path for ev in events}
    scored: list[tuple[int, int, float, str]] = []
    for ev in events:
        if ev.kind == "imports" or ev.event_id.endswith("::__all__"):
            continue
        if (ev.kind == "class" or ev.container_end_line > ev.end_line) and ev.raw_tokens > LARGE_CONTAINER_TOKENS:
            continue
        nbs = edges.get(ev.event_id, ())
        if not nbs:
            continue
        other_files = {path_by_id[nb] for nb in nbs if nb in path_by_id and path_by_id[nb] != ev.path}
        if not other_files:
            continue
        scored.append((len(other_files), len(nbs), ev.novelty_crest, ev.event_id))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))
    return [eid for _, _, _, eid in scored[:max_keys]]


def _compress_with_shared_bus(
    skel_events: Sequence[SkeletonEvent],
    skel_sources: Mapping[str, str],
    *,
    rack: Mapping[str, BandCompressorSpec] = DEFAULT_MULTIBAND_RACK,
    explicit_keys: Sequence[str] = (),
    task: str = "",
    enable_bus_task_ducking: bool = False,
    call_edges: Mapping[str, Sequence[str]] | None = None,
) -> CompressedSkeleton:
    """Compress skeleton events with explicit sidechain or multi-file shared-bus ducking.

    When ``enable_bus_task_ducking=True`` and no explicit ``sidechain_key_ids`` were given:
    - With ``task``: promotes top task-relevant symbols as bus sidechain keys (``reason="task"``).
    - Without ``task``: promotes top cross-file call-graph hubs as bus keys (``reason="bus_hub"``),
      keeping hubs ``[full]`` and 1-hop neighbors ``[stub]`` while ducking off-hub siblings.
    """
    auto_bus_keys: list[str] = []
    auto_bus_reason = "task"
    active_keys: Sequence[str] = explicit_keys
    edges: Mapping[str, Sequence[str]] | None = call_edges

    if not explicit_keys and enable_bus_task_ducking:
        if task.strip():
            auto_bus_keys = _select_task_bus_keys(skel_events, task)
            active_keys = auto_bus_keys
        else:
            if edges is None:
                edges = extract_call_edges(skel_events, skel_sources)
            auto_bus_keys = _select_crossfile_bus_keys(skel_events, edges)
            auto_bus_reason = "bus_hub"
            active_keys = auto_bus_keys

    neighbor_ids: tuple[str, ...] = ()
    if active_keys:
        if edges is None:
            edges = extract_call_edges(skel_events, skel_sources)
        nb: set[str] = set()
        for kid in active_keys:
            nb.update(edges.get(kid, ()))
        neighbor_ids = tuple(sorted(nb))

    comp = compress_skeleton(
        skel_events,
        rack=rack,
        sidechain_key_ids=active_keys,
        neighbor_ids=neighbor_ids,
        task=task,
    )
    if auto_bus_keys:
        relabeled = [
            CompressedEvent(ce.event, ce.mode, ce.tokens_used, auto_bus_reason)
            if ce.reason == "sidechain_key"
            else ce
            for ce in comp.events
        ]
        comp = _rebuild_compressed(comp, relabeled)
    return comp


def _apply_synergy_bus(
    comp: CompressedSkeleton,
    skel_events: Sequence[SkeletonEvent],
    skel_sources: Mapping[str, str],
    *,
    task: str = "",
    explicit_keys: Sequence[str] = (),
) -> tuple[CompressedSkeleton, dict[str, Any] | None]:
    """Apply Hermitian cross-file Synergy auto-fusion and auto-ducking on multi-file batches.

    - Positive synergy (`delta_max > +0.5%`, split prime `4 + 9 = 13`): promotes the sibling's
      top substantive symbol to `[stub]` (or `[full]` if small & task-matched) so both halves
      of a split prime stay visible together.
    - Strong anti-synergy (`delta_avg < -5.0%`, orthogonal concern): ducks off-task, non-key
      entries down to `[addr]` so orthogonal imports never pollute the anchor's spectrum.
    """
    ev_paths = list(skel_sources.keys())
    if len(ev_paths) < 2:
        return comp, None

    events_by_p: dict[str, list[SkeletonEvent]] = {}
    for ev in skel_events:
        events_by_p.setdefault(ev.path, []).append(ev)
    if len(events_by_p) < 2:
        return comp, None

    # Pick anchor file: explicit key's file > highest task-relevance file > first path
    anchor_path = ev_paths[0]
    if explicit_keys:
        ev_map = {ev.event_id: ev.path for ev in skel_events}
        for k in explicit_keys:
            if k in ev_map and ev_map[k] in skel_sources:
                anchor_path = ev_map[k]
                break
    elif task.strip():
        rel_scores = score_task_relevance(skel_events, task, include_path_terms=True)
        best_by_p: dict[str, float] = {}
        for ev, sc in zip(skel_events, rel_scores):
            if sc > best_by_p.get(ev.path, -1.0):
                best_by_p[ev.path] = sc
        if best_by_p:
            top_p = max(ev_paths, key=lambda p: best_by_p.get(p, 0.0))
            if best_by_p.get(top_p, 0.0) > 0.0:
                anchor_path = top_p

    synergy = analyze_batch_synergy(skel_sources, events_by_p, anchor_path)
    fused_files = {r["file"] for r in synergy["fused_primes"]}
    ducked_files = {r["file"] for r in synergy["ducked_orthogonal"]}
    if not fused_files and not ducked_files:
        return comp, synergy

    rel_by_id: dict[str, float] = {}
    if task.strip():
        for ev, sc in zip(skel_events, score_task_relevance(skel_events, task, include_path_terms=True)):
            rel_by_id[ev.event_id] = sc

    hard_protected = frozenset({"sidechain_key", "focus"})
    items = list(comp.events)
    changed = False

    # 1. Auto-Fuse: ensure every positive-synergy split-prime sibling exposes its top substantive entry
    for fpath in fused_files:
        file_idxs = [i for i, ce in enumerate(items) if ce.event.path == fpath]
        if not file_idxs:
            continue
        cands = [
            i for i in file_idxs
            if items[i].event.kind in _BUS_SUBSTANTIVE_KINDS
            and not ((items[i].event.kind == "class" or items[i].event.container_end_line > items[i].event.end_line) and items[i].event.raw_tokens > LARGE_CONTAINER_TOKENS)
        ]
        if cands:
            best_i = max(cands, key=lambda i: (rel_by_id.get(items[i].event.event_id, 0.0), items[i].event.novelty_crest))
            ev = items[best_i].event
            if items[best_i].mode == "addr":
                if rel_by_id.get(ev.event_id, 0.0) > 0.0 and ev.full_tokens <= 600:
                    items[best_i] = CompressedEvent(ev, "full", ev.full_tokens, "synergy_fuse")
                else:
                    items[best_i] = CompressedEvent(ev, "stub", ev.stub_tokens, "synergy_fuse")
                changed = True
            elif items[best_i].reason not in hard_protected:
                # Tag top fused-prime symbol with synergy_fuse priority so budget demotion protects it!
                items[best_i] = CompressedEvent(ev, items[best_i].mode, items[best_i].tokens_used, "synergy_fuse")
                changed = True

    # 2. Auto-Duck: compress orthogonal anti-synergy siblings (`delta_avg < -5%`)!
    #    - Explicit user sidechain_key/focus stay untouched.
    #    - Any [full] entry in an orthogonal file steps down to [stub] (never dump full orthogonal bodies!).
    #    - Off-task/weak entries step down to [addr], keeping at most 1 top [stub] entry for orientation.
    for dpath in ducked_files:
        d_idxs = [i for i, ce in enumerate(items) if ce.event.path == dpath]
        if not d_idxs:
            continue
        top_orth_i = max(d_idxs, key=lambda i: (rel_by_id.get(items[i].event.event_id, 0.0), items[i].event.novelty_crest))
        for i in d_idxs:
            ce = items[i]
            if ce.reason in hard_protected:
                continue
            if ce.mode == "full":
                # Keep at most 1 [stub] if top entry had strong task relevance; duck rest to [addr]
                if i == top_orth_i and rel_by_id.get(ce.event.event_id, 0.0) > 0.0:
                    items[i] = CompressedEvent(ce.event, "stub", ce.event.stub_tokens, "synergy_duck")
                else:
                    items[i] = CompressedEvent(ce.event, "addr", ce.event.addr_tokens, "synergy_duck")
                changed = True
            elif ce.mode == "stub" and not (i == top_orth_i and rel_by_id.get(ce.event.event_id, 0.0) > 0.0):
                items[i] = CompressedEvent(ce.event, "addr", ce.event.addr_tokens, "synergy_duck")
                changed = True

    if changed:
        comp = _rebuild_compressed(comp, items)
    return comp, synergy


def _demote_compressed_to_budget(
    comp: CompressedSkeleton,
    sources_by_path: Mapping[str, str],
    max_tokens: int,
    *,
    task: str = "",
    preserve_per_file: bool = False,
    blind: bool = False,
    blind_path_order: Sequence[str] | None = None,
) -> tuple[CompressedSkeleton, list[str], bool]:
    """Progressively demote full->stub->addr, then drop lowest-priority entries to fit ``max_tokens``.

    Preserves immutable task-relevance + reason priorities across all passes so task-matched
    symbols are NEVER dropped ahead of irrelevant constants, and (when ``preserve_per_file=True``)
    keeps at least one top-ranked entry per file while lower-relevance entries remain droppable.
    Returns ``(compressed, omitted_event_ids, truncated)``.
    """
    items: list[CompressedEvent] = list(comp.events)
    if (
        not items
        or estimate_tokens(
            render_skeleton(comp, sources_by_path, blind=blind, blind_path_order=blind_path_order)
        ) <= max_tokens
    ):
        return comp, [], False

    tier_rank = {"high": 2, "mid": 1, "low": 0}
    reason_rank = {
        "sidechain_key": 5,
        "fm_modulator": 5,
        "focus": 4,
        "anti_alias": 4,
        "neighbor_guard": 3,
        "reverb_1hop": 3,
        "synergy_fuse": 3,
        "parallel_upward": 3,
        "task": 2,
        "bus_hub": 2,
        "reverb_2hop": 1,
        "multiband_fit": 1,
        "unmask_notch": 0,
        "deess_notch": 0,
        "multiband_limit": 0,
        "sidechain_ducked": 0,
        "synergy_duck": 0,
    }
    kind_rank = {"func": 2, "async_func": 2, "method": 2, "class": 2, "heading": 2, "block": 1, "doc": 1, "const": 0, "imports": 0}

    relevance = score_task_relevance([ce.event for ce in items], task, include_path_terms=True) if task.strip() else [0.0 for _ in items]
    # Immutable priority per original index: NEVER overwritten when Pass 1/2 demotes mode!
    orig_reason = [ce.reason for ce in items]
    orig_pri = [
        (
            1 if orig_reason[i] == "sidechain_key" else 0,
            1 if orig_reason[i] in ("focus", "synergy_fuse") else 0,
            0 if orig_reason[i] == "synergy_duck" else (1 if relevance[i] > 0.0 else 0),
            0.0 if orig_reason[i] == "synergy_duck" else round(relevance[i], 4),
            reason_rank.get(orig_reason[i], 0),
            kind_rank.get(items[i].event.kind, 1),
            tier_rank.get(items[i].event.relative_tier, 1),
            items[i].event.novelty_crest,
        )
        for i in range(len(items))
    ]

    # When a task is active in packet mode, ensure top task-relevant entries start with signatures (`stub`)
    # even if their band limiter pushed them down to `addr`, so irrelevant constants demote/drop first.
    if task.strip() and preserve_per_file:
        for i, ce in enumerate(items):
            if ce.mode == "addr" and relevance[i] > 0.0 and orig_reason[i] != "synergy_duck":
                items[i] = CompressedEvent(ce.event, "stub", ce.event.stub_tokens, ce.reason)

    def _drop_order(indices: Sequence[int]) -> list[int]:
        return sorted(
            indices,
            key=lambda i: (orig_pri[i], -items[i].tokens_used),
        )

    def _fits(curr: Sequence[CompressedEvent]) -> CompressedSkeleton | None:
        cand = _rebuild_compressed(comp, curr)
        if not blind and cand.compressed_total_tokens > max_tokens:
            return None
        if estimate_tokens(render_skeleton(cand, sources_by_path, blind=blind, blind_path_order=blind_path_order)) <= max_tokens:
            return cand
        return None

    keep_flags = [True] * len(items)
    file_counts = Counter(ce.event.path for ce in items)
    _protected_reasons = frozenset({"sidechain_key", "fm_modulator", "focus", "anti_alias", "synergy_fuse", "parallel_upward"})
    rel_sym = score_task_relevance([ce.event for ce in items], task, include_path_terms=False) if task.strip() else [0.0 for _ in items]
    peak_rel = max(rel_sym, default=0.0)
    gate_thresh = min(0.18, 0.25 * peak_rel) if peak_rel > 0.0 else 0.0

    # Pass 1A: Demote below-gate unpinned full -> stub first
    low_full = [
        i for i, ce in enumerate(items)
        if ce.mode == "full" and orig_reason[i] not in _protected_reasons and rel_sym[i] <= gate_thresh
    ]
    for idx in _drop_order(low_full):
        ev = items[idx].event
        items[idx] = CompressedEvent(ev, "stub", ev.stub_tokens, orig_reason[idx])
        fitted = _fits(items)
        if fitted is not None:
            return fitted, [], False

    # Pass 2A: Demote below-gate unpinned stub -> addr (fits with 0 omissions when possible)
    unmatched_stubs = [
        i for i, ce in enumerate(items)
        if ce.mode == "stub" and orig_reason[i] not in _protected_reasons and rel_sym[i] <= gate_thresh
    ]
    for idx in _drop_order(unmatched_stubs):
        ev = items[idx].event
        items[idx] = CompressedEvent(ev, "addr", ev.addr_tokens, orig_reason[idx])
        fitted = _fits(items)
        if fitted is not None:
            return fitted, [], False

    # Pass 2B (Ch. 12 Fig. 12.10 Noise Gate): before crushing high-signal/pinned full or stub entries,
    # gate below-threshold unpinned addr room hiss (keeping >= 1 entry per file) so wanted signal survives!
    if preserve_per_file and task.strip():
        noise_addrs = _drop_order([
            i for i, ce in enumerate(items)
            if keep_flags[i] and ce.mode == "addr" and orig_reason[i] not in _protected_reasons and rel_sym[i] <= gate_thresh
        ])
        for idx in noise_addrs:
            p = items[idx].event.path
            if file_counts[p] <= 1:
                continue
            keep_flags[idx] = False
            file_counts[p] -= 1
            kept = [ce for k, ce in enumerate(items) if keep_flags[k]]
            fitted = _fits(kept)
            if fitted is not None:
                omitted_ids = [items[k].event.event_id for k in range(len(items)) if not keep_flags[k]]
                return fitted, omitted_ids, True

    # Pass 1B: Demote remaining high-signal non-key full -> stub only if still over budget
    rem_full = [
        i for i, ce in enumerate(items)
        if keep_flags[i] and ce.mode == "full" and orig_reason[i] != "sidechain_key"
    ]
    for idx in _drop_order(rem_full):
        ev = items[idx].event
        items[idx] = CompressedEvent(ev, "stub", ev.stub_tokens, orig_reason[idx])
        kept = [ce for k, ce in enumerate(items) if keep_flags[k]]
        fitted = _fits(kept)
        if fitted is not None:
            omitted_ids = [items[k].event.event_id for k in range(len(items)) if not keep_flags[k]]
            return fitted, omitted_ids, bool(omitted_ids)

    # Pass 2C: Demote remaining non-key stub -> addr (lowest priority first)
    rem_stubs = [
        i for i, ce in enumerate(items)
        if keep_flags[i] and ce.mode == "stub" and orig_reason[i] != "sidechain_key"
    ]
    for idx in _drop_order(rem_stubs):
        ev = items[idx].event
        items[idx] = CompressedEvent(ev, "addr", ev.addr_tokens, orig_reason[idx])
        kept = [ce for k, ce in enumerate(items) if keep_flags[k]]
        fitted = _fits(kept)
        if fitted is not None:
            omitted_ids = [items[k].event.event_id for k in range(len(items)) if not keep_flags[k]]
            return fitted, omitted_ids, bool(omitted_ids)

    # Pass 3: Drop lowest-priority remaining non-key entries (preserve >= 1 top entry per file before final pass)
    droppable = _drop_order([i for i in range(len(items)) if keep_flags[i] and orig_reason[i] != "sidechain_key"])

    if preserve_per_file:
        deferred: list[int] = []
        for idx in droppable:
            p = items[idx].event.path
            if file_counts[p] <= 1:
                deferred.append(idx)
                continue
            keep_flags[idx] = False
            file_counts[p] -= 1
            kept = [ce for k, ce in enumerate(items) if keep_flags[k]]
            fitted = _fits(kept)
            if fitted is not None:
                omitted_ids = [items[k].event.event_id for k in range(len(items)) if not keep_flags[k]]
                return fitted, omitted_ids, True
        remaining_droppable = deferred
    else:
        remaining_droppable = droppable

    for idx in remaining_droppable:
        keep_flags[idx] = False
        kept = [ce for k, ce in enumerate(items) if keep_flags[k]]
        fitted = _fits(kept)
        if fitted is not None:
            omitted_ids = [items[k].event.event_id for k in range(len(items)) if not keep_flags[k]]
            return fitted, omitted_ids, True

    kept = [ce for k, ce in enumerate(items) if keep_flags[k]]
    omitted_ids = [items[k].event.event_id for k in range(len(items)) if not keep_flags[k]]
    return _rebuild_compressed(comp, kept), omitted_ids, True


def _resolve_event_ids(
    requested_ids: Sequence[str],
    events: Sequence[SkeletonEvent],
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Map exact, suffix, or unqualified C++/class leaf names to canonical ``SkeletonEvent.event_id``s.

    Returns ``(resolved_ids, missing_ids, ambiguous_matches)``.
    """
    by_exact: dict[str, str] = {e.event_id: e.event_id for e in events}
    by_suffix: dict[str, list[str]] = {}
    by_tail: dict[str, list[str]] = {}

    for ev in events:
        if "::" in ev.event_id:
            suf = ev.event_id.split("::", 1)[1]
            by_suffix.setdefault(suf, []).append(ev.event_id)
            # Index dot-qualified tails (`gex.gps_route.find_silences` -> `gps_route.find_silences`, `find_silences`)
            if "." in suf:
                parts = suf.split(".")
                for start_i in range(1, len(parts)):
                    tail = ".".join(parts[start_i:])
                    by_tail.setdefault(tail, []).append(ev.event_id)
        elif "#" in ev.event_id:
            suf = ev.event_id.split("#", 1)[1]
            by_suffix.setdefault(suf, []).append(ev.event_id)
            by_suffix.setdefault(f"#{suf}", []).append(ev.event_id)

    resolved: list[str] = []
    missing: list[str] = []
    ambiguous: dict[str, list[str]] = {}
    seen_resolved: set[str] = set()

    def _add_resolved(eid: str) -> None:
        if eid not in seen_resolved:
            seen_resolved.add(eid)
            resolved.append(eid)

    for raw in requested_ids:
        rid = raw.strip()
        if rid in by_exact:
            _add_resolved(by_exact[rid])
            continue
        candidate_suf = rid.split("::", 1)[1] if "::" in rid else (rid.split("#", 1)[1] if "#" in rid else rid)
        matches = by_suffix.get(rid) or by_suffix.get(candidate_suf) or []
        if len(matches) == 1:
            _add_resolved(matches[0])
            continue
        if len(matches) > 1:
            missing.append(rid)
            ambiguous[rid] = matches[:8]
            continue
        tail_matches = by_tail.get(candidate_suf, [])
        if len(tail_matches) == 1:
            _add_resolved(tail_matches[0])
            continue
        if len(tail_matches) > 1:
            missing.append(rid)
            ambiguous[rid] = tail_matches[:8]
            continue
        missing.append(rid)
    return resolved, missing, ambiguous


# ---------------------------------------------------------------------------
# Stateful MCP Server Instance (Blue-Team Confinement + LRU Sessions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FileFingerprint:
    label: str
    real_path: str
    mtime_ns: int
    sha256: str
    charset: str = ""  # if it is an older one than Unicode


@dataclass
class _SessionRecord:
    session_id: str
    files: tuple[str, ...]
    session: FrozenPrefixSession
    task: str
    fingerprints: tuple[_FileFingerprint, ...] = ()
    tap_digest: str = ""
    seen_note_lines: set[str] = field(default_factory=set)
    event_last_turn: dict[str, int] = field(default_factory=dict)
    last_band_ref: list[str] = field(default_factory=list)
    envelope_state: dict[str, Any] = field(default_factory=dict)


@dataclass
class _LeftOut:
    """The files in folders that a call did not take. Without a word on them, part of a project passes for all of it."""

    more: int = 0  # over the limit
    limit: str = ""  # what a call takes
    too_large: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)

    def note(self, *, names: bool = True) -> str:
        parts = []
        if self.more:
            count = f"{self.more:,}{'+' if self.more >= MAX_COUNTED_LEFT_OUT else ''}"
            parts.append(f"{count} more {'file' if self.more == 1 else 'files'}: {self.limit}. Name folders or files to see others")
        for files, why in ((self.too_large, "too large"), (self.unreadable, "can't be read")):
            if files:
                shown = ", ".join(files[:5]) + (f" and {len(files) - 5:,} more" if len(files) > 5 else "")
                parts.append(f"{shown if names else len(files)} ({why})")
        return "; ".join(parts)


def _but(left: _LeftOut) -> str:
    """For an error: the files that are there, but too large or not readable."""
    note = left.note()
    return f", but {note}" if note else ""


def _says_what_it_left_out(tool: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """For a tool that takes folders: its answer has ``files_left_out`` if it did not take all of their files."""

    @functools.wraps(tool)
    def run(self: "PrismMCPServer", arguments: dict[str, Any]) -> dict[str, Any]:
        left_out = _LeftOut()
        result = tool(self, arguments, left_out)
        note = left_out.note(names=arguments.get("blind") is not True)
        return {**result, "files_left_out": note} if note else result

    return run


# Packed identifiers are scoped to canonical paths even when event labels are
# shorter, e.g. the same relative path in two allowed repositories.
def _packed_names(events: Sequence[SkeletonEvent]) -> tuple[str, ...]:
    names = tuple(e.event_id.removeprefix(e.path) for e in events)
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Empty or ambiguous identifier set. Use a regular skeleton and line ranges.")
    return names


def _packed_records(packet: str) -> dict[str, tuple[str, tuple[str, ...] | str]]:
    if not isinstance(packet, str) or len(packet) > 4 * MAX_BUDGET_TOKENS + 2:
        raise ValueError("Invalid or oversized packed_ids")
    return unpack_files(packet, max_files=MAX_FILES_PER_CALL)


def _packed_value(events: Sequence[SkeletonEvent], text: str, floor: int | None) -> tuple[str, ...] | str:
    if floor is None:
        return _packed_names(events)
    if estimate_tokens(text) <= floor:
        return text
    try:
        names = _packed_names(events)
    except ValueError:
        return text
    if any("\n" in name for name in names) or sum(len(k.encode()) + 1 for k in names) >= len(text.encode()):
        return text
    return names


def _fallback_span(path: str, text: str, allow_large: bool) -> dict[str, Any]:
    """Retain exact line endings and the final newline, even for an empty file."""
    tokens = estimate_tokens(text)
    if text:
        breaks = text.count("\n") + text.count("\r") - text.count("\r\n")
        start_line = 1
        lines = breaks + int(not text.endswith(("\n", "\r")))
    else:
        start_line = 0
        lines = 0
    span = {
        "path": path, "event_id": path + "#source", "tokens": tokens,
        "start_line": start_line, "end_line": lines,
    }
    result = {"ok": True, "path": path, "fallback": True, "missing_ids": [], "partial": False}
    if tokens > LARGE_CONTAINER_TOKENS and not allow_large:
        return {
            **result, "spans": [], "total_tokens": 0,
            "guarded_containers": [{**span, "hint": "Request lines or use allow_large=true."}],
        }
    return {**result, "spans": [{**span, "source": text}], "total_tokens": tokens}


def _packed_selection(
    names: tuple[str, ...], events: Sequence[SkeletonEvent], requested: Sequence[str],
) -> list[str]:
    """Only exact names or 1-based ordinals. Never autocorrect a packed lookup."""
    if len(requested) > 32:
        raise ValueError("Request at most 32 packed IDs at a time")
    exact = {name: e.event_id for name, e in zip(names, events)}
    selected: list[str] = []
    for key in requested:
        if key in exact:
            selected.append(exact[key])
        elif re.fullmatch(r"@[1-9][0-9]{0,8}", key) and int(key[1:]) <= len(events):
            selected.append(events[int(key[1:]) - 1].event_id)
        else:
            raise ValueError("Unknown packed identifier or ordinal")
    return list(dict.fromkeys(selected))


def _own_files() -> set[tuple[str, int, int]] | None:
    """Prism's own files, when each was written, and its size. That changes when pip or git puts another version there."""
    try:
        with os.scandir(os.path.dirname(__file__)) as entries:
            found: set[tuple[str, int, int]] = set()
            for e in entries:
                if not e.name.endswith(".py"):
                    continue
                try:
                    st = e.stat()
                except OSError:
                    continue
                found.add((e.name, st.st_mtime_ns, st.st_size))
            return found
    except OSError:  # run from a zip file or directory unreadable
        return None


class PrismMCPServer:
    """Blue-Team-hardened MCP server holding root confinement and LRU-bounded sessions."""

    def __init__(
        self,
        allowed_roots: Sequence[str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
        max_sessions: int = MAX_SESSIONS,
        debug: bool = False,
        audit_log: str | Path | None = None,
        audit_model: str = "",
        audit_agent: str = "",
        audit_session: str = "",
    ) -> None:
        self.allowed_roots: tuple[str, ...] = _resolve_roots(allowed_roots, env=env)
        self._root_aliases: dict[str, str] = _build_root_aliases(self.allowed_roots)
        self.max_sessions = max(1, int(max_sessions))
        self.debug = bool(debug)
        self._files_at_start = _own_files()
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _SessionRecord] = OrderedDict()
        env_src = env if env is not None else os.environ
        cache_db_env = env_src.get("PRISM_SUMMARY_CACHE_DB", "").strip()
        self._summary_cache: SummaryBlockCache | None = SummaryBlockCache(cache_db_env) if cache_db_env else None
        self._mem_event_cache: OrderedDict[tuple[str, str], tuple[SkeletonEvent, ...]] = OrderedDict()
        self._last_node_ids: dict[str, str] = {}

        audit_path_raw = str(audit_log).strip() if audit_log is not None else env_src.get("PRISM_AUDIT_LOG", "").strip()
        self._audit_ledger: PrismAuditLedger | None = (
            PrismAuditLedger(
                audit_path_raw,
                model=audit_model or env_src.get("PRISM_AUDIT_MODEL", "").strip(),
                agent=audit_agent or env_src.get("PRISM_AUDIT_AGENT", "").strip(),
                session_id=audit_session or env_src.get("PRISM_AUDIT_SESSION", "").strip(),
                visibility="mcp_blackbox",
            )
            if audit_path_raw
            else None
        )

        self._typo_corrector = TypoCorrector()
        self._single_flight = SingleFlightCoalescer()
        self._neg_cache = NegativeLookupCache()
        self._neg_file_shas: dict[str, str] = {}
        self._packet_cache = BoundedSlackPacketCache()

        self._tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "prism_skeleton": self.tool_prism_skeleton,
            "prism_hydrate": self.tool_prism_hydrate,
            "prism_session": self.tool_prism_session,
            "prism_spectrum": self.tool_prism_spectrum,
            "prism_packet": self.tool_prism_packet,
            "prism_log": self.tool_prism_log,
            "prism_binary": self.tool_prism_binary,
        }

    def _extract_cached_events(self, source: str, label: str) -> tuple[SkeletonEvent, ...]:
        """PoCL SHA-256 + Audacity MinMaxRMS cached event extraction for code files."""
        suf = Path(label).suffix.lower()
        if suf in LEDGER_SUFFIXES or suf in _MD_SUFFIXES:
            return _extract_file_events(source, label)
        sha = hashlib.sha256(source.encode("utf-8", errors="replace")).hexdigest()
        mkey = (sha, label)
        with self._lock:
            cached = self._mem_event_cache.get(mkey)
            if cached is not None:
                self._mem_event_cache.move_to_end(mkey)
                return cached
        if self._summary_cache is not None:
            evs = self._single_flight.do(mkey, lambda: self._summary_cache.get_or_extract(source, label)[0])
        else:
            evs = self._single_flight.do(mkey, lambda: _extract_file_events(source, label))
        with self._lock:
            self._mem_event_cache[mkey] = evs
            while len(self._mem_event_cache) > 256:
                self._mem_event_cache.popitem(last=False)
        return evs

    def _log(self, msg: str, *, always: bool = False) -> None:
        if not (self.debug or always):
            return
        try:
            sys.stderr.write(f"[prism-mcp] {msg}\n")
            sys.stderr.flush()
        except (AttributeError, OSError, ValueError):  # nobody reads it
            pass

    def _record_audit_call(
        self,
        tool_name: str,
        raw_args: Mapping[str, Any] | None,
        response: Mapping[str, Any] | None,
        *,
        is_error: bool = False,
        error_text: str = "",
        elapsed_ms: int | None = None,
    ) -> None:
        if self._audit_ledger is None:
            return
        try:
            self._audit_ledger.record_tool_call(
                tool_name,
                raw_args,
                response,
                is_error=is_error,
                error_text=error_text,
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:
            self._log(f"audit ledger write warning: {type(exc).__name__}: {exc}")

    def _canonical_label(self, real_path: str, matched_root: str) -> str:
        rel = Path(os.path.relpath(real_path, matched_root)).as_posix()
        if len(self.allowed_roots) == 1:
            return rel
        return f"{self._root_aliases[matched_root]}/{rel}"

    def _compact_event_label(self, real_path: str, matched_root: str) -> str:
        """Compute a compact repo-relative (or root-relative) label for event IDs.

        Avoids burning ~35% of skeleton tokens on worktree container prefixes like
        ``GEX-gemini-worktrees/<worktree>/...`` while staying strictly inside ``matched_root``.
        """
        cur = os.path.dirname(real_path)
        while _is_within_root(cur, matched_root):
            if os.path.exists(on_disk(os.path.join(cur, ".git"))):
                return Path(os.path.relpath(real_path, cur)).as_posix()
            if cur == matched_root:
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        return Path(os.path.relpath(real_path, matched_root)).as_posix()

    def _resolve_allowed_file_with_root(self, raw_path: str) -> tuple[str, str, str]:
        """Resolve ``raw_path`` into ``(canonical_label, real_abs_path, matched_root)``.

        Checks null bytes, unconditional deny-list (on BOTH logical and resolved realpath),
        and ``os.path.realpath`` root confinement BEFORE touching file contents.
        Never leaks host paths outside allowed roots in error strings.
        """
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Path must be a non-empty string.")
        if "\x00" in raw_path:
            raise SecurityError("Access denied: invalid path.")

        cleaned = _drive_path(raw_path.strip())

        # Check unconditional deny-list on the raw/logical path FIRST (catches non-existent .env / .claude/projects / .xlsx)
        if _matches_deny_list(cleaned):
            raise SecurityError("Access denied: path matches security deny-list.")

        expanded = os.path.expanduser(cleaned)
        if expanded != cleaned and _matches_deny_list(expanded):
            raise SecurityError("Access denied: path matches security deny-list.")
        if _on_another_host(expanded, self.allowed_roots):
            raise SecurityError("Access denied: path escapes allowed roots.")

        if os.path.isabs(expanded):
            real = str(real_path(expanded))
            matched_root: str | None = None
            for root in self.allowed_roots:
                if _is_within_root(real, root):
                    matched_root = root
                    break
            if matched_root is None:
                raise SecurityError("Access denied: path escapes allowed roots.")
            if _matches_deny_list(real):
                raise SecurityError("Access denied: path matches security deny-list.")
            if not os.path.exists(on_disk(real)):
                raise FileNotFoundError(f"File not found within allowed roots: {self._canonical_label(real, matched_root)}")
            return self._canonical_label(real, matched_root), real, matched_root

        # Relative path: evaluate against allowed roots in order
        saw_escape = False
        first_valid_missing: tuple[str, str] | None = None
        norm_rel = cleaned.replace("\\", "/")

        for root in self.allowed_roots:
            candidates = [os.path.join(root, norm_rel)]
            if len(self.allowed_roots) > 1:
                alias = self._root_aliases[root]
                if norm_rel.startswith(alias + "/"):
                    candidates.insert(0, os.path.join(root, norm_rel[len(alias) + 1 :]))

            for cand in candidates:
                real = str(real_path(cand))
                if not _is_within_root(real, root):
                    # Immediate refusal if an actual symlink in this root escapes confinement
                    if os.path.lexists(on_disk(cand)):
                        raise SecurityError("Access denied: path escapes allowed roots.")
                    saw_escape = True
                    continue
                if _matches_deny_list(real):
                    raise SecurityError("Access denied: path matches security deny-list.")
                label = self._canonical_label(real, root)
                if os.path.exists(on_disk(real)):
                    return label, real, root
                if first_valid_missing is None:
                    first_valid_missing = (label, real)

        if saw_escape:
            raise SecurityError("Access denied: path escapes allowed roots.")
        if first_valid_missing is not None:
            raise FileNotFoundError(f"File not found within allowed roots: {first_valid_missing[0]}")
        raise SecurityError("Access denied: path escapes allowed roots.")

    def _resolve_allowed_file(self, raw_path: str) -> tuple[str, str]:
        label, real, _ = self._resolve_allowed_file_with_root(raw_path)
        return label, real

    def _read_safe_file_meta(self, raw_path: str) -> tuple[str, str, str, int, _FileFingerprint]:
        """Validate and read a single bounded text file.

        Returns ``(canonical_label, compact_event_label, text, byte_len, fingerprint)``.
        """
        label, real, matched_root = self._resolve_allowed_file_with_root(raw_path)
        try:
            st = os.stat(on_disk(real))
        except OSError as exc:
            raise FileNotFoundError(f"Unable to read file: {label}") from exc

        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {label}")
        file_cap = MAX_MD_FILE_BYTES if Path(real).suffix.lower() in _MD_SUFFIXES else MAX_FILE_BYTES
        if st.st_size > file_cap:
            raise ValueError(f"File {label!r} exceeds per-file size limit ({file_cap:,} bytes).")

        try:
            with open(on_disk(real), "rb") as fh:
                raw = fh.read(file_cap + 1)
        except OSError as exc:
            raise FileNotFoundError(f"Unable to read file: {label} ({exc.strerror or type(exc).__name__})") from exc
        if len(raw) > file_cap:
            raise ValueError(f"File {label!r} exceeds per-file size limit ({file_cap:,} bytes).")
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")) and not raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
            charset = ""
            try:
                text = raw.decode("utf-16")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Binary file refused: {label}") from exc
            if "\x00" in text[:4096]:
                raise ValueError(f"Binary file refused: {label}")
        else:
            if b"\x00" in raw[:8192]:
                raise ValueError(f"Binary file refused: {label}")
            text, charset = decoded(raw)
        compact = self._compact_event_label(real, matched_root)
        fp = _FileFingerprint(
            label=label,
            real_path=real,
            mtime_ns=st.st_mtime_ns,
            sha256=hashlib.sha256(raw).hexdigest(),
            charset=charset,
        )
        return label, compact, text, len(raw), fp

    def _read_safe_file(self, raw_path: str) -> tuple[str, str, int]:
        """Validate and read a single bounded text file -> ``(label, text, byte_len)``."""
        label, _, text, byte_len, _ = self._read_safe_file_meta(raw_path)
        return label, text, byte_len

    def _expand_directory_entries(
        self,
        raw_path: str,
        max_count: int,
        left_out: _LeftOut | None = None,
        named: frozenset[str] = frozenset(),
        seen: set[str] | None = None,
    ) -> list[str]:
        """Safely expand a directory argument into bounded, sorted, non-sensitive source files.

        ``left_out`` takes note of the others. ``named`` are files that the call has already.
        """
        left = _LeftOut() if left_out is None else left_out
        seen_files = set(named) if seen is None else seen
        label, real, matched_root = self._resolve_allowed_file_with_root(raw_path)
        if not os.path.isdir(on_disk(real)):
            return [raw_path]
        found: list[str] = []
        has_named = False
        more_here = 0
        before_tl = len(left.too_large)
        before_ur = len(left.unreadable)

        def _shut(exc: OSError) -> None:
            if not exc.filename:
                return
            fn = os.fspath(exc.filename)
            if _matches_deny_list(fn):
                return
            lbl = f"{self._canonical_label(fn, matched_root)}/"
            if lbl not in left.unreadable:
                left.unreadable.append(lbl)

        for dirpath, dirnames, filenames in walk_folders(real, onerror=_shut):
            rel_parts = set(Path(os.path.relpath(dirpath, real)).parts)
            inside_src = bool(rel_parts & _DIR_EXPAND_SOURCE_ANCESTORS)
            # Prune hidden/build/denied directories in-place before descending
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in _DIR_EXPAND_SKIP_DIRS or d.startswith("."):
                    continue
                if d in _DIR_EXPAND_BUILD_OUT_DIRS and not inside_src:
                    continue
                cand_d = os.path.join(dirpath, d)
                real_d = str(real_path(cand_d))
                if not _is_within_root(real_d, matched_root) or _matches_deny_list(cand_d) or _matches_deny_list(real_d):
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs
            for fn in sorted(filenames):
                fn_low = fn.lower()
                if (
                    Path(fn).suffix.lower() not in _DIR_EXPAND_SUFFIXES
                    and fn not in SUPPORTED_SKELETON_FILENAMES
                    and not fn.startswith("Kconfig.")
                    and not fn_low.endswith(("_defconfig", "-defconfig"))
                    and not fn_low.startswith("config-")
                ):
                    continue
                cand_f = os.path.join(dirpath, fn)
                if os.path.islink(on_disk(cand_f)):
                    continue
                real_f = str(real_path(cand_f))
                if not _is_within_root(real_f, matched_root) or _matches_deny_list(cand_f) or _matches_deny_list(real_f):
                    continue
                if real_f in seen_files:
                    has_named = True
                    continue
                try:
                    st = os.stat(on_disk(real_f))
                except OSError:
                    seen_files.add(real_f)
                    left.unreadable.append(self._canonical_label(real_f, matched_root))
                    continue
                file_cap = MAX_MD_FILE_BYTES if Path(real_f).suffix.lower() in _MD_SUFFIXES else MAX_FILE_BYTES
                if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
                    continue
                if st.st_size > file_cap:
                    seen_files.add(real_f)
                    left.too_large.append(self._canonical_label(real_f, matched_root))
                    continue
                if len(found) >= max_count:
                    seen_files.add(real_f)
                    left.more += 1
                    more_here += 1
                    if left.more >= MAX_COUNTED_LEFT_OUT:
                        return found
                    continue
                try:
                    with open(on_disk(real_f), "rb") as _fh:
                        _head = _fh.read(8192)
                except OSError:
                    seen_files.add(real_f)
                    left.unreadable.append(self._canonical_label(real_f, matched_root))
                    continue
                if b"\x00" in _head and not (
                    _head.startswith((b"\xff\xfe", b"\xfe\xff"))
                    and not _head.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"))
                ):
                    continue
                seen_files.add(real_f)
                found.append(real_f)
        if not (found or has_named or more_here):
            here = _LeftOut(too_large=left.too_large[before_tl:], unreadable=left.unreadable[before_ur:])
            raise ValueError(f"Directory {label!r} contains no supported non-sensitive source files{_but(here)}.")
        return found

    def _focus_packet_paths(
        self,
        raw_paths: Any,
        task: str,
        *,
        focus_top_k: int | None = None,
        min_files: int = 1,
        left_out: _LeftOut | None = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Focus directory/multi-file inputs via N-Lambdaphone before packet compression.

        - ``focus_top_k == 0``: explicit opt-out (returns ``raw_paths`` unchanged).
        - ``focus_top_k is None`` and no directory in ``raw_paths``: preserves explicit file list unchanged.
        - Directory input (auto) or ``focus_top_k >= 1``: collects Blue-Team-sanitized candidates
          (confined to ``allowed_roots`` and filtered by ``_matches_deny_list``) and ranks them with
          ``focus_lambdaphones`` (+ git co-change when available).
        """
        if focus_top_k == 0:
            return raw_paths, None
        if not isinstance(raw_paths, list) or not raw_paths:
            return raw_paths, None
        if len(raw_paths) > MAX_FILES_PER_CALL:
            return raw_paths, None

        resolved_items: list[tuple[str, str, str, bool]] = []
        has_dir = False
        for item in raw_paths:
            if not isinstance(item, str) or not item.strip():
                return raw_paths, None
            _, real_probe, matched_root = self._resolve_allowed_file_with_root(item)
            is_dir = os.path.isdir(on_disk(real_probe))
            if is_dir:
                has_dir = True
            resolved_items.append((item, real_probe, matched_root, is_dir))

        if not has_dir and focus_top_k is None:
            return raw_paths, None

        explicit_reals: list[str] = []
        candidate_reals: list[tuple[str, str, bool]] = []  # (real_path, matched_root, from_dir)
        seen_reals: set[str] = set()
        left = _LeftOut() if left_out is None else left_out
        left.limit = f"prism_packet compares up to {MAX_FOCUS_SCAN_FILES} files and {MAX_FOCUS_SCAN_BYTES // 1_000_000} MB"
        named = frozenset(real_probe for _, real_probe, _, is_dir in resolved_items if not is_dir)
        walked_seen: set[str] = set(named)
        for item, real_probe, matched_root, is_dir in resolved_items:
            if is_dir:
                room = MAX_FOCUS_SCAN_FILES - len(named | seen_reals)
                for fp_str in self._expand_directory_entries(item, room, left, named, seen=walked_seen):
                    if fp_str not in seen_reals:
                        seen_reals.add(fp_str)
                        candidate_reals.append((fp_str, matched_root, True))
            else:
                if real_probe not in seen_reals:
                    seen_reals.add(real_probe)
                    candidate_reals.append((real_probe, matched_root, False))
                if real_probe not in explicit_reals:
                    explicit_reals.append(real_probe)

        if not candidate_reals:
            return raw_paths, None

        eff_top_k = focus_top_k if focus_top_k is not None else DEFAULT_FOCUS_TOP_K
        if has_dir and focus_top_k is None and explicit_reals:
            eff_top_k = max(eff_top_k, len(explicit_reals))
        eff_top_k = min(MAX_FILES_PER_CALL, eff_top_k)

        distinct_roots = sorted({mr for _, mr, _ in candidate_reals})
        multi_root = len(distinct_roots) > 1
        root_idx = {mr: i for i, mr in enumerate(distinct_roots)}

        rel_sources: dict[str, str] = {}
        rel_to_real: dict[str, str] = {}
        real_to_rel: dict[str, str] = {}
        scan_bytes = 0
        for real_f, matched_root, from_dir in sorted(candidate_reals, key=lambda cand: cand[2]):  # files that were named first
            if from_dir and scan_bytes >= MAX_FOCUS_SCAN_BYTES:
                left.more += 1
                continue
            try:
                _, _, text, byte_len, _ = self._read_safe_file_meta(real_f)
            except (ValueError, FileNotFoundError) as exc:
                if from_dir:
                    if isinstance(exc, FileNotFoundError):
                        left.unreadable.append(self._canonical_label(real_f, matched_root))
                    continue
                raise
            if scan_bytes + byte_len > MAX_FOCUS_SCAN_BYTES:
                if from_dir and rel_sources:
                    left.more += 1
                    continue
                if not from_dir and not rel_sources:
                    raise ValueError(f"Total read size exceeds focus limit ({MAX_FOCUS_SCAN_BYTES:,} bytes).")
                continue
            rel = os.path.relpath(real_f, matched_root).replace("\\", "/")
            if multi_root:
                rel = f"r{root_idx[matched_root]}/{rel}"
            if rel in rel_sources:
                continue
            scan_bytes += byte_len
            rel_sources[rel] = text
            rel_to_real[rel] = real_f
            real_to_rel[real_f] = rel

        if not rel_sources:
            return raw_paths, None

        cochange = None
        if not multi_root and distinct_roots:
            cochange = build_git_cochange(
                Path(distinct_roots[0]),
                max_commits=120,
                allowed_paths=frozenset(rel_sources.keys()),
            )

        focus_res = focus_lambdaphones(
            task,
            rel_sources,
            cochange=cochange,
            top_k=eff_top_k,
        )

        selected_reals: list[str] = []
        selected_set: set[str] = set()

        def _push(real_f: str) -> None:
            if real_f not in selected_set:
                selected_set.add(real_f)
                selected_reals.append(real_f)

        # Preserve explicitly named anchor files when auto-focusing a mixed [file, dir] call
        if has_dir and focus_top_k is None:
            for rf in explicit_reals:
                if rf in real_to_rel:
                    _push(rf)

        for hit in focus_res.hits:
            if len(selected_reals) >= eff_top_k:
                break
            rf = rel_to_real.get(hit.path)
            if rf:
                _push(rf)

        fallback_reason: str | None = None
        if focus_top_k is None and len(rel_sources) <= eff_top_k:
            # Small directories (<= top_k): keep every file, ordered with N-Lambdaphone hits first
            for rf, _, _ in candidate_reals:
                if rf in real_to_rel:
                    _push(rf)
        elif len(selected_reals) < min_files:
            # Fail-visible top-up (e.g. mode='mid_side' requires >=2 files when dir has >=2)
            if not selected_reals:
                fallback_reason = "no_lexical_hits"
            target_n = eff_top_k if not selected_reals else min(eff_top_k, max(min_files, len(selected_reals)))
            for rf, _, _ in candidate_reals:
                if rf in real_to_rel:
                    _push(rf)
                    if len(selected_reals) >= target_n:
                        break

        meta: dict[str, Any] = {
            "active": True,
            "scanned_files": len(rel_sources),
            "selected_files": len(selected_reals),
            "top_k": eff_top_k,
            "channels": list(focus_res.active_channels),
            "cochange_commits": focus_res.cochange_commits_scanned,
            "hits": [
                {
                    "path": h.path,
                    "score": round(h.score, 4),
                    "channels": {k: round(v, 3) for k, v in h.channel_scores.items()},
                }
                for h in focus_res.hits
            ],
        }
        if focus_res.cochange_error:
            meta["cochange_error"] = focus_res.cochange_error
        if fallback_reason:
            meta["fallback"] = fallback_reason
        return selected_reals, meta

    def _load_paths_detailed(
        self,
        raw_paths: Any,
        left_out: _LeftOut | None = None,
    ) -> tuple[
        list[str],
        dict[str, str],
        dict[str, str],
        dict[str, str],
        dict[str, list[SkeletonEvent]],
        list[SkeletonEvent],
        list[_FileFingerprint],
    ]:
        """Validate, bound, read, and extract skeletons with collision-free compact event labels."""
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError("'paths' must be a non-empty list of file path strings.")
        if len(raw_paths) > MAX_FILES_PER_CALL:
            raise ValueError(f"Too many files ({len(raw_paths)} > {MAX_FILES_PER_CALL}).")

        left = _LeftOut() if left_out is None else left_out
        reals: list[str] = []
        for item in raw_paths:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Every entry in 'paths' must be a non-empty string.")
            reals.append(self._resolve_allowed_file_with_root(item)[1])
        named = frozenset(real for real in reals if not os.path.isdir(on_disk(real)))  # these have their place, whatever the folders hold
        expanded_inputs: list[tuple[str, bool]] = []
        room = MAX_FILES_PER_CALL - len(named)
        walked_seen: set[str] = set(named)
        for item, real in zip(raw_paths, reals):
            if real in named:
                expanded_inputs.append((item, False))
                continue
            left.limit = f"a call takes up to {MAX_FILES_PER_CALL} files and {MAX_TOTAL_BYTES // 1_000_000} MB"
            taken = self._expand_directory_entries(item, room, left, named, seen=walked_seen)
            room -= len(taken)
            expanded_inputs.extend((fp_str, True) for fp_str in taken)

        loaded: list[tuple[str, str, str, _FileFingerprint]] = []
        seen_canonical: set[str] = set()
        total_bytes = 0

        for item, from_dir in sorted(expanded_inputs, key=lambda pair: pair[1]):  # reserve byte budget for named files first
            try:
                label, compact, text, byte_len, fp = self._read_safe_file_meta(item)
            except (ValueError, FileNotFoundError) as exc:
                if from_dir:
                    if isinstance(exc, FileNotFoundError):
                        left.unreadable.append(self._resolve_allowed_file(item)[0])
                    continue
                raise
            if label in seen_canonical:
                continue
            if total_bytes + byte_len > MAX_TOTAL_BYTES:
                if from_dir and loaded:
                    left.more += 1
                    continue
                raise ValueError(f"Total read size exceeds per-call limit ({MAX_TOTAL_BYTES:,} bytes).")
            total_bytes += byte_len
            seen_canonical.add(label)
            loaded.append((label, compact, text, fp))
        if not loaded:
            raise ValueError("No readable source files found within per-call size limits.")

        compact_counts = Counter(c for _, c, _, _ in loaded)
        canonical_files: list[str] = []
        event_labels: dict[str, str] = {}
        sources_by_canonical: dict[str, str] = {}
        sources_by_event_label: dict[str, str] = {}
        events_by_canonical: dict[str, list[SkeletonEvent]] = {}
        all_events: list[SkeletonEvent] = []
        fingerprints: list[_FileFingerprint] = []

        for label, compact, text, fp in loaded:
            ev_label = label if compact_counts[compact] > 1 else compact
            canonical_files.append(label)
            event_labels[label] = ev_label
            sources_by_canonical[label] = text
            sources_by_event_label[ev_label] = text
            file_events = list(self._extract_cached_events(text, ev_label))
            events_by_canonical[label] = file_events
            all_events.extend(file_events)
            fingerprints.append(fp)

        return (
            canonical_files,
            event_labels,
            sources_by_canonical,
            sources_by_event_label,
            events_by_canonical,
            all_events,
            fingerprints,
        )

    def _check_session_staleness(self, rec: _SessionRecord) -> list[str]:
        """Re-check recorded ``(mtime_ns, sha256)`` fingerprints against disk safely."""
        stale: list[str] = []
        for fp in rec.fingerprints:
            real_now = str(real_path(fp.real_path))
            if not any(_is_within_root(real_now, root) for root in self.allowed_roots):
                stale.append(fp.label)
                continue
            if _matches_deny_list(real_now):
                stale.append(fp.label)
                continue
            try:
                st = os.stat(on_disk(real_now))
                file_cap = MAX_MD_FILE_BYTES if Path(real_now).suffix.lower() in _MD_SUFFIXES else MAX_FILE_BYTES
                if not stat.S_ISREG(st.st_mode) or st.st_size > file_cap:
                    stale.append(fp.label)
                    continue
                with open(on_disk(real_now), "rb") as fh:
                    raw = fh.read(file_cap + 1)
                if len(raw) > file_cap:
                    stale.append(fp.label)
                    continue
                cur_sha = hashlib.sha256(raw).hexdigest()
                if cur_sha != fp.sha256:
                    stale.append(fp.label)
            except OSError:
                stale.append(fp.label)
        return stale

    # -----------------------------------------------------------------------
    # Tool 1: prism_skeleton
    # -----------------------------------------------------------------------

    @_says_what_it_left_out
    def tool_prism_skeleton(self, arguments: dict[str, Any], left_out: _LeftOut) -> dict[str, Any]:
        raw_paths = arguments.get("paths")
        task = arguments.get("task", "")
        if task is None:
            task = ""
        if not isinstance(task, str):
            raise ValueError("'task' must be a string.")

        raw_keys = arguments.get("sidechain_key_ids", [])
        if raw_keys is None:
            raw_keys = []
        if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
            raise ValueError("'sidechain_key_ids' must be a list of strings.")

        band_gains = arguments.get("band_gains")
        rack = _build_gain_rack(band_gains) if band_gains is not None else DEFAULT_MULTIBAND_RACK

        raw_max_tokens = arguments.get("max_tokens")
        if raw_max_tokens is None:
            max_tokens = DEFAULT_SKELETON_MAX_TOKENS
        else:
            if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int):
                raise ValueError("'max_tokens' must be an integer.")
            if raw_max_tokens < MIN_MAX_TOKENS or raw_max_tokens > MAX_BUDGET_TOKENS:
                raise ValueError(f"'max_tokens' must be between {MIN_MAX_TOKENS} and {MAX_BUDGET_TOKENS}.")
            max_tokens = raw_max_tokens

        raw_floor = arguments.get("passthrough_below_tokens", DEFAULT_PASSTHROUGH_BELOW_TOKENS)
        if isinstance(raw_floor, bool) or not isinstance(raw_floor, int) or raw_floor < 0:
            raise ValueError("'passthrough_below_tokens' must be an integer >= 0.")
        passthrough_floor = raw_floor

        include_event_ids = arguments.get("include_event_ids", False)
        if not isinstance(include_event_ids, bool):
            raise ValueError("'include_event_ids' must be a boolean.")

        packet_mode = arguments.get("mode", "skeleton")
        if not isinstance(packet_mode, str) or packet_mode not in ("skeleton", "granular", "mid_side", "vocoder", "ambisonic"):
            raise ValueError("'mode' must be one of: skeleton, granular, mid_side, vocoder, ambisonic.")

        window = arguments.get("window", 3)
        if isinstance(window, bool) or not isinstance(window, int) or window < 0 or window > 12:
            raise ValueError("'window' must be an integer between 0 and 12.")

        position_independent = arguments.get("position_independent", False)
        if not isinstance(position_independent, bool):
            raise ValueError("'position_independent' must be a boolean.")

        blind_mode = arguments.get("blind", False)
        if not isinstance(blind_mode, bool):
            raise ValueError("'blind' must be a boolean.")

        (
            files,
            event_labels,
            sources_by_canonical,
            sources_by_ev,
            events_by_canonical,
            all_events,
            fingerprints,
        ) = self._load_paths_detailed(raw_paths, left_out)

        if "pack" in arguments:
            packing = arguments["pack"]
            if packing not in ("fast", "dense", "lossless"):
                raise ValueError("'pack' must be 'fast', 'dense' or 'lossless'")
            if task or raw_keys or band_gains or packet_mode != "skeleton" or include_event_ids or blind_mode:
                raise ValueError("Packed mode indexes every name. Omit task, filters and blind mode.")
            # Only the explicit lossless mode can put source text into a packet.
            floor = passthrough_floor if packing == "lossless" else None
            records = {
                fp.label: (fp.sha256, _packed_value(
                    events_by_canonical[fp.label], sources_by_canonical[fp.label], floor
                ))
                for fp in fingerprints
            }
            if packing == "lossless":
                packet = pack_files((p, digest, value) for p, (digest, value) in records.items())
            else:
                packet = pack_ids(
                    ((p, (digest, *names)) for p, (digest, names) in records.items()),
                    dense=packing == "dense",
                )
            tokens = estimate_tokens(packet)
            if tokens > max_tokens:
                raise ValueError(f"Packed IDs need {tokens} tokens. Raise max_tokens or split the batch.")
            if _packed_records(packet) != records:
                raise ValueError("Packed file round trip failed")
            fallbacks = [p for p, (_, value) in records.items() if isinstance(value, str)]
            return {
                "ok": True, "mode": "packed_ids", "files": files, "packed_ids": packet,
                "counts": [0 if p in fallbacks else len(records[p][1]) for p in files], "tokens": tokens,
                **({"fallback_files": fallbacks} if packing == "lossless" else {}),
            }

        # Granular Cloud Synthesis mode: cross-file +/-window micro-grains under max_tokens
        if packet_mode == "granular":
            gc = granular_cloud(sources_by_ev, task, window=window, budget_tokens=max_tokens, blind=blind_mode)
            out_sgc: dict[str, Any] = {
                "ok": True,
                "mode": "granular",
                "task": task,
                "files": files,
                "files_hit": gc["files_hit"],
                "raw_tokens": gc["raw_tokens"],
                "packet_tokens": gc["cloud_tokens"],
                "budget_tokens": max_tokens,
                "compression_ratio": gc["compression_ratio"],
                "savings_pct": gc["savings_pct"],
                "truncated": gc["truncated"],
                "grains_total": gc["grains_total"],
                "grains_included": gc["grains_included"],
                "deduped_grains": gc["deduped_grains"],
                "packet": gc["cloud"],
            }
            if blind_mode:
                out_sgc["blind"] = True
                out_sgc["blind_file_map"] = gc.get("blind_file_map", {})
            return out_sgc

        # Ch. 9 Mid/Side (M/S) Matrix mode: shared core emitted ONCE (Mid) + unique deltas per file (Side)
        if packet_mode == "mid_side":
            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            ms = mid_side_encode(sources_by_ev, ev_by_ev_lbl, task=task, budget_tokens=max_tokens, blind=blind_mode)
            return {
                "ok": True,
                "mode": "mid_side",
                "task": task,
                "files": files,
                "budget_tokens": max_tokens,
                **ms,
            }

        # Ch. 9 First-Order 3D Ambisonics B-Format (W, X, Y, Z) mode
        if packet_mode == "ambisonic":
            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            amb = ambisonic_bformat_encode(
                sources_by_ev, ev_by_ev_lbl, task=task, budget_tokens=max_tokens, blind=blind_mode
            )
            return {
                "ok": True,
                "mode": "ambisonic",
                "task": task,
                "files": files,
                "budget_tokens": max_tokens,
                **amb,
            }

        # Ch. 8 Channel Vocoder + Ch. 5 Ring-Mod Diff mode: paths[0] modulates paths[1:] (or task modulates paths[0])
        if packet_mode == "vocoder":
            if len(files) >= 2:
                mod_lbl = files[0]
                mod_ev_lbl = event_labels[mod_lbl]
                mod_txt = sources_by_canonical[mod_lbl]
                mod_evs = events_by_canonical[mod_lbl]
                carr_sources = {event_labels[lbl]: sources_by_canonical[lbl] for lbl in files[1:]}
                carr_evs = [ev for lbl in files[1:] for ev in events_by_canonical[lbl]]
            else:
                mod_ev_lbl = "task_envelope"
                mod_txt = task
                mod_evs = []
                carr_sources = dict(sources_by_ev)
                carr_evs = list(all_events)
            voc = vocoder_cross_synth(
                mod_ev_lbl,
                mod_txt,
                mod_evs,
                carr_sources,
                carr_evs,
                task=task,
                budget_tokens=max_tokens,
                blind=blind_mode,
            )
            return {
                "ok": True,
                "mode": "vocoder",
                "task": task,
                "files": files,
                "budget_tokens": max_tokens,
                **voc,
            }

        per_file_raw_tok = {lbl: estimate_tokens(sources_by_canonical[lbl]) for lbl in files}
        raw_total = sum(per_file_raw_tok.values())

        # Determine eligible raw-passthrough files (small <= floor OR defensive TSX truncation fallback).
        # Single small files stay dry at 1.00x unity gain; multi-file batches WITH a task disable
        # auto-passthrough so shared-bus multiband + task-sidechain ducking can shrink off-task siblings.
        passthrough_files: list[str] = []
        passthrough_blocks: list[str] = []
        skeleton_files: list[str] = []
        has_task = bool(task.strip())
        allow_auto_passthrough = (not blind_mode) and (not raw_keys) and (band_gains is None) and not (has_task and len(files) > 1)

        if allow_auto_passthrough:
            cand_pt_files: list[str] = []
            cand_pt_blocks: list[str] = []
            for lbl in files:
                text = sources_by_canonical[lbl]
                ev_lbl = event_labels[lbl]
                ftok = per_file_raw_tok[lbl]
                fevs = events_by_canonical[lbl]
                is_small = passthrough_floor > 0 and ftok <= passthrough_floor
                is_truncated_tsx = Path(lbl).suffix.lower() in _JSX_SUFFIXES and _has_truncated_tsx_span(fevs, text)
                if is_small or is_truncated_tsx:
                    why = "tsx truncation guard" if (is_truncated_tsx and not is_small) else f"<= {passthrough_floor:,} floor"
                    cand_pt_files.append(lbl)
                    cand_pt_blocks.append(_format_raw_passthrough(ev_lbl, text, ftok, passthrough_floor, reason=why))
                else:
                    skeleton_files.append(lbl)

            pt_tok = estimate_tokens("\n\n".join(cand_pt_blocks)) if cand_pt_blocks else 0
            # Keep raw passthrough only when it respects max_tokens (leaving room for any skeletonized files)
            min_skel_room = 128 if skeleton_files else 0
            if cand_pt_files and pt_tok + min_skel_room <= max_tokens:
                passthrough_files = cand_pt_files
                passthrough_blocks = cand_pt_blocks
            else:
                skeleton_files = list(files)
        else:
            skeleton_files = list(files)

        # Case 1: All files passed through raw (no skeleton overhead!)
        if passthrough_files and not skeleton_files:
            rendered = "\n\n".join(passthrough_blocks) + "\n"
            skel_tokens = estimate_tokens(rendered)
            ratio = round(raw_total / max(1, skel_tokens), 2) if raw_total else 1.0
            savings_pct = round(100.0 * (1.0 - skel_tokens / max(1, raw_total)), 1) if raw_total else 0.0
            out: dict[str, Any] = {
                "ok": True,
                "mode": "raw_passthrough",
                "files": files,
                "raw_passthrough_files": passthrough_files,
                "raw_tokens": raw_total,
                "skeleton_tokens": skel_tokens,
                "compression_ratio": ratio,
                "savings_pct": savings_pct,
                "sidechain_active": False,
                "truncated": False,
                "omitted_events": 0,
                "events_summary": {"total": len(all_events), "full": 0, "stub": 0, "addr": 0},
                "skeleton": rendered,
            }
            if include_event_ids:
                out["event_ids"] = [ev.event_id for ev in all_events]
            return out

        # Case 2: Skeletonize remaining files (plus any mixed raw-passthrough blocks)
        skel_events: list[SkeletonEvent] = [ev for lbl in skeleton_files for ev in events_by_canonical[lbl]]
        skel_sources: dict[str, str] = {event_labels[lbl]: sources_by_canonical[lbl] for lbl in skeleton_files}
        notes: list[str] = []

        if not skel_events:
            if passthrough_blocks:
                rendered = "\n\n".join(passthrough_blocks) + "\n"
                skel_tokens = estimate_tokens(rendered)
            else:
                rendered = "(No supported skeleton entries found.)"
                skel_tokens = 0
            out_empty: dict[str, Any] = {
                "ok": True,
                "mode": "mixed" if passthrough_files else "skeleton",
                "files": files,
                "raw_passthrough_files": passthrough_files,
                "raw_tokens": raw_total,
                "skeleton_tokens": skel_tokens,
                "compression_ratio": round(raw_total / max(1, skel_tokens), 2) if skel_tokens else 1.0,
                "savings_pct": round(100.0 * (1.0 - skel_tokens / max(1, raw_total)), 1) if skel_tokens and raw_total else 0.0,
                "sidechain_active": False,
                "truncated": False,
                "omitted_events": 0,
                "events_summary": {"total": 0, "full": 0, "stub": 0, "addr": 0},
                "skeleton": rendered,
            }
            if include_event_ids:
                out_empty["event_ids"] = []
            return out_empty

        resolved_keys, _, _ = _resolve_event_ids(raw_keys, skel_events) if raw_keys else ([], [], {})
        multi_file_bus_duck = (band_gains is None) and (len(skeleton_files) > 1) and (len({ev.path for ev in skel_events}) > 1)
        comp = _compress_with_shared_bus(
            skel_events,
            skel_sources,
            rack=rack,
            explicit_keys=resolved_keys,
            task=task,
            enable_bus_task_ducking=multi_file_bus_duck,
        )
        synergy_summary: dict[str, Any] | None = None
        if multi_file_bus_duck:
            comp, synergy_summary = _apply_synergy_bus(
                comp,
                skel_events,
                skel_sources,
                task=task,
                explicit_keys=resolved_keys,
            )

        # Large Markdown (>10k raw tok) with no task/sidechain/EQ -> compact headings-only TOC!
        large_md_ev_paths = {
            event_labels[lbl]
            for lbl in skeleton_files
            if Path(lbl).suffix.lower() in _MD_SUFFIXES and per_file_raw_tok[lbl] > LARGE_MD_TOC_TOKENS
        }
        if large_md_ev_paths and not task.strip() and not resolved_keys and band_gains is None:
            toc_events: list[CompressedEvent] = []
            for ce in comp.events:
                if ce.event.path in large_md_ev_paths and ce.mode != "stub":
                    toc_events.append(CompressedEvent(ce.event, "stub", ce.event.stub_tokens, "md_toc"))
                else:
                    toc_events.append(ce)
            comp = _rebuild_compressed(comp, toc_events)
            notes.append(
                "Large Markdown (>10k tok, no task): rendered as headings-only TOC; "
                "pass task='...' or call prism_hydrate(path, ['#heading-slug']) for exact sections."
            )

        pt_text = "\n\n".join(passthrough_blocks) if passthrough_blocks else ""
        pt_tokens = estimate_tokens(pt_text) + 4 if pt_text else 0
        skel_budget = max(MIN_MAX_TOKENS, max_tokens - pt_tokens)
        blind_order_skel = [event_labels[lbl] for lbl in files] if blind_mode else None
        comp, omitted_ids, truncated = _demote_compressed_to_budget(
            comp,
            skel_sources,
            skel_budget,
            task=task,
            blind=blind_mode,
            blind_path_order=blind_order_skel,
        )

        rendered_skel = render_skeleton(
            comp,
            skel_sources,
            position_independent=position_independent,
            blind=blind_mode,
            blind_path_order=blind_order_skel,
        )
        rendered = f"{rendered_skel.rstrip()}\n\n{pt_text}\n" if pt_text else rendered_skel
        skel_tokens = estimate_tokens(rendered)
        if skel_tokens > max_tokens:
            max_chars_s = max(64, max_tokens * 4 - 28)
            clipped_s: list[str] = []
            used_c = 0
            for ln in rendered.splitlines():
                if used_c + len(ln) + 1 > max_chars_s:
                    break
                clipped_s.append(ln)
                used_c += len(ln) + 1
            rendered = ("\n".join(clipped_s) if clipped_s else rendered[:max_chars_s].rstrip()) + "\n... [clipped to budget]\n"
            skel_tokens = estimate_tokens(rendered)
            truncated = True
        ratio = round(raw_total / max(1, skel_tokens), 2) if raw_total else 1.0
        savings_pct = round(100.0 * (1.0 - skel_tokens / max(1, raw_total)), 1) if raw_total else 0.0

        safeguard = _jsx_or_low_ratio_note([event_labels[lbl] for lbl in skeleton_files], ratio)
        if safeguard:
            notes.append(safeguard)

        mode_counts = Counter(ce.mode for ce in comp.events)
        result: dict[str, Any] = {
            "ok": True,
            "mode": "mixed" if passthrough_files else "skeleton",
            "files": files,
            "raw_passthrough_files": passthrough_files,
            "raw_tokens": raw_total,
            "skeleton_tokens": skel_tokens,
            "compression_ratio": ratio,
            "savings_pct": savings_pct,
            "sidechain_active": comp.sidechain_active,
            "shared_bus_active": comp.sidechain_active and multi_file_bus_duck,
            "truncated": truncated,
            "omitted_events": len(omitted_ids),
            "events_summary": {
                "total": len(comp.events),
                "full": mode_counts.get("full", 0),
                "stub": mode_counts.get("stub", 0),
                "addr": mode_counts.get("addr", 0),
            },
            "skeleton": rendered,
        }
        if blind_mode:
            result["blind"] = True
            result["blind_file_map"] = {f"@F{i}": event_labels[lbl] for i, lbl in enumerate(files)}
        if notes:
            result["note"] = " ".join(notes)
        if synergy_summary is not None:
            result["synergy"] = synergy_summary
        if include_event_ids:
            result["event_ids"] = [ce.event.event_id for ce in comp.events]
        return result

    # -----------------------------------------------------------------------
    # Tool 2: prism_hydrate
    # -----------------------------------------------------------------------

    def tool_prism_hydrate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = arguments.get("path")
        raw_ids = arguments.get("event_ids")
        raw_lines = arguments.get("lines")
        include_constants = arguments.get("include_constants", False)

        if raw_ids is not None:
            if not isinstance(raw_ids, list) or not all(isinstance(x, str) and x.strip() for x in raw_ids):
                raise ValueError("'event_ids' must be a list of non-empty strings.")
        else:
            raw_ids = []

        if raw_lines is not None:
            if not isinstance(raw_lines, list) or not all(isinstance(x, str) and x.strip() for x in raw_lines):
                raise ValueError("'lines' must be a list of line range strings like '10-45'.")
            if len(raw_lines) > 32:
                raise ValueError("Too many line ranges (max 32 per call).")
        else:
            raw_lines = []

        if not isinstance(include_constants, bool):
            raise ValueError("'include_constants' must be a boolean.")

        packed = "packed_ids" in arguments
        if packed and ((raw_ids and raw_lines) or include_constants):
            raise ValueError("Use packed_ids with exact event_ids or fallback lines")
        if not packed and not raw_ids and not raw_lines and not include_constants:
            raise ValueError("Provide at least one of 'event_ids', 'lines', or 'include_constants=true'.")

        allow_large = arguments.get("allow_large", False)
        if not isinstance(allow_large, bool):
            raise ValueError("'allow_large' must be a boolean.")

        label, compact_label, text, _, fp = self._read_safe_file_meta(raw_path)
        with self._lock:
            prev_sha = self._neg_file_shas.get(compact_label)
            if prev_sha is not None and prev_sha != fp.sha256:
                self._neg_cache.invalidate_path(compact_label)
            self._neg_file_shas[compact_label] = fp.sha256

        events = self._extract_cached_events(text, compact_label)
        ev_by_id = {ev.event_id: ev for ev in events}

        resolved_ids: list[str] = []
        missing_ids: list[str] = []
        ambiguous_ids: dict[str, list[str]] = {}
        auto_corrected: dict[str, str] = {}
        neg_cache_hits: list[str] = []
        charset_note = f"The file is in {fp.charset}, not UTF-8. Keep that when you write it." if fp.charset else ""
        if packed:
            # The caller's explicit path has already passed the ordinary root,
            # suffix and size checks. Never open a path decoded from a packet.
            record = _packed_records(arguments["packed_ids"]).get(label)
            if record is None or record[0] != fp.sha256:
                raise ValueError("Packed path or source digest changed. Repack the file.")
            value = record[1]
            if isinstance(value, str):
                # CRC protects transport integrity, not authenticity. Verify
                # against the allowed source before returning any client text.
                if value != text:
                    raise ValueError("Packed fallback does not match the source")
                if not raw_lines and not raw_ids:
                    res = _fallback_span(label, value, allow_large)
                    if charset_note:
                        res["note"] = charset_note
                    return res
                if raw_ids:
                    resolved_ids = _packed_selection(_packed_names(events), events, raw_ids)
            else:
                if raw_lines:
                    raise ValueError("Packed line ranges require a fallback file")
                names = _packed_names(events)
                if names != value:
                    raise ValueError("Packed identifier list changed. Repack the file.")
                if not raw_ids:
                    res = {"ok": True, "path": label, "event_ids": list(names)}
                    if charset_note:
                        res["note"] = charset_note
                    return res
                resolved_ids = _packed_selection(names, events, raw_ids)
        elif raw_ids:
            # FreeBSD/OpenMatrix negative-lookup short-circuit for previously proved misses
            ids_to_lookup: list[str] = []
            for rid in raw_ids:
                r_clean = rid.strip()
                if self._neg_cache.is_known_absent(compact_label, r_clean):
                    neg_cache_hits.append(r_clean)
                    missing_ids.append(r_clean)
                else:
                    ids_to_lookup.append(rid)

            if ids_to_lookup:
                r_res, r_miss, ambiguous_ids = _resolve_event_ids(ids_to_lookup, events)
                resolved_ids.extend(r_res)
                # Clang Sema TypoCorrector: self-heal unique close event_id typos (never guesses on ties)
                if r_miss and events:
                    full_ids = [ev.event_id for ev in events]
                    still_missing: list[str] = []
                    seen_r = set(resolved_ids)
                    for mid in r_miss:
                        if mid in ambiguous_ids:
                            still_missing.append(mid)
                            continue
                        healed, _ = self._typo_corrector.suggest(mid, full_ids, scope=compact_label)
                        if healed is not None and healed in ev_by_id:
                            auto_corrected[mid] = healed
                            if healed not in seen_r:
                                resolved_ids.append(healed)
                                seen_r.add(healed)
                        else:
                            still_missing.append(mid)
                            self._neg_cache.record_miss(compact_label, mid, positive_count=len(events))
                    missing_ids.extend(still_missing)
                else:
                    for mid in r_miss:
                        if mid not in ambiguous_ids:
                            self._neg_cache.record_miss(compact_label, mid, positive_count=len(events))
                    missing_ids.extend(r_miss)

        if include_constants:
            seen_r = set(resolved_ids)
            for ev in events:
                if ev.kind == "const" and ev.event_id not in seen_r:
                    resolved_ids.append(ev.event_id)
                    seen_r.add(ev.event_id)

        spans = hydrate_spans(events, {compact_label: text}, resolved_ids) if resolved_ids else ()

        span_dicts: list[dict[str, Any]] = []
        guarded_containers: list[dict[str, Any]] = []
        for sp in spans:
            ev = ev_by_id.get(sp.event_id)
            is_container = ev is not None and (ev.kind == "class" or ev.container_end_line > ev.end_line)
            if is_container and sp.tokens > LARGE_CONTAINER_TOKENS and not allow_large:
                children = [
                    c.event_id
                    for c in events
                    if c.event_id != ev.event_id and c.start_line >= ev.start_line and c.end_line <= sp.end_line
                ]
                if children:
                    guarded_containers.append(
                        {
                            "event_id": sp.event_id,
                            "start_line": sp.start_line,
                            "end_line": sp.end_line,
                            "tokens": sp.tokens,
                            "child_count": len(children),
                            "child_event_ids": children[:40],
                            "hint": (
                                f"Container exceeds {LARGE_CONTAINER_TOKENS:,} tok; "
                                "hydrate specific child_event_ids or re-call with allow_large=true."
                            ),
                        }
                    )
                    continue
            span_dicts.append(
                {
                    "event_id": sp.event_id,
                    "path": sp.path,
                    "start_line": sp.start_line,
                    "end_line": sp.end_line,
                    "tokens": sp.tokens,
                    "source": sp.source,
                }
            )

        # Exact 1-indexed line-range hydration (replaces `sed -n` / `head` shell bypasses)
        if raw_lines:
            from prism.skeleton import split_source_lines
            src_lines = split_source_lines(text, keepends=True)
            total_lines = len(src_lines)
            for spec in raw_lines:
                m = _LINE_RANGE_RX.match(spec)
                if not m:
                    raise ValueError(f"Invalid line range {spec!r}; expected 'START-END' or 'LINE'.")
                s_ln = int(m.group(1))
                e_ln = int(m.group(2)) if m.group(2) is not None else s_ln
                if s_ln < 1 or e_ln < s_ln:
                    raise ValueError(f"Invalid line range {spec!r}: start must be >= 1 and <= end.")
                if total_lines == 0 or s_ln > total_lines:
                    missing_ids.append(f"L{s_ln}-L{e_ln}")
                    continue
                e_clamped = min(e_ln, total_lines)
                chunk = "".join(src_lines[s_ln - 1 : e_clamped])
                tok = estimate_tokens(chunk)
                if tok > LARGE_CONTAINER_TOKENS and not allow_large:
                    guarded_containers.append(
                        {
                            "event_id": f"{compact_label}#L{s_ln}-L{e_clamped}",
                            "start_line": s_ln,
                            "end_line": e_clamped,
                            "tokens": tok,
                            "hint": (
                                f"Line range exceeds {LARGE_CONTAINER_TOKENS:,} tok; "
                                "narrow range or re-call with allow_large=true."
                            ),
                        }
                    )
                    continue
                span_dicts.append(
                    {
                        "event_id": f"{compact_label}#L{s_ln}-L{e_clamped}",
                        "path": compact_label,
                        "start_line": s_ln,
                        "end_line": e_clamped,
                        "tokens": tok,
                        "source": chunk,
                    }
                )

        if not span_dicts and not guarded_containers:
            err_res: dict[str, Any] = {
                "ok": False,
                "error": "None of the requested event_ids/lines/constants matched.",
                "path": label,
                "spans": [],
                "missing_ids": missing_ids,
                "total_tokens": 0,
            }
            if ambiguous_ids:
                err_res["ambiguous_ids"] = ambiguous_ids
            if neg_cache_hits:
                err_res["negative_cache_hits"] = neg_cache_hits
            if events:
                err_res["available_event_ids"] = [ev.event_id for ev in events[:30]]
            return err_res

        partial = bool(missing_ids)
        result: dict[str, Any] = {
            "ok": True,
            "partial": partial,
            "path": label,
            "spans": span_dicts,
            "missing_ids": missing_ids,
            "total_tokens": sum(int(sp["tokens"]) for sp in span_dicts),
        }
        notes: list[str] = []
        if auto_corrected:
            result["auto_corrected"] = auto_corrected
            notes.append(f"Auto-corrected {len(auto_corrected)} event_id typo(s) via Clang-style unique-best lookup.")
        if neg_cache_hits:
            result["negative_cache_hits"] = neg_cache_hits
        if ambiguous_ids:
            result["ambiguous_ids"] = ambiguous_ids
        if partial:
            if events:
                result["available_event_ids"] = [ev.event_id for ev in events[:30]]
            notes.append("Some requested event_ids did not match (see missing_ids and available_event_ids).")
        if guarded_containers:
            result["guarded_containers"] = guarded_containers
            notes.append(
                f"Guarded {len(guarded_containers)} large container(s) > {LARGE_CONTAINER_TOKENS:,} tok; "
                "hydrate child_event_ids or pass allow_large=true."
            )
        if charset_note:
            notes.append(charset_note)
        if notes:
            result["note"] = " ".join(notes)
        return result

    # -----------------------------------------------------------------------
    # Tool 3: prism_session
    # -----------------------------------------------------------------------

    @_says_what_it_left_out
    def tool_prism_session(self, arguments: dict[str, Any], left_out: _LeftOut) -> dict[str, Any]:
        op = arguments.get("op")
        if op not in ("start", "delta", "status", "close"):
            raise ValueError("'op' must be one of: start, delta, status, close.")

        raw_sid = arguments.get("session_id")
        if raw_sid is not None:
            if not isinstance(raw_sid, str) or not _SESSION_ID_RX.fullmatch(raw_sid):
                raise ValueError("'session_id' must be 1-64 alphanumeric, '-', or '_' characters.")

        if op == "start":
            raw_paths = arguments.get("paths")
            task = arguments.get("task", "")
            if task is None:
                task = ""
            if not isinstance(task, str):
                raise ValueError("'task' must be a string.")

            include_event_ids = arguments.get("include_event_ids", False)
            if not isinstance(include_event_ids, bool):
                raise ValueError("'include_event_ids' must be a boolean.")

            files, _, _, sources_by_ev, _, events, fingerprints = self._load_paths_detailed(raw_paths, left_out)
            if not events:
                raise ValueError("No supported skeleton entries found in the provided paths.")

            sess = FrozenPrefixSession(events, sources_by_ev, task=task)
            turn1 = sess.turn_one()
            sid = raw_sid or f"s_{secrets.token_hex(6)}"

            evicted_id: str | None = None
            with self._lock:
                if sid in self._sessions:
                    self._sessions.move_to_end(sid)
                elif len(self._sessions) >= self.max_sessions:
                    evicted_id, _ = self._sessions.popitem(last=False)
                self._sessions[sid] = _SessionRecord(
                    session_id=sid,
                    files=tuple(files),
                    session=sess,
                    task=task,
                    fingerprints=tuple(fingerprints),
                    tap_digest=build_delay_tap_digest(task, events),
                )

            payload: dict[str, Any] = {
                "ok": True,
                "op": "start",
                "session_id": sid,
                "files": files,
                "turn_index": turn1.turn_index,
                "prefix_sha256": turn1.prefix_sha256,
                "prefix_intact": turn1.prefix_intact,
                "frozen_prefix_tokens": turn1.total_prompt_tokens,
                "total_prompt_tokens": turn1.total_prompt_tokens,
                "stale": False,
                "stale_files": [],
                "prompt_text": turn1.prompt_text,
            }
            if include_event_ids:
                payload["event_ids"] = [ev.event_id for ev in sess.events]
            if evicted_id is not None:
                payload["evicted_session_id"] = evicted_id
            return payload

        if op == "status":
            with self._lock:
                if raw_sid is None:
                    summaries = []
                    for rec in self._sessions.values():
                        stale_files = self._check_session_staleness(rec)
                        item: dict[str, Any] = {
                            "session_id": rec.session_id,
                            "files": list(rec.files),
                            "turn_index": rec.session.turn_index,
                            "prefix_sha256": rec.session.prefix_sha256,
                            "frozen_prefix_tokens": rec.session.frozen_prefix_tokens,
                            "cache_hits": rec.session.cache_hits,
                            "stale": bool(stale_files),
                            "stale_files": stale_files,
                        }
                        if stale_files:
                            item["stale_warning"] = (
                                f"Disk changes detected in {', '.join(stale_files)}; "
                                "re-start session or prism_hydrate before editing."
                            )
                        summaries.append(item)
                    return {
                        "ok": True,
                        "op": "status",
                        "active_sessions": len(summaries),
                        "max_sessions": self.max_sessions,
                        "sessions": summaries,
                    }
                rec = self._sessions.get(raw_sid)
                if rec is None:
                    raise ValueError(f"Unknown session_id: {raw_sid!r}")
                self._sessions.move_to_end(raw_sid)
                stale_files = self._check_session_staleness(rec)
                status_out: dict[str, Any] = {
                    "ok": True,
                    "op": "status",
                    "session_id": rec.session_id,
                    "files": list(rec.files),
                    "task": rec.task,
                    "turn_index": rec.session.turn_index,
                    "prefix_sha256": rec.session.prefix_sha256,
                    "frozen_prefix_tokens": rec.session.frozen_prefix_tokens,
                    "cache_hits": rec.session.cache_hits,
                    "prefix_busts": rec.session.prefix_busts,
                    "stale": bool(stale_files),
                    "stale_files": stale_files,
                    "active_sessions": len(self._sessions),
                    "max_sessions": self.max_sessions,
                }
                if rec.envelope_state:
                    status_out["envelope"] = dict(rec.envelope_state)
                if stale_files:
                    status_out["stale_warning"] = (
                        f"Disk changes detected in {', '.join(stale_files)}; "
                        "re-start session or prism_hydrate before editing."
                    )
                return status_out

        if op == "close":
            if raw_sid is None:
                raise ValueError("'session_id' is required for op='close'.")
            with self._lock:
                if raw_sid not in self._sessions:
                    raise ValueError(f"Unknown session_id: {raw_sid!r}")
                del self._sessions[raw_sid]
                remaining = len(self._sessions)
            return {
                "ok": True,
                "op": "close",
                "session_id": raw_sid,
                "closed": True,
                "active_sessions": remaining,
            }

        # op == "delta"
        if raw_sid is None:
            raise ValueError("'session_id' is required for op='delta'.")

        raw_hyd = arguments.get("hydrate_ids", [])
        if raw_hyd is None:
            raw_hyd = []
        if not isinstance(raw_hyd, list) or not all(isinstance(x, str) for x in raw_hyd):
            raise ValueError("'hydrate_ids' must be a list of strings.")

        raw_cues = arguments.get("focus_cue_ids", [])
        if raw_cues is None:
            raw_cues = []
        if not isinstance(raw_cues, list) or not all(isinstance(x, str) for x in raw_cues):
            raise ValueError("'focus_cue_ids' must be a list of strings.")

        note = arguments.get("note", "")
        if note is None:
            note = ""
        if not isinstance(note, str):
            raise ValueError("'note' must be a string.")
        if len(note) > MAX_NOTE_CHARS:
            raise ValueError(f"'note' exceeds max length ({MAX_NOTE_CHARS} chars).")

        include_full_prompt = arguments.get("include_full_prompt", False)
        if not isinstance(include_full_prompt, bool):
            raise ValueError("'include_full_prompt' must be a boolean.")

        with self._lock:
            rec = self._sessions.get(raw_sid)
            if rec is None:
                raise ValueError(f"Unknown session_id: {raw_sid!r}")
            self._sessions.move_to_end(raw_sid)
            if rec.session.turn_index >= MAX_SESSION_TURNS:
                raise ValueError(f"Session {raw_sid!r} reached max turn cap ({MAX_SESSION_TURNS}).")

            stale_files = self._check_session_staleness(rec)
            hyd_ids, missing_hyd, _ = _resolve_event_ids(raw_hyd, rec.session.events) if raw_hyd else ([], [], {})
            cue_ids, missing_cues, _ = _resolve_event_ids(raw_cues, rec.session.events) if raw_cues else ([], [], {})
            filtered_note, comb_cancelled = comb_notch_note(note, rec.seen_note_lines) if note.strip() else (note, 0)
            prior_len = len(rec.session.frozen_prefix) + sum(len(d) for d in rec.session._deltas)
            turn = rec.session.append_delta(
                hydrate_ids=hyd_ids,
                focus_cue_ids=cue_ids,
                note=filtered_note,
            )
            delay_tap = format_delay_tap(turn.turn_index, turn.prefix_sha256, rec.tap_digest)
            if delay_tap:
                # Append the delay tap into the session transcript itself so accumulated deltas and
                # `include_full_prompt` remain byte-identical with accurate token totals.
                tap_chunk = f"\n{delay_tap}\n"
                rec.session._deltas.append(tap_chunk)
                full_prompt_now = rec.session.frozen_prefix + "".join(rec.session._deltas)
                delta_text = full_prompt_now[prior_len:]
                delta_tok_total = estimate_tokens(delta_text) if delta_text else 0
                total_prompt_tok = estimate_tokens(full_prompt_now)
            else:
                full_prompt_now = turn.prompt_text
                delta_text = full_prompt_now[prior_len:]
                delta_tok_total = turn.appended_delta_tokens
                total_prompt_tok = turn.total_prompt_tokens
            active_turn_ids = list(dict.fromkeys([*hyd_ids, *cue_ids]))
            ev_bands = {ev.event_id: ev.band for ev in rec.session.events}
            doppler_info = doppler_trajectory_shift(
                turn.turn_index,
                active_turn_ids,
                rec.event_last_turn,
                event_bands=ev_bands,
                last_band_ref=rec.last_band_ref,
                stale_paths=stale_files,
            )

            envelope_info = update_session_envelope(rec.envelope_state, delta_tok_total)

        delta_out: dict[str, Any] = {
            "ok": True,
            "op": "delta",
            "session_id": raw_sid,
            "turn_index": turn.turn_index,
            "prefix_sha256": turn.prefix_sha256,
            "prefix_intact": full_prompt_now.startswith(rec.session.frozen_prefix),
            "cached_prefix_tokens": turn.cached_prefix_tokens,
            "appended_delta_tokens": delta_tok_total,
            "total_prompt_tokens": total_prompt_tok,
            "stale": bool(stale_files),
            "stale_files": stale_files,
            "missing_ids": missing_hyd + missing_cues,
            "delay_tap_fired": bool(delay_tap),
            "comb_cancelled_lines": comb_cancelled,
            "envelope": envelope_info,
            "delta_text": delta_text,
        }
        if doppler_info["blue_shifted"] or doppler_info["red_shifted"]:
            delta_out["doppler"] = doppler_info
        if delay_tap:
            delta_out["delay_tap"] = delay_tap
        if stale_files:
            delta_out["stale_warning"] = (
                f"Disk changes detected in {', '.join(stale_files)}; "
                "re-start session or prism_hydrate before editing."
            )
        if include_full_prompt:
            delta_out["prompt_text"] = full_prompt_now
        return delta_out

    # -----------------------------------------------------------------------
    # Tool 4: prism_spectrum
    # -----------------------------------------------------------------------

    @_says_what_it_left_out
    def tool_prism_spectrum(self, arguments: dict[str, Any], left_out: _LeftOut) -> dict[str, Any]:
        raw_paths = arguments.get("paths")
        depth = arguments.get("depth", 1)
        if isinstance(depth, bool) or not isinstance(depth, int) or depth not in (1, 2):
            raise ValueError("'depth' must be 1 or 2.")
        closure = arguments.get("closure", False)
        if not isinstance(closure, bool):
            raise ValueError("'closure' must be a boolean.")
        audit_mode = arguments.get("audit")
        if audit_mode is not None:
            if not isinstance(audit_mode, str) or audit_mode not in ("xray", "llm", "phase_delta"):
                raise ValueError("'audit' must be 'xray', 'llm', or 'phase_delta'.")
        files, event_labels, sources_by_canonical, sources_by_ev, events_by_canonical, all_events, _ = (
            self._load_paths_detailed(raw_paths, left_out)
        )

        per_file: list[dict[str, Any]] = []
        engine_used = "prism.stdlib"
        total_bytes = 0
        total_est_tokens = 0
        total_skel_tokens = 0

        for label in files:
            text = sources_by_canonical[label]
            ev_label = event_labels[label]
            byte_len = len(text.encode("utf-8"))
            est_tok = estimate_tokens(text)
            spec = _compute_text_spectrum(text, ev_label)
            engine_used = spec["engine"]

            file_events = events_by_canonical[label]
            if file_events:
                comp = compress_skeleton(file_events)
                skel_tok = estimate_tokens(render_skeleton(comp, {ev_label: text}))
            else:
                skel_tok = est_tok

            comp_ratio = round(est_tok / max(1, skel_tok), 2) if est_tok else 1.0
            savings_pct = round(100.0 * (1.0 - skel_tok / max(1, est_tok)), 1) if est_tok else 0.0

            total_bytes += byte_len
            total_est_tokens += est_tok
            total_skel_tokens += skel_tok

            file_entry: dict[str, Any] = {
                "path": label,
                "band": infer_se_band(ev_label),
                "bytes": byte_len,
                "lines": len(text.splitlines()),
                "est_tokens": est_tok,
                "lex_tokens": spec["lex_tokens"],
                "semantic_tokens": spec["semantic_tokens"],
                "bnd_pct": spec["bnd_pct"],
                "shannon_entropy_h": spec["shannon_entropy_h"],
                "rework_risk_r": spec["rework_risk_r"],
                "risk_score": spec["risk_score"],
                "risk_tier": spec["risk_tier"],
                "est_rework_prob": spec["est_rework_prob"],
                "recommended_preset": spec["recommended_preset"],
                "pressure_pct": spec["pressure_pct"],
                "tru_mag_pct": spec["tru_mag_pct"],
                "skeleton_tokens": skel_tok,
                "compression_ratio": comp_ratio,
                "savings_pct": savings_pct,
                "pole_shares": spec["pole_shares"],
            }
            if depth == 2 or closure:
                slew_stats = [measure_event_slew(ev, text) for ev in file_events if ev.kind in ("func", "async_func", "method", "class")]
                file_entry["max_slew_rate"] = round(max((s["slew_rate"] for s in slew_stats), default=0.0), 3)
                file_entry["nyquist_hotspots"] = sum(1 for s in slew_stats if s["nyquist_exceeded"])
            if depth == 2:
                file_entry["recursive_12x12"] = recursive_prism(text, events=file_events, max_depth=2)
            per_file.append(file_entry)

        if len(per_file) == 1:
            only = per_file[0]
            totals = {
                "files": 1,
                "bytes": only["bytes"],
                "est_tokens": only["est_tokens"],
                "lex_tokens": only["lex_tokens"],
                "bnd_pct": only["bnd_pct"],
                "shannon_entropy_h": only["shannon_entropy_h"],
                "rework_risk_r": only["rework_risk_r"],
                "risk_tier": only["risk_tier"],
                "skeleton_tokens": only["skeleton_tokens"],
                "compression_ratio": only["compression_ratio"],
                "savings_pct": only["savings_pct"],
            }
        else:
            combined_text = "\n".join(sources_by_canonical[p] for p in files)
            worst = max(per_file, key=lambda r: (r["risk_score"], r["rework_risk_r"]))
            agg_spec = _compute_text_spectrum(combined_text, event_labels[worst["path"]])
            if all_events:
                agg_comp = compress_skeleton(all_events)
                agg_skel_tok = estimate_tokens(render_skeleton(agg_comp, sources_by_ev))
            else:
                agg_skel_tok = total_skel_tokens
            totals = {
                "files": len(files),
                "bytes": total_bytes,
                "est_tokens": total_est_tokens,
                "lex_tokens": agg_spec["lex_tokens"],
                "bnd_pct": agg_spec["bnd_pct"],
                "shannon_entropy_h": agg_spec["shannon_entropy_h"],
                "rework_risk_r": worst["rework_risk_r"],
                "risk_tier": worst["risk_tier"],
                "skeleton_tokens": agg_skel_tok,
                "compression_ratio": round(total_est_tokens / max(1, agg_skel_tok), 2) if total_est_tokens else 1.0,
                "savings_pct": round(100.0 * (1.0 - agg_skel_tok / max(1, total_est_tokens)), 1) if total_est_tokens else 0.0,
            }

        out_spec: dict[str, Any] = {
            "ok": True,
            "engine": engine_used,
            "totals": totals,
            "files": per_file,
        }
        if closure:
            from prism.bio_primitives import compute_3d_contact_12x12, find_fiedler_hinge_scissors

            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            out_spec["additive_duality"] = analyze_additive_duality(sources_by_ev, ev_by_ev_lbl)
            out_spec["repo_ir"] = build_repo_ir(sources_by_ev, ev_by_ev_lbl, additive_duality=out_spec["additive_duality"])
            out_spec["contacts_3d"] = compute_3d_contact_12x12(sources_by_ev, ev_by_ev_lbl)
            out_spec["hinge_scissors"] = find_fiedler_hinge_scissors(sources_by_ev, ev_by_ev_lbl, top_k=4)
            if len(files) >= 2:
                out_spec["imd_crosstalk"] = measure_imd_crosstalk(all_events, sources_by_ev)
        if audit_mode in ("xray", "llm"):
            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            non_atomic = scan_non_atomic_writes(sources_by_ev, ev_by_ev_lbl, max_findings=10)
            policy = scan_policy_scars(sources_by_ev, max_findings=10)
            graph_spec = compute_graph_spectrum(sources_by_ev, events_by_path=ev_by_ev_lbl, max_modes=6)
            audit_block: dict[str, Any] = {
                "mode": audit_mode,
                "graph_spectrum": graph_spec,
                "non_atomic_writes": non_atomic,
                "policy_scars": policy,
            }
            if audit_mode == "llm":
                audit_block["eval_grader_scars"] = scan_eval_grader_scars(sources_by_ev, max_findings=20)
                audit_block["dataset_pipeline_scars"] = scan_dataset_pipeline_scars(sources_by_ev, max_findings=20)
                comp_d = measure_compression_density(sources_by_ev, hydrate_sample_n=6)
                audit_block["compression_density"] = {
                    "stub_ratio": comp_d["stub_compression_ratio"],
                    "multiband_ratio": comp_d["multiband_compression_ratio"],
                    "boilerplate_reducible_pct": comp_d["boilerplate_reducible_pct"],
                    "hydration_lossless_pct": comp_d["hydration_lossless_pct"],
                }
            out_spec["audit"] = audit_block
        elif audit_mode == "phase_delta":
            from prism.blind_prime import audit_source_phase_delta

            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            all_pd = []
            for ev_lbl, src in sources_by_ev.items():
                all_pd.extend(audit_source_phase_delta(src, ev_lbl, events=ev_by_ev_lbl.get(ev_lbl)))
            all_pd.sort(key=lambda f: (-f.phase_delta, f.path, f.start_line))
            out_spec["audit"] = {
                "mode": "phase_delta",
                "scanned": len(all_pd),
                "critical_lies": sum(1 for f in all_pd if f.severity == "critical_lie"),
                "mismatches": sum(1 for f in all_pd if f.severity == "mismatch"),
                "drifts": sum(1 for f in all_pd if f.severity == "drift"),
                "findings": [f.to_dict() for f in all_pd[:25]],
            }
        return out_spec

    # -----------------------------------------------------------------------
    # Tool 5: prism_packet
    # -----------------------------------------------------------------------

    @_says_what_it_left_out
    def tool_prism_packet(self, arguments: dict[str, Any], left_out: _LeftOut) -> dict[str, Any]:
        raw_paths = arguments.get("paths")
        task = arguments.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("'task' must be a non-empty string.")
        task = task.strip()

        raw_budget = arguments.get("budget_tokens", DEFAULT_PACKET_BUDGET)
        if isinstance(raw_budget, bool) or not isinstance(raw_budget, int):
            raise ValueError("'budget_tokens' must be an integer.")
        if raw_budget < MIN_BUDGET_TOKENS or raw_budget > MAX_BUDGET_TOKENS:
            raise ValueError(f"'budget_tokens' must be between {MIN_BUDGET_TOKENS} and {MAX_BUDGET_TOKENS}.")
        budget_tokens = raw_budget

        raw_keys = arguments.get("sidechain_key_ids", [])
        if raw_keys is None:
            raw_keys = []
        if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
            raise ValueError("'sidechain_key_ids' must be a list of strings.")

        raw_floor = arguments.get("passthrough_below_tokens", DEFAULT_PASSTHROUGH_BELOW_TOKENS)
        if isinstance(raw_floor, bool) or not isinstance(raw_floor, int) or raw_floor < 0:
            raise ValueError("'passthrough_below_tokens' must be an integer >= 0.")
        passthrough_floor = raw_floor

        include_event_ids = arguments.get("include_event_ids", False)
        if not isinstance(include_event_ids, bool):
            raise ValueError("'include_event_ids' must be a boolean.")

        packet_mode = arguments.get("mode", "skeleton")
        if not isinstance(packet_mode, str) or packet_mode not in ("skeleton", "granular", "mid_side", "vocoder", "ambisonic"):
            raise ValueError("'mode' must be one of: skeleton, granular, mid_side, vocoder, ambisonic.")

        window = arguments.get("window", 3)
        if isinstance(window, bool) or not isinstance(window, int) or window < 0 or window > 12:
            raise ValueError("'window' must be an integer between 0 and 12.")

        position_independent = arguments.get("position_independent", False)
        if not isinstance(position_independent, bool):
            raise ValueError("'position_independent' must be a boolean.")

        blind_mode = arguments.get("blind", False)
        if not isinstance(blind_mode, bool):
            raise ValueError("'blind' must be a boolean.")

        raw_focus_top_k = arguments.get("focus_top_k", None)
        if raw_focus_top_k is not None:
            if isinstance(raw_focus_top_k, bool) or not isinstance(raw_focus_top_k, int):
                raise ValueError("'focus_top_k' must be an integer >= 0.")
            if raw_focus_top_k < 0 or raw_focus_top_k > MAX_FILES_PER_CALL:
                raise ValueError(f"'focus_top_k' must be between 0 and {MAX_FILES_PER_CALL}.")

        effective_paths, lambdaphone_meta = self._focus_packet_paths(
            raw_paths,
            task,
            focus_top_k=raw_focus_top_k,
            min_files=2 if packet_mode == "mid_side" else 1,
            left_out=left_out,
        )

        (
            files,
            event_labels,
            sources_by_canonical,
            sources_by_ev,
            events_by_canonical,
            all_events,
            fingerprints,
        ) = self._load_paths_detailed(effective_paths, left_out)

        def _scrub_early_blind(payload: dict[str, Any]) -> dict[str, Any]:
            if not blind_mode:
                return payload
            bfm = payload.get("blind_file_map")
            if not isinstance(bfm, dict) or not bfm:
                bfm = {f"@F{i}": event_labels[lbl] for i, lbl in enumerate(files)}
                payload["blind_file_map"] = bfm
            payload["blind"] = True
            rev: dict[str, str] = {}
            for alias, ev_lbl in bfm.items():
                rev[str(ev_lbl)] = str(alias)
            for lbl in files:
                ev_lbl = event_labels[lbl]
                alias = rev.get(ev_lbl)
                if alias:
                    rev[lbl] = alias
            ev_lookup = {ev.event_id: ev for ev in all_events}
            sym_rev: dict[str, str] = {}
            for ev in all_events:
                nm = getattr(ev, "name", "")
                if isinstance(nm, str) and nm and nm not in sym_rev:
                    sym_rev[nm] = f"@S{len(sym_rev)}"

            def _map_str(val: str, scrub_syms: bool = False) -> str:
                if val in rev:
                    return rev[val]
                ev_obj = ev_lookup.get(val)
                if ev_obj is not None:
                    al = rev.get(ev_obj.path, "@F?")
                    return f"{al}:L{ev_obj.start_line}-L{ev_obj.end_line}"
                if "::" in val:
                    p_part, _ = val.split("::", 1)
                    if p_part in rev:
                        return f"{rev[p_part]}:L?"
                if scrub_syms and val in sym_rev:
                    return sym_rev[val]
                return val

            _sym_keys = frozenset(
                {"top_resonances", "ring_diff_untested", "ring_diff_covered", "shared_motifs", "asymmetric_motifs"}
            )
            _skip_keys = frozenset({"blind_file_map", "blind_ident_map", "packet", "task"})

            def _walk(obj: Any, scrub_syms: bool = False) -> Any:
                if isinstance(obj, str):
                    return _map_str(obj, scrub_syms=scrub_syms)
                if isinstance(obj, list):
                    return [_walk(x, scrub_syms=scrub_syms) for x in obj]
                if isinstance(obj, tuple):
                    return [_walk(x, scrub_syms=scrub_syms) for x in obj]
                if isinstance(obj, dict):
                    out_d: dict[Any, Any] = {}
                    for k, v in obj.items():
                        nk = _map_str(k, scrub_syms=scrub_syms) if isinstance(k, str) else k
                        if k in _skip_keys:
                            out_d[nk] = v
                        else:
                            out_d[nk] = _walk(v, scrub_syms=(scrub_syms or (k in _sym_keys)))
                    return out_d
                return obj

            return _walk(payload)

        # Granular Cloud Synthesis mode: cross-file +/-window micro-grains under budget_tokens
        if packet_mode == "granular":
            gc = granular_cloud(sources_by_ev, task, window=window, budget_tokens=budget_tokens, blind=blind_mode)
            out_gc: dict[str, Any] = {
                "ok": True,
                "mode": "granular",
                "task": task,
                "files": files,
                "files_hit": gc["files_hit"],
                "raw_tokens": gc["raw_tokens"],
                "packet_tokens": gc["cloud_tokens"],
                "budget_tokens": budget_tokens,
                "compression_ratio": gc["compression_ratio"],
                "savings_pct": gc["savings_pct"],
                "truncated": gc["truncated"],
                "grains_total": gc["grains_total"],
                "grains_included": gc["grains_included"],
                "deduped_grains": gc["deduped_grains"],
                "packet": gc["cloud"],
            }
            if blind_mode:
                out_gc["blind"] = True
                out_gc["blind_file_map"] = gc.get("blind_file_map", {})
            if lambdaphone_meta is not None:
                out_gc["lambdaphone"] = lambdaphone_meta
            return _scrub_early_blind(out_gc)

        # Ch. 9 Mid/Side (M/S) Matrix mode: shared core emitted ONCE (Mid) + unique deltas per file (Side)
        if packet_mode == "mid_side":
            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            ms = mid_side_encode(sources_by_ev, ev_by_ev_lbl, task=task, budget_tokens=budget_tokens, blind=blind_mode)
            out_ms: dict[str, Any] = {
                "ok": True,
                "mode": "mid_side",
                "task": task,
                "files": files,
                "budget_tokens": budget_tokens,
                **ms,
            }
            if lambdaphone_meta is not None:
                out_ms["lambdaphone"] = lambdaphone_meta
            return _scrub_early_blind(out_ms)

        # Ch. 9 First-Order 3D Ambisonics B-Format (W, X, Y, Z) mode: N-file rotatable sound field
        if packet_mode == "ambisonic":
            ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in files}
            amb = ambisonic_bformat_encode(
                sources_by_ev, ev_by_ev_lbl, task=task, budget_tokens=budget_tokens, blind=blind_mode
            )
            out_amb: dict[str, Any] = {
                "ok": True,
                "mode": "ambisonic",
                "task": task,
                "files": files,
                "budget_tokens": budget_tokens,
                **amb,
            }
            if lambdaphone_meta is not None:
                out_amb["lambdaphone"] = lambdaphone_meta
            return _scrub_early_blind(out_amb)

        # Ch. 8 Channel Vocoder + Ch. 5 Ring-Mod Diff mode: paths[0] modulates paths[1:] (or task modulates paths[0])
        if packet_mode == "vocoder":
            if len(files) >= 2:
                mod_lbl = files[0]
                mod_ev_lbl = event_labels[mod_lbl]
                mod_txt = sources_by_canonical[mod_lbl]
                mod_evs = events_by_canonical[mod_lbl]
                carr_sources = {event_labels[lbl]: sources_by_canonical[lbl] for lbl in files[1:]}
                carr_evs = [ev for lbl in files[1:] for ev in events_by_canonical[lbl]]
            else:
                mod_ev_lbl = "task_envelope"
                mod_txt = task
                mod_evs = []
                carr_sources = dict(sources_by_ev)
                carr_evs = list(all_events)
            voc = vocoder_cross_synth(
                mod_ev_lbl,
                mod_txt,
                mod_evs,
                carr_sources,
                carr_evs,
                task=task,
                budget_tokens=budget_tokens,
                blind=blind_mode,
            )
            out_voc: dict[str, Any] = {
                "ok": True,
                "mode": "vocoder",
                "task": task,
                "files": files,
                "budget_tokens": budget_tokens,
                **voc,
            }
            if lambdaphone_meta is not None:
                out_voc["lambdaphone"] = lambdaphone_meta
            return _scrub_early_blind(out_voc)

        per_file_raw_tok = {lbl: estimate_tokens(sources_by_canonical[lbl]) for lbl in files}
        raw_total = sum(per_file_raw_tok.values())
        display_files = [event_labels[lbl] for lbl in files]
        blind_file_map_pkt = (
            {f"@F{i}": event_labels[lbl] for i, lbl in enumerate(files)} if blind_mode else {}
        )

        focus_hdr = ""
        if lambdaphone_meta is not None and lambdaphone_meta["scanned_files"] > lambdaphone_meta["selected_files"]:
            ch_s = "+".join(lambdaphone_meta["channels"]) or "fallback"
            focus_hdr = (
                f"# focus: N-Lambdaphone {lambdaphone_meta['selected_files']}/"
                f"{lambdaphone_meta['scanned_files']} files ({ch_s})\n"
            )
        if blind_mode:
            blind_hdr_files = ", ".join(
                f"@F{i} ({Path(event_labels[lbl]).suffix.lower() or 'text'})" for i, lbl in enumerate(files)
            )
            header = f"# PRISM PACKET (BLIND)\n{focus_hdr}# files ({len(files)}): {blind_hdr_files}\n"
        else:
            header = f"# PRISM PACKET | task: {task[:200]}\n{focus_hdr}# files ({len(files)}): {', '.join(display_files)}\n"
        # Reserve tokens for packet header + explicit footer
        overhead_reserve = estimate_tokens(header) + 52
        body_budget = max(64, budget_tokens - overhead_reserve)

        # Single small file (<= floor, fits budget) stays dry at unity gain;
        # multi-file batches always engage shared-bus task-sidechain ducking (prism_packet always has a task).
        passthrough_files: list[str] = []
        passthrough_blocks: list[str] = []
        skeleton_files: list[str] = []
        allow_auto_passthrough = (not blind_mode) and (not raw_keys) and (len(files) == 1) and (passthrough_floor > 0)

        if allow_auto_passthrough:
            cand_pt_files: list[str] = []
            cand_pt_blocks: list[str] = []
            for lbl in files:
                text = sources_by_canonical[lbl]
                ev_lbl = event_labels[lbl]
                ftok = per_file_raw_tok[lbl]
                fevs = events_by_canonical[lbl]
                is_small = ftok <= passthrough_floor
                is_truncated_tsx = Path(lbl).suffix.lower() in _JSX_SUFFIXES and _has_truncated_tsx_span(fevs, text)
                if is_small or is_truncated_tsx:
                    why = "tsx truncation guard" if (is_truncated_tsx and not is_small) else f"<= {passthrough_floor:,} floor"
                    cand_pt_files.append(lbl)
                    cand_pt_blocks.append(_format_raw_passthrough(ev_lbl, text, ftok, passthrough_floor, reason=why))
                else:
                    skeleton_files.append(lbl)

            pt_tok = estimate_tokens("\n\n".join(cand_pt_blocks)) if cand_pt_blocks else 0
            min_skel_room = 96 if skeleton_files else 0
            if cand_pt_files and pt_tok + min_skel_room <= body_budget:
                passthrough_files = cand_pt_files
                passthrough_blocks = cand_pt_blocks
            else:
                skeleton_files = list(files)
        else:
            skeleton_files = list(files)

        skel_events: list[SkeletonEvent] = [ev for lbl in skeleton_files for ev in events_by_canonical[lbl]]
        skel_sources: dict[str, str] = {event_labels[lbl]: sources_by_canonical[lbl] for lbl in skeleton_files}

        # Minimum budget check: refuse cleanly if budget_tokens cannot fit even 1 signature per file
        files_with_events = [lbl for lbl in skeleton_files if events_by_canonical[lbl]]
        if files_with_events:
            one_per_file: list[CompressedEvent] = []
            for lbl in files_with_events:
                shortest_ev = min(events_by_canonical[lbl], key=lambda e: e.stub_tokens)
                one_per_file.append(CompressedEvent(shortest_ev, "stub", shortest_ev.stub_tokens, "min_check"))
            min_comp = CompressedSkeleton(
                events=tuple(one_per_file),
                raw_total_tokens=raw_total,
                compressed_total_tokens=sum(ce.tokens_used for ce in one_per_file),
                compression_ratio=1.0,
                per_band_raw={},
                per_band_compressed={},
                sidechain_active=False,
            )
            min_skel_tok = estimate_tokens(
                render_skeleton(
                    min_comp,
                    skel_sources,
                    blind=blind_mode,
                    blind_path_order=display_files if blind_mode else None,
                )
            )
            pt_reserve = (estimate_tokens("\n\n".join(passthrough_blocks)) + 4) if passthrough_blocks else 0
            min_budget_needed = estimate_tokens(header) + 40 + pt_reserve + min_skel_tok
            if min_budget_needed > budget_tokens:
                return {
                    "ok": False,
                    "error": (
                        f"budget_tokens ({budget_tokens:,}) is too small to fit even 1 signature per file "
                        f"(need >= {min_budget_needed:,} tokens across {len(files_with_events)} files). "
                        "Increase budget_tokens or pass fewer paths."
                    ),
                    "min_budget_tokens": min_budget_needed,
                    "files": files,
                    "budget_tokens": budget_tokens,
                }

        resolved_keys, _, _ = _resolve_event_ids(raw_keys, skel_events) if raw_keys and skel_events else ([], [], {})
        fm_ids, fm_signals = extract_fm_modulator(task, skel_events) if skel_events else ([], [])
        effective_keys = list(dict.fromkeys([*resolved_keys, *fm_ids]))

        omitted_ids: list[str] = []
        truncated = False
        included_ids: list[str] = []
        shared_bus_active = False
        synergy_summary_pkt: dict[str, Any] | None = None
        halo_counts: dict[str, Any] = {"hop0": 0, "hop1": 0, "hop2": 0, "promoted_hop1": 0, "duck_gain": 1.0}
        deess_info: dict[str, Any] = {"deessed_events": 0, "gated_events": 0, "tokens_saved": 0}
        unmask_info: dict[str, Any] = {"notched_events": 0, "colliding_bands": [], "tokens_unmasked": 0}
        aa_info: dict[str, Any] = {"oversampled": 0, "oversampled_ids": [], "nyquist_hotspots": [], "max_slew_rate": 0.0}
        final_rad_receipt: list[dict[str, Any]] = []
        imd_info: dict[str, Any] = {"imd_risk": 0.0, "severity": "none", "non_harmonic_pairs": []}
        gd_meta: dict[str, Any] | None = None
        thermo_meta: dict[str, Any] | None = None
        isomers_meta: dict[str, Any] | None = None
        kinetics_meta: dict[str, Any] | None = None
        stoich_meta: dict[str, Any] | None = None
        psycho_meta: dict[str, Any] | None = None
        sk_info: dict[str, Any] = {"active": False, "gain_reduction_db": 0.0, "demoted_events": 0, "parallel_boosted": 0}
        demand_info: dict[str, Any] | None = None
        gut_info: dict[str, Any] | None = None
        node_delta_info: dict[str, Any] | None = None
        frame_stats: dict[str, Any] | None = None
        token_ledger: dict[str, Any] | None = None
        cost_passthrough_info: dict[str, Any] | None = None
        if len(files) == 1 and events_by_canonical[files[0]]:
            _single_skel_est = sum(ev.stub_tokens for ev in events_by_canonical[files[0]])
            _prefer_raw, _cost_meta = should_passthrough_cost_based(raw_total, _single_skel_est)
            cost_passthrough_info = {"prefer_raw": _prefer_raw, **_cost_meta}
        req_preset = str(arguments.get("preset", "") or "").strip().upper()
        compact_response = bool(arguments.get("compact", False))
        pkt_cache_key = (
            tuple((fp.label, fp.sha256) for fp in fingerprints),
            task,
            tuple(raw_keys),
            passthrough_floor,
            include_event_ids,
            position_independent,
            blind_mode,
            req_preset,
            bool(arguments.get("gut_feeling", True)),
            arguments.get("collapse_gaps"),
            compact_response,
            raw_focus_top_k,
            lambdaphone_meta["scanned_files"] if lambdaphone_meta is not None else 0,
        )
        # OpenCV ocl.cpp bounded-slack best-fit packet reuse (<=12.5% oversize slack or exact hit)
        cache_hit, cached_res, cache_meta = self._packet_cache.get(pkt_cache_key, budget_tokens)
        if cache_hit and isinstance(cached_res, dict):
            out_cached = {**cached_res, "packet_cache": cache_meta}
            old_budget = cached_res.get("budget_tokens")
            if isinstance(old_budget, int) and old_budget != budget_tokens:
                out_cached["budget_tokens"] = budget_tokens
                pkt_txt = out_cached.get("packet")
                if isinstance(pkt_txt, str):
                    out_cached["packet"] = pkt_txt.replace(
                        f"| budget={old_budget:,} tok", f"| budget={budget_tokens:,} tok"
                    )
                    out_cached["packet_tokens"] = estimate_tokens(out_cached["packet"])
            if skel_events:
                curr_nids, _ = compute_node_ids(skel_events, skel_sources)
                skel_path_prefixes = tuple(f"{p}::" for p in skel_sources)
                with self._lock:
                    prev_sub = {
                        k: v
                        for k, v in self._last_node_ids.items()
                        if k.startswith(skel_path_prefixes) or k in curr_nids
                    }
                    if prev_sub:
                        out_cached["node_delta"] = diff_node_states(prev_sub, curr_nids).to_dict()
                    else:
                        out_cached.pop("node_delta", None)
                    for k in list(prev_sub):
                        if k not in curr_nids:
                            self._last_node_ids.pop(k, None)
                    self._last_node_ids.update(curr_nids)
            return out_cached

        if req_preset in KNOB_PRESETS:
            preset_name, preset_cfg = req_preset, dict(KNOB_PRESETS[req_preset])
        else:
            preset_name, preset_cfg = select_knob_preset(raw_total)
        pt_text = "\n\n".join(passthrough_blocks) if passthrough_blocks else ""

        if skel_events:
            pt_tok = estimate_tokens(pt_text) + 4 if pt_text else 0
            skel_body_budget = max(64, body_budget - pt_tok)
            multi_file_bus_duck = (len(skeleton_files) > 1) and (len({ev.path for ev in skel_events}) > 1)

            # Precompute intra-slice call graph ONCE (directed caller->callee + symmetric 1-hop)
            directed_call_edges = extract_call_edges(skel_events, skel_sources, directed=True)
            _undir_edges: dict[str, set[str]] = {}
            for _src_id, _dst_ids in directed_call_edges.items():
                _undir_edges.setdefault(_src_id, set()).update(_dst_ids)
                for _dst_id in _dst_ids:
                    _undir_edges.setdefault(_dst_id, set()).add(_src_id)
            shared_call_edges = {k: tuple(sorted(v)) for k, v in _undir_edges.items() if v}

            # [0] Mesa NIR + GEGL + Blender Backward Demand Pass (eliminates dead A<->B mutual cycles)
            demand_res = backward_demand_pass(
                skel_events,
                skel_sources,
                anchor_ids=effective_keys,
                task=task,
                call_edges=shared_call_edges,
            )
            demand_info = demand_res.to_dict()

            # [1] Primary Routing: Shared Bus Multiband + Hermitian Synergy Fuse/Duck (Ch. 12 Fig. 12.13)
            comp = _compress_with_shared_bus(
                skel_events,
                skel_sources,
                explicit_keys=effective_keys,
                task=task,
                enable_bus_task_ducking=multi_file_bus_duck,
                call_edges=shared_call_edges,
            )
            if multi_file_bus_duck:
                comp, synergy_summary_pkt = _apply_synergy_bus(
                    comp,
                    skel_events,
                    skel_sources,
                    task=task,
                    explicit_keys=effective_keys,
                )
            anchor_p = synergy_summary_pkt["anchor"] if synergy_summary_pkt else (event_labels[skeleton_files[0]] if skeleton_files else "")
            fused_p = [r["file"] for r in synergy_summary_pkt["fused_primes"]] if synergy_summary_pkt else []

            # [2] Chain C Step 1 — Pre-Compression Gate & Split-Band De-Esser FIRST (Reiss & McPherson Ch. 12 p. 293)
            comp, gated_ids, deess_info = apply_split_band_deesser(
                comp,
                skel_body_budget,
                task=task,
                addr_floor_cap_ratio=float(preset_cfg["addr_floor_cap_ratio"]),
                addr_floor_cap_min=int(preset_cfg["addr_floor_cap_min"]),
            )

            # [3] Chain C Step 2 — Lookahead Soft-Knee Compressor with S/M/L full-promote cap + OpenMC 5% hysteresis
            if multi_file_bus_duck or comp.compressed_total_tokens > skel_body_budget:
                comp, sk_info = apply_lookahead_soft_knee(
                    comp,
                    skel_body_budget,
                    task=task,
                    full_promote_raw_cap=int(preset_cfg["full_promote_raw_cap"]),
                    hysteresis_margin=0.05,
                )

            # [4] Chain C Step 3 — Cross-Adaptive Dynamic Unmasking EQ with S/M/L collision floor
            if multi_file_bus_duck:
                comp, unmask_info = apply_cross_adaptive_unmask(
                    comp,
                    anchor_path=anchor_p,
                    task=task,
                    collision_floor_tokens=int(preset_cfg["collision_floor_tokens"]),
                )

            # [5] Chain C Step 4 — Anti-Alias Slew Oversampling AFTER Gate/Soft-Knee/Unmask (protects Nyquist invariants!)
            aa_min_h = int(preset_cfg["aa_min_headroom"])
            aa_headroom = max(aa_min_h, skel_body_budget - comp.compressed_total_tokens) if skel_body_budget >= 320 else 0
            if aa_headroom > 0:
                comp, aa_info = apply_anti_alias_oversample(
                    comp,
                    skel_sources,
                    task=task,
                    headroom_tokens=aa_headroom,
                )

            # [5b] Bio Stop-Brake Survival Gate ("Moderna Trap" Guard): pin compact brake-heavy spans within headroom
            stop_brake_info: dict[str, Any] | None = None
            from prism.bio_primitives import apply_stop_brake_pinning

            sb_headroom = max(0, skel_body_budget - comp.compressed_total_tokens)
            comp, stop_brake_info = apply_stop_brake_pinning(
                comp,
                skel_sources,
                max_pins=3,
                max_pin_tokens=200,
                headroom_tokens=sb_headroom,
            )

            shared_bus_active = comp.sidechain_active and multi_file_bus_duck

            # [6] Final Budget Ceiling Limiter — hold back S/M/L reverb reserve so Halo isn't starved to 0!
            reverb_reserve = int(skel_body_budget * float(preset_cfg["reverb_reserve_ratio"])) if skel_body_budget >= 400 else 0
            limiter_budget = max(64, skel_body_budget - reverb_reserve)
            comp, demote_omitted, demote_trunc = _demote_compressed_to_budget(
                comp,
                skel_sources,
                limiter_budget,
                task=task,
                preserve_per_file=True,
                blind=blind_mode,
                blind_path_order=display_files if blind_mode else None,
            )
            omitted_ids = [*gated_ids, *demote_omitted]
            truncated = bool(gated_ids) or demote_trunc

            # [7] Pure Data `switch~`/`bang` Gut Feeling + Ducked 2-Hop Reverb Halo AT END of chain
            full_ids_now = [ce.event.event_id for ce in comp.events if ce.mode == "full"]
            gut_enabled = bool(arguments.get("gut_feeling", True))
            gut_res = evaluate_gut_feeling(
                skel_events,
                skel_sources,
                full_ids=full_ids_now,
                elided_ids=omitted_ids,
                call_edges=shared_call_edges,
                enabled=gut_enabled,
            )
            gut_info = gut_res.to_dict()
            seed_ids = list(effective_keys) if effective_keys else full_ids_now[:4]
            if not seed_ids:
                seed_ids = [ce.event.event_id for ce in comp.events if ce.mode == "stub"][:4]
            if seed_ids:
                direct_tok = estimate_tokens(
                    render_skeleton(
                        comp,
                        skel_sources,
                        blind=blind_mode,
                        blind_path_order=display_files if blind_mode else None,
                    )
                )
                reverb_headroom = max(0, skel_body_budget - direct_tok)
                direct_level = direct_tok / max(1.0, float(skel_body_budget))
                duck_gain = max(0.0, 1.0 - (direct_level / 0.95) ** 2)
                reverb_cap = int(reverb_headroom * min(1.0, 0.30 + 0.70 * duck_gain)) if reverb_headroom > 0 else 0
                comp, halo_counts = apply_reverb_halo(
                    comp,
                    skel_events,
                    skel_sources,
                    seed_ids=seed_ids,
                    max_added_tokens=reverb_cap,
                    duck_gain=duck_gain,
                    call_edges=shared_call_edges,
                )

            # [8] Anti-starvation floor (Blender conservative fallback / NIR assert_not_starved):
            # If the budget limiter demoted every event to `addr`, promote top task-ranked events
            # to `stub`/`full` within budget so we NEVER emit a signature-free all-gap packet!
            if comp.events and not any(ce.mode in ("full", "stub") for ce in comp.events):
                ce_list = list(comp.events)
                rel_scores = score_task_relevance([ce.event for ce in ce_list], task, include_path_terms=True) if task.strip() else [0.0] * len(ce_list)
                order_idx = sorted(
                    range(len(ce_list)),
                    key=lambda idx: (-rel_scores[idx], ce_list[idx].event.stub_tokens),
                )
                used_tok = sum(ce.tokens_used for ce in ce_list)
                promoted_n = 0
                for idx in order_idx:
                    ev = ce_list[idx].event
                    if promoted_n < 2 and ev.raw_tokens <= int(preset_cfg["full_promote_raw_cap"]) and (used_tok - ce_list[idx].tokens_used + ev.full_tokens) <= skel_body_budget:
                        used_tok = used_tok - ce_list[idx].tokens_used + ev.full_tokens
                        ce_list[idx] = CompressedEvent(ev, "full", ev.full_tokens, "anti_starve_full")
                        promoted_n += 1
                    elif (used_tok - ce_list[idx].tokens_used + ev.stub_tokens) <= skel_body_budget:
                        used_tok = used_tok - ce_list[idx].tokens_used + ev.stub_tokens
                        ce_list[idx] = CompressedEvent(ev, "stub", ev.stub_tokens, "anti_starve_stub")
                        promoted_n += 1
                    if promoted_n >= 8:
                        break
                if promoted_n > 0:
                    comp = CompressedSkeleton(
                        events=tuple(ce_list),
                        raw_total_tokens=comp.raw_total_tokens,
                        compressed_total_tokens=used_tok,
                        compression_ratio=round(comp.raw_total_tokens / max(1, used_tok), 2),
                        per_band_raw=comp.per_band_raw,
                        per_band_compressed=comp.per_band_compressed,
                        sidechain_active=comp.sidechain_active,
                    )

            # [8b] Anchor Full-Body Guarantee: on large C/C++ corpora (L preset), ensure at least
            # 1-2 top task-matched functions fit as `full` when headroom permits (eliminates Full=0 blind spots).
            if comp.events and not any(ce.mode == "full" for ce in comp.events) and skel_body_budget >= 400:
                ce_list_f = list(comp.events)
                rel_f = score_task_relevance([ce.event for ce in ce_list_f], task, include_path_terms=True) if task.strip() else [0.0] * len(ce_list_f)
                eff_set = set(effective_keys)
                max_anchor_raw = min(380, max(int(preset_cfg["full_promote_raw_cap"]), skel_body_budget // 4))
                cand_f = [
                    idx for idx, ce in enumerate(ce_list_f)
                    if ce.event.kind in ("func", "method")
                    and ce.event.raw_tokens <= max_anchor_raw
                    and (ce.event.event_id in eff_set or rel_f[idx] > 0.0)
                ]
                cand_f.sort(key=lambda idx: (-(1 if ce_list_f[idx].event.event_id in eff_set else 0), -rel_f[idx], ce_list_f[idx].event.raw_tokens))
                used_f = estimate_tokens(
                    render_skeleton(
                        comp,
                        skel_sources,
                        position_independent=position_independent,
                        blind=blind_mode,
                        blind_path_order=display_files if blind_mode else None,
                    )
                )
                promoted_f = 0
                for idx in cand_f:
                    ev = ce_list_f[idx].event
                    delta_f = max(0, ev.full_tokens - ce_list_f[idx].tokens_used)
                    if used_f + delta_f <= skel_body_budget:
                        used_f += delta_f
                        ce_list_f[idx] = CompressedEvent(ev, "full", ev.full_tokens, "anchor_full_floor")
                        promoted_f += 1
                    if promoted_f >= 2:
                        break
                if promoted_f > 0:
                    comp_tok_f = sum(ce.tokens_used for ce in ce_list_f)
                    comp = CompressedSkeleton(
                        events=tuple(ce_list_f),
                        raw_total_tokens=comp.raw_total_tokens,
                        compressed_total_tokens=comp_tok_f,
                        compression_ratio=round(comp.raw_total_tokens / max(1, comp_tok_f), 2),
                        per_band_raw=comp.per_band_raw,
                        per_band_compressed=comp.per_band_compressed,
                        sidechain_active=comp.sidechain_active,
                    )

            if not compact_response:
                # Budget cuts and floor promotions can change the anti-alias receipt.
                final_modes = dict.fromkeys(omitted_ids, "omitted")
                final_modes.update((ce.event.event_id, ce.mode) for ce in comp.events)
                emitters = []
                for ev in skel_events:
                    event_mode = final_modes.get(ev.event_id)
                    if event_mode is None or event_mode == "full":
                        continue
                    rad = measure_event_radiation(ev, skel_sources.get(ev.path, ""))
                    if rad.emits_radiation:
                        emitters.append((ev.event_id, event_mode, rad))
                emitters.sort(key=lambda item: (-item[2].gamma, -item[2].beta, item[0]))
                final_rad_receipt = [
                    {"event_id": eid, "mode": event_mode, "tier": rad.tier, "badges": list(rad.badges)}
                    for eid, event_mode, rad in emitters[:8]
                ]

            # [9] Ch. 4 All-Pass Phaser + Tracktion `nodeID` state delta + Audacity `FrameStats`
            comp = phaser_order_events(
                comp, anchor_path=anchor_p, fused_files=fused_p, call_edges=directed_call_edges
            )
            gd = measure_group_delay(
                [ce.event.event_id for ce in comp.events],
                directed_call_edges,
                token_weights={ce.event.event_id: ce.tokens_used for ce in comp.events},
            )
            if gd.edge_count > 0:
                gd_meta = {
                    "edges": gd.edge_count,
                    "inversion_rate": gd.inversion_rate,
                    "dispersion": gd.dispersion_score,
                }
            if not compact_response:
                le = measure_landauer_erasure(skel_events, comp.events, skel_sources)
                if le.total_events > 0:
                    thermo_meta = {
                        "retained_bits_pct": le.retained_bits_pct,
                        "erasure_ratio": le.erasure_ratio,
                        "mean_entropy_bits": le.mean_entropy_bits,
                    }
                try:
                    iso_rep = detect_structural_isomers(skel_events, skel_sources, min_ops=6, top_k=6)
                    if (
                        iso_rep.clone_group_count
                        or iso_rep.isomer_group_count
                        or iso_rep.chiral_inversion_count
                    ):
                        isomers_meta = {
                            "clone_groups": iso_rep.clone_group_count,
                            "clone_members": iso_rep.clone_member_count,
                            "isomer_groups": iso_rep.isomer_group_count,
                            "chiral_inversions": iso_rep.chiral_inversion_count,
                        }
                except Exception:
                    isomers_meta = None
                if directed_call_edges and len(directed_call_edges) <= 256:
                    try:
                        kin = analyze_catalysis_and_bottlenecks(directed_call_edges, top_k=4)
                        seed = kin.catalysts[0].node if kin.catalysts else next(iter(directed_call_edges))
                        imp = compute_impulse_response(directed_call_edges, [seed], gain=0.85, steps=24, top_k=4)
                        kinetics_meta = {
                            "bibo_stable": imp.bibo_stable,
                            "peak_gain": imp.peak_gain,
                            "t60_hops": imp.t60_hops,
                            "top_catalyst_betweenness": round(kin.top_catalyst_betweenness, 6),
                        }
                    except Exception:
                        kinetics_meta = None
                if sources_by_canonical and len(sources_by_canonical) <= 64:
                    try:
                        from prism.stoich import audit_resource_stoichiometry

                        st_audit = audit_resource_stoichiometry(sources_by_canonical)
                        if st_audit.functions_with_ops > 0:
                            stoich_meta = {
                                "balance_ratio": st_audit.stoichiometry.balance_ratio,
                                "conserved_moieties": len(st_audit.stoichiometry.conservation_laws),
                                "unbalanced_species": len(st_audit.unbalanced_species),
                                "rank": st_audit.stoichiometry.rank,
                            }
                    except Exception:
                        stoich_meta = None
                if files:
                    try:
                        from prism.psycho import (
                            analyze_loudness_dynamics,
                            analyze_psychoacoustic_masking,
                            compute_fisher_rao_distance,  # noqa: F401  (imported for API parity; scalar fx only)
                        )

                        ps_band_tokens: dict[str, int] = {}
                        for ps_lbl in files:
                            ps_band = infer_se_band(event_labels[ps_lbl])
                            ps_band_tokens[ps_band] = ps_band_tokens.get(ps_band, 0) + estimate_tokens(
                                sources_by_canonical[ps_lbl]
                            )
                        ps_symbol_tokens = {ev.event_id: max(1, int(ev.raw_tokens or 0)) for ev in all_events}
                        mask_rep = analyze_psychoacoustic_masking(ps_band_tokens)
                        if mask_rep.active_band_count > 0:
                            loud_rep = analyze_loudness_dynamics(ps_symbol_tokens)
                            psycho_meta = {
                                "masked_bands": len(mask_rep.masked_bands),
                                "min_smr_db": mask_rep.min_smr_db,
                                "crest_factor_db": loud_rep.crest_factor_db,
                                "regime": loud_rep.regime,
                            }
                    except Exception:
                        psycho_meta = None
            if multi_file_bus_duck:
                active_evs = [ce.event for ce in comp.events if ce.mode in ("full", "stub")]
                imd_info = measure_imd_crosstalk(active_evs, skel_sources)

            # Tracktion `nodeID` delta against previous packet reads in this server (file-scoped so removals appear!)
            curr_nids, _ = compute_node_ids(skel_events, skel_sources)
            skel_path_prefixes = tuple(f"{p}::" for p in skel_sources)
            with self._lock:
                prev_sub = {
                    k: v
                    for k, v in self._last_node_ids.items()
                    if k.startswith(skel_path_prefixes) or k in curr_nids
                }
                node_delta_info = diff_node_states(prev_sub, curr_nids).to_dict() if prev_sub else None
                for k in list(prev_sub):
                    if k not in curr_nids:
                        self._last_node_ids.pop(k, None)
                self._last_node_ids.update(curr_nids)

            # Audacity `FrameStats` (excludes unparsed 0-event files from effective ratio!)
            unparsed_tok = sum(
                per_file_raw_tok[lbl]
                for lbl in skeleton_files
                if not events_by_canonical[lbl]
            )
            parsed_ev_labels = [event_labels[lbl] for lbl in skeleton_files if events_by_canonical[lbl]]
            frame_stats = compute_frame_stats(
                comp,
                skel_sources,
                gated_count=len(gated_ids),
                unparsed_raw_tokens=unparsed_tok,
                parsed_paths=parsed_ev_labels,
                anchor_ids=effective_keys,
            )

            # SQL-Ledger zero-sum token ledger (every raw token accounted for: sum == 0)
            full_tok_sum = sum(ce.tokens_used for ce in comp.events if ce.mode == "full") + sum(
                per_file_raw_tok[lbl] for lbl in passthrough_files
            )
            stub_tok_sum = sum(ce.tokens_used for ce in comp.events if ce.mode == "stub")
            addr_tok_sum = sum(ce.tokens_used for ce in comp.events if ce.mode == "addr")
            token_ledger = compute_token_ledger(
                raw_total,
                full_tokens=full_tok_sum,
                stub_tokens=stub_tok_sum,
                addr_tokens=addr_tok_sum,
                unparsed_tokens=unparsed_tok,
            )

            # Render with libembroidery / Audacity `-N` jump-run gap collapse when truncated or M/L corpus
            # AND at least 1 stub/full event survives (never collapse an entire packet into gap markers).
            ev_by_skel_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in skeleton_files}
            has_visible_sig = (frame_stats["full_kept"] + frame_stats["stub_kept"]) > 0
            use_gap_collapse = bool(arguments.get("collapse_gaps", (truncated or preset_name in ("M", "L")) and has_visible_sig))
            skel_body = render_skeleton(
                comp,
                skel_sources,
                collapse_gaps=use_gap_collapse,
                all_events_by_path=ev_by_skel_lbl,
                position_independent=position_independent,
                blind=blind_mode,
                blind_path_order=display_files if blind_mode else None,
            ).rstrip("\n")
            body = f"{skel_body}\n\n{pt_text}" if pt_text else skel_body
            included_ids = [ce.event.event_id for ce in comp.events]
        elif pt_text:
            body = pt_text
            included_ids = [ev.event_id for ev in all_events]
            token_ledger = compute_token_ledger(
                raw_total,
                full_tokens=raw_total,
                stub_tokens=0,
                addr_tokens=0,
                unparsed_tokens=0,
            )
        else:
            body = "(No supported skeleton entries found in the provided files.)"
            # Honest all-unparsed FrameStats & SQL-Ledger: NEVER claim fake 386x on unparsed files!
            empty_comp = CompressedSkeleton(
                events=(),
                raw_total_tokens=raw_total,
                compressed_total_tokens=0,
                compression_ratio=0.0,
                per_band_raw={},
                per_band_compressed={},
                sidechain_active=False,
            )
            frame_stats = compute_frame_stats(
                empty_comp,
                skel_sources,
                gated_count=0,
                unparsed_raw_tokens=raw_total,
                parsed_paths=[],
                anchor_ids=effective_keys,
            )
            token_ledger = compute_token_ledger(
                raw_total,
                full_tokens=0,
                stub_tokens=0,
                addr_tokens=0,
                unparsed_tokens=raw_total,
            )

        # Final hard safety clip if a single huge pinned entry still pushed past budget
        max_body_chars = max(256, body_budget * 4)
        pre_clip_bytes = len(body.encode("utf-8"))
        if pre_clip_bytes > max_body_chars:
            lines_clipped: list[str] = []
            used_bytes = 0
            for ln in body.splitlines():
                ln_b = len(ln.encode("utf-8")) + 1
                if used_bytes + ln_b > max_body_chars - 32:
                    break
                lines_clipped.append(ln)
                used_bytes += ln_b
            body = "\n".join(lines_clipped) + "\n... [clipped to budget]"
            truncated = True
            if thermo_meta is not None and pre_clip_bytes > 0:
                clip_frac = min(1.0, max(0.0, used_bytes / pre_clip_bytes))
                adj_ret = round(thermo_meta["retained_bits_pct"] * clip_frac, 2)
                thermo_meta = {
                    "retained_bits_pct": adj_ret,
                    "erasure_ratio": round(max(0.0, min(1.0, 1.0 - adj_ret / 100.0)), 4),
                    "mean_entropy_bits": thermo_meta["mean_entropy_bits"],
                }

        all_unparsed = bool(raw_total > 0 and not skel_events and not pt_text)
        # Settle exact packet token count in the explicit truncation/ratio footer
        omitted_count = len(omitted_ids)
        pkt_tokens = estimate_tokens(header + "\n" + body) + 40
        packet = ""
        for _ in range(6):
            ratio = 0.0 if all_unparsed else (round(raw_total / max(1, pkt_tokens), 2) if raw_total else 1.0)
            savings_pct = 0.0 if all_unparsed else (round(100.0 * (1.0 - pkt_tokens / max(1, raw_total)), 1) if raw_total else 0.0)
            footer = (
                f"\n# PRISM PACKET FOOTER | raw={raw_total:,} tok -> packet={pkt_tokens:,} tok "
                f"({ratio:.2f}x, {savings_pct:.1f}% saved) | budget={budget_tokens:,} tok "
                f"| truncated={'yes' if truncated else 'no'} (omitted={omitted_count}) "
                f"| hydrate exact spans via prism_hydrate"
            )
            packet = f"{header}\n{body}\n{footer}\n"
            counted = estimate_tokens(packet)
            if counted == pkt_tokens:
                break
            pkt_tokens = counted

        ratio = 0.0 if all_unparsed else (round(raw_total / max(1, pkt_tokens), 2) if raw_total else 1.0)
        savings_pct = 0.0 if all_unparsed else (round(100.0 * (1.0 - pkt_tokens / max(1, raw_total)), 1) if raw_total else 0.0)
        mode = "unparsed" if all_unparsed else ("raw_passthrough" if (passthrough_files and not skeleton_files) else ("mixed" if passthrough_files else "skeleton"))
        result: dict[str, Any] = {
            "ok": True,
            "mode": mode,
            "preset": preset_name,
            "task": task,
            "files": files,
            "raw_passthrough_files": passthrough_files,
            "raw_tokens": raw_total,
            "packet_tokens": pkt_tokens,
            "budget_tokens": budget_tokens,
            "compression_ratio": ratio,
            "savings_pct": savings_pct,
            "shared_bus_active": shared_bus_active,
            "truncated": truncated,
            "included_events": len(included_ids),
            "omitted_events": omitted_count,
            "omitted_event_ids": omitted_ids[:50],
            "packet": packet,
        }
        if compact_response:
            out_cmp: dict[str, Any] = {
                "ok": True,
                "mode": mode,
                "raw_tokens": raw_total,
                "packet_tokens": pkt_tokens,
                "budget_tokens": budget_tokens,
                "compression_ratio": ratio,
                "savings_pct": savings_pct,
                "truncated": truncated,
                "omitted_events": omitted_count,
                "packet": packet,
            }
            if blind_mode:
                out_cmp["blind"] = True
                out_cmp["blind_file_map"] = blind_file_map_pkt
            return out_cmp
        if blind_mode:
            result["blind"] = True
            result["blind_file_map"] = blind_file_map_pkt
            # Scrub real file paths and symbol names from all packet metadata in blind mode!
            _rev_blind = {real_p: alias for alias, real_p in (blind_file_map_pkt or {}).items()}
            _ev_by_id = {ev.event_id: ev for ev in skel_events}

            def _blind_eid(eid: str) -> str:
                ev_obj = _ev_by_id.get(eid)
                if ev_obj is not None:
                    alias = _rev_blind.get(ev_obj.path, "@F?")
                    return f"{alias}:L{ev_obj.start_line}-L{ev_obj.end_line}"
                if "::" in eid:
                    p_part, _ = eid.split("::", 1)
                    return f"{_rev_blind.get(p_part, '@F?')}:L?"
                return _rev_blind.get(eid, "@F?")

            result["files"] = [_rev_blind.get(p, "@F?") for p in result["files"]]
            result["omitted_event_ids"] = [_blind_eid(eid) for eid in result["omitted_event_ids"]]
            if synergy_summary_pkt is not None:
                synergy_summary_pkt = dict(synergy_summary_pkt)
                if "anchor" in synergy_summary_pkt:
                    synergy_summary_pkt["anchor"] = _rev_blind.get(str(synergy_summary_pkt["anchor"]), "@F?")
                for _skey in ("fused_primes", "ducked_orthogonal", "neutral"):
                    if isinstance(synergy_summary_pkt.get(_skey), list):
                        synergy_summary_pkt[_skey] = [
                            {**row, "file": _rev_blind.get(str(row["file"]), "@F?")} if isinstance(row, dict) and "file" in row else row
                            for row in synergy_summary_pkt[_skey]
                        ]
            if sk_info and isinstance(sk_info.get("per_file_gr_db"), dict):
                sk_info = dict(sk_info)
                sk_info["per_file_gr_db"] = {
                    _rev_blind.get(str(k), "@F?"): v for k, v in sk_info["per_file_gr_db"].items()
                }
            if final_rad_receipt:
                final_rad_receipt = [
                    {**row, "event_id": _blind_eid(str(row["event_id"]))}
                    for row in final_rad_receipt
                ]
            if aa_info:
                aa_info = dict(aa_info)
                if "oversampled_ids" in aa_info:
                    aa_info["oversampled_ids"] = [_blind_eid(str(x)) for x in aa_info["oversampled_ids"]]
                if "nyquist_hotspots" in aa_info:
                    aa_info["nyquist_hotspots"] = [
                        {**h, "event_id": _blind_eid(str(h["event_id"]))}
                        for h in aa_info["nyquist_hotspots"]
                    ]
                if "radiation_receipt" in aa_info:
                    aa_info["radiation_receipt"] = [
                        {**r, "event_id": _blind_eid(str(r["event_id"]))}
                        for r in aa_info["radiation_receipt"]
                    ]
            if imd_info and imd_info.get("non_harmonic_pairs"):
                imd_info = dict(imd_info)
                imd_info["non_harmonic_pairs"] = [
                    {**p, "a": _blind_eid(str(p["a"])), "b": _blind_eid(str(p["b"]))}
                    for p in imd_info["non_harmonic_pairs"]
                ]
            if gut_info is not None and isinstance(gut_info.get("closure_ids"), list):
                gut_info = dict(gut_info)
                gut_info["closure_ids"] = [_blind_eid(str(x)) for x in gut_info["closure_ids"]]
            if demand_info is not None and isinstance(demand_info.get("missing_anchors"), list):
                demand_info = dict(demand_info)
                demand_info["missing_anchors"] = [_blind_eid(str(x)) for x in demand_info["missing_anchors"]]
            if node_delta_info is not None:
                node_delta_info = dict(node_delta_info)
                for _nk in ("changed_ids", "added_ids", "removed_ids"):
                    if isinstance(node_delta_info.get(_nk), list):
                        node_delta_info[_nk] = [_blind_eid(str(x)) for x in node_delta_info[_nk]]
            if "stop_brake_info" in locals() and stop_brake_info is not None:
                stop_brake_info = dict(stop_brake_info)
                if isinstance(stop_brake_info.get("pinned_events"), list):
                    stop_brake_info["pinned_events"] = [
                        _blind_eid(str(x)) for x in stop_brake_info["pinned_events"]
                    ]
                if isinstance(stop_brake_info.get("dropped_brake_snippets"), list):
                    stop_brake_info["dropped_brake_snippets"] = [
                        {
                            "event_id": _blind_eid(str(row.get("event_id", ""))),
                            "line": row.get("line", 0),
                        }
                        for row in stop_brake_info["dropped_brake_snippets"]
                        if isinstance(row, dict)
                    ]
            if include_event_ids:
                included_ids = [_blind_eid(eid) for eid in included_ids]
        if frame_stats is not None:
            result["frame_stats"] = frame_stats
        if token_ledger is not None:
            result["token_ledger"] = token_ledger
        if cost_passthrough_info is not None:
            result["cost_passthrough"] = cost_passthrough_info
        if position_independent:
            result["position_independent"] = True
        if lambdaphone_meta is not None:
            result["lambdaphone"] = lambdaphone_meta
        if demand_info is not None:
            result["demand"] = demand_info
        if gut_info is not None:
            result["gut_feeling"] = gut_info
        if final_rad_receipt:
            result["radiation_receipt"] = final_rad_receipt
        if node_delta_info is not None:
            result["node_delta"] = node_delta_info
        if "stop_brake_info" in locals() and stop_brake_info is not None and stop_brake_info.get("raw_brakes", 0) > 0:
            result["stop_brake_gate"] = stop_brake_info
        if len(omitted_ids) > 50:
            result["omitted_event_ids_truncated"] = True
        if synergy_summary_pkt is not None:
            result["synergy"] = synergy_summary_pkt
        if (
            fm_signals
            or halo_counts["hop1"]
            or halo_counts["hop2"]
            or deess_info["deessed_events"]
            or deess_info["gated_events"]
            or unmask_info["notched_events"]
            or aa_info["oversampled"]
            or aa_info.get("radiation_receipt")
            or imd_info["non_harmonic_pairs"]
            or sk_info["active"]
            or gd_meta is not None
            or (thermo_meta is not None and thermo_meta["erasure_ratio"] > 0.0)
            or isomers_meta is not None
            or (
                kinetics_meta is not None
                and (not kinetics_meta["bibo_stable"] or kinetics_meta["top_catalyst_betweenness"] > 0.0)
            )
            or stoich_meta is not None
            or psycho_meta is not None
        ):
            fx_meta: dict[str, Any] = {
                "fm_signals": fm_signals,
                "reverb_halo": halo_counts,
                "phaser_ordered": True,
            }
            if deess_info["deessed_events"] or deess_info["gated_events"]:
                fx_meta["deesser_gate"] = deess_info
            if unmask_info["notched_events"]:
                fx_meta["unmask"] = unmask_info
            if aa_info["oversampled"] or aa_info["nyquist_hotspots"] or aa_info.get("radiation_receipt"):
                fx_meta["anti_alias"] = aa_info
            if imd_info["non_harmonic_pairs"]:
                fx_meta["imd_crosstalk"] = imd_info
            if sk_info["active"]:
                fx_meta["soft_knee"] = sk_info
            if gd_meta is not None:
                fx_meta["group_delay"] = gd_meta
            if thermo_meta is not None:
                fx_meta["thermo"] = thermo_meta
            if isomers_meta is not None:
                fx_meta["isomers"] = isomers_meta
            if kinetics_meta is not None:
                fx_meta["kinetics"] = kinetics_meta
            if stoich_meta is not None:
                fx_meta["stoich"] = stoich_meta
            if psycho_meta is not None:
                fx_meta["psycho"] = psycho_meta
            result["fx"] = fx_meta
        if include_event_ids:
            result["event_ids"] = included_ids
        if mode != "raw_passthrough":
            safeguard = _jsx_or_low_ratio_note([event_labels[lbl] for lbl in skeleton_files], ratio)
            if safeguard:
                result["note"] = safeguard
        self._packet_cache.put(pkt_cache_key, budget_tokens, pkt_tokens, dict(result))
        return result

    # -----------------------------------------------------------------------
    # Tool 6: prism_log (Bash / Test-Runner / Compiler / Diff Compressor)
    # -----------------------------------------------------------------------

    def tool_prism_log(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_text = arguments.get("text")
        raw_path = arguments.get("path")
        if raw_text is not None and raw_path is not None:
            raise ValueError("Provide either 'text' or 'path', not both.")
        if raw_text is None and raw_path is None:
            raise ValueError("Provide either 'text' (raw stdout/stderr) or 'path' (log file in roots).")

        kind = arguments.get("kind", "auto")
        if not isinstance(kind, str) or kind not in ("auto", "pytest", "compiler", "diff", "bash"):
            raise ValueError("'kind' must be one of: auto, pytest, compiler, diff, bash.")

        max_tokens = arguments.get("max_tokens", 1200)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 64 or max_tokens > MAX_BUDGET_TOKENS:
            raise ValueError(f"'max_tokens' must be an integer between 64 and {MAX_BUDGET_TOKENS}.")

        source_label: str | None = None
        if raw_path is not None:
            label, _, text, _, _ = self._read_safe_file_meta(raw_path)
            source_label = label
        else:
            if not isinstance(raw_text, str):
                raise ValueError("'text' must be a string.")
            if len(raw_text) > MAX_LOG_TEXT_CHARS:
                raise ValueError(f"'text' exceeds max length ({MAX_LOG_TEXT_CHARS:,} chars).")
            text = raw_text

        res = compress_log(text, kind=kind, max_tokens=max_tokens)
        if source_label is not None:
            res["path"] = source_label
        return res

    # -----------------------------------------------------------------------
    # Tool 7: prism_binary (Binary Prism X-Ray: WASM / ARM64 / x86-64)
    # -----------------------------------------------------------------------

    def tool_prism_binary(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = arguments.get("path")
        k = arguments.get("k", 6)
        top_n = arguments.get("top_n", 5)

        if isinstance(k, bool) or not isinstance(k, int) or k < 2 or k > 24:
            raise ValueError("'k' must be an integer between 2 and 24.")
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1 or top_n > 20:
            raise ValueError("'top_n' must be an integer between 1 and 20.")

        label, real, _ = self._resolve_allowed_file_with_root(raw_path)
        suf = Path(real).suffix.lower()
        if suf not in _BINARY_XRAY_SUFFIXES:
            raise ValueError(
                f"Unsupported binary extension {suf!r}; allowed: {', '.join(sorted(_BINARY_XRAY_SUFFIXES))}."
            )
        try:
            st = os.stat(on_disk(real))
        except OSError as exc:
            raise FileNotFoundError(f"Unable to read binary: {label}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {label}")
        if st.st_size > MAX_BINARY_BYTES:
            raise ValueError(f"Binary {label!r} exceeds size limit ({MAX_BINARY_BYTES:,} bytes).")

        res = analyze_binary(Path(real), k=k, top_n=top_n)
        res["path"] = label
        return res

    # -----------------------------------------------------------------------
    # JSON-RPC 2.0 Dispatcher
    # -----------------------------------------------------------------------

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        has_id = "id" in message
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params")

        if not isinstance(method, str) or not method:
            if not has_id:
                return None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing 'method' string")

        # Notifications (no id, or notifications/*) produce zero output
        if not has_id or method.startswith("notifications/"):
            return None

        if params is None:
            params_dict: dict[str, Any] = {}
        elif isinstance(params, dict):
            params_dict = params
        else:
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object")

        if method == "initialize":
            req_ver = params_dict.get("protocolVersion")
            client_info = params_dict.get("clientInfo")
            if self._audit_ledger is not None and isinstance(client_info, dict):
                self._audit_ledger.set_client_info(
                    name=str(client_info.get("name") or ""),
                    version=str(client_info.get("version") or ""),
                )
            negotiated = (
                req_ver
                if isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            t0 = time.perf_counter()
            tool_name = params_dict.get("name")
            raw_args = params_dict.get("arguments", {})

            if not isinstance(tool_name, str) or tool_name not in self._tool_handlers:
                err_payload = {
                    "ok": False,
                    "error": f"Unknown tool: {tool_name!r}",
                    "available_tools": sorted(self._tool_handlers.keys()),
                }
                self._record_audit_call(
                    str(tool_name or ""),
                    raw_args if isinstance(raw_args, dict) else None,
                    err_payload,
                    is_error=True,
                    error_text=err_payload["error"],
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
                return _jsonrpc_result(
                    req_id,
                    _tool_text_response(err_payload, is_error=True),
                )

            if raw_args is None:
                raw_args = {}
            if not isinstance(raw_args, dict):
                err_payload = {"ok": False, "error": "'arguments' must be a JSON object"}
                self._record_audit_call(
                    tool_name,
                    None,
                    err_payload,
                    is_error=True,
                    error_text=err_payload["error"],
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
                return _jsonrpc_result(
                    req_id,
                    _tool_text_response(err_payload, is_error=True),
                )

            try:
                output = self._tool_handlers[tool_name](raw_args)
            except (SecurityError, ValueError, FileNotFoundError, TypeError) as exc:
                self._log(f"tool {tool_name} rejected: {exc}")
                err_payload = {"ok": False, "tool": tool_name, "error": str(exc)}
                self._record_audit_call(
                    tool_name,
                    raw_args,
                    err_payload,
                    is_error=True,
                    error_text=f"{type(exc).__name__}: {exc}",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
                return _jsonrpc_result(
                    req_id,
                    _tool_text_response(err_payload, is_error=True),
                )
            except OSError:
                self._log(f"tool {tool_name} I/O error")
                err_payload = {"ok": False, "tool": tool_name, "error": "I/O error reading allowed file."}
                self._record_audit_call(
                    tool_name,
                    raw_args,
                    err_payload,
                    is_error=True,
                    error_text=err_payload["error"],
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
                return _jsonrpc_result(
                    req_id,
                    _tool_text_response(err_payload, is_error=True),
                )
            except Exception as exc:
                frames = traceback.extract_tb(exc.__traceback__)
                where = f" ({os.path.basename(frames[-1].filename)}:{frames[-1].lineno})" if frames else ""
                try:
                    detail = str(exc)
                except Exception:
                    detail = "<unprintable>"
                self._log(f"tool {tool_name} internal error: {type(exc).__name__}: {detail}{where}", always=True)
                error = "Internal tool error."
                now = _own_files() if self._files_at_start is not None else None
                if now is not None and now != self._files_at_start:  # what it loads from now on need not fit what it has loaded
                    error = "Prism was updated while this server was running. Restart the server, for example by restarting your editor."
                err_payload = {"ok": False, "tool": tool_name, "error": error}
                self._record_audit_call(
                    tool_name,
                    raw_args,
                    err_payload,
                    is_error=True,
                    error_text=f"{type(exc).__name__}: {detail}",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )
                return _jsonrpc_result(
                    req_id,
                    _tool_text_response(err_payload, is_error=True),
                )

            is_err = isinstance(output, dict) and output.get("ok") is False
            self._record_audit_call(
                tool_name,
                raw_args,
                output if isinstance(output, dict) else None,
                is_error=is_err,
                error_text=str(output.get("error") or "") if (is_err and isinstance(output, dict)) else "",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )
            return _jsonrpc_result(req_id, _tool_text_response(output, is_error=is_err))

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


# ---------------------------------------------------------------------------
# Ultra-Lean MCP Tool Schemas (< 1,000 tokens total for tools/list!)
# ---------------------------------------------------------------------------

_RO_ANNOTATIONS: dict[str, Any] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}
_SESSION_ANNOTATIONS: dict[str, Any] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "prism_skeleton",
        "description": "Skeleton or packed_ids.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}},
                "pack": {"type": "string", "enum": ["fast", "dense", "lossless"]},
                "task": {"type": "string"},
                "sidechain_key_ids": {"type": "array", "items": {"type": "string"}},
                "band_gains": {"type": "object", "additionalProperties": {"type": "number"}},
                "max_tokens": {"type": "integer", "minimum": MIN_MAX_TOKENS, "default": DEFAULT_SKELETON_MAX_TOKENS},
                "passthrough_below_tokens": {"type": "integer", "minimum": 0, "default": DEFAULT_PASSTHROUGH_BELOW_TOKENS},
                "blind": {"type": "boolean"},
            },
            "required": ["paths"],
            "additionalProperties": False,
        },
        "annotations": _RO_ANNOTATIONS,
    },
    {
        "name": "prism_hydrate",
        "description": "Exact spans or list packed_ids.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "event_ids": {"type": "array", "items": {"type": "string"}},
                "packed_ids": {"type": "string"},
                "lines": {"type": "array", "items": {"type": "string"}},
                "include_constants": {"type": "boolean"},
                "allow_large": {"type": "boolean"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "annotations": _RO_ANNOTATIONS,
    },
    {
        "name": "prism_session",
        "description": "Frozen-prefix session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["start", "delta", "status", "close"]},
                "session_id": {"type": "string"},
                "paths": {"type": "array", "items": {"type": "string"}},
                "task": {"type": "string"},
                "hydrate_ids": {"type": "array", "items": {"type": "string"}},
                "focus_cue_ids": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string"},
                "include_full_prompt": {"type": "boolean"},
            },
            "required": ["op"],
            "additionalProperties": False,
        },
        "annotations": _SESSION_ANNOTATIONS,
    },
    {
        "name": "prism_spectrum",
        "description": "Tokens, risk R, depth=2, audit=xray|llm|phase_delta.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}},
                "depth": {"type": "integer", "minimum": 1, "maximum": 2, "default": 1},
                "closure": {"type": "boolean"},
                "audit": {"type": "string", "enum": ["xray", "llm", "phase_delta"]},
            },
            "required": ["paths"],
            "additionalProperties": False,
        },
        "annotations": _RO_ANNOTATIONS,
    },
    {
        "name": "prism_packet",
        "description": "Task packet (5 modes); blind.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}},
                "task": {"type": "string"},
                "budget_tokens": {"type": "integer", "minimum": MIN_BUDGET_TOKENS, "default": DEFAULT_PACKET_BUDGET},
                "mode": {"type": "string", "enum": ["skeleton", "granular", "mid_side", "vocoder", "ambisonic"]},
                "sidechain_key_ids": {"type": "array", "items": {"type": "string"}},
                "passthrough_below_tokens": {"type": "integer", "minimum": 0, "default": DEFAULT_PASSTHROUGH_BELOW_TOKENS},
                "position_independent": {"type": "boolean"},
                "focus_top_k": {"type": "integer", "minimum": 0},
                "blind": {"type": "boolean"},
            },
            "required": ["paths", "task"],
            "additionalProperties": False,
        },
        "annotations": _RO_ANNOTATIONS,
    },
    {
        "name": "prism_log",
        "description": "Compress build and test logs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "path": {"type": "string"},
                "kind": {"type": "string", "enum": ["auto", "pytest", "compiler", "diff", "bash"]},
                "max_tokens": {"type": "integer", "minimum": 64, "default": 1200},
            },
            "additionalProperties": False,
        },
        "annotations": _RO_ANNOTATIONS,
    },
    {
        "name": "prism_binary",
        "description": "Binary X-Ray (.wasm/.dylib/.so/.o): SSA DAG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "k": {"type": "integer", "minimum": 2, "maximum": 24, "default": 6},
                "top_n": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "annotations": _RO_ANNOTATIONS,
    },
]


# ---------------------------------------------------------------------------
# Wire Framing & Stdio Loop
# ---------------------------------------------------------------------------


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_text_response(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str),
            }
        ],
        "isError": is_error,
    }


MAX_STDIO_LINE_BYTES = 4_000_000


def serve_stdio(
    server: PrismMCPServer | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server loop over stdio until EOF."""
    srv = server if server is not None else PrismMCPServer()
    # Decode invalid UTF-8 bytes via surrogateescape so malformed frames (even inside JSON strings)
    # are rejected with -32700 without stalling the stream or silently substituting U+FFFD.
    in_stream = stdin if stdin is not None else _utf8_stdio(sys.stdin, "surrogateescape")
    out_stream = stdout if stdout is not None else _utf8_stdio(sys.stdout, "strict")
    _out_enc = (getattr(out_stream, "encoding", None) or "utf-8").lower().replace("_", "-")
    _out_is_utf8 = _out_enc in ("utf-8", "utf8", "utf-8-sig")

    def _emit(payload: dict[str, Any]) -> bool:
        try:
            text = json.dumps(payload, separators=(",", ":"), ensure_ascii=not _out_is_utf8) + "\n"
            if _out_is_utf8:
                try:
                    text.encode("utf-8")
                except UnicodeEncodeError:
                    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n"
            try:
                out_stream.write(text)
            except UnicodeEncodeError:
                out_stream.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n")
            out_stream.flush()
            return True
        except BrokenPipeError:
            return False

    while True:
        raw_line = in_stream.readline(MAX_STDIO_LINE_BYTES + 1)
        if not raw_line:
            break
        if len(raw_line) > MAX_STDIO_LINE_BYTES and not raw_line.endswith("\n"):
            # Drain remainder of oversized line safely and return JSON-RPC error
            while True:
                chunk = in_stream.readline(65536)
                if not chunk or chunk.endswith("\n"):
                    break
            if not _emit(_jsonrpc_error(None, -32600, "Invalid Request: frame exceeds max line size")):
                break
            continue

        line = raw_line.strip()
        if not line:
            continue

        # Reject invalid raw UTF-8 wire bytes (decoded as surrogates by surrogateescape)
        # before json.loads() so bad bytes inside JSON strings cannot be silently mutated.
        try:
            line.encode("utf-8")
        except UnicodeEncodeError:
            if not _emit(_jsonrpc_error(None, -32700, "Parse error: invalid UTF-8")):
                break
            continue

        # Guard deeply nested JSON frames before json.loads() so iterative decoders (Python 3.15+)
        # cannot allocate tens of thousands of nested containers on a single frame.
        _depth = 0
        _in_str = False
        _esc = False
        _too_deep = False
        for _ch in line:
            if _in_str:
                if _esc:
                    _esc = False
                elif _ch == "\\":
                    _esc = True
                elif _ch == '"':
                    _in_str = False
            elif _ch == '"':
                _in_str = True
            elif _ch == "{" or _ch == "[":
                _depth += 1
                if _depth > 256:
                    _too_deep = True
                    break
            elif _ch == "}" or _ch == "]":
                _depth -= 1
        if _too_deep:
            if not _emit(_jsonrpc_error(None, -32700, "Parse error: JSON nesting depth exceeded")):
                break
            continue

        try:
            decoded = json.loads(line)
        except (json.JSONDecodeError, RecursionError, ValueError) as exc:
            msg = exc.msg if isinstance(exc, json.JSONDecodeError) else type(exc).__name__
            if not _emit(_jsonrpc_error(None, -32700, f"Parse error: {msg}")):
                break
            continue

        if not isinstance(decoded, dict):
            if not _emit(_jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")):
                break
            continue

        try:
            response = srv.handle_message(decoded)
        except Exception:
            req_id = decoded.get("id") if "id" in decoded else None
            response = _jsonrpc_error(req_id, -32603, "Internal server error") if req_id is not None else None
        if response is not None:
            if not _emit(response):
                break

    return 0


@ends_quietly
def main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    parser = argparse.ArgumentParser(
        prog="prism-mcp",
        description="Zero-dependency Blue-Team-hardened Prism MCP stdio server.",
    )
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        help="Allowed filesystem root directory (repeatable; overrides PRISM_ALLOWED_ROOTS).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Emit diagnostic messages to stderr (never stdout).",
    )
    parser.add_argument(
        "--audit-log",
        default=None,
        help="Append-only SHA-256 hash-chained JSONL audit ledger path (overrides PRISM_AUDIT_LOG).",
    )
    parser.add_argument(
        "--audit-model",
        default="",
        help="Optional model label attached to audit entries (overrides PRISM_AUDIT_MODEL).",
    )
    parser.add_argument(
        "--audit-agent",
        default="",
        help="Optional agent harness label attached to audit entries (overrides PRISM_AUDIT_AGENT).",
    )
    parser.add_argument(
        "--audit-session",
        default="",
        help="Optional session/run id attached to audit entries (overrides PRISM_AUDIT_SESSION).",
    )
    args = parser.parse_args(argv)
    debug = bool(args.debug or os.environ.get("PRISM_MCP_DEBUG", "").strip() in ("1", "true", "yes"))

    try:
        server = PrismMCPServer(
            allowed_roots=args.root,
            debug=debug,
            audit_log=args.audit_log,
            audit_model=args.audit_model,
            audit_agent=args.audit_agent,
            audit_session=args.audit_session,
        )
    except ValueError as exc:
        sys.stderr.write(f"prism-mcp configuration error: {exc}\n")
        return 2

    return serve_stdio(server)


if __name__ == "__main__":
    raise SystemExit(main())

"""Cross-engine zero-dependency demand analysis, Gut Feeling trigger, nodeID delta,
and content-addressed MinMaxRMS SQLite summary cache for Prism.

Synthesized from verified systems primitives across 11 open-source engines:
  1. Mesa NIR (`nir_opt_dce.c`) + GEGL (`gegl-graph-traversal.c`) + Blender
     (`socket_usage_inference.cc`): Backward fixpoint demand pass that eliminates
     dead mutual cycles (A <-> B) unreachable from live sinks, with conservative
     fallback on empty seeds and strict `assert_anchors_not_dead` invariant.
  2. Pure Data (`d_ugen.c` `switch~`/`bang`): Zero-cost dormant Gut Feeling
     detector that stays asleep by default and fires a single-shot `bang` for
     bounded 1-hop full-body prime closure only when structural asymmetry G >= tau.
  3. Tracktion Engine (`tracktion_Node.h` `nodeID` state transfer) + OpenGL DSA
     (`GL_MAP_PERSISTENT_BIT`): Canonical normalized-body `nodeID` hashes +
     bottom-up file `subgraph_id` for delta-only repeat reads.
  4. PoCL OpenCL (`pocl_cache.c` SHA disk cache) + Audacity (`SampleBlock.h`
     `MinMaxRMS` + `SqliteSampleBlock.cpp` negative-ID virtual silent blocks):
     Zero-dependency SQLite content-addressed summary/skeleton cache + `-N` gap
     run encoder.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ._safe_io import on_disk
from .dsp_fx import measure_event_slew
from .skeleton import (
    SkeletonEvent,
    estimate_tokens,
    extract_call_edges,
    extract_skeleton,
    score_task_relevance,
)

__all__ = [
    "PARSER_CACHE_VERSION",
    "DemandPassResult",
    "GutFeelingResult",
    "NodeDeltaResult",
    "SummaryBlockEnvelope",
    "SummaryBlockCache",
    "backward_demand_pass",
    "evaluate_gut_feeling",
    "compute_node_ids",
    "diff_node_states",
    "encode_negative_gap_runs",
]

PARSER_CACHE_VERSION = "prism-skel-v407"

_COMMENT_LINE_RX = re.compile(r"^\s*(?://|#|/\*|\*/|\*)")
_WS_RUN_RX = re.compile(r"\s+")
_IDENT_RX = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_OBLIGATION_RX = re.compile(
    r"\b(?:assert|raise|throw|panic|guard|validate|verify|lock|mutex|atomic|"
    r"fallback|sanitize|ubsan|asan|tsan|invariant|requires|noexcept|rollback|"
    r"commit|barrier|fence|bounds|overflow|nan|inf|utf8|encoding)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Mesa NIR + GEGL + Blender Backward Demand Pass (Cycle-Eliminating)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DemandPassResult:
    """Result of backward fixpoint demand propagation from live sinks."""

    live_ids: frozenset[str]
    dead_ids: frozenset[str]
    dead_cycle_ids: frozenset[str]
    seed_ids: tuple[str, ...]
    used_conservative_fallback: bool
    anchors_live: bool
    missing_anchors: tuple[str, ...]
    hops_executed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "live_count": len(self.live_ids),
            "dead_count": len(self.dead_ids),
            "dead_cycle_count": len(self.dead_cycle_ids),
            "seed_count": len(self.seed_ids),
            "used_conservative_fallback": self.used_conservative_fallback,
            "anchors_live": self.anchors_live,
            "missing_anchors": list(self.missing_anchors),
            "hops_executed": self.hops_executed,
        }


def backward_demand_pass(
    events: Sequence[SkeletonEvent],
    sources_by_path: Mapping[str, str],
    *,
    anchor_ids: Sequence[str] = (),
    task: str = "",
    call_edges: Mapping[str, Sequence[str]] | None = None,
    include_callers: bool = True,
    max_hops: int = 8,
    conservative_fallback_k: int = 6,
    strict_anchors: bool = False,
) -> DemandPassResult:
    """Propagate liveness backward from non-removable sinks (anchors/edit targets).

    Unlike call-degree or naive refcounting (where a dead mutual cycle `A <-> B`
    has in-degree >= 1 and survives forever), this follows Mesa NIR's
    `nir_opt_dce.c` bitset fixpoint: only nodes reachable from declared live
    sinks are marked live. Any mutual cycle disconnected from the sinks stays
    marked dead and is explicitly identified in ``dead_cycle_ids``.

    Follows Blender `socket_usage_inference.cc` when ``anchor_ids`` is empty:
    instead of returning an empty live set (`F0` starvation), falls back to a
    conservative non-empty seed set from top task-relevant events.

    Follows Mesa NIR `assert_inputs_not_dead`: verifies every valid anchor in
    ``anchor_ids`` stays live (raising ``ValueError`` when ``strict_anchors`` is
    True and an anchor is missing from ``events``).
    """
    all_ids = [ev.event_id for ev in events]
    all_id_set = set(all_ids)
    edges = dict(call_edges) if call_edges is not None else extract_call_edges(events, sources_by_path)

    # Reverse adjacency (callee -> callers) for edit-impact visibility when enabled.
    rev_edges: dict[str, list[str]] = defaultdict(list)
    for caller, callees in edges.items():
        for callee in callees:
            rev_edges[callee].append(caller)

    valid_anchors = [aid for aid in dict.fromkeys(anchor_ids) if aid in all_id_set]
    missing_anchors = tuple(aid for aid in dict.fromkeys(anchor_ids) if aid not in all_id_set)
    if strict_anchors and missing_anchors:
        raise ValueError(f"assert_anchors_not_dead failed: anchors missing from events: {missing_anchors}")

    used_fallback = False
    seeds = list(valid_anchors)
    if not seeds and events:
        used_fallback = True
        if task.strip():
            scores = score_task_relevance(events, task, include_path_terms=True)
            ranked = sorted(
                zip(scores, range(len(events)), all_ids),
                key=lambda t: (-t[0], t[1]),
            )
            positive = [eid for sc, _, eid in ranked if sc > 0.0][: max(1, conservative_fallback_k)]
            seeds = positive or [eid for _, _, eid in ranked[: max(1, min(3, conservative_fallback_k))]]
        else:
            # Conservative fallback: keep non-import structural anchors (first K funcs/classes)
            non_trivial = [
                ev.event_id
                for ev in events
                if ev.kind not in ("imports", "doc", "comment")
            ]
            seeds = (non_trivial or all_ids)[: max(1, conservative_fallback_k)]

    live: set[str] = set(seeds)
    frontier: set[str] = set(seeds)
    hops = 0
    while frontier and hops < max_hops:
        nxt: set[str] = set()
        for node in frontier:
            # Backward demand: if `node` is live, every dependency `node` calls is live!
            for dep in edges.get(node, ()):
                if dep in all_id_set and dep not in live:
                    live.add(dep)
                    nxt.add(dep)
            # Optional 1-hop caller awareness for the initial sink layer (edit impact)
            if include_callers and hops == 0:
                for caller in rev_edges.get(node, ()):
                    if caller in all_id_set and caller not in live:
                        live.add(caller)
                        nxt.add(caller)
        if not nxt:
            break
        frontier = nxt
        hops += 1

    # Always keep module doc / imports for files that have at least one live symbol
    live_paths = {ev.path for ev in events if ev.event_id in live}
    for ev in events:
        if ev.path in live_paths and ev.kind in ("imports", "doc"):
            live.add(ev.event_id)

    dead = all_id_set - live

    # Identify dead mutual cycles (dead nodes with non-zero internal degree among dead nodes)
    dead_cycle: set[str] = set()
    for node in dead:
        out_dead = [c for c in edges.get(node, ()) if c in dead and c != node]
        in_dead = [c for c in rev_edges.get(node, ()) if c in dead and c != node]
        if out_dead and in_dead:
            dead_cycle.add(node)

    anchors_live = (not missing_anchors) and all(a in live for a in valid_anchors)
    return DemandPassResult(
        live_ids=frozenset(live),
        dead_ids=frozenset(dead),
        dead_cycle_ids=frozenset(dead_cycle),
        seed_ids=tuple(seeds),
        used_conservative_fallback=used_fallback,
        anchors_live=anchors_live,
        missing_anchors=missing_anchors,
        hops_executed=hops,
    )


# ---------------------------------------------------------------------------
# 2. Pure Data `switch~` / `bang` Gut Feeling Trigger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GutFeelingResult:
    """Single-shot demand-driven Gut Feeling evaluation (Pure Data `switch~`/`bang`)."""

    switch_on: bool
    bang_fired: bool
    gut_score: float
    g_ref: float
    g_obl: float
    threshold: float
    closure_ids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "switch_on": self.switch_on,
            "bang_fired": self.bang_fired,
            "gut_score": round(self.gut_score, 4),
            "g_ref": round(self.g_ref, 4),
            "g_obl": round(self.g_obl, 4),
            "threshold": self.threshold,
            "closure_ids": list(self.closure_ids),
            "reason": self.reason,
        }


def evaluate_gut_feeling(
    events: Sequence[SkeletonEvent],
    sources_by_path: Mapping[str, str],
    *,
    full_ids: Sequence[str],
    elided_ids: Sequence[str] = (),
    call_edges: Mapping[str, Sequence[str]] | None = None,
    threshold: float = 0.35,
    max_closure: int = 4,
    enabled: bool = True,
) -> GutFeelingResult:
    """Dormant `switch~` detector that fires a single-shot `bang` when `G >= tau`.

    Zero-cost when ``enabled=False`` (returns immediately with ``switch_on=False``).
    When armed, computes two concrete structural asymmetries (never regex fluff):
      - ``G_ref``: fraction of 1-hop callees of currently-full symbols that are
        NOT currently full (dangling reference mass across compressed boundaries).
      - ``G_obl``: fraction of those non-full 1-hop neighbors carrying safety/
        contract obligations (guards, assertions, locks, fallbacks, sanitizers).
      - ``G = max(G_ref, G_obl)``: if ``G >= threshold``, fires a single-shot
        ``bang`` returning up to ``max_closure`` highest-risk neighbor IDs for
        bounded 1-hop full-body prime closure.
    """
    if not enabled or not events or not full_ids:
        return GutFeelingResult(
            switch_on=False,
            bang_fired=False,
            gut_score=0.0,
            g_ref=0.0,
            g_obl=0.0,
            threshold=threshold,
            closure_ids=(),
            reason="switch_off_dormant",
        )

    ev_by_id = {ev.event_id: ev for ev in events}
    full_set = set(full_ids)
    elided_set = set(elided_ids)
    edges = dict(call_edges) if call_edges is not None else extract_call_edges(events, sources_by_path)

    total_refs = 0
    dangling_counts: dict[str, int] = defaultdict(int)
    for fid in full_set:
        for dep in edges.get(fid, ()):
            if dep == fid or dep not in ev_by_id:
                continue
            total_refs += 1
            if dep not in full_set:
                dangling_counts[dep] += 1

    if total_refs == 0 or not dangling_counts:
        return GutFeelingResult(
            switch_on=True,
            bang_fired=False,
            gut_score=0.0,
            g_ref=0.0,
            g_obl=0.0,
            threshold=threshold,
            closure_ids=(),
            reason="closed_prime_zero_dangling_refs",
        )

    dangling_total = sum(dangling_counts.values())
    g_ref = dangling_total / max(1, total_refs)

    # Check obligation density on the dangling 1-hop neighbors
    obl_scores: list[tuple[float, str]] = []
    obl_hits = 0
    for dep_id, ref_cnt in dangling_counts.items():
        ev = ev_by_id[dep_id]
        src = sources_by_path.get(ev.path, "")
        lines = src.splitlines()
        body = "\n".join(lines[max(0, ev.start_line - 1) : min(len(lines), ev.end_line)])
        n_obl = len(_OBLIGATION_RX.findall(body))
        if n_obl > 0:
            obl_hits += 1
        # Rank closure candidates by obligation density + reference weight + elision penalty
        elide_bonus = 1.5 if dep_id in elided_set else 1.0
        priority = (ref_cnt + 2.0 * min(n_obl, 6)) * elide_bonus
        obl_scores.append((priority, dep_id))

    g_obl = obl_hits / max(1, len(dangling_counts))
    gut_score = max(g_ref, g_obl)

    if gut_score < threshold:
        return GutFeelingResult(
            switch_on=True,
            bang_fired=False,
            gut_score=gut_score,
            g_ref=g_ref,
            g_obl=g_obl,
            threshold=threshold,
            closure_ids=(),
            reason="below_threshold_stay_asleep",
        )

    obl_scores.sort(key=lambda t: (-t[0], t[1]))
    closure = tuple(eid for _, eid in obl_scores[: max(1, max_closure)])
    return GutFeelingResult(
        switch_on=True,
        bang_fired=True,
        gut_score=gut_score,
        g_ref=g_ref,
        g_obl=g_obl,
        threshold=threshold,
        closure_ids=closure,
        reason="bang_1hop_prime_closure",
    )


# ---------------------------------------------------------------------------
# 3. Tracktion `nodeID` State-Transfer + OpenGL Persistent Prefix Deltas
# ---------------------------------------------------------------------------


from prism.skeleton_types import is_comment_line as _is_line_comment


def _normalize_body(text: str, path: str = "", *, source: str = "") -> str:
    """Indentation- and semantics-preserving canonical body representation (comments ignored per language)."""
    from prism.skeleton_types import split_source_lines

    ctx = source or text
    kept: list[str] = []
    for ln in split_source_lines(text):
        stripped = ln.strip()
        if not stripped:
            continue
        if _is_line_comment(stripped, path, source=ctx):
            continue
        # Preserve leading indentation (critical for Python/YAML/Makefile control flow!)
        indent_len = len(ln) - len(ln.lstrip(" \t"))
        indent = ln[:indent_len]
        body_norm = _WS_RUN_RX.sub(" ", stripped)
        kept.append(f"{indent}{body_norm}")
    return "\n".join(kept)


def compute_node_ids(
    events: Sequence[SkeletonEvent],
    sources_by_path: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute Tracktion-style structural `nodeID` hashes per event & per file.

    Returns ``(event_node_ids, file_subgraph_ids)`` where:
      - ``event_node_ids[event_id]`` is a 12-hex SHA-256 of ``(kind, norm_body)``.
      - ``file_subgraph_ids[path]`` combines child `nodeID`s bottom-up (like
        `SummingNode.h:87-88`), so editing one symbol updates only its own
        `nodeID` and parent file `subgraph_id` while leaving siblings untouched.
    """
    from prism.skeleton_types import split_source_lines

    event_node_ids: dict[str, str] = {}
    per_file: dict[str, list[tuple[str, str]]] = defaultdict(list)
    lines_cache: dict[str, list[str]] = {}

    for ev in events:
        if ev.path not in lines_cache:
            lines_cache[ev.path] = split_source_lines(sources_by_path.get(ev.path, ""))
        lines = lines_cache[ev.path]
        snippet = "\n".join(lines[max(0, ev.start_line - 1) : min(len(lines), ev.end_line)])
        norm = _normalize_body(snippet, path=ev.path, source=sources_by_path.get(ev.path, ""))
        digest = hashlib.sha256(f"{ev.kind}\0{norm}".encode("utf-8", errors="replace")).hexdigest()[:12]
        event_node_ids[ev.event_id] = digest
        per_file[ev.path].append((ev.event_id, digest))

    file_subgraph_ids: dict[str, str] = {}
    for path, pairs in per_file.items():
        h = hashlib.sha256()
        for eid, nid in sorted(pairs):
            h.update(eid.encode("utf-8", errors="replace"))
            h.update(b":")
            h.update(nid.encode("ascii"))
            h.update(b"\n")
        file_subgraph_ids[path] = h.hexdigest()[:12]

    return event_node_ids, file_subgraph_ids


@dataclass(frozen=True)
class NodeDeltaResult:
    """Delta between a previously cached graph (`oldGraph`) and `newGraph`."""

    unchanged_ids: tuple[str, ...]
    changed_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    removed_ids: tuple[str, ...]
    warm_hit_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "unchanged_count": len(self.unchanged_ids),
            "changed_count": len(self.changed_ids),
            "added_count": len(self.added_ids),
            "removed_count": len(self.removed_ids),
            "changed_ids": list(self.changed_ids),
            "added_ids": list(self.added_ids),
            "removed_ids": list(self.removed_ids),
            "warm_hit_ratio": round(self.warm_hit_ratio, 4),
        }


def diff_node_states(
    prev_node_ids: Mapping[str, str],
    curr_node_ids: Mapping[str, str],
) -> NodeDeltaResult:
    """Compare previous and current `nodeID` maps for Tracktion-style state transplant."""
    unchanged: list[str] = []
    changed: list[str] = []
    added: list[str] = []
    removed: list[str] = []

    for eid, nid in curr_node_ids.items():
        if eid not in prev_node_ids:
            added.append(eid)
        elif prev_node_ids[eid] == nid:
            unchanged.append(eid)
        else:
            changed.append(eid)

    for eid in prev_node_ids:
        if eid not in curr_node_ids:
            removed.append(eid)

    total = max(1, len(curr_node_ids))
    return NodeDeltaResult(
        unchanged_ids=tuple(unchanged),
        changed_ids=tuple(changed),
        added_ids=tuple(added),
        removed_ids=tuple(removed),
        warm_hit_ratio=len(unchanged) / total,
    )


# ---------------------------------------------------------------------------
# 4. Audacity Negative-ID Virtual Silent Blocks (Gap Run Encoder)
# ---------------------------------------------------------------------------


def encode_negative_gap_runs(
    included_events: Sequence[SkeletonEvent],
    all_events_for_path: Sequence[SkeletonEvent],
) -> list[dict[str, int]]:
    """Collapse consecutive elided events into Audacity-style negative-ID gap runs.

    Matches `SqliteSampleBlock.cpp:127-131` (negative ID encodes silent length
    directly with zero row overhead) and `libembroidery/emb-pattern.c:844-881`
    (`combineJumpStitches`).
    """
    inc_ids = {ev.event_id for ev in included_events}
    ordered = sorted(all_events_for_path, key=lambda e: (e.start_line, e.end_line))
    runs: list[dict[str, int]] = []
    cur_start: int | None = None
    cur_end: int = 0
    cur_count: int = 0

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_count
        if cur_start is not None and cur_count > 0:
            n_lines = max(1, cur_end - cur_start + 1)
            runs.append(
                {
                    "gap_id": -n_lines,
                    "start_line": cur_start,
                    "end_line": cur_end,
                    "elided_count": cur_count,
                }
            )
        cur_start = None
        cur_end = 0
        cur_count = 0

    for ev in ordered:
        if ev.event_id not in inc_ids:
            if cur_start is None:
                cur_start = ev.start_line
                cur_end = ev.end_line
                cur_count = 1
            else:
                cur_end = max(cur_end, ev.end_line)
                cur_count += 1
        else:
            _flush()
    _flush()
    return runs


# ---------------------------------------------------------------------------
# 5. PoCL SHA-256 + Audacity MinMaxRMS SQLite Summary & Skeleton Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SummaryBlockEnvelope:
    """Audacity `MinMaxRMS`-style statistical envelope stored per content hash."""

    content_sha256: str
    parser_version: str
    path: str
    raw_lines: int
    raw_tokens: int
    event_count: int
    fn_count: int
    parsed_cov: float
    min_slew: float
    max_slew: float
    rms_slew: float
    obligation_count: int
    subgraph_id: str
    node_ids: Mapping[str, str]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "content_sha256": self.content_sha256,
            "parser_version": self.parser_version,
            "path": self.path,
            "raw_lines": self.raw_lines,
            "raw_tokens": self.raw_tokens,
            "event_count": self.event_count,
            "fn_count": self.fn_count,
            "parsed_cov": round(self.parsed_cov, 4),
            "min_slew": round(self.min_slew, 4),
            "max_slew": round(self.max_slew, 4),
            "rms_slew": round(self.rms_slew, 4),
            "obligation_count": self.obligation_count,
            "subgraph_id": self.subgraph_id,
            "cache_hit": self.cache_hit,
        }


def _serialize_event(ev: SkeletonEvent) -> dict[str, Any]:
    return {
        "event_id": ev.event_id,
        "path": ev.path,
        "start_line": ev.start_line,
        "end_line": ev.end_line,
        "kind": ev.kind,
        "band": ev.band,
        "signature": ev.signature,
        "raw_tokens": ev.raw_tokens,
        "stub_tokens": ev.stub_tokens,
        "addr_tokens": ev.addr_tokens,
        "novelty_crest": ev.novelty_crest,
        "section_progress": ev.section_progress,
        "full_tokens": ev.full_tokens,
        "relative_tier": ev.relative_tier,
        "body_terms": sorted(ev.body_terms),
        "container_end_line": ev.container_end_line,
    }


def _deserialize_event(d: Mapping[str, Any], *, target_path: str | None = None) -> SkeletonEvent:
    old_path = str(d["path"])
    new_path = target_path if target_path is not None else old_path
    eid = str(d["event_id"])
    if new_path != old_path and eid.startswith(old_path + "::"):
        eid = new_path + "::" + eid.split("::", 1)[1]
    ev_band = str(d["band"])
    s_ln = int(d["start_line"])
    e_ln = int(d["end_line"])
    addr_tok = (
        estimate_tokens(f"[{ev_band}:{eid} L{s_ln}-{e_ln}]")
        if new_path != old_path
        else int(d["addr_tokens"])
    )
    return SkeletonEvent(
        event_id=eid,
        path=new_path,
        start_line=s_ln,
        end_line=e_ln,
        kind=str(d["kind"]),
        band=ev_band,
        signature=str(d["signature"]),
        raw_tokens=int(d["raw_tokens"]),
        stub_tokens=int(d["stub_tokens"]),
        addr_tokens=addr_tok,
        novelty_crest=float(d["novelty_crest"]),
        section_progress=float(d["section_progress"]),
        full_tokens=int(d["full_tokens"]),
        relative_tier=str(d["relative_tier"]),
        body_terms=frozenset(d.get("body_terms", ())),
        container_end_line=int(d.get("container_end_line", 0)),
    )


class SummaryBlockCache:
    """Zero-dependency SQLite content-addressed skeleton & MinMaxRMS summary cache.

    Keyed by ``(content_sha256, suffix, parser_version)`` following PoCL's
    `pocl_cache.c` content-addressed build cache and Audacity's `SqliteSampleBlock`
    precomputed `MinMaxRMS` block summaries.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        Path(on_disk(self.db_path)).parent.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Commit, then close: a connection's own ``with`` only commits, and Windows cannot delete an open file."""
        with closing(sqlite3.connect(on_disk(self.db_path), timeout=5.0)) as conn, conn:
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "locked" not in msg and "busy" not in msg:
                    raise
            else:
                conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS summary_blocks (
                    content_sha256 TEXT NOT NULL,
                    suffix TEXT NOT NULL,
                    parser_version TEXT NOT NULL,
                    raw_lines INTEGER NOT NULL,
                    raw_tokens INTEGER NOT NULL,
                    event_count INTEGER NOT NULL,
                    fn_count INTEGER NOT NULL,
                    parsed_cov REAL NOT NULL,
                    min_slew REAL NOT NULL,
                    max_slew REAL NOT NULL,
                    rms_slew REAL NOT NULL,
                    obligation_count INTEGER NOT NULL,
                    subgraph_id TEXT NOT NULL,
                    node_ids_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    updated_ts REAL NOT NULL,
                    PRIMARY KEY (content_sha256, suffix, parser_version)
                )
                """
            )

    @staticmethod
    def hash_bytes(raw_bytes: bytes) -> str:
        return hashlib.sha256(raw_bytes).hexdigest()

    def get_or_extract(
        self,
        source: str,
        path: str,
        *,
        band: str | None = None,
        parser_version: str = PARSER_CACHE_VERSION,
    ) -> tuple[tuple[SkeletonEvent, ...], SummaryBlockEnvelope]:
        """Return cached ``(events, envelope)`` on SHA hit, or extract & persist on miss."""
        from prism.skeleton import infer_se_band

        raw_bytes = source.encode("utf-8", errors="replace")
        sha = self.hash_bytes(raw_bytes)
        suf = Path(path).suffix.lower()
        eff_band = band or infer_se_band(path)
        key_ver = f"{parser_version}:{eff_band}"

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT raw_lines, raw_tokens, event_count, fn_count, parsed_cov,
                       min_slew, max_slew, rms_slew, obligation_count,
                       subgraph_id, node_ids_json, events_json
                FROM summary_blocks
                WHERE content_sha256 = ? AND suffix = ? AND parser_version = ?
                """,
                (sha, suf, key_ver),
            ).fetchone()

        if row is not None:
            self._hits += 1
            raw_lines, raw_tok, ev_cnt, fn_cnt, cov, mn, mx, rms, obl, sub_id, nids_j, evs_j = row
            raw_evs = json.loads(evs_j)
            evs = tuple(_deserialize_event(d, target_path=path) for d in raw_evs)
            raw_nids = json.loads(nids_j)
            # Re-prefix node_id keys if same content moved to another path
            nids = {
                (path + "::" + k.split("::", 1)[1] if "::" in k else k): v
                for k, v in raw_nids.items()
            }
            env = SummaryBlockEnvelope(
                content_sha256=sha,
                parser_version=key_ver,
                path=path,
                raw_lines=int(raw_lines),
                raw_tokens=int(raw_tok),
                event_count=int(ev_cnt),
                fn_count=int(fn_cnt),
                parsed_cov=float(cov),
                min_slew=float(mn),
                max_slew=float(mx),
                rms_slew=float(rms),
                obligation_count=int(obl),
                subgraph_id=str(sub_id),
                node_ids=nids,
                cache_hit=True,
            )
            return evs, env

        self._misses += 1
        from prism.skeleton_types import split_source_lines

        evs = extract_skeleton(source, path, band=band)
        lines = split_source_lines(source)
        raw_lines = len(lines)
        raw_tok = estimate_tokens(source)
        cov_set: set[int] = set()
        fn_cnt = 0
        slews: list[float] = []
        for ev in evs:
            cov_set.update(range(ev.start_line, ev.end_line + 1))
            if ev.kind in ("func", "function", "method", "def"):
                fn_cnt += 1
            sm = measure_event_slew(ev, source)
            slews.append(float(sm.get("slew_rate", sm.get("slew_score", sm.get("slew", 0.0)))))

        parsed_cov = len(cov_set) / max(1, raw_lines)
        min_slew = min(slews) if slews else 0.0
        max_slew = max(slews) if slews else 0.0
        rms_slew = math.sqrt(sum(s * s for s in slews) / len(slews)) if slews else 0.0
        obligation_cnt = len(_OBLIGATION_RX.findall(source))
        nids, sub_ids = compute_node_ids(evs, {path: source})
        sub_id = sub_ids.get(path, sha[:12])

        evs_json = json.dumps([_serialize_event(e) for e in evs], separators=(",", ":"))
        nids_json = json.dumps(nids, separators=(",", ":"))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO summary_blocks (
                    content_sha256, suffix, parser_version,
                    raw_lines, raw_tokens, event_count, fn_count, parsed_cov,
                    min_slew, max_slew, rms_slew, obligation_count,
                    subgraph_id, node_ids_json, events_json, updated_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sha,
                    suf,
                    key_ver,
                    raw_lines,
                    raw_tok,
                    len(evs),
                    fn_cnt,
                    parsed_cov,
                    min_slew,
                    max_slew,
                    rms_slew,
                    obligation_cnt,
                    sub_id,
                    nids_json,
                    evs_json,
                    time.time(),
                ),
            )

        env = SummaryBlockEnvelope(
            content_sha256=sha,
            parser_version=key_ver,
            path=path,
            raw_lines=raw_lines,
            raw_tokens=raw_tok,
            event_count=len(evs),
            fn_count=fn_cnt,
            parsed_cov=parsed_cov,
            min_slew=min_slew,
            max_slew=max_slew,
            rms_slew=rms_slew,
            obligation_count=obligation_cnt,
            subgraph_id=sub_id,
            node_ids=nids,
            cache_hit=False,
        )
        return evs, env

    def get_envelope_only(
        self,
        source_bytes: bytes,
        path: str,
        *,
        band: str | None = None,
        parser_version: str = PARSER_CACHE_VERSION,
    ) -> SummaryBlockEnvelope | None:
        """O(1) Audacity-style MinMaxRMS envelope lookup without deserializing events."""
        from prism.skeleton import infer_se_band

        sha = self.hash_bytes(source_bytes)
        suf = Path(path).suffix.lower()
        eff_band = band or infer_se_band(path)
        key_ver = f"{parser_version}:{eff_band}"
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT raw_lines, raw_tokens, event_count, fn_count, parsed_cov,
                       min_slew, max_slew, rms_slew, obligation_count,
                       subgraph_id, node_ids_json
                FROM summary_blocks
                WHERE content_sha256 = ? AND suffix = ? AND parser_version = ?
                """,
                (sha, suf, key_ver),
            ).fetchone()
        if row is None:
            return None
        raw_lines, raw_tok, ev_cnt, fn_cnt, cov, mn, mx, rms, obl, sub_id, nids_j = row
        return SummaryBlockEnvelope(
            content_sha256=sha,
            parser_version=key_ver,
            path=path,
            raw_lines=int(raw_lines),
            raw_tokens=int(raw_tok),
            event_count=int(ev_cnt),
            fn_count=int(fn_cnt),
            parsed_cov=float(cov),
            min_slew=float(mn),
            max_slew=float(mx),
            rms_slew=float(rms),
            obligation_count=int(obl),
            subgraph_id=str(sub_id),
            node_ids=json.loads(nids_j),
            cache_hit=True,
        )

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total_rows = int(conn.execute("SELECT COUNT(*) FROM summary_blocks").fetchone()[0])
        total_ops = self._hits + self._misses
        return {
            "db_path": str(self.db_path),
            "cached_blocks": total_rows,
            "session_hits": self._hits,
            "session_misses": self._misses,
            "hit_rate": round(self._hits / max(1, total_ops), 4),
        }

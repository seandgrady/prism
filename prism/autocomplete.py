"""Cross-Corpus Prime-Field Autocomplete & Gut-Feeling Intuit Line-Drawing (zero external deps).

Compresses a reference corpus of mature open-source repositories (e.g., our 78-repo / 6.65M-token
OSS corpus on disk) into a compact 12-pole Hermitian + 18-capability Prime Field, then scans any
target codebase strictly BLIND (no backlog/board peeking!) by intersecting four Prism signals:
  1. **Gut Feeling `switch~/bang` Asymmetry** (`evaluate_gut_feeling`) — local files/functions with
     highest dangling 1-hop prime references and unclosed obligation density (`g_ref`, `g_obl`).
  2. **Additive Duality (`analyze_additive_duality`)** — 12-band Major<->Minor open gaps plus
     intra-file leave-one-out Hermitian extraction seams (`file_purity_gain_pct > 0`).
  3. **Nearest-Prime OSS Neighbor Projection** — cosine similarity in 12-pole + structural space
     against the compressed OSS Prime Field to find the target's K nearest mature production peers
     and compute the Capability Deficit Vector (motifs present in >=60% of peers, missing/thin here).
  4. **Intuit Line-Drawing** — draws explicit, falsifiable lines ONLY where a local code scar
     (Gut Feeling `bang` / obligation hotspot / extraction seam / open SE band) intersects a
     peer-backed missing capability, citing concrete OSS reference mechanisms and exact target seams.

100% pure Python stdlib. Zero external dependencies.
"""
from __future__ import annotations

import ast
from collections import Counter
import math
import pathlib
import re
from typing import Any, Mapping, Sequence

from prism.demand_cache import evaluate_gut_feeling
from prism.eidophone import build_code_graph
from prism.py_to_cpp_tagger import tag_repo_for_py_to_cpp
from prism.recursive import (
    POLES_12,
    analyze_additive_duality,
    compute_file_12x12_matrix,
    hermitian_purity,
)
from prism.skeleton import (
    SUPPORTED_SKELETON_SUFFIXES,
    SkeletonEvent,
    estimate_tokens,
    extract_skeleton,
    infer_se_band,
)

__all__ = [
    "CAPABILITY_AXES",
    "BLIND_EXCLUDE_NAMES",
    "compute_repo_fingerprint",
    "build_oss_prime_field",
    "scan_open_decisions",
    "scan_non_atomic_writes",
    "scan_policy_scars",
    "scan_open_triads",
    "autocomplete_repo",
]

# Files strictly excluded during BLIND autocomplete scans (zero backlog/board leakage)
BLIND_EXCLUDE_NAMES: frozenset[str] = frozenset(
    {
        "backlog.md",
        "board.md",
        "recommend.md",
        "claude_backlog.md",
        "todo.md",
        "roadmap.md",
    }
)
BLIND_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "target",
        "dist",
        "build",
        "board",
        "meetings",
        "test_artifacts",
        "fixtures",
        "scratch",
        "scratchpad",
    }
)

# 18 concrete architectural capability axes mined across Waves 1-7 (each tied to real code tokens,
# NEVER vague prose). Each entry: (key, label, regex_pattern, oss_exemplar_hint).
CAPABILITY_AXES: tuple[tuple[str, str, str, str], ...] = (
    (
        "negative_cache",
        "Negative-Lookup Cache (Miss Short-Circuit)",
        r"\b(?:neg_?cache|negstate|not_found_functions|negative_cache|known_absent|ncnegfactor|miss_cache|cache_miss)\b",
        "FreeBSD vfs_cache.c (2-hit hot promotion + ncnegfactor) & OpenMatrix Evaluator.cpp",
    ),
    (
        "rate_limit_backpressure",
        "Rate Governor & Backpressure Watermark",
        r"\b(?:rate_?limit|backoff|retry_after|throttle|backpressure|watermark|high_water|low_water|half_open|token_bucket|rate_governor)\b",
        "Claudecraft single-probe RateGovernor & Apache httpd queues_next_expiry",
    ),
    (
        "deadline_cancellation",
        "Stale-at-Dequeue Deadline & Cancellation Drain",
        r"\b(?:deadline|cancel_?token|cancel_?event|abandon_?if_?stale|stale_?after|timed_?out|ctx_done|context_cancel|abort_signal)\b",
        "Compiler Explorer compilation-queue.ts stale-at-dequeue & psqlODBC cancel_data_at_exec",
    ),
    (
        "transaction_rollback",
        "Transactional Rollback / Savepoint / Idempotency",
        r"\b(?:rollback|savepoint|transaction_?scope|idempoten|two_phase|begin_tx|commit_tx|wal_?frame|journal_mode|atomic_write)\b",
        "SQLite wal.c, PostgreSQL snapmgr.c & Audacity TransactionScope",
    ),
    (
        "incremental_delta",
        "Incremental Generation / Dirty-Bit / Read-Extent Delta",
        r"\b(?:dirty_?bit|dirty_?flag|generation|epoch|lookahead_bytes|read_extent|node_?id|delta_?hash|invalidate|stale_?check|local_changes)\b",
        "Tree-sitter subtree.c read-extent, Vital author-credited gen counter & Tracktion nodeID",
    ),
    (
        "bloom_or_index",
        "Bloom / Radix / Multi-Index Fast-Reject Filter",
        r"\b(?:bloom_?filter|bloom_?trunc|radix_?tree|bighint|fanout|midx|bitmap_?index|aho_?corasick|trie_?node)\b",
        "Git commit-graph.c 3-state Bloom, FreeBSD subr_blist.c bighint & ClamAV matcher-ac.c",
    ),
    (
        "lockfree_snapshot",
        "Lock-Free Snapshot / RCU / Copy-on-Write Isolation",
        r"\b(?:snapshot|export_snapshot|rcu_?read|grace_?period|copy_on_write|cow_|seqc|smr_|mvcc|overlay_?cache|fresh_?dirty)\b",
        "Linux RCU tree.c, PostgreSQL ExportSnapshot & Bitcoin FRESH/DIRTY overlay",
    ),
    (
        "bounded_eviction",
        "Bounded Pool / Slack-Fit Reuse / TTL Eviction",
        r"\b(?:lru_?cache|lfu|evict|max_entries|max_free_index|ttl|expiry_time|slack|best_fit|ring_?buffer|circular_queue)\b",
        "OpenCV ocl.cpp <=12.5% slack reuse, unixODBC borrow-count ttl & Ollama demand eviction",
    ),
    (
        "audit_zero_sum",
        "Zero-Sum Reconciliation / Hash-Chained Audit Ledger",
        r"\b(?:reconcil|double_entry|zero_sum|balanced|debit|credit|audit_?log|hash_?chain|ledger|checksum|sha256|merkle)\b",
        "SQL-Ledger balanced double-entry & Bitcoin/Git content-addressed hashes",
    ),
    (
        "fault_isolation_recovery",
        "Fault Containment / Trap Sandbox / Poison-Bit Guard",
        r"\b(?:sandbox|trap|dont_cache|poison|circuit_?breaker|quarantine|recovery_?ctx|fallback|estae|unwind|guard_?page)\b",
        "ClamAV dont_cache_flag, z/OS recovery.c & PyTorch failure-sorted guards",
    ),
    (
        "dependency_graph_dce",
        "DAG Topo-Order / Backward Demand / Weak-Ref Pruning",
        r"\b(?:toposort|topological|dependency_?graph|backward_demand|weak_?usage|mark_?weak|cycle_?detect|dead_?code|reachab|feedback_?order)\b",
        "Vital two-phase feedback barrier, Compiler Explorer weak refs & Mesa NIR demand DCE",
    ),
    (
        "streaming_batch_flush",
        "Non-Blocking Setaside / Must-Flush Batching / Chunking",
        r"\b(?:flush_?upto|flush_?threshold|setaside|brigade|chunk|batch_?size|morsel|pipeline_?exec|stream_?chunk|entry_?bits)\b",
        "Apache httpd core_filters.c must-flush boundary & esbuild reachability-bitset chunking",
    ),
    (
        "schema_contract_validation",
        "Strict Schema / Contract / Type Boundary Validation",
        r"\b(?:validate|schema|contract|invariant|assert_|json_?schema|constraint|strict_?mode|parse_?error|check_?bounds)\b",
        "Clang Sema/Diagnostic contracts & scikit-learn explicit metadata routing",
    ),
    (
        "auth_confinement_rbac",
        "Auth / Root Confinement / Capability Deny-List",
        r"\b(?:auth|rbac|permission|deny_?list|allowed_?root|realpath|confinement|capability|token_?verify|jwt|hmac|csrf)\b",
        "Home-Alone Blue-Team confinement, unixODBC capability table & z/OS cross-memory auth",
    ),
    (
        "observability_telemetry",
        "Structured Telemetry / Health Probe / Frame Stats",
        r"\b(?:metric|telemetry|histogram|frame_?stats|health_?check|probe|latency|counter|prometheus|trace_?id|scorecard)\b",
        "Audacity FrameStats, Prometheus TSDB & Apache scoreboard",
    ),
    (
        "deterministic_replay_sim",
        "Deterministic Clock / Replay / Adversarial Simulation",
        r"\b(?:replay_?clock|inject_?clock|deterministic|seed|simulat|fixture|ablation|persona|shock|chaos|fuzz)\b",
        "FoundationDB deterministic flow sim, Claudecraft clock-injected governor & strop killer-cases",
    ),
    (
        "connection_or_worker_pool",
        "Worker Sharding / Connection Pooling / Single-Flight",
        r"\b(?:worker_?pool|conn_?pool|single_?flight|coalesce|shard|binpack|work_?steal|semaphore|concurrency|need_data)\b",
        "FileZilla SingleFlightCoalescer, GROMACS front-loaded sharding & unixODBC conn pool",
    ),
    (
        "typo_or_error_diagnostics",
        "Self-Healing Typo / Structured Fix-It Diagnostics",
        r"\b(?:typo_?correct|edit_?distance|levenshtein|fix_?it|did_you_mean|auto_?correct|suggest_?fix|diagnostic_?note)\b",
        "Clang Sema unique-best typo heal & Diagnostic FixItHint",
    ),
)

_CAP_REGEXES: tuple[tuple[str, str, re.Pattern[str], str], ...] = tuple(
    (
        key,
        label,
        re.compile(r"(?<![A-Za-z])" + rx.replace(r"\b", "") + r"(?![A-Za-z])", re.IGNORECASE),
        hint,
    )
    for key, label, rx, hint in CAPABILITY_AXES
)

# Domain-affinity patterns anchoring WHERE in a codebase each missing prime actually belongs
# (eliminates arbitrary file<->capability pairing; lines draw ONLY onto structurally relevant files!)
_CAP_AFFINITY_RX: dict[str, re.Pattern[str]] = {
    "negative_cache": re.compile(r"\b(?:lookup|resolve|find|search|cache|get_|fetch|query|load_)\w*", re.I),
    "rate_limit_backpressure": re.compile(r"\b(?:http|fetch|server|api|client|request|sweep|poll|send|dispatch|webhook)\w*", re.I),
    "deadline_cancellation": re.compile(r"\b(?:async|await|spawn|exec|worker|queue|bench|run_|process|stream|fetch)\w*", re.I),
    "transaction_rollback": re.compile(r"\b(?:sql|insert|update|delete|store|db|workflow|transition|contract|ledger|write|save)\w*", re.I),
    "incremental_delta": re.compile(r"\b(?:cache|index|build|compile|sync|reconcil|refresh|scan|parse|state|watch)\w*", re.I),
    "bloom_or_index": re.compile(r"\b(?:search|lookup|scan|match|filter|index|query|graph|table|list_)\w*", re.I),
    "lockfree_snapshot": re.compile(r"\b(?:store|state|cache|concurrent|thread|mutex|lock|shared|session|read_)\w*", re.I),
    "bounded_eviction": re.compile(r"\b(?:cache|pool|buffer|queue|store|session|history|log|memory|ring)\w*", re.I),
    "audit_zero_sum": re.compile(r"\b(?:cents|amount|balance|invoice|bill|cost|ledger|pay|price|rate|wage|fuel|reconcil|offer)\w*", re.I),
    "fault_isolation_recovery": re.compile(r"\b(?:trap|sandbox|error|catch|retry|process|exec|spawn|guard|boot|vm|server)\w*", re.I),
    "dependency_graph_dce": re.compile(r"\b(?:graph|dep|node|edge|order|plan|schedule|route|workflow|pipeline|import)\w*", re.I),
    "streaming_batch_flush": re.compile(r"\b(?:stream|batch|flush|chunk|write|send|socket|http|response|export|feed)\w*", re.I),
    "schema_contract_validation": re.compile(r"\b(?:parse|input|request|contract|payload|config|json|schema|spec|form)\w*", re.I),
    "auth_confinement_rbac": re.compile(r"\b(?:auth|key|sign|verify|token|user|server|route|path|file|guard|access)\w*", re.I),
    "observability_telemetry": re.compile(r"\b(?:server|run|bench|score|status|report|metric|log|audit|monitor|health)\w*", re.I),
    "deterministic_replay_sim": re.compile(r"\b(?:clock|date|now|time|replay|sim|bench|shock|feed|schedule|test)\w*", re.I),
    "connection_or_worker_pool": re.compile(r"\b(?:db|conn|client|worker|spawn|pool|server|async|parallel|team|agent)\w*", re.I),
    "typo_or_error_diagnostics": re.compile(r"\b(?:error|invalid|unknown|missing|parse|cli|command|resolve|lookup|diag)\w*", re.I),
}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def compute_repo_fingerprint(
    slug: str,
    sources_by_path: Mapping[str, str],
    *,
    events_by_path: Mapping[str, Sequence[SkeletonEvent]] | None = None,
    domain: str = "",
) -> dict[str, Any]:
    """Compute a compressed 12-pole + 12x12 Hermitian + 18-capability fingerprint for one repo."""
    ev_map: dict[str, Sequence[SkeletonEvent]] = {}
    if events_by_path is not None:
        ev_map = {k: v for k, v in events_by_path.items()}
    else:
        for p, txt in sources_by_path.items():
            ev_map[p] = extract_skeleton(txt, p)

    m_total = [[0.0] * 12 for _ in range(12)]
    raw_tokens = 0
    skel_events_total = 0
    band_tokens: Counter[str] = Counter()
    cap_hits: Counter[str] = Counter()
    cap_files: dict[str, list[str]] = {k: [] for k, _, _, _ in _CAP_REGEXES}

    for p, txt in sources_by_path.items():
        rtok = estimate_tokens(txt)
        raw_tokens += rtok
        evs = ev_map.get(p, ())
        skel_events_total += len(evs)
        band_tokens[infer_se_band(p)] += rtok
        m_file = compute_file_12x12_matrix(txt, events=evs)
        for i in range(12):
            for j in range(12):
                m_total[i][j] += m_file[i][j]
        for key, _, rx, _ in _CAP_REGEXES:
            cnt = len(rx.findall(txt))
            if cnt > 0:
                cap_hits[key] += cnt
                if len(cap_files[key]) < 4:
                    cap_files[key].append(p)

    # Row-marginal 12-pole shares (sum to 1.0)
    pole_raw = [sum(m_total[i]) for i in range(12)]
    pole_sum = sum(pole_raw) or 1.0
    pole_vec = [round(v / pole_sum, 4) for v in pole_raw]
    purity = hermitian_purity(m_total)

    # Capability density normalized per 10k raw tokens (scale-invariant across 5k vs 380k repos!)
    scale_10k = max(0.5, raw_tokens / 10_000.0)
    cap_density = {
        key: round(cap_hits[key] / scale_10k, 2)
        for key, _, _, _ in _CAP_REGEXES
    }
    cap_present = {
        key: (cap_hits[key] >= 2 or (raw_tokens < 15_000 and cap_hits[key] >= 1))
        for key, _, _, _ in _CAP_REGEXES
    }

    return {
        "slug": slug,
        "domain": domain,
        "files_count": len(sources_by_path),
        "raw_tokens": raw_tokens,
        "events_count": skel_events_total,
        "pole_vec": pole_vec,
        "pole_shares": {POLES_12[i]: pole_vec[i] for i in range(12)},
        "hermitian_top3_pct": purity["top3_pct"],
        "chirality_pct": purity["chirality_pct"],
        "band_tokens": dict(band_tokens),
        "cap_hits": {k: int(cap_hits[k]) for k, _, _, _ in _CAP_REGEXES},
        "cap_density": cap_density,
        "cap_present": cap_present,
        "cap_files": {k: v for k, v in cap_files.items() if v},
    }


def build_oss_prime_field(
    repo_sources: Sequence[tuple[str, str, Mapping[str, str]]],
) -> dict[str, Any]:
    """Build the compressed Cross-Corpus OSS Prime Field from `(slug, domain, sources_by_path)`."""
    fps = [
        compute_repo_fingerprint(slug, srcs, domain=dom)
        for slug, dom, srcs in repo_sources
        if srcs
    ]
    total_raw = sum(f["raw_tokens"] for f in fps)
    cap_prevalence = {}
    for key, label, _, hint in _CAP_REGEXES:
        holders = [f["slug"] for f in fps if f["cap_present"][key]]
        cap_prevalence[key] = {
            "label": label,
            "count": len(holders),
            "pct": round(100.0 * len(holders) / max(1, len(fps)), 1),
            "exemplars": holders[:8],
            "oss_hint": hint,
        }
    return {
        "repo_count": len(fps),
        "total_raw_tokens": total_raw,
        "repos": fps,
        "capability_prevalence": cap_prevalence,
    }


def _collect_blind_sources(
    root: pathlib.Path,
    *,
    include_subdirs: Sequence[str] | None = None,
    max_files: int = 80,
    max_file_bytes: int = 400_000,
) -> dict[str, str]:
    """Collect non-sensitive source files strictly BLIND (no BACKLOG/BOARD/RECOMMEND/secrets)."""
    roots_to_scan = [root / s for s in include_subdirs] if include_subdirs else [root]
    candidates: list[tuple[int, str, pathlib.Path]] = []
    for base in roots_to_scan:
        if not base.exists():
            continue
        for fp in base.rglob("*"):
            if not fp.is_file() or fp.is_symlink():
                continue
            rel = fp.relative_to(root).as_posix()
            parts_lower = [pt.lower() for pt in fp.relative_to(root).parts]
            if any(pt in BLIND_EXCLUDE_DIRS or pt.startswith(".") for pt in parts_lower[:-1]):
                continue
            name_l = fp.name.lower()
            if name_l in BLIND_EXCLUDE_NAMES or name_l.startswith(".env") or name_l.endswith((".pem", ".key", ".db", ".sqlite", ".sqlite3", ".csv", ".xlsx", ".pdf")):
                continue
            suf = fp.suffix.lower()
            if suf not in SUPPORTED_SKELETON_SUFFIXES or suf in (".md", ".markdown"):
                continue
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz <= 0 or sz > max_file_bytes:
                continue
            # Prioritize production source over tests slightly while still including tests for band closure
            is_test = int(infer_se_band(rel) == "TEST")
            candidates.append((is_test, -sz, rel, fp))

    # Balanced cap: up to 75% non-test, 25% test so TEST<->CODE band closure is faithfully measured
    non_tests = sorted((c for c in candidates if c[0] == 0), key=lambda t: (t[1], t[2]))
    tests = sorted((c for c in candidates if c[0] == 1), key=lambda t: (t[1], t[2]))
    n_non = min(len(non_tests), int(max_files * 0.78))
    n_tst = min(len(tests), max_files - n_non)
    chosen = non_tests[:n_non] + tests[:n_tst]
    out: dict[str, str] = {}
    for _, _, rel, fp in sorted(chosen, key=lambda t: t[2]):
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        out[rel] = raw.decode("utf-8", errors="replace")
    return out


_OPEN_DECISION_RX = re.compile(
    r"(?:#|//|/\*|\*|--|\"\"\")\s*(TODO|FIXME|XXX|HACK|TBD|UNIMPLEMENTED|OPEN\s+DECISION)\b[:\s-]*(.{0,120})",
    re.IGNORECASE,
)
_DB_WRITE_CALL_RX = re.compile(
    r"(?:\b(?!insert_or_assign\b)(?:insert|update|delete|upsert)_(?!(?:display|title|tasks|task_count|samples|scan|footer|metrics|progress|widths|status|state|weights|weight_version|weights_from_disk|token_table|class|ui|view|screen|widget|layout|bar|label|chart|theme|cached|cache|progress_widths|config|config_from_dict|pipeline_config|autoscaler|running_batch|teacher_ema|max_iops|selection|task_selection|button|frame|canvas|slider|text|textbox|htmlbox|image|link|page|pages|pdf|font|rect|shape|stream|line|polygon|tooltip|cursor|panel|window|dialog|menu)\b)[a-z0-9_]+\s*\(|\bINSERT\s+INTO\b|\bUPDATE\s+[a-z_][a-z0-9_]*\s+SET\b|\bDELETE\s+FROM\b)",
    re.IGNORECASE,
)
_FS_UNLINK_RX = re.compile(
    r"(?:\b(?:os\.(?:unlink|remove)|shutil\.rmtree)\s*\([^)\n]*\)|[A-Za-z0-9_.)\]]+\.\s*unlink\s*\([^)\n]*\))",
    re.IGNORECASE,
)
_TEMP_UNLINK_RX = re.compile(
    r"(?:\b(?:tmp|temp|staged|staging|tar_path|out_p|lock|pid)\w*\s*\.\s*unlink\s*\(|\b(?:os\.(?:unlink|remove)|shutil\.rmtree)\s*\(\s*(?:tmp|temp|staged|staging)\w*)",
    re.IGNORECASE,
)
_DB_COMMIT_RX = re.compile(
    r"\b(?:session|db|conn|connection|cur|cursor|tx)\s*\.\s*commit\s*\(|\bcommit_tx\s*\(",
    re.IGNORECASE,
)
_TX_GUARD_RX = re.compile(
    r"(?:\b(?:[a-z0-9_]*transaction|begin|atomic)\s*\("
    r"|\b(?:BEGIN\s+(?:IMMEDIATE|EXCLUSIVE|DEFERRED|TRANSACTION)|tx\.commit|commit_tx|FOR\s+UPDATE|SAVEPOINT|ON\s+COMMIT\s+(?:DROP|DELETE\s+ROWS)|pipeline\s*=\s*True)\b"
    r"|\bwith\s+[^\n:]*\b(?:_?conn(?:ection)?|_?connect|_?cursor|session|tx)\b"
    r"|\.(?:commit|rollback)\s*\()",
    re.IGNORECASE,
)
_DENY_LIST_DEF_RX = re.compile(r"\b(?:FORBIDDEN|DENY|BLOCKED|BLACKLIST)_[A-Z0-9_]+\b")
_DENY_COLLECTION_RHS_RX = re.compile(
    r"(?:=|\:[^=\n]+=)\s*(?:\[|\{|\(|frozenset\s*\(|set\s*\(|tuple\s*\(|new\s+Set\s*\(|re\.compile\s*\(|RegExp\s*\(|/)",
    re.IGNORECASE,
)
_DENY_MEMBERSHIP_RX = re.compile(
    r"(?:\bin\s+(?:FORBIDDEN|DENY|BLOCKED|BLACKLIST)_[A-Z0-9_]+\b"
    r"|\b(?:FORBIDDEN|DENY|BLOCKED|BLACKLIST)_[A-Z0-9_]+\s*\.\s*(?:has|includes|match|search|test|contains)\s*\()",
)
_ALLOW_LIST_ENFORCE_RX = re.compile(r"\b(?:allowedSet|allow_?list|ALLOWED_[A-Z0-9_]+|not\s+in\s+allowed|!allowed)\b", re.IGNORECASE)
_ANCHORED_REMOTE_RX = re.compile(r"/(?:\\/|[^/\n])*?(?:github|gitlab|bitbucket|seandgrady|seagrady)(?:\\/|[^/\n])*?\(\\\.git\)\?\$/")
_ON_DATA_RX = re.compile(r"\.on\(\s*['\"]data['\"]")
_STREAM_HALT_RX = re.compile(r"\.(?:pause|destroy)\s*\(")


def scan_open_decisions(
    sources_by_path: Mapping[str, str],
    *,
    max_findings: int = 20,
) -> list[dict[str, Any]]:
    """Stage-1 Semantic Scar Scanner: locate unresolved TODO/FIXME/OPEN DECISION markers with exact file:line."""
    findings: list[dict[str, Any]] = []
    for path, src in sorted(sources_by_path.items()):
        if infer_se_band(path) in ("TEST", "UNIT", "INTEGRATION"):
            continue
        for lineno, line in enumerate(src.splitlines(), start=1):
            m = _OPEN_DECISION_RX.search(line)
            if not m:
                continue
            findings.append(
                {
                    "scar_type": "open_decision",
                    "severity": "medium",
                    "file": path,
                    "line": lineno,
                    "tag": m.group(1).upper(),
                    "detail": m.group(2).strip() or line.strip()[:120],
                }
            )
            if len(findings) >= max_findings:
                return findings
    return findings


_SQLITE_CONN_BIND_RX_TMPL = r"\b{name}\s*(?::\s*(?:sqlite3\s*\.\s*)?Connection\b|=\s*sqlite3\s*\.\s*connect\s*\()"
_WITH_BARE_NAME_RX = re.compile(r"^\s*with\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", re.MULTILINE)


def _py_def_of_event(lines: list[str], start_line: int, end_line: int) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[str]] | None:
    """Parse just one event's lines (dedented) into its def node, with the dedented lines its offsets refer to.

    Line numbers in the node are relative to the event: node.lineno == 1 means the event's first line.
    Returns None when the slice does not parse as one def (the caller then keeps the plain text count).
    """
    seg = lines[start_line - 1 : end_line]
    indents = [len(ln) - len(ln.lstrip()) for ln in seg if ln.strip()]
    if not indents:
        return None
    cut = min(indents)
    ded = [ln[cut:] for ln in seg]
    try:
        tree = ast.parse("\n".join(ded))
    except (SyntaxError, ValueError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    return tree.body[0], ded


def _py_block_text(lines: list[str], stmts: Sequence[ast.stmt]) -> str:
    """Source text of a statement list, cut at the first and last statements' column offsets."""
    first, last = stmts[0], stmts[-1]
    end_line = last.end_lineno or last.lineno
    seg = lines[first.lineno - 1 : end_line]
    if not seg:
        return ""
    if len(seg) == 1:
        return seg[0][first.col_offset : last.end_col_offset]
    return "\n".join([seg[0][first.col_offset :], *seg[1:-1], seg[-1][: last.end_col_offset]])


def _py_exclusive_branch_excess(lines: list[str], stmts: Sequence[ast.stmt]) -> int:
    """Writes counted more than once because they sit in mutually exclusive if/elif/else or match branches.

    A plain text count sums every branch; only one branch runs, so the right count takes the larger one.
    """
    excess = 0

    def count(block: Sequence[ast.stmt]) -> int:
        if not block:
            return 0
        return len(_DB_WRITE_CALL_RX.findall(_py_block_text(lines, block))) - _py_exclusive_branch_excess(lines, block)

    for stmt in stmts:
        if isinstance(stmt, ast.If):
            excess += min(count(stmt.body), count(stmt.orelse))
            excess += _py_exclusive_branch_excess(lines, stmt.body) + _py_exclusive_branch_excess(lines, stmt.orelse)
        elif isinstance(stmt, ast.Match):
            per_case = [count(case.body) for case in stmt.cases]
            if per_case:
                excess += sum(per_case) - max(per_case)
            excess += sum(_py_exclusive_branch_excess(lines, case.body) for case in stmt.cases)
        elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for field_name in ("body", "orelse", "finalbody"):
                child = getattr(stmt, field_name, None)
                if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                    excess += _py_exclusive_branch_excess(lines, child)
            for handler in getattr(stmt, "handlers", ()) or ():
                excess += _py_exclusive_branch_excess(lines, handler.body)
    return excess


def _with_sqlite_connection_guard(text: str) -> bool:
    """`with db:` where `db` is visibly a sqlite3 connection (annotated or bound to sqlite3.connect) is a transaction."""
    for m in _WITH_BARE_NAME_RX.finditer(text):
        name = re.escape(m.group(1))
        if re.search(_SQLITE_CONN_BIND_RX_TMPL.format(name=name), text):
            return True
    return False


def scan_non_atomic_writes(
    sources_by_path: Mapping[str, str],
    events_by_path: Mapping[str, Sequence[SkeletonEvent]],
    *,
    max_findings: int = 15,
) -> list[dict[str, Any]]:
    """Stage-1 Semantic Scar Scanner: flag functions issuing >=2 DB/state writes without a transaction boundary.

    Only the function's own body is read: a transaction opened by its callers is not checked, and each finding
    says so (`caller_transactions: "not_checked"`).
    """
    findings: list[dict[str, Any]] = []
    for path, evs in sorted(events_by_path.items()):
        if infer_se_band(path) in ("TEST", "UNIT", "INTEGRATION"):
            continue
        src = sources_by_path.get(path, "")
        if not src:
            continue
        lines = src.splitlines()
        is_py = path.endswith((".py", ".pyi"))
        for ev in evs:
            if ev.kind not in ("func", "async_func", "method"):
                continue
            # Exclude the declaration header line so `fn insert_offer(...) { INSERT INTO ... }` counts as 1 write, not 2!
            body = "\n".join(lines[ev.start_line : ev.end_line])
            writes = _DB_WRITE_CALL_RX.findall(body)
            parsed = None
            # Only a def that could be flagged needs the AST: 2+ write matches, or a decorated one with any match.
            if is_py and (len(writes) >= 2 or (writes and lines[ev.start_line - 1].lstrip().startswith("@"))):
                parsed = _py_def_of_event(lines, ev.start_line, ev.end_line)
                if parsed is not None and parsed[0].lineno > 1:
                    # A decorated def's event starts at the decorator: skip through the `def` line itself.
                    body = "\n".join(lines[ev.start_line - 1 + parsed[0].lineno : ev.end_line])
                    writes = _DB_WRITE_CALL_RX.findall(body)
            n_writes = len(writes)
            if parsed is not None and n_writes >= 2:
                n_writes -= _py_exclusive_branch_excess(parsed[1], parsed[0].body)
            non_temp_unlinks = [m.group(0) for m in _FS_UNLINK_RX.finditer(body) if not _TEMP_UNLINK_RX.search(m.group(0))]
            has_db_commit = bool(_DB_COMMIT_RX.search(body))
            if non_temp_unlinks and (writes or has_db_commit):
                # DB transactions/commits cannot roll back a filesystem unlink across stores
                findings.append(
                    {
                        "scar_type": "non_atomic_multi_write",
                        "severity": "high",
                        "file": path,
                        "event_id": ev.event_id,
                        "lines": f"L{ev.start_line}-L{ev.end_line}",
                        "write_calls": len(non_temp_unlinks) + max(n_writes, 1 if has_db_commit else 0),
                        "classification": "cross_store_unlink_db_commit",
                        "detail": (
                            f"{ev.event_id} combines filesystem unlink with DB write/commit "
                            "across separate stores without two-phase compensation"
                        ),
                    }
                )
            elif n_writes >= 2 and not (
                _TX_GUARD_RX.search(body)
                or _with_sqlite_connection_guard("\n".join(lines[ev.start_line - 1 : ev.end_line]))
            ):
                findings.append(
                    {
                        "scar_type": "non_atomic_multi_write",
                        "severity": "high",
                        "file": path,
                        "event_id": ev.event_id,
                        "lines": f"L{ev.start_line}-L{ev.end_line}",
                        "write_calls": n_writes,
                        "caller_transactions": "not_checked",
                        "detail": (
                            f"{ev.event_id} performs {n_writes} write operations without "
                            "an explicit transaction/FOR UPDATE boundary (caller transactions not checked)"
                        ),
                    }
                )
    findings.sort(key=lambda r: (-r["write_calls"], r["file"], r["lines"]))
    return findings[:max_findings]


_JS_TS_SUFFIXES: frozenset[str] = frozenset({".js", ".ts", ".mjs", ".cjs", ".tsx", ".jsx"})


def _scan_python_policy_deny_list_ast(src: str) -> tuple[int, str] | None:
    """AST-verified deny-list detector for Python files (eliminates string/comment/multiline-str FPs)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        # 1) Assignment of a real collection or compiled regex to a DENY/BLOCKED/FORBIDDEN/BLACKLIST symbol
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            val = node.value
            if val is None:
                continue
            is_collection_or_rx = isinstance(val, (ast.Set, ast.List, ast.Tuple, ast.Dict)) or (
                isinstance(val, ast.Call)
                and (
                    (isinstance(val.func, ast.Name) and val.func.id in ("set", "frozenset", "tuple", "list"))
                    or (isinstance(val.func, ast.Attribute) and val.func.attr == "compile")
                )
            )
            if not is_collection_or_rx:
                continue
            for tgt in targets:
                if isinstance(tgt, ast.Name) and _DENY_LIST_DEF_RX.fullmatch(tgt.id):
                    return (node.lineno, tgt.id)
        # 2) Membership check (`x in BLOCKED_*` or `BLOCKED_*.match(...)`)
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(comp, ast.Name):
                    if _DENY_LIST_DEF_RX.fullmatch(comp.id):
                        return (node.lineno, comp.id)
    return None


def scan_policy_scars(
    sources_by_path: Mapping[str, str],
    *,
    max_findings: int = 15,
) -> list[dict[str, Any]]:
    """Stage-1 Semantic Scar Scanner: hybrid AST (Python) + polyglot regex (JS/TS/Go/Rust/C++) security scars."""
    findings: list[dict[str, Any]] = []
    for path, src in sorted(sources_by_path.items()):
        if infer_se_band(path) in ("TEST", "UNIT", "INTEGRATION"):
            continue
        lines = src.splitlines()
        suffix = pathlib.Path(path).suffix.lower()
        # 1. Deny-list-only quarantine/policy check without enforced allow-list.
        # Python uses AST (ignoring scalar/multiline string constants like `BLOCKED_RESPONSE = ("..." "...")`);
        # non-Python languages use the fast polyglot regex fallback.
        if not _ALLOW_LIST_ENFORCE_RX.search(src):
            m_deny_hit: tuple[int, str] | None = None
            if suffix == ".py":
                m_deny_hit = _scan_python_policy_deny_list_ast(src)
            else:
                for idx, ln in enumerate(lines, start=1):
                    m_sym = _DENY_LIST_DEF_RX.search(ln)
                    if not m_sym:
                        continue
                    tail = ln[m_sym.end() :]
                    if _DENY_COLLECTION_RHS_RX.search(tail) or _DENY_MEMBERSHIP_RX.search(ln):
                        m_deny_hit = (idx, m_sym.group(0))
                        break
            if m_deny_hit is not None:
                findings.append(
                    {
                        "scar_type": "deny_list_without_allow_list",
                        "severity": "high",
                        "file": path,
                        "line": m_deny_hit[0],
                        "detail": f"Deny-list symbol ({m_deny_hit[1]}) without enforced allow-list check",
                    }
                )
        # 2. Trailing-slash bypass on `$`-anchored git remote pattern (polyglot)
        for idx, ln in enumerate(lines, start=1):
            if _ANCHORED_REMOTE_RX.search(ln):
                findings.append(
                    {
                        "scar_type": "anchored_remote_trailing_slash",
                        "severity": "medium",
                        "file": path,
                        "line": idx,
                        "detail": "Anchored git remote regex ending with (\\.git)?$ misses trailing '/' URLs",
                    }
                )
        # 3. Node HTTP `req.on('data'` reader rejecting oversize payloads without halting stream (JS/TS only)
        if suffix in _JS_TS_SUFFIXES and _ON_DATA_RX.search(src) and "too large" in src.lower() and not _STREAM_HALT_RX.search(src):
            m_d = _ON_DATA_RX.search(src)
            lineno = src[: m_d.start()].count("\n") + 1 if m_d else 1
            findings.append(
                {
                    "scar_type": "unhalted_oversize_stream",
                    "severity": "high",
                    "file": path,
                    "line": lineno,
                    "detail": "Stream data handler rejects oversize payload without calling pause()/destroy()",
                }
            )
    return findings[:max_findings]


def scan_open_triads(
    root: str | pathlib.Path,
    *,
    include_subdirs: Sequence[str] | None = None,
    min_degree: int = 4,
    max_findings: int = 12,
    max_files: int = 2000,
) -> list[dict[str, Any]]:
    """Stage-1 Open-Triad Scanner: flag load-bearing production modules (`degree >= min_degree`)
    that have ZERO direct or transitive test coverage (missing the `Test` vertex of their triad).
    When the `max_files` cap truncated the graph, each finding carries `graph_files_dropped`."""
    graph = build_code_graph(root, include_subdirs=include_subdirs, max_files=max_files)
    if not graph.test_nodes:
        return []
    fwd: dict[int, list[int]] = {}
    for u, v, _ in graph.directed_edges:
        fwd.setdefault(u, []).append(v)
    idx_by = {fn: i for i, fn in enumerate(graph.nodes)}
    covered: set[int] = set()
    stack: list[int] = []
    for srcs in graph.test_to_src.values():
        for s in srcs:
            idx = idx_by.get(s)
            if idx is not None and idx not in covered:
                covered.add(idx)
                stack.append(idx)
    while stack:
        u = stack.pop()
        for v in fwd.get(u, ()):
            if v not in covered:
                covered.add(v)
                stack.append(v)

    findings: list[dict[str, Any]] = []
    for i, fn in enumerate(graph.nodes):
        if i in covered or fn.endswith("__init__.py"):
            continue
        deg = len(graph.undirected_adj[i])
        if deg >= min_degree:
            findings.append(
                {
                    "scar_type": "open_triad_untested_hub",
                    "severity": "high",
                    "file": fn,
                    "degree": deg,
                    "detail": f"Load-bearing module ({deg} static couplings) has 0 direct or transitive test coverage",
                }
            )
    if graph.files_dropped:
        for r in findings:
            r["graph_files_dropped"] = graph.files_dropped
    findings.sort(key=lambda r: (-r["degree"], r["file"]))
    return findings[:max_findings]


def autocomplete_repo(
    target_slug: str,
    target_root: str | pathlib.Path,
    prime_field: Mapping[str, Any],
    *,
    include_subdirs: Sequence[str] | None = None,
    max_files: int = 80,
    top_k_peers: int = 8,
    peer_support_threshold: float = 0.50,
    min_peer_tokens: int = 500,
    include_legacy_cap_lines: bool = False,
) -> dict[str, Any]:
    """Run BLIND 2-Stage Cross-Corpus Autocomplete:
      Stage 1 (zero-LLM, zero-dep): Calibrated Gut-Feeling hotspots + Structural Semantic Scar Scanners
        (non-atomic multi-writes, policy/allow-list/stream scars, open decisions, Python->C++ prime tagger).
      Stage 2 (Claude/LLM hydration): Hydrate only top Stage-1 hotspots/scars cleanly via Prism MCP.
    """
    root = pathlib.Path(target_root).resolve()
    sources = _collect_blind_sources(root, include_subdirs=include_subdirs, max_files=max_files)
    events_by_path: dict[str, tuple[SkeletonEvent, ...]] = {
        p: extract_skeleton(txt, p) for p, txt in sources.items()
    }
    all_events: list[SkeletonEvent] = [ev for evs in events_by_path.values() for ev in evs]

    # 1. Target fingerprint
    fp = compute_repo_fingerprint(target_slug, sources, events_by_path=events_by_path, domain="target")

    # 2. Additive Duality (12-band open gaps + intra-file Hermitian extraction seams on top 24 non-test files)
    seam_paths = sorted(
        (p for p in sources if infer_se_band(p) != "TEST"),
        key=lambda p: -estimate_tokens(sources[p]),
    )[:24]
    seam_sources = {p: sources[p] for p in seam_paths}
    seam_events = {p: events_by_path[p] for p in seam_paths}
    duality_bands = analyze_additive_duality(sources, {p: () for p in sources}, min_func_tokens=10**9)
    duality_seams = analyze_additive_duality(seam_sources, seam_events, min_func_tokens=80, top_seams=3)
    duality = {
        "closure_pct": duality_bands["closure_pct"],
        "open_gaps": duality_bands["open_gaps"],
        "extraction_seams": duality_seams["extraction_seams"],
    }

    # 3. Calibrated Continuous Gut-Feeling Asymmetry Scan (non-test production files only;
    #    prevents max(g_ref, g_obl) == 1.0 saturation by weighting ref ratio + obligation ratio + call volume!)
    gut_hotspots: list[dict[str, Any]] = []
    gut_by_file: dict[str, dict[str, Any]] = {}
    for p, evs in events_by_path.items():
        if infer_se_band(p) == "TEST" or len(evs) < 3:
            continue
        code_evs = [e for e in evs if e.kind in ("func", "async_func", "method")]
        if not code_evs:
            continue
        code_evs.sort(key=lambda e: -e.raw_tokens)
        focus_ids = [e.event_id for e in code_evs[:2]]
        elided_ids = [e.event_id for e in code_evs[2:]]
        gut = evaluate_gut_feeling(evs, {p: sources[p]}, full_ids=focus_ids, elided_ids=elided_ids, threshold=0.20, max_closure=4)
        n_closure = len(gut.closure_ids)
        # Calibrated continuous score in [0, 1] with genuine rank separation across files!
        vol_term = min(1.0, math.log1p(len(code_evs) + n_closure) / 3.5)
        cal_score = round(0.45 * gut.g_ref + 0.35 * gut.g_obl + 0.20 * vol_term, 3)
        rec_g = {
            "file": p,
            "band": infer_se_band(p),
            "gut_score": cal_score,
            "raw_gut": round(gut.gut_score, 3),
            "g_ref": round(gut.g_ref, 3),
            "g_obl": round(gut.g_obl, 3),
            "focus": focus_ids,
            "closure_primes": list(gut.closure_ids),
            "bang_fired": gut.bang_fired,
        }
        gut_by_file[p] = rec_g
        if gut.bang_fired:
            gut_hotspots.append(rec_g)
    gut_hotspots.sort(key=lambda h: (-h["gut_score"], -h["g_ref"], h["file"]))

    # 4. Architectural-Domain Nearest-Prime OSS Neighbor Projection:
    #    70% normalized 18-capability architecture profile + 30% 12-pole spectral profile
    #    (clusters by architectural function — DB/ledger/server/sandbox — not just syntax braces!)
    cap_keys = [k for k, _, _, _ in _CAP_REGEXES]

    def _embed(rec: Mapping[str, Any]) -> list[float]:
        cap_v = [math.log1p(float(rec.get("cap_density", {}).get(k, 0.0))) for k in cap_keys]
        c_norm = math.sqrt(sum(x * x for x in cap_v)) or 1.0
        cap_unit = [0.70 * (x / c_norm) for x in cap_v]
        pv = [float(x) for x in rec["pole_vec"]]
        p_norm = math.sqrt(sum(x * x for x in pv)) or 1.0
        pole_unit = [0.30 * (x / p_norm) for x in pv]
        return cap_unit + pole_unit

    t_emb = _embed(fp)
    scored_peers: list[tuple[float, Mapping[str, Any]]] = []
    for peer in prime_field.get("repos", ()):
        if peer["raw_tokens"] < min_peer_tokens:
            continue
        sim = _cosine(t_emb, _embed(peer))
        scored_peers.append((sim, peer))
    scored_peers.sort(key=lambda t: -t[0])
    top_peers = scored_peers[: max(1, top_k_peers)]

    # 5. Capability Deficit Vector against nearest mature architectural OSS peers
    deficits: list[dict[str, Any]] = []
    for key, label, _, hint in _CAP_REGEXES:
        peer_present = [p for _, p in top_peers if p["cap_present"].get(key)]
        support = len(peer_present) / max(1, len(top_peers))
        if support < peer_support_threshold:
            continue
        peer_dens = sorted(p["cap_density"].get(key, 0.0) for p in peer_present)
        peer_med = peer_dens[len(peer_dens) // 2] if peer_dens else 0.0
        t_dens = fp["cap_density"].get(key, 0.0)
        t_hits = fp["cap_hits"].get(key, 0)
        if t_hits == 0 or (peer_med > 0 and t_dens < peer_med * 0.35):
            gap_score = round(support * (1.0 - min(1.0, t_dens / max(0.5, peer_med))), 3)
            deficits.append(
                {
                    "capability": key,
                    "label": label,
                    "peer_support_pct": round(100.0 * support, 1),
                    "peer_median_density": round(peer_med, 2),
                    "target_density": round(t_dens, 2),
                    "target_hits": t_hits,
                    "gap_score": gap_score,
                    "peer_exemplars": [p["slug"] for p in peer_present[:4]],
                    "oss_mechanism": hint,
                }
            )
    deficits.sort(key=lambda d: (-d["gap_score"], -d["peer_support_pct"]))

    # 6. Stage-1 Structural Semantic Scar Scanners (proven 2-stage architecture: replaces noisy
    #    homonym regex capability projections on pure domain code with concrete structural scars!)
    scars_non_atomic = scan_non_atomic_writes(sources, events_by_path)
    scars_policy = scan_policy_scars(sources)
    scars_open = scan_open_decisions(sources)
    scars_triads = scan_open_triads(root, include_subdirs=include_subdirs)
    stage1_scars: list[dict[str, Any]] = [*scars_non_atomic, *scars_policy, *scars_triads, *scars_open]

    py_sources = {p: txt for p, txt in sources.items() if p.endswith(".py")}
    py_to_cpp_report = (
        tag_repo_for_py_to_cpp(target_slug, root, files=list(py_sources.keys()), max_py_files=40)
        if py_sources
        else None
    )

    seams_flat: list[dict[str, Any]] = []
    seams_by_file: dict[str, dict[str, Any]] = {}
    for p, srec in duality.get("extraction_seams", {}).items():
        for sm in srec.get("top_seams", ()):
            entry = {"file": p, "core_purity_pct": srec["core_purity_pct"], **sm}
            seams_flat.append(entry)
            if p not in seams_by_file:
                seams_by_file[p] = entry
    seams_flat.sort(key=lambda r: (-r["file_purity_gain_pct"], -r["tokens"]))

    # Optional legacy cross-corpus regex capability lines (opt-in only via `include_legacy_cap_lines=True`)
    prod_files = [p for p in sources if infer_se_band(p) != "TEST"]
    legacy_cap_lines: list[dict[str, Any]] = []
    if include_legacy_cap_lines:
        for df in deficits[:8]:
            cap_k = df["capability"]
            aff_rx = _CAP_AFFINITY_RX.get(cap_k)
            scored_anchors: list[tuple[float, str, int]] = []
            for p in prod_files:
                aff_hits = len(aff_rx.findall(sources[p])) if aff_rx else 0
                if aff_hits == 0:
                    continue
                g_rec = gut_by_file.get(p)
                g_val = g_rec["gut_score"] if g_rec else 0.15
                comb = math.log1p(aff_hits) * (0.4 + g_val)
                scored_anchors.append((comb, p, aff_hits))
            scored_anchors.sort(key=lambda t: (-t[0], t[1]))
            if not scored_anchors:
                continue
            _, best_file, best_aff_hits = scored_anchors[0]
            g_best = gut_by_file.get(best_file)
            s_best = seams_by_file.get(best_file)
            legacy_cap_lines.append(
                {
                    "rank": len(legacy_cap_lines) + 1,
                    "missing_prime": cap_k,
                    "label": df["label"],
                    "confidence": df["gap_score"],
                    "peer_support_pct": df["peer_support_pct"],
                    "peer_exemplars": df["peer_exemplars"],
                    "oss_mechanism": df["oss_mechanism"],
                    "local_gut_scar": best_file,
                    "local_affinity_hits": best_aff_hits,
                    "local_gut_score": g_best["gut_score"] if g_best else 0.0,
                    "local_closure_primes": g_best["closure_primes"][:3] if g_best else [],
                    "local_extraction_seam": (
                        f"{s_best['event_id']} ({s_best['lines']}, +{s_best['file_purity_gain_pct']}% purity)"
                        if s_best
                        else None
                    ),
                }
            )

    return {
        "target": target_slug,
        "root": str(root),
        "architecture": "2-stage-structural-v2",
        "blind_files_scanned": len(sources),
        "raw_tokens": fp["raw_tokens"],
        "events_count": fp["events_count"],
        "fingerprint": {
            "pole_shares": fp["pole_shares"],
            "hermitian_top3_pct": fp["hermitian_top3_pct"],
            "chirality_pct": fp["chirality_pct"],
            "band_tokens": fp["band_tokens"],
        },
        "nearest_oss_peers": [
            {"slug": p["slug"], "domain": p["domain"], "cosine": round(sim, 4), "raw_tokens": p["raw_tokens"]}
            for sim, p in top_peers
        ],
        "additive_duality": {
            "closure_pct": duality["closure_pct"],
            "open_gaps": duality["open_gaps"],
            "top_extraction_seams": seams_flat[:8],
        },
        "gut_feeling_hotspots": gut_hotspots[:10],
        "stage1_scars": stage1_scars,
        "py_to_cpp_primes": py_to_cpp_report,
        "capability_deficits": deficits[:10],
        "intuit_lines": legacy_cap_lines if include_legacy_cap_lines else stage1_scars,
    }

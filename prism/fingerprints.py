"""Auditable Agent Fingerprinting, Multi-Source Ingestion & Temporal Drift Engine (`prism.fingerprints`).

Ingests driver choice trajectories across five auditable sources into one canonical
`DriverTrip` / `PDN/1` model:
  1. `mcp_blackbox`      — `prism.audit.v1` SHA-256 hash-chained ledgers (`PrismMCPServer`)
  2. `transcript_jsonl`  — Worker tool-use JSONL logs (e.g. `.prism-cache/logs/workers/*.jsonl`)
  3. `tag_team_summary`  — `.prism_tag_team/<run>/` (upgrades to `mcp_blackbox` if audit logs exist)
  4. `knobs_ledger`      — `.prism_hub/telemetry/knobs*.jsonl` (`lab.knobs`)
  5. `replay_stream`     — `prism.replay` / `lab.evolution_matrix` JSON outputs

Privacy & Honesty Invariants:
  - Hard-refuses `~/.claude/projects` paths (enforces repo-local / Prism-telemetry boundary).
  - Never fabricates unseen tool calls from summary-only logs (`visibility` is always tracked).
  - Never reports `prism_adoption=1.0` on MCP-only black-box logs where raw `Read`/`Grep`
    bypasses are unobserved (`prism_adoption=None` unless host-read visibility is present).
  - Pure Python 3.10+ stdlib (depends only on `prism.driver_lang` and `prism.audit_ledger`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from prism.audit_ledger import (
    AUDIT_SCHEMA,
    load_audit_entries,
    verify_audit_chain,
)
from prism.driver_lang import (
    ALL_VERBS,
    HOST_READ_VERBS,
    MAP_VERBS,
    PRISM_READ_VERBS,
    PRISM_VERBS,
    DriverManeuver,
    DriverTrip,
    detect_trip_idioms,
    maneuver_from_knob_event,
    maneuver_from_tool_call,
    parse_maneuver,
)
from prism._numeric import shannon_entropy_counts as _shannon_bits
from prism._safe_io import on_disk, open_text, read_text_file, real_path
from prism.eidophone import solve_laplacian_modes

__all__ = [
    "FINGERPRINT_VERSION",
    "AXIS_NAMES",
    "ROAD_CLASSES",
    "HOST_VISIBLE_LEVELS",
    "AgentFingerprint",
    "classify_trip_road",
    "compute_sideband_entropy",
    "fold_trip_contacts",
    "cluster_verbs_blind",
    "cluster_trips_blind",
    "format_cluster_report",
    "ingest_audit_ledger",
    "ingest_worker_transcript",
    "ingest_tag_team_dir",
    "ingest_knobs_ledger",
    "ingest_replay_results",
    "ingest_path",
    "ingest_sources",
    "build_fingerprint",
    "build_fingerprints_by_model",
    "jensen_shannon_divergence",
    "cosine_similarity",
    "compare_fingerprints",
    "track_fingerprint_drift",
    "identify_driver",
    "evaluate_leave_one_out",
    "format_fingerprint_report",
]

FINGERPRINT_VERSION = "FPR/1"
AXIS_NAMES: tuple[str, ...] = (
    "prism_adoption",
    "map_discipline",
    "symbol_precision",
    "knob_tuning",
    "batch_leverage",
    "kv_cruise",
    "edit_surgicality",
    "reliability",
)
HOST_VISIBLE_LEVELS: frozenset[str] = frozenset({"transcript_jsonl", "replay_stream"})
ROAD_CLASSES: tuple[str, ...] = ("code_map", "binary_audit", "knob_deck", "host_only", "summary_only")
_BATCHABLE_VERBS: frozenset[str] = frozenset({"SKL", "PKT", "SPC", "SES"})
_CODE_PRISM_VERBS: frozenset[str] = frozenset({"SKL", "HYD", "SES", "SPC", "PKT"})


def classify_trip_road(trip: DriverTrip) -> str:
    """Classify the task 'road' a trip drove on so driver comparisons don't confound task type with model style.

    - `summary_only`: no turn-level maneuvers observed
    - `knob_deck`: `lab.knobs` telemetry session (`KNB` maneuvers)
    - `code_map`: uses code-structure Prism controls (`SKL`, `HYD`, `SES`, `SPC`, `PKT`)
    - `binary_audit`: Prism calls are strictly binary/log inspection (`BIN`, `LOG`)
    - `host_only`: maneuvers observed, zero Prism calls (pure host bypass / raw tools)
    """
    if not trip.maneuvers:
        return "summary_only"
    verbs = {m.verb for m in trip.maneuvers}
    if "KNB" in verbs and not (verbs & set(PRISM_VERBS)):
        return "knob_deck"
    p_verbs = verbs & set(PRISM_VERBS)
    if not p_verbs:
        return "host_only"
    if p_verbs & _CODE_PRISM_VERBS:
        return "code_map"
    return "binary_audit"


def _assert_safe_ingest_path(path: str | Path) -> Path:
    """Enforce data boundary: refuse reading `~/.claude/projects` transcripts."""
    p = real_path(os.path.expanduser(str(path)))
    parts_low = [pt.lower() for pt in p.parts]
    for i in range(len(parts_low) - 1):
        if parts_low[i] == ".claude" and parts_low[i + 1] == "projects":
            raise PermissionError(
                "Refusing to read ~/.claude/projects transcripts (outside Prism audit boundary)."
            )
    return Path(on_disk(p, below=True))


def _median(vals: Sequence[float | int]) -> float | None:
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return round(s[mid], 3)
    return round(0.5 * (s[mid - 1] + s[mid]), 3)


def _mean(vals: Sequence[float | int]) -> float | None:
    if not vals:
        return None
    return round(sum(float(v) for v in vals) / len(vals), 3)


def compute_sideband_entropy(maneuvers: Sequence[DriverManeuver]) -> dict[str, Any]:
    """Compute synonymous driver sideband entropy `H(VERB+MODS) - H(VERB)` over Prism maneuvers.

    Biological twin of `H_codon - H_AA` (SARS-CoV-2 WT 1.359 -> Pfizer 0.737 -> Moderna 0.312):
    measures how much extra information a driver packs into choice modifiers (budgets, `k`, `top_n`,
    addressing, modes, overrides) inside each control verb.
    """
    p_mvs = [m for m in maneuvers if m.is_prism]
    if not p_mvs:
        return {
            "prism_calls": 0,
            "verb_entropy_bits": None,
            "spelling_entropy_bits": None,
            "sideband_entropy_bits": None,
            "unique_prism_spellings": 0,
        }
    verb_c = Counter(m.verb for m in p_mvs)
    spell_c = Counter(f"{m.verb}[{' '.join(m.modifiers)}]" for m in p_mvs)
    h_verb = _shannon_bits(verb_c)
    h_spell = _shannon_bits(spell_c)
    h_side = max(0.0, h_spell - h_verb)
    return {
        "prism_calls": len(p_mvs),
        "verb_entropy_bits": round(h_verb, 3),
        "spelling_entropy_bits": round(h_spell, 3),
        "sideband_entropy_bits": round(h_side, 3),
        "unique_prism_spellings": len(spell_c),
    }


def fold_trip_contacts(maneuvers: Sequence[DriverManeuver]) -> dict[str, Any]:
    """Fold a 1D maneuver trace into its 3D same-file contact graph via privacy-safe `path_hashes`.

    Biological twin of 1D amino-acid ribbon vs. 3D folded protein contacts: consecutive touches on
    the same target file (`path_hash_8`) bridge intervening `Bash` ('intron') turns, exposing real
    `SKL -> HYD -> EDT/WRT` circuits hidden in flat lag-1 bigrams.
    """
    flat_pairs = 0
    flat_prism_action = 0
    for a, b in zip(maneuvers, maneuvers[1:]):
        flat_pairs += 1
        if a.verb in ("SKL", "HYD") and b.verb in ("HYD", "EDT", "WRT"):
            flat_prism_action += 1

    contacts: Counter[str] = Counter()
    intron_spans: list[int] = []
    last_touch: dict[str, tuple[int, str]] = {}
    folded_prism_action = 0
    total_contacts = 0

    for idx, mv in enumerate(maneuvers):
        if not mv.path_hashes:
            continue
        for ph in mv.path_hashes:
            if ph in last_touch:
                prev_idx, prev_v = last_touch[ph]
                gap = idx - prev_idx - 1
                if gap > 0:
                    intron_spans.append(gap)
                key = f"{prev_v}->{mv.verb}"
                contacts[key] += 1
                total_contacts += 1
                if prev_v in ("SKL", "HYD") and mv.verb in ("HYD", "EDT", "WRT"):
                    folded_prism_action += 1
            last_touch[ph] = (idx, mv.verb)

    flat_pct = round(100.0 * flat_prism_action / flat_pairs, 2) if flat_pairs > 0 else 0.0
    folded_pct = round(100.0 * folded_prism_action / total_contacts, 2) if total_contacts > 0 else 0.0
    lift = round(folded_pct / flat_pct, 2) if (flat_pct > 0.0 and total_contacts > 0) else None
    return {
        "total_contacts": total_contacts,
        "intron_bridged_contacts": len(intron_spans),
        "median_intron_span": _median(intron_spans),
        "max_intron_span": max(intron_spans) if intron_spans else None,
        "flat_prism_action_pct": flat_pct,
        "folded_prism_action_pct": folded_pct,
        "signal_lift": lift,
        "contact_counts": dict(contacts.most_common(12)),
    }


# ---------------------------------------------------------------------------
# 1. Five Auditable Source Ingesters
# ---------------------------------------------------------------------------


def ingest_audit_ledger(path: str | Path) -> list[DriverTrip]:
    """Ingest a `prism.audit.v1` SHA-256 hash-chained JSONL ledger (verifying chain integrity)."""
    p = _assert_safe_ingest_path(path)
    ver = verify_audit_chain(p)
    if ver.entry_count == 0:
        return []
    entries = load_audit_entries(p)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in entries:
        drv = rec.get("driver") if isinstance(rec.get("driver"), Mapping) else {}
        model = str(drv.get("model") or drv.get("agent") or "unknown")
        sid = str(rec.get("session_id") or p.stem)
        grouped[(sid, model)].append(rec)

    trips: list[DriverTrip] = []
    for (sid, model), recs in sorted(grouped.items()):
        maneuvers: list[DriverManeuver] = []
        agent = "unknown"
        ts_list: list[str] = []
        for rec in recs:
            drv = rec.get("driver") if isinstance(rec.get("driver"), Mapping) else {}
            if agent == "unknown" and drv.get("agent"):
                agent = str(drv["agent"])
            ts = str(rec.get("ts") or "")
            if ts:
                ts_list.append(ts)
            pdn_s = str(rec.get("pdn") or "")
            if not pdn_s:
                continue
            try:
                parsed = parse_maneuver(pdn_s)
            except ValueError:
                continue
            ch = rec.get("choices") if isinstance(rec.get("choices"), Mapping) else {}
            tel = rec.get("telemetry") if isinstance(rec.get("telemetry"), Mapping) else {}
            exts = tuple(str(e) for e in (ch.get("extensions") or ()) if isinstance(e, str))
            p_hashes = tuple(str(h) for h in (ch.get("path_hashes_8") or ()) if isinstance(h, str))
            tuned = tuple(str(t) for t in (ch.get("tuned_knobs") or parsed.tuned_knobs) if isinstance(t, str))
            maneuvers.append(
                DriverManeuver(
                    verb=parsed.verb,
                    modifiers=parsed.modifiers,
                    outcome=parsed.outcome,
                    raw_tokens=parsed.raw_tokens,
                    out_tokens=parsed.out_tokens,
                    ratio=parsed.ratio,
                    elapsed_ms=parsed.elapsed_ms,
                    tool_name=str(rec.get("tool") or ""),
                    tuned_knobs=tuned,
                    file_count=int(ch.get("file_count", parsed.file_count) or 0),
                    extensions=exts,
                    path_hashes=p_hashes,
                    error_code=str(tel.get("error_code") or ""),
                    ts=ts,
                    seq=int(rec.get("seq") or len(maneuvers) + 1),
                )
            )
        trips.append(
            DriverTrip(
                trip_id=sid,
                model=model,
                agent=agent,
                visibility="mcp_blackbox",
                source=p.name,
                started_at=min(ts_list) if ts_list else "",
                ended_at=max(ts_list) if ts_list else "",
                maneuvers=tuple(maneuvers),
                summary_metrics={
                    "chain_verified": ver.ok,
                    "head_sha256": ver.head_sha256,
                    "chain_errors": list(ver.errors),
                },
            )
        )
    return trips


def ingest_worker_transcript(path: str | Path) -> list[DriverTrip]:
    """Ingest a worker JSONL tool-use transcript (e.g., `.prism-cache/logs/workers/*.jsonl`)."""
    p = _assert_safe_ingest_path(path)
    if not p.is_file():
        return []

    tool_uses: list[tuple[str, str, str, str, dict[str, Any]]] = []  # (ts, model, tid, name, inp)
    results: dict[str, tuple[bool, str]] = {}
    model_counts: Counter[str] = Counter()
    seen_msg_ids: set[str] = set()
    usage_totals = {"input_tokens": 0, "cache_creation_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0}
    ts_list: list[str] = []
    prism_in_init = False
    session_id = p.stem

    with open_text(p) as fh:
        for line in fh:
            s = line.strip()
            if not s or not s.startswith("{"):
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            ts = rec.get("timestamp") or rec.get("written_at")
            ts_s = str(ts) if isinstance(ts, str) and ts else ""
            if ts_s:
                ts_list.append(ts_s)

            if rec.get("type") == "system" and rec.get("subtype") == "init":
                if rec.get("session_id"):
                    session_id = str(rec["session_id"])
                tools_list = rec.get("tools")
                if isinstance(tools_list, list) and any("prism" in str(t).lower() for t in tools_list):
                    prism_in_init = True
                continue

            msg = rec.get("message")
            if not isinstance(msg, dict):
                continue
            m = msg.get("model")
            m_str = str(m) if isinstance(m, str) and m and m != "<synthetic>" else ""
            if m_str:
                mid = str(msg.get("id") or "")
                if mid and mid not in seen_msg_ids:
                    seen_msg_ids.add(mid)
                    u = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                    usage_totals["input_tokens"] += int(u.get("input_tokens") or 0)
                    usage_totals["cache_creation_tokens"] += int(u.get("cache_creation_input_tokens") or 0)
                    usage_totals["cache_read_tokens"] += int(u.get("cache_read_input_tokens") or 0)
                    usage_totals["output_tokens"] += int(u.get("output_tokens") or 0)

            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "tool_use":
                    tname = str(blk.get("name") or "")
                    inp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                    tid = str(blk.get("id") or "")
                    tool_uses.append((ts_s, m_str, tid, tname, inp))
                    if m_str:
                        model_counts[m_str] += 1
                elif bt == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    raw_c = blk.get("content")
                    if isinstance(raw_c, list):
                        txt = "\n".join(str(x.get("text") or "") for x in raw_c if isinstance(x, dict))
                    else:
                        txt = str(raw_c or "")
                    results[tid] = (bool(blk.get("is_error")), txt)

    if not model_counts and not tool_uses:
        return []

    primary_model = model_counts.most_common(1)[0][0] if model_counts else "unknown"
    prism_available = prism_in_init or any("prism" in tu[3].lower() for tu in tool_uses)
    maneuvers: list[DriverManeuver] = []
    seen_map = False
    for idx, (ts_s, m_str, tid, tname, inp) in enumerate(tool_uses, start=1):
        # Attribute sub-agent haiku/synthetic calls separately only if primary matches
        if m_str and m_str != primary_model:
            continue
        is_err, res_txt = results.get(tid, (False, ""))
        parsed_resp: Mapping[str, Any] | None = None
        if res_txt.strip().startswith("{"):
            try:
                obj = json.loads(res_txt)
                if isinstance(obj, dict):
                    parsed_resp = obj
            except json.JSONDecodeError:
                parsed_resp = None
        elif tid in results and not is_err:
            parsed_resp = {"ok": True}

        mv = maneuver_from_tool_call(
            tname,
            inp,
            parsed_resp,
            is_error=is_err,
            error_text=res_txt[:200] if is_err else "",
            prior_mapped=seen_map,
            prism_available=prism_available,
            ts=ts_s,
            seq=idx,
        )
        if mv.verb in MAP_VERBS and not mv.is_error:
            seen_map = True
        maneuvers.append(mv)

    denom = usage_totals["input_tokens"] + usage_totals["cache_creation_tokens"] + usage_totals["cache_read_tokens"]
    cache_hit_pct = round(100.0 * usage_totals["cache_read_tokens"] / denom, 1) if denom > 0 else None
    summary: dict[str, Any] = {
        "prism_available": prism_available,
        "assistant_turns": len(seen_msg_ids),
        "input_tokens": usage_totals["input_tokens"],
        "cache_creation_tokens": usage_totals["cache_creation_tokens"],
        "cache_read_tokens": usage_totals["cache_read_tokens"],
        "output_tokens": usage_totals["output_tokens"],
    }
    if cache_hit_pct is not None:
        summary["cache_hit_pct"] = cache_hit_pct

    agent = "claude" if "claude" in primary_model.lower() else "worker"
    return [
        DriverTrip(
            trip_id=f"{p.stem}:{session_id[:8]}",
            model=primary_model,
            agent=agent,
            visibility="transcript_jsonl",
            source=p.name,
            started_at=min(ts_list) if ts_list else "",
            ended_at=max(ts_list) if ts_list else "",
            maneuvers=tuple(maneuvers),
            summary_metrics=summary,
        )
    ]


def ingest_tag_team_dir(path: str | Path) -> list[DriverTrip]:
    """Ingest a `.prism_tag_team` run dir (or parent dir of runs) honestly by visibility."""
    root = _assert_safe_ingest_path(path)
    if not root.is_dir():
        return []

    run_dirs: list[Path] = []
    if (root / "board.jsonl").is_file() or any(root.glob("*.raw.log")) or any(root.glob("*.prism_audit.jsonl")):
        run_dirs = [root]
    else:
        for child in sorted(root.iterdir()):
            if child.is_dir() and (
                (child / "board.jsonl").is_file()
                or any(child.glob("*.raw.log"))
                or any(child.glob("*.prism_audit.jsonl"))
            ):
                run_dirs.append(child)

    trips: list[DriverTrip] = []
    for rdir in run_dirs:
        # Check for black-box audit logs first (highest fidelity!)
        audit_by_worker: dict[str, Path] = {}
        for af in sorted(rdir.glob("*.prism_audit.jsonl")):
            wid = af.name[: -len(".prism_audit.jsonl")]
            audit_by_worker[wid] = af

        raw_by_worker: dict[str, Path] = {}
        for rf in sorted(rdir.glob("*.raw.log")):
            wid = rf.name[: -len(".raw.log")]
            raw_by_worker[wid] = rf

        workers = sorted(set(audit_by_worker.keys()) | set(raw_by_worker.keys()))
        for wid in workers:
            raw_meta: dict[str, Any] = {}
            raw_model = ""
            raw_runner = "claude"
            if wid in raw_by_worker:
                raw_txt = read_text_file(raw_by_worker[wid]).strip()
                if raw_txt.startswith("{"):
                    try:
                        obj = json.loads(raw_txt)
                    except json.JSONDecodeError:
                        obj = None
                    if isinstance(obj, dict):
                        mu = obj.get("modelUsage") if isinstance(obj.get("modelUsage"), dict) else {}
                        models = sorted(str(k) for k in mu.keys() if isinstance(k, str) and k.strip())
                        raw_model = models[0] if models else ""
                        u = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                        in_t = int(u.get("input_tokens") or 0)
                        cc_t = int(u.get("cache_creation_input_tokens") or 0)
                        cr_t = int(u.get("cache_read_input_tokens") or 0)
                        out_t = int(u.get("output_tokens") or 0)
                        denom = in_t + cc_t + cr_t
                        raw_meta = {
                            "num_turns": int(obj.get("num_turns") or 0),
                            "total_cost_usd": float(obj.get("total_cost_usd") or 0.0),
                            "input_tokens": in_t,
                            "cache_creation_tokens": cc_t,
                            "cache_read_tokens": cr_t,
                            "output_tokens": out_t,
                            "cache_hit_pct": round(100.0 * cr_t / denom, 1) if denom > 0 else None,
                            "subtype": str(obj.get("subtype") or ""),
                            "permission_denials": len(obj.get("permission_denials") or []),
                        }

            if wid in audit_by_worker:
                at = ingest_audit_ledger(audit_by_worker[wid])
                for t in at:
                    merged_metrics = dict(raw_meta)
                    merged_metrics.update(dict(t.summary_metrics))
                    trips.append(
                        DriverTrip(
                            trip_id=f"{rdir.name}:{wid}",
                            model=raw_model or t.model,
                            agent=t.agent or raw_runner,
                            visibility="mcp_blackbox",
                            source=f"{rdir.name}/{wid}.prism_audit.jsonl",
                            started_at=t.started_at,
                            ended_at=t.ended_at,
                            maneuvers=t.maneuvers,
                            summary_metrics=merged_metrics,
                        )
                    )
            elif raw_meta:
                # Summary-only historical run (honestly tagged; zero fabricated tool calls)
                trips.append(
                    DriverTrip(
                        trip_id=f"{rdir.name}:{wid}",
                        model=raw_model or "unknown",
                        agent=raw_runner,
                        visibility="tag_team_summary",
                        source=f"{rdir.name}/{wid}.raw.log",
                        maneuvers=(),
                        summary_metrics=raw_meta,
                    )
                )
    return trips


def ingest_knobs_ledger(path: str | Path) -> list[DriverTrip]:
    """Ingest a `lab/knobs.py` telemetry ledger (`knobs.jsonl` / `knobs_gex_replay.jsonl`)."""
    p = _assert_safe_ingest_path(path)
    if not p.is_file():
        return []
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open_text(p) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or not s.startswith("{"):
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "knob" in rec and "session_id" in rec:
                by_session[str(rec["session_id"])].append(rec)

    trips: list[DriverTrip] = []
    for sid, recs in sorted(by_session.items()):
        agents = Counter(str(r.get("agent") or "unknown") for r in recs)
        primary_agent = agents.most_common(1)[0][0]
        mvs = tuple(maneuver_from_knob_event(r, seq=i) for i, r in enumerate(recs, start=1))
        ts_vals = [str(r.get("ts")) for r in recs if r.get("ts") is not None]
        trips.append(
            DriverTrip(
                trip_id=sid,
                model=f"knobs:{primary_agent}",
                agent=primary_agent,
                visibility="knobs_ledger",
                source=p.name,
                started_at=min(ts_vals) if ts_vals else "",
                ended_at=max(ts_vals) if ts_vals else "",
                maneuvers=mvs,
                summary_metrics={"knob_events": len(mvs)},
            )
        )
    return trips


def ingest_replay_results(path: str | Path) -> list[DriverTrip]:
    """Ingest `prism.replay` / `lab.evolution_matrix` JSON result files."""
    p = _assert_safe_ingest_path(path)
    if not p.is_file():
        return []
    try:
        data = json.loads(read_text_file(p))
    except json.JSONDecodeError:
        return []

    records: list[dict[str, Any]] = []
    if isinstance(data, list):
        records = [r for r in data if isinstance(r, dict)]
    elif isinstance(data, dict):
        if "results" in data and isinstance(data["results"], list):
            records = [r for r in data["results"] if isinstance(r, dict)]
        elif "live_matrix" in data and isinstance(data["live_matrix"], list):
            records = [r for r in data["live_matrix"] if isinstance(r, dict)]
        elif "arm_name" in data:
            records = [data]

    trips: list[DriverTrip] = []
    for i, rec in enumerate(records, start=1):
        usage = rec.get("agent_usage") if isinstance(rec.get("agent_usage"), dict) else {}
        backend = str(rec.get("backend") or usage.get("backend") or "unknown")
        model = str(usage.get("resolved_model") or usage.get("model") or rec.get("model") or backend)
        arm = str(rec.get("arm_name") or f"arm_{i}")
        raw_trace = rec.get("driver_trace")
        maneuvers: list[DriverManeuver] = []
        if isinstance(raw_trace, list):
            for idx, tr in enumerate(raw_trace, start=1):
                if isinstance(tr, dict) and tr.get("pdn"):
                    try:
                        parsed = parse_maneuver(str(tr["pdn"]))
                        maneuvers.append(
                            DriverManeuver(
                                verb=parsed.verb,
                                modifiers=parsed.modifiers,
                                outcome=parsed.outcome,
                                raw_tokens=parsed.raw_tokens,
                                out_tokens=parsed.out_tokens,
                                ratio=parsed.ratio,
                                elapsed_ms=parsed.elapsed_ms,
                                tool_name=str(tr.get("tool_name") or ""),
                                tuned_knobs=tuple(tr.get("tuned_knobs") or parsed.tuned_knobs),
                                file_count=int(tr.get("file_count", parsed.file_count) or 0),
                                path_hashes=tuple(str(h) for h in (tr.get("path_hashes") or ()) if isinstance(h, str)),
                                seq=idx,
                            )
                        )
                    except ValueError:
                        continue
        vis = "replay_stream" if maneuvers else "replay_summary"
        in_t = int(usage.get("input_tokens") or 0)
        cc_t = int(usage.get("cache_creation_input_tokens") or 0)
        cr_t = int(usage.get("cache_read_input_tokens") or 0)
        out_t = int(usage.get("output_tokens") or 0)
        denom = in_t + cc_t + cr_t
        metrics: dict[str, Any] = {
            "verify_passed": bool(rec.get("verify_passed", False)),
            "assistant_turns": int(rec.get("assistant_turns") or 0),
            "tool_turns": int(rec.get("tool_turns") or 0),
            "elapsed_seconds": float(rec.get("elapsed_seconds") or 0.0),
            "watchdog_status": str(rec.get("watchdog_status") or ""),
            "input_tokens": in_t,
            "cache_creation_tokens": cc_t,
            "cache_read_tokens": cr_t,
            "output_tokens": out_t,
        }
        if denom > 0:
            metrics["cache_hit_pct"] = round(100.0 * cr_t / denom, 1)
        trips.append(
            DriverTrip(
                trip_id=f"{p.stem}:{arm}",
                model=model,
                agent=backend,
                visibility=vis,
                source=p.name,
                maneuvers=tuple(maneuvers),
                summary_metrics=metrics,
            )
        )
    return trips


def _peek_jsonl_kind(path: Path) -> str:
    """Classify a `.jsonl` file by peeking its first non-empty JSON record."""
    try:
        with open_text(path) as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    return "unknown"
                if obj.get("schema") == AUDIT_SCHEMA or ("entry_sha256" in obj and "pdn" in obj):
                    return "audit_ledger"
                if "knob" in obj and "session_id" in obj:
                    return "knobs_ledger"
                if obj.get("type") in ("system", "assistant", "user", "result"):
                    return "worker_transcript"
                return "unknown"
    except (OSError, json.JSONDecodeError):
        return "unknown"
    return "unknown"


def ingest_path(path: str | Path) -> list[DriverTrip]:
    """Auto-detect and ingest any supported audit file or telemetry directory."""
    p = _assert_safe_ingest_path(path)
    if p.is_file():
        suf = p.suffix.lower()
        if suf == ".jsonl":
            kind = _peek_jsonl_kind(p)
            if kind == "audit_ledger":
                return ingest_audit_ledger(p)
            if kind == "knobs_ledger":
                return ingest_knobs_ledger(p)
            if kind == "worker_transcript":
                return ingest_worker_transcript(p)
            return []
        if suf == ".json":
            return ingest_replay_results(p)
        return []

    if p.is_dir():
        # Tag-team directory?
        if p.name == ".prism_tag_team" or (p / "board.jsonl").is_file() or any(p.glob("*.raw.log")):
            return ingest_tag_team_dir(p)
        trips: list[DriverTrip] = []
        for child in sorted(p.iterdir()):
            if child.name.startswith(".") and child.name not in (".prism_tag_team", ".prism_hub", ".prism-cache"):
                continue
            if child.is_file() and child.suffix.lower() in (".jsonl", ".json"):
                trips.extend(ingest_path(child))
            elif child.is_dir() and child.name in (".prism_tag_team", "telemetry", "workers"):
                trips.extend(ingest_path(child))
        return trips
    return []


def ingest_sources(paths: Sequence[str | Path]) -> list[DriverTrip]:
    """Ingest multiple files or directories into one unified list of `DriverTrip`s."""
    all_trips: list[DriverTrip] = []
    for raw in paths:
        all_trips.extend(ingest_path(raw))
    return all_trips


# ---------------------------------------------------------------------------
# 2. Agent Fingerprint Construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentFingerprint:
    """Auditable behavioral signature of an agent/model driving Prism."""

    model: str
    trips: int
    total_maneuvers: int
    prism_maneuvers: int
    visibility_counts: Mapping[str, int]
    road_counts: Mapping[str, int]
    chains_verified: int
    chains_broken: int
    first_ts: str
    last_ts: str
    prism_control_dist: Mapping[str, float]
    action_dist: Mapping[str, float]
    prism_verb_counts: Mapping[str, int]
    host_verb_counts: Mapping[str, int]
    axes: Mapping[str, float | None]
    idiom_counts: Mapping[str, int]
    top_prism_bigrams: tuple[tuple[str, int], ...]
    top_action_bigrams: tuple[tuple[str, int], ...]
    top_3d_contacts: tuple[tuple[str, int], ...]
    fold_summary: Mapping[str, Any]
    sideband_entropy_bits: float | None
    param_profile: Mapping[str, Any]
    efficiency: Mapping[str, Any]
    fingerprint_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FINGERPRINT_VERSION,
            "model": self.model,
            "fingerprint_code": self.fingerprint_code,
            "trips": self.trips,
            "total_maneuvers": self.total_maneuvers,
            "prism_maneuvers": self.prism_maneuvers,
            "visibility_counts": dict(self.visibility_counts),
            "road_counts": dict(self.road_counts),
            "chains_verified": self.chains_verified,
            "chains_broken": self.chains_broken,
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "prism_control_dist": dict(self.prism_control_dist),
            "action_dist": dict(self.action_dist),
            "prism_verb_counts": dict(self.prism_verb_counts),
            "host_verb_counts": dict(self.host_verb_counts),
            "axes": dict(self.axes),
            "sideband_entropy_bits": self.sideband_entropy_bits,
            "idiom_counts": dict(self.idiom_counts),
            "top_prism_bigrams": [[k, v] for k, v in self.top_prism_bigrams],
            "top_action_bigrams": [[k, v] for k, v in self.top_action_bigrams],
            "top_3d_contacts": [[k, v] for k, v in self.top_3d_contacts],
            "fold_summary": dict(self.fold_summary),
            "param_profile": dict(self.param_profile),
            "efficiency": dict(self.efficiency),
        }


def _format_axis_short(val: float | None) -> str:
    if val is None:
        return "na"
    return f"{val:.2f}".lstrip("0") if val < 1.0 else "1.0"


def build_fingerprint(model: str, trips: Sequence[DriverTrip]) -> AgentFingerprint:
    """Compute a complete, honest `AgentFingerprint` from a model's `DriverTrip`s."""
    vis_counts: Counter[str] = Counter()
    road_counts: Counter[str] = Counter()
    prism_verbs: Counter[str] = Counter()
    host_verbs: Counter[str] = Counter()
    all_verb_counts: Counter[str] = Counter()
    idiom_counts: Counter[str] = Counter()
    prism_bigrams: Counter[str] = Counter()
    action_bigrams: Counter[str] = Counter()
    all_prism_mvs: list[DriverManeuver] = []
    contacts_3d: Counter[str] = Counter()
    fold_intron_spans: list[int] = []
    fold_flat_pairs = 0
    fold_flat_pa = 0
    fold_total_contacts = 0
    fold_pa_contacts = 0

    chains_verified = 0
    chains_broken = 0
    ts_all: list[str] = []

    # Axis accumulators
    host_vis_prism_reads = 0
    host_vis_raw_reads = 0
    hyd_total = 0
    hyd_mapped = 0
    sym_addr_num = 0
    sym_addr_den = 0
    tuned_prism = 0
    batch_num = 0
    batch_den = 0
    ses_total = 0
    edt_total = 0
    wrt_total = 0
    prism_err_total = 0

    # Parameter profile accumulators
    skel_budgets: list[int] = []
    skel_files: list[int] = []
    skel_total = 0
    skel_with_task = 0
    skel_with_sc = 0
    skel_with_eq = 0
    hyd_lines = 0
    hyd_evts = 0
    hyd_allow_large = 0
    bin_total = 0
    bin_custom_k = 0
    bin_custom_n = 0
    log_total = 0
    log_explicit_kind = 0
    dsc_ritual_trips = 0
    prism_active_trips = 0

    # Efficiency & summary accumulators
    raw_tok_sum = 0
    out_tok_sum = 0
    ratios: list[float] = []
    pt_count = 0
    trunc_count = 0
    deny_count = 0
    err_count = 0
    cache_hits: list[float] = []
    costs: list[float] = []
    turns_list: list[int] = []
    out_per_trip: list[int] = []

    total_maneuvers = 0
    prism_maneuvers = 0

    for trip in trips:
        vis_counts[trip.visibility] += 1
        road_counts[classify_trip_road(trip)] += 1
        if trip.started_at:
            ts_all.append(trip.started_at)
        if trip.ended_at:
            ts_all.append(trip.ended_at)
        sm = trip.summary_metrics or {}
        if "chain_verified" in sm:
            if sm["chain_verified"]:
                chains_verified += 1
            else:
                chains_broken += 1
        if sm.get("cache_hit_pct") is not None:
            cache_hits.append(float(sm["cache_hit_pct"]))
        if sm.get("total_cost_usd") is not None:
            costs.append(float(sm["total_cost_usd"]))
        t_turns = sm.get("num_turns") or sm.get("assistant_turns")
        if isinstance(t_turns, (int, float)) and t_turns > 0:
            turns_list.append(int(t_turns))
        if isinstance(sm.get("output_tokens"), (int, float)) and sm["output_tokens"] > 0:
            out_per_trip.append(int(sm["output_tokens"]))

        mvs = trip.maneuvers
        total_maneuvers += len(mvs)
        trip_idioms = detect_trip_idioms(mvs)
        for k, v in trip_idioms.items():
            idiom_counts[k] += v
        if trip_idioms.get("DISCOVERY_RITUAL"):
            dsc_ritual_trips += 1

        p_seq = [m for m in mvs if m.is_prism]
        if p_seq:
            prism_active_trips += 1
        prism_maneuvers += len(p_seq)

        is_host_visible = trip.visibility in HOST_VISIBLE_LEVELS
        for mv in mvs:
            all_verb_counts[mv.verb] += 1
            if mv.is_prism:
                prism_verbs[mv.verb] += 1
                if is_host_visible and mv.verb in PRISM_READ_VERBS:
                    host_vis_prism_reads += 1
                if mv.is_tuned:
                    tuned_prism += 1
                if mv.verb in _BATCHABLE_VERBS:
                    batch_den += 1
                    if mv.file_count >= 2:
                        batch_num += 1
                if mv.verb == "SES":
                    ses_total += 1
                    if "@delta" in mv.modifiers and ("#hyd" in mv.modifiers or "#cue" in mv.modifiers):
                        sym_addr_den += 1
                        if "#hyd" in mv.modifiers:
                            sym_addr_num += 1
                elif mv.verb == "SKL":
                    skel_total += 1
                    if mv.file_count > 0:
                        skel_files.append(mv.file_count)
                    if "+task" in mv.modifiers:
                        skel_with_task += 1
                    if "+sc" in mv.modifiers:
                        skel_with_sc += 1
                    if "+eq" in mv.modifiers:
                        skel_with_eq += 1
                    for mod in mv.modifiers:
                        if mod.startswith("b") and mod[1:].isdigit():
                            skel_budgets.append(int(mod[1:]))
                elif mv.verb == "HYD":
                    hyd_total += 1
                    if not mv.is_blind:
                        hyd_mapped += 1
                    has_evt = "#evt" in mv.modifiers or "#mix" in mv.modifiers
                    has_ln = "#ln" in mv.modifiers or "#mix" in mv.modifiers
                    if has_evt or has_ln:
                        sym_addr_den += 1
                        if has_evt:
                            sym_addr_num += 1
                            hyd_evts += 1
                        if has_ln:
                            hyd_lines += 1
                    if "!large" in mv.modifiers:
                        hyd_allow_large += 1
                elif mv.verb == "BIN":
                    bin_total += 1
                    if "k" in mv.tuned_knobs:
                        bin_custom_k += 1
                    if "top_n" in mv.tuned_knobs:
                        bin_custom_n += 1
                elif mv.verb == "LOG":
                    log_total += 1
                    if any(t.startswith("kind:") for t in mv.tuned_knobs):
                        log_explicit_kind += 1

                if mv.outcome == "pt":
                    pt_count += 1
                elif mv.outcome == "trunc":
                    trunc_count += 1
                elif mv.outcome == "deny":
                    deny_count += 1
                    prism_err_total += 1
                elif mv.outcome == "err":
                    err_count += 1
                    prism_err_total += 1

                if mv.raw_tokens is not None and mv.out_tokens is not None and mv.raw_tokens > 0:
                    raw_tok_sum += mv.raw_tokens
                    out_tok_sum += mv.out_tokens
                if mv.ratio is not None and mv.ratio > 0:
                    ratios.append(mv.ratio)
            else:
                host_verbs[mv.verb] += 1
                if mv.verb == "KNB":
                    if mv.raw_tokens is not None and mv.out_tokens is not None and mv.raw_tokens > 0:
                        raw_tok_sum += mv.raw_tokens
                        out_tok_sum += mv.out_tokens
                    if mv.ratio is not None and mv.ratio > 0:
                        ratios.append(mv.ratio)
                if is_host_visible and mv.verb in HOST_READ_VERBS:
                    host_vis_raw_reads += 1
                if mv.verb == "EDT":
                    edt_total += 1
                elif mv.verb == "WRT":
                    wrt_total += 1

        for a, b in zip(p_seq, p_seq[1:]):
            prism_bigrams[f"{a.verb}->{b.verb}"] += 1
        for a, b in zip(mvs, mvs[1:]):
            action_bigrams[f"{a.verb}->{b.verb}"] += 1
        all_prism_mvs.extend(p_seq)

        # Accumulate 3D same-file folded contacts per trip (never crossing session boundaries)
        last_touch: dict[str, tuple[int, str]] = {}
        for a, b in zip(mvs, mvs[1:]):
            fold_flat_pairs += 1
            if a.verb in ("SKL", "HYD") and b.verb in ("HYD", "EDT", "WRT"):
                fold_flat_pa += 1
        for idx_m, mv in enumerate(mvs):
            for ph in mv.path_hashes:
                if ph in last_touch:
                    prev_idx, prev_v = last_touch[ph]
                    gap = idx_m - prev_idx - 1
                    if gap > 0:
                        fold_intron_spans.append(gap)
                    contacts_3d[f"{prev_v}->{mv.verb}"] += 1
                    fold_total_contacts += 1
                    if prev_v in ("SKL", "HYD") and mv.verb in ("HYD", "EDT", "WRT"):
                        fold_pa_contacts += 1
                last_touch[ph] = (idx_m, mv.verb)

    prism_dist = {
        v: round(prism_verbs[v] / prism_maneuvers, 4) if prism_maneuvers > 0 else 0.0
        for v in PRISM_VERBS
    }
    action_dist = {
        v: round(all_verb_counts[v] / total_maneuvers, 4) if total_maneuvers > 0 else 0.0
        for v in ALL_VERBS
    }

    axes: dict[str, float | None] = {
        "prism_adoption": (
            round(host_vis_prism_reads / (host_vis_prism_reads + host_vis_raw_reads), 3)
            if (host_vis_prism_reads + host_vis_raw_reads) > 0
            else None
        ),
        "map_discipline": round(hyd_mapped / hyd_total, 3) if hyd_total > 0 else None,
        "symbol_precision": round(sym_addr_num / sym_addr_den, 3) if sym_addr_den > 0 else None,
        "knob_tuning": round(tuned_prism / prism_maneuvers, 3) if prism_maneuvers > 0 else None,
        "batch_leverage": round(batch_num / batch_den, 3) if batch_den > 0 else None,
        "kv_cruise": round(ses_total / prism_maneuvers, 3) if prism_maneuvers > 0 else None,
        "edit_surgicality": round(edt_total / (edt_total + wrt_total), 3) if (edt_total + wrt_total) > 0 else None,
        "reliability": round(1.0 - (prism_err_total / prism_maneuvers), 3) if prism_maneuvers > 0 else None,
    }

    sb = compute_sideband_entropy(all_prism_mvs)
    sideband_h = sb["sideband_entropy_bits"]

    flat_pa_pct = round(100.0 * fold_flat_pa / fold_flat_pairs, 2) if fold_flat_pairs > 0 else 0.0
    folded_pa_pct = round(100.0 * fold_pa_contacts / fold_total_contacts, 2) if fold_total_contacts > 0 else 0.0
    fold_lift = round(folded_pa_pct / flat_pa_pct, 2) if (flat_pa_pct > 0.0 and fold_total_contacts > 0) else None
    fold_summary: dict[str, Any] = {
        "total_contacts": fold_total_contacts,
        "intron_bridged_contacts": len(fold_intron_spans),
        "median_intron_span": _median(fold_intron_spans),
        "max_intron_span": max(fold_intron_spans) if fold_intron_spans else None,
        "flat_prism_action_pct": flat_pa_pct,
        "folded_prism_action_pct": folded_pa_pct,
        "signal_lift": fold_lift,
    }

    param_profile: dict[str, Any] = {
        "verb_entropy_bits": sb["verb_entropy_bits"],
        "spelling_entropy_bits": sb["spelling_entropy_bits"],
        "sideband_entropy_bits": sideband_h,
        "unique_prism_spellings": sb["unique_prism_spellings"],
        "skel_calls": skel_total,
        "skel_median_budget": _median(skel_budgets),
        "skel_median_files": _median(skel_files),
        "skel_task_rate": round(skel_with_task / skel_total, 3) if skel_total > 0 else None,
        "skel_sidechain_rate": round(skel_with_sc / skel_total, 3) if skel_total > 0 else None,
        "skel_eq_rate": round(skel_with_eq / skel_total, 3) if skel_total > 0 else None,
        "hyd_calls": hyd_total,
        "hyd_line_rate": round(hyd_lines / hyd_total, 3) if hyd_total > 0 else None,
        "hyd_event_rate": round(hyd_evts / hyd_total, 3) if hyd_total > 0 else None,
        "hyd_allow_large_rate": round(hyd_allow_large / hyd_total, 3) if hyd_total > 0 else None,
        "bin_calls": bin_total,
        "bin_custom_k_rate": round(bin_custom_k / bin_total, 3) if bin_total > 0 else None,
        "bin_custom_top_n_rate": round(bin_custom_n / bin_total, 3) if bin_total > 0 else None,
        "log_calls": log_total,
        "log_explicit_kind_rate": round(log_explicit_kind / log_total, 3) if log_total > 0 else None,
        "discovery_ritual_rate": round(dsc_ritual_trips / prism_active_trips, 3) if prism_active_trips > 0 else None,
    }

    efficiency: dict[str, Any] = {
        "raw_tokens_total": raw_tok_sum,
        "out_tokens_total": out_tok_sum,
        "weighted_compression_ratio": round(raw_tok_sum / out_tok_sum, 2) if (raw_tok_sum > 0 and out_tok_sum > 0) else None,
        "median_compression_ratio": _median(ratios),
        "passthrough_count": pt_count,
        "truncation_count": trunc_count,
        "deny_count": deny_count,
        "error_count": err_count,
        "mean_cache_hit_pct": _mean(cache_hits),
        "total_cost_usd": round(sum(costs), 4) if costs else None,
        "median_turns": _median(turns_list),
        "mean_output_tokens_per_trip": _mean(out_per_trip),
    }

    top_controls = sorted(
        ((v, prism_dist[v]) for v in PRISM_VERBS if prism_dist[v] > 0.0),
        key=lambda kv: (-kv[1], kv[0]),
    )[:3]
    if top_controls:
        top_ctrl_str = ",".join(f"{k}:{int(round(100 * v))}%" for k, v in top_controls)
    elif host_verbs.get("KNB", 0) > 0:
        top_ctrl_str = f"KNB:100%"
    else:
        top_ctrl_str = "none"
    top_idioms = [k for k, _ in sorted(idiom_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    idiom_str = ",".join(top_idioms) or "none"
    ax_str = " ".join(
        f"{short}={_format_axis_short(axes[full])}"
        for short, full in (
            ("adopt", "prism_adoption"),
            ("map", "map_discipline"),
            ("sym", "symbol_precision"),
            ("tune", "knob_tuning"),
            ("batch", "batch_leverage"),
            ("kv", "kv_cruise"),
            ("edit", "edit_surgicality"),
            ("rel", "reliability"),
        )
    )
    hside_str = "na" if sideband_h is None else f"{sideband_h:.2f}"
    code = f"{FINGERPRINT_VERSION}[{model} | {ax_str} hside={hside_str} | top={top_ctrl_str} | idioms={idiom_str}]"

    return AgentFingerprint(
        model=model,
        trips=len(trips),
        total_maneuvers=total_maneuvers,
        prism_maneuvers=prism_maneuvers,
        visibility_counts=dict(sorted(vis_counts.items())),
        road_counts=dict(sorted(road_counts.items())),
        chains_verified=chains_verified,
        chains_broken=chains_broken,
        first_ts=min(ts_all) if ts_all else "",
        last_ts=max(ts_all) if ts_all else "",
        prism_control_dist=prism_dist,
        action_dist=action_dist,
        prism_verb_counts=dict(sorted(prism_verbs.items())),
        host_verb_counts=dict(sorted(host_verbs.items())),
        axes=axes,
        idiom_counts=dict(sorted(idiom_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        top_prism_bigrams=tuple(prism_bigrams.most_common(6)),
        top_action_bigrams=tuple(action_bigrams.most_common(6)),
        top_3d_contacts=tuple(contacts_3d.most_common(6)),
        fold_summary=fold_summary,
        sideband_entropy_bits=sideband_h,
        param_profile=param_profile,
        efficiency=efficiency,
        fingerprint_code=code,
    )


def build_fingerprints_by_model(trips: Sequence[DriverTrip]) -> dict[str, AgentFingerprint]:
    """Group trips by `model` and build one `AgentFingerprint` per distinct driver."""
    grouped: dict[str, list[DriverTrip]] = defaultdict(list)
    for t in trips:
        grouped[t.model].append(t)
    return {m: build_fingerprint(m, grouped[m]) for m in sorted(grouped.keys())}


# ---------------------------------------------------------------------------
# 3. Distance Metrics, Temporal Drift & Driver Attribution
# ---------------------------------------------------------------------------


def jensen_shannon_divergence(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Base-2 Jensen-Shannon divergence in `[0.0, 1.0]` over discrete probability maps."""
    keys = sorted(set(p.keys()) | set(q.keys()))
    sum_p = sum(max(0.0, float(p.get(k, 0.0))) for k in keys)
    sum_q = sum(max(0.0, float(q.get(k, 0.0))) for k in keys)
    if sum_p <= 0.0 and sum_q <= 0.0:
        return 0.0
    if sum_p <= 0.0 or sum_q <= 0.0:
        return 1.0

    def _kl(dist_a: list[float], dist_m: list[float]) -> float:
        acc = 0.0
        for a, m in zip(dist_a, dist_m):
            if a > 0.0 and m > 0.0:
                acc += a * math.log2(a / m)
        return acc

    pn = [max(0.0, float(p.get(k, 0.0))) / sum_p for k in keys]
    qn = [max(0.0, float(q.get(k, 0.0))) / sum_q for k in keys]
    mn = [0.5 * (a + b) for a, b in zip(pn, qn)]
    js = 0.5 * _kl(pn, mn) + 0.5 * _kl(qn, mn)
    return round(max(0.0, min(1.0, js)), 4)


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """Cosine similarity in `[0.0, 1.0]` for non-negative feature vectors."""
    if len(u) != len(v) or not u:
        return 0.0
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return round(max(0.0, min(1.0, dot / (nu * nv))), 4)


def compare_fingerprints(a: AgentFingerprint, b: AgentFingerprint) -> dict[str, Any]:
    """Compare two `AgentFingerprint`s across control mix, behavioral axes, and idioms."""
    prism_js = jensen_shannon_divergence(a.prism_control_dist, b.prism_control_dist)
    action_js = jensen_shannon_divergence(a.action_dist, b.action_dist)

    shared_deltas: list[tuple[str, float, float, float]] = []
    u_vec: list[float] = []
    v_vec: list[float] = []
    for ax in AXIS_NAMES:
        va = a.axes.get(ax)
        vb = b.axes.get(ax)
        if va is not None and vb is not None:
            shared_deltas.append((ax, round(vb - va, 3), va, vb))
            u_vec.append(va)
            v_vec.append(vb)

    # Append 7-dim Prism control mix to cosine vector so control preference always contributes
    for verb in PRISM_VERBS:
        u_vec.append(float(a.prism_control_dist.get(verb, 0.0)))
        v_vec.append(float(b.prism_control_dist.get(verb, 0.0)))

    cos_sim = cosine_similarity(u_vec, v_vec)
    axis_l1 = (
        round(sum(abs(d[1]) for d in shared_deltas) / len(shared_deltas), 4)
        if shared_deltas
        else None
    )

    # Combined interpretable distance in [0, 1]
    parts: list[float] = []
    if a.prism_maneuvers > 0 or b.prism_maneuvers > 0:
        parts.append(math.sqrt(prism_js))  # JS distance is a true metric in [0, 1]
    if axis_l1 is not None:
        parts.append(axis_l1)
    if a.total_maneuvers > 0 and b.total_maneuvers > 0:
        parts.append(math.sqrt(action_js))
    combined_dist = round(sum(parts) / len(parts), 4) if parts else 1.0

    # Top human-readable behavioral divergences
    divergences: list[str] = []
    for ax, delta, va, vb in sorted(shared_deltas, key=lambda item: -abs(item[1])):
        if abs(delta) >= 0.08:
            divergences.append(f"{ax}: {va:.2f} vs {vb:.2f} ({delta:+.2f})")
    ctrl_diffs = sorted(
        ((v, b.prism_control_dist[v] - a.prism_control_dist[v], a.prism_control_dist[v], b.prism_control_dist[v]) for v in PRISM_VERBS),
        key=lambda item: -abs(item[1]),
    )
    for v, delta, pa, pb in ctrl_diffs[:3]:
        if abs(delta) >= 0.08:
            divergences.append(f"control.{v}: {100*pa:.0f}% vs {100*pb:.0f}% ({100*delta:+.0f}pp)")
    if a.sideband_entropy_bits is not None and b.sideband_entropy_bits is not None:
        sd = round(b.sideband_entropy_bits - a.sideband_entropy_bits, 2)
        if abs(sd) >= 0.30:
            divergences.append(f"sideband_H: {a.sideband_entropy_bits:.2f} vs {b.sideband_entropy_bits:.2f} ({sd:+.2f} bits)")

    return {
        "model_a": a.model,
        "model_b": b.model,
        "cosine_similarity": cos_sim,
        "prism_js_divergence": prism_js,
        "action_js_divergence": action_js,
        "axis_l1_distance": axis_l1,
        "combined_distance": combined_dist,
        "shared_axes_compared": len(shared_deltas),
        "top_divergences": divergences[:6],
    }


def track_fingerprint_drift(
    trips: Sequence[DriverTrip],
    model: str,
    *,
    mode: str = "halves",
    window_size: int = 5,
    road: str | None = None,
) -> dict[str, Any]:
    """Measure whether a single model's Prism driving fingerprint drifts over time.

    Passing `road="code_map"` or `road="binary_audit"` separates genuine driver drift
    from task/road mix shifts; when `road=None`, `road_mix_js` reports how much of any
    measured shift was driven by changing task types!
    """
    mine = [
        t for t in trips
        if t.model == model and t.maneuvers and (road is None or classify_trip_road(t) == road)
    ]
    mine.sort(key=lambda t: (t.started_at or "", t.trip_id))
    if len(mine) < 2:
        return {
            "model": model,
            "mode": mode,
            "road": road or "all",
            "trips_evaluated": len(mine),
            "verdict": "INSUFFICIENT_DATA",
            "windows": [],
            "transitions": [],
        }

    buckets: list[tuple[str, list[DriverTrip]]] = []
    if mode == "day":
        by_day: dict[str, list[DriverTrip]] = defaultdict(list)
        for t in mine:
            day = (t.started_at or "")[:10] or "undated"
            by_day[day].append(t)
        buckets = sorted(by_day.items())
    elif mode == "window":
        w = max(1, int(window_size))
        for start in range(0, len(mine), w):
            chunk = mine[start : start + w]
            buckets.append((f"W{start // w + 1} (trips {start + 1}..{start + len(chunk)})", chunk))
    else:
        mid = len(mine) // 2
        buckets = [
            (f"early (1..{mid})", mine[:mid]),
            (f"late ({mid + 1}..{len(mine)})", mine[mid:]),
        ]

    if len(buckets) < 2:
        return {
            "model": model,
            "mode": mode,
            "road": road or "all",
            "trips_evaluated": len(mine),
            "verdict": "INSUFFICIENT_DATA",
            "windows": [{"label": lbl, "trips": len(ch)} for lbl, ch in buckets],
            "transitions": [],
        }

    win_fps: list[tuple[str, AgentFingerprint]] = [
        (lbl, build_fingerprint(f"{model}@{lbl}", ch)) for lbl, ch in buckets
    ]
    transitions: list[dict[str, Any]] = []
    max_dist = 0.0
    max_road_js = 0.0
    for (lbl_a, fp_a), (lbl_b, fp_b) in zip(win_fps, win_fps[1:]):
        cmp = compare_fingerprints(fp_a, fp_b)
        road_js = jensen_shannon_divergence(
            {k: float(v) for k, v in fp_a.road_counts.items()},
            {k: float(v) for k, v in fp_b.road_counts.items()},
        )
        max_dist = max(max_dist, cmp["combined_distance"])
        max_road_js = max(max_road_js, road_js)
        transitions.append(
            {
                "from": lbl_a,
                "to": lbl_b,
                "combined_distance": cmp["combined_distance"],
                "prism_js_divergence": cmp["prism_js_divergence"],
                "axis_l1_distance": cmp["axis_l1_distance"],
                "road_mix_js": road_js,
                "top_divergences": cmp["top_divergences"],
            }
        )

    if max_dist < 0.18:
        verdict = "STABLE"
    elif road is None and max_road_js >= 0.40:
        verdict = "ROAD_SHIFT"
    elif max_dist < 0.35:
        verdict = "SHIFTING"
    else:
        verdict = "DRIFTED"

    return {
        "model": model,
        "mode": mode,
        "road": road or "all",
        "trips_evaluated": len(mine),
        "verdict": verdict,
        "max_combined_distance": round(max_dist, 4),
        "max_road_mix_js": round(max_road_js, 4),
        "windows": [
            {
                "label": lbl,
                "trips": fp.trips,
                "prism_maneuvers": fp.prism_maneuvers,
                "road_counts": dict(fp.road_counts),
                "first_ts": fp.first_ts,
                "last_ts": fp.last_ts,
                "fingerprint_code": fp.fingerprint_code,
            }
            for lbl, fp in win_fps
        ],
        "transitions": transitions,
    }


def identify_driver(
    trip: DriverTrip,
    references: Mapping[str, AgentFingerprint],
) -> dict[str, Any]:
    """Attribute a single (unlabeled) `DriverTrip` to its nearest reference `AgentFingerprint`."""
    probe = build_fingerprint(trip.trip_id, [trip])
    ranked: list[dict[str, Any]] = []
    for ref_model, ref_fp in sorted(references.items()):
        if ref_fp.total_maneuvers == 0:
            continue
        cmp = compare_fingerprints(probe, ref_fp)
        score = round(max(0.0, 1.0 - cmp["combined_distance"]), 4)
        ranked.append(
            {
                "model": ref_model,
                "similarity": score,
                "combined_distance": cmp["combined_distance"],
                "cosine_similarity": cmp["cosine_similarity"],
                "prism_js_divergence": cmp["prism_js_divergence"],
                "top_divergences": cmp["top_divergences"],
            }
        )
    ranked.sort(key=lambda r: (-r["similarity"], r["combined_distance"], r["model"]))
    top = ranked[0] if ranked else None
    margin = round(ranked[0]["similarity"] - ranked[1]["similarity"], 4) if len(ranked) >= 2 else None
    return {
        "trip_id": trip.trip_id,
        "actual_model": trip.model,
        "predicted_model": top["model"] if top else None,
        "top_similarity": top["similarity"] if top else None,
        "margin_over_second": margin,
        "probe_fingerprint_code": probe.fingerprint_code,
        "candidates": ranked,
    }


def evaluate_leave_one_out(
    trips: Sequence[DriverTrip],
    *,
    min_maneuvers: int = 5,
    min_model_trips: int = 2,
    stratify_by_road: bool = True,
) -> dict[str, Any]:
    """Leave-One-Out Cross-Validation proving whether fingerprints separate real drivers.

    When `stratify_by_road=True`, builds per-road reference fingerprints when a candidate
    model has training trips on the probe's exact road (`code_map` vs `binary_audit`),
    preventing task-type shifts from confounding driver attribution.
    """
    eligible = [t for t in trips if len(t.maneuvers) >= min_maneuvers]
    counts = Counter(t.model for t in eligible)
    valid_models = sorted(m for m, c in counts.items() if c >= min_model_trips)
    if len(valid_models) < 2:
        return {
            "evaluated": 0,
            "correct": 0,
            "accuracy_pct": None,
            "stratified_by_road": stratify_by_road,
            "models": valid_models,
            "per_model": {},
            "note": "Need >=2 models with >=2 eligible trips each for LOOCV.",
        }

    pool = [t for t in eligible if t.model in valid_models]
    correct = 0
    per_model: dict[str, dict[str, int]] = {m: {"total": 0, "correct": 0} for m in valid_models}
    per_road: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    confusion: dict[str, Counter[str]] = {m: Counter() for m in valid_models}

    for idx, held_out in enumerate(pool):
        rest = pool[:idx] + pool[idx + 1 :]
        probe_road = classify_trip_road(held_out)
        if stratify_by_road:
            refs: dict[str, AgentFingerprint] = {}
            for m in valid_models:
                m_all = [t for t in rest if t.model == m]
                m_same_road = [t for t in m_all if classify_trip_road(t) == probe_road]
                chosen = m_same_road if m_same_road else m_all
                if chosen:
                    refs[m] = build_fingerprint(m, chosen)
        else:
            refs = build_fingerprints_by_model(rest)

        pred = identify_driver(held_out, refs)
        guess = str(pred["predicted_model"] or "")
        per_model[held_out.model]["total"] += 1
        per_road[probe_road]["total"] += 1
        confusion[held_out.model][guess] += 1
        if guess == held_out.model:
            correct += 1
            per_model[held_out.model]["correct"] += 1
            per_road[probe_road]["correct"] += 1

    return {
        "evaluated": len(pool),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / len(pool), 1) if pool else None,
        "stratified_by_road": stratify_by_road,
        "models": valid_models,
        "per_model": per_model,
        "per_road": dict(sorted(per_road.items())),
        "confusion": {m: dict(sorted(c.items())) for m, c in confusion.items()},
    }


# ---------------------------------------------------------------------------
# 3B. Blind Eidophone Fiedler Discovery (Zero Model Labels!)
# ---------------------------------------------------------------------------


def _largest_connected_component(adj: Sequence[Sequence[tuple[int, float]]]) -> list[int]:
    n = len(adj)
    visited = [False] * n
    best: list[int] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, w in adj[u]:
                if w > 0.0 and not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if len(comp) > len(best):
            best = sorted(comp)
    return best


def cluster_verbs_blind(
    trips: Sequence[DriverTrip],
    *,
    drop_introns: bool = True,
) -> dict[str, Any]:
    """Run blind Eidophone Graph Laplacian on verb transitions (zero semantic labels)."""
    verbs_present = sorted({
        mv.verb
        for t in trips
        for mv in t.maneuvers
        if not (drop_introns and mv.verb == "SH")
    })
    if len(verbs_present) < 3:
        return {"ok": False, "verbs": verbs_present, "axis": [], "note": "Need >=3 verbs."}

    v2i = {v: i for i, v in enumerate(verbs_present)}
    w_map: dict[tuple[int, int], float] = defaultdict(float)
    for t in trips:
        seq = [mv.verb for mv in t.maneuvers if not (drop_introns and mv.verb == "SH")]
        for a, b in zip(seq, seq[1:]):
            if a != b and a in v2i and b in v2i:
                ia, ib = v2i[a], v2i[b]
                w_map[(ia, ib)] += 1.0
                w_map[(ib, ia)] += 1.0

    adj: list[list[tuple[int, float]]] = [[] for _ in range(len(verbs_present))]
    for (ia, ib), w in sorted(w_map.items()):
        adj[ia].append((ib, w))
    lcc = _largest_connected_component(adj)
    if len(lcc) < 3:
        return {"ok": False, "verbs": verbs_present, "axis": [], "note": "Verb graph disconnected (<3 nodes in LCC)."}

    l2i = {old: idx for idx, old in enumerate(lcc)}
    sub_adj: list[list[tuple[int, float]]] = [[] for _ in range(len(lcc))]
    for old in lcc:
        ni = l2i[old]
        for nb, w in adj[old]:
            if nb in l2i:
                sub_adj[ni].append((l2i[nb], w))

    evals, evecs, resids = solve_laplacian_modes(sub_adj, num_modes=min(2, len(lcc) - 1))
    if not evals:
        return {"ok": False, "verbs": verbs_present, "axis": [], "note": "Eigensolver returned no modes."}
    fvec = evecs[0]
    axis = sorted(
        ({"verb": verbs_present[lcc[i]], "fiedler": round(float(fvec[i]), 4)} for i in range(len(lcc))),
        key=lambda item: (item["fiedler"], item["verb"]),
    )
    hinge = sorted(axis, key=lambda item: abs(item["fiedler"]))[:3]
    return {
        "ok": True,
        "drop_introns": drop_introns,
        "lambda_2": round(float(evals[0]), 4),
        "residual": float(resids[0]) if resids else None,
        "axis": axis,
        "hinge_verbs": [h["verb"] for h in hinge],
    }


def cluster_trips_blind(
    trips: Sequence[DriverTrip],
    *,
    road: str | None = None,
    drop_introns: bool = True,
    include_3d_contacts: bool = True,
    min_similarity: float = 0.01,
) -> dict[str, Any]:
    """Unsupervised Eidophone Fiedler discovery over `PDN/1` trips (ZERO model labels used!).

    Biological twin of the blind Codon-Graph Laplacian: constructs a trip-to-trip similarity
    graph purely from intron-spliced `PDN/1` signatures + 3D same-file contacts, computes its
    Fiedler eigenvector via `prism.eidophone.solve_laplacian_modes`, and detects:
      1. Natural behavioral clusters (largest-gap & zero-crossing bipartitions)
      2. Unannounced / hidden sub-populations inside a single labeled model (`hidden_split_alerts`).
    """
    pool = [
        t for t in trips
        if t.maneuvers and (road is None or classify_trip_road(t) == road)
    ]
    if len(pool) < 3:
        return {
            "ok": False,
            "road": road or "all",
            "trips_evaluated": len(pool),
            "note": "Need >=3 trips with maneuvers for blind Fiedler clustering.",
            "ordered_trips": [],
            "hidden_split_alerts": [],
        }

    # Build per-trip signature bags (STRICTLY zero model labels!)
    bags: list[Counter[str]] = []
    for t in pool:
        bag: Counter[str] = Counter()
        for mv in t.maneuvers:
            if drop_introns and mv.verb == "SH":
                continue
            bag[mv.core_signature()] += 1
        if include_3d_contacts:
            f_res = fold_trip_contacts(t.maneuvers)
            for ck, cnt in (f_res.get("contact_counts") or {}).items():
                bag[f"3d:{ck}"] += cnt
        bags.append(bag)

    n = len(pool)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        va = bags[i]
        na = math.sqrt(sum(v * v for v in va.values()))
        if na <= 0.0:
            continue
        for j in range(i + 1, n):
            vb = bags[j]
            nb = math.sqrt(sum(v * v for v in vb.values()))
            if nb <= 0.0:
                continue
            dot = sum(va[k] * vb[k] for k in va if k in vb)
            sim = dot / (na * nb)
            if sim >= min_similarity:
                adj[i].append((j, sim))
                adj[j].append((i, sim))

    lcc = _largest_connected_component(adj)
    isolated = [pool[i].trip_id for i in range(n) if i not in set(lcc)]
    if len(lcc) < 3:
        return {
            "ok": False,
            "road": road or "all",
            "trips_evaluated": len(pool),
            "lcc_size": len(lcc),
            "isolated_trip_ids": isolated,
            "note": "Trip similarity graph has <3 connected trips.",
            "ordered_trips": [],
            "hidden_split_alerts": [],
        }

    l2i = {old: idx for idx, old in enumerate(lcc)}
    sub_adj: list[list[tuple[int, float]]] = [[] for _ in range(len(lcc))]
    for old in lcc:
        ni = l2i[old]
        for nb, w in adj[old]:
            if nb in l2i:
                sub_adj[ni].append((l2i[nb], w))

    evals, evecs, resids = solve_laplacian_modes(sub_adj, num_modes=min(2, len(lcc) - 1))
    if not evals:
        return {
            "ok": False,
            "road": road or "all",
            "trips_evaluated": len(pool),
            "note": "Eigensolver returned no modes.",
            "ordered_trips": [],
            "hidden_split_alerts": [],
        }
    fvec = evecs[0]
    ordered = sorted(
        (
            {
                "fiedler": round(float(fvec[i]), 4),
                "trip_id": pool[lcc[i]].trip_id,
                "model": pool[lcc[i]].model,
                "road": classify_trip_road(pool[lcc[i]]),
                "source": pool[lcc[i]].source,
                "prism_calls": len(pool[lcc[i]].prism_maneuvers),
            }
            for i in range(len(lcc))
        ),
        key=lambda item: (item["fiedler"], item["trip_id"]),
    )

    # Largest spectral gap split along sorted Fiedler coordinate
    best_gap = -1.0
    best_cut = len(ordered) // 2
    for idx in range(1, len(ordered)):
        gap = ordered[idx]["fiedler"] - ordered[idx - 1]["fiedler"]
        if gap > best_gap:
            best_gap = gap
            best_cut = idx

    cluster_left = ordered[:best_cut]
    cluster_right = ordered[best_cut:]

    # Post-hoc audit metrics (comparing blind partition against observed model labels)
    def _maj(items: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
        if not items:
            return "", 0
        c = Counter(str(x["model"]) for x in items)
        return c.most_common(1)[0]

    left_dom, left_hits = _maj(cluster_left)
    right_dom, right_hits = _maj(cluster_right)
    distinct_models = sorted({str(x["model"]) for x in ordered})
    purity_pct = round(100.0 * (left_hits + right_hits) / len(ordered), 1) if ordered else None

    # Hidden sub-population detector: does a single labeled model split across a large spectral gap?
    hidden_alerts: list[dict[str, Any]] = []
    if best_gap >= 0.30:
        left_by_m = Counter(str(x["model"]) for x in cluster_left)
        right_by_m = Counter(str(x["model"]) for x in cluster_right)
        for m in distinct_models:
            if left_by_m[m] >= 2 and right_by_m[m] >= 2:
                hidden_alerts.append({
                    "model": m,
                    "left_trips": left_by_m[m],
                    "right_trips": right_by_m[m],
                    "spectral_gap": round(best_gap, 4),
                    "reason": f"Single labeled model `{m}` split across Fiedler gap {best_gap:.3f} ({left_by_m[m]} vs {right_by_m[m]} trips) — inspect for silent model update or hidden task regime.",
                })

    verb_axis = cluster_verbs_blind(pool, drop_introns=drop_introns)
    return {
        "ok": True,
        "road": road or "all",
        "drop_introns": drop_introns,
        "include_3d_contacts": include_3d_contacts,
        "trips_evaluated": len(pool),
        "lcc_size": len(lcc),
        "isolated_trip_ids": isolated,
        "lambda_2": round(float(evals[0]), 4),
        "residual": float(resids[0]) if resids else None,
        "largest_gap": round(best_gap, 4),
        "cut_index": best_cut,
        "cluster_left_size": len(cluster_left),
        "cluster_right_size": len(cluster_right),
        "cluster_left_dominant_model": left_dom,
        "cluster_right_dominant_model": right_dom,
        "distinct_models": distinct_models,
        "bipartition_purity_pct": purity_pct,
        "hidden_split_alerts": hidden_alerts,
        "ordered_trips": ordered,
        "verb_fiedler": verb_axis,
    }


def format_cluster_report(res: Mapping[str, Any]) -> str:
    """Format a `cluster_trips_blind()` result into an auditable Markdown report."""
    if not res.get("ok"):
        return f"# Blind Eidophone Fiedler Discovery\n\n- **Status:** skipped ({res.get('note', 'insufficient data')})\n"

    lines = [
        "# Blind Eidophone Fiedler Discovery (Zero Model Labels)",
        "",
        f"- **Road:** `{res['road']}` · **Trips (LCC):** `{res['lcc_size']}/{res['trips_evaluated']}` · "
        f"**λ₂:** `{res['lambda_2']:.4f}` · **Largest spectral gap:** `{res['largest_gap']:.4f}`",
        f"- **Blind Bipartition:** Left (`n={res['cluster_left_size']}`, dom=`{res['cluster_left_dominant_model']}`) | "
        f"Right (`n={res['cluster_right_size']}`, dom=`{res['cluster_right_dominant_model']}`) · "
        f"**Post-hoc Purity:** `{res['bipartition_purity_pct']}%`",
    ]
    if res.get("hidden_split_alerts"):
        lines.append("- **Hidden Sub-Population Alerts:**")
        for al in res["hidden_split_alerts"]:
            lines.append(f"  - {al['reason']}")
    vf = res.get("verb_fiedler") or {}
    if vf.get("ok"):
        v_str = "  ".join(f"{x['verb']}({x['fiedler']:+.2f})" for x in vf["axis"])
        lines.append(f"- **Blind Verb Fiedler Axis (λ₂={vf['lambda_2']:.4f}, hinge={','.join(vf['hinge_verbs'])}):** `{v_str}`")

    lines.extend([
        "",
        "| Fiedler v₂ | Side | Model (post-hoc) | Road | Prism Calls | Source |",
        "|---:|---|---|---|---:|---|",
    ])
    cut = int(res.get("cut_index") or 0)
    for idx, row in enumerate(res.get("ordered_trips") or ()):
        side = "LEFT" if idx < cut else "RIGHT"
        lines.append(
            f"| `{row['fiedler']:+.4f}` | {side} | `{row['model']}` | `{row['road']}` | {row['prism_calls']} | `{row['source']}` |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Auditable Markdown / Terminal Report Formatter
# ---------------------------------------------------------------------------


def format_fingerprint_report(
    fingerprints: Mapping[str, AgentFingerprint],
    *,
    comparisons: Sequence[Mapping[str, Any]] | None = None,
    drift_reports: Sequence[Mapping[str, Any]] | None = None,
    loocv: Mapping[str, Any] | None = None,
    sample_trips: Mapping[str, str] | None = None,
) -> str:
    """Render an auditable Markdown report of Prism Driver Fingerprints."""
    lines: list[str] = [
        "# Prism Agent Driver Fingerprints (`PDN/1` · `FPR/1`)",
        "",
        "## 1. Driver Fingerprint Summary",
        "",
        "| Model | Trips | Prism Calls | Visibility | Adopt | Map | Sym | Tune | Batch | KV | Edit | Rel | Sideband H | Top Controls |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for model in sorted(fingerprints.keys()):
        fp = fingerprints[model]
        vis_s = ", ".join(f"{k}:{v}" for k, v in sorted(fp.visibility_counts.items()))
        top_c = ", ".join(
            f"{v}:{int(round(100 * p))}%"
            for v, p in sorted(fp.prism_control_dist.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            if p > 0
        ) or ("KNB:100%" if fp.host_verb_counts.get("KNB", 0) > 0 else "—")
        ax = fp.axes
        fmt = lambda x: "—" if x is None else f"{100 * x:.0f}%"
        hside = "—" if fp.sideband_entropy_bits is None else f"{fp.sideband_entropy_bits:.2f}b"
        lines.append(
            f"| `{model}` | {fp.trips} | {fp.prism_maneuvers} | `{vis_s}` | "
            f"{fmt(ax['prism_adoption'])} | {fmt(ax['map_discipline'])} | "
            f"{fmt(ax['symbol_precision'])} | {fmt(ax['knob_tuning'])} | "
            f"{fmt(ax['batch_leverage'])} | {fmt(ax['kv_cruise'])} | "
            f"{fmt(ax['edit_surgicality'])} | {fmt(ax['reliability'])} | `{hside}` | `{top_c}` |"
        )

    lines.extend(["", "## 2. Canonical `FPR/1` Fingerprint Codes", ""])
    for model in sorted(fingerprints.keys()):
        fp = fingerprints[model]
        lines.append(f"- `{fp.fingerprint_code}`")
        if sample_trips and model in sample_trips:
            lines.append(f"  - Sample trip: `{sample_trips[model]}`")
        if fp.top_3d_contacts:
            c3 = ", ".join(f"{k}×{v}" for k, v in fp.top_3d_contacts[:4])
            lift = fp.fold_summary.get("signal_lift")
            med_gap = fp.fold_summary.get("median_intron_span")
            lift_s = f" · lift={lift:.2f}x" if lift is not None else ""
            gap_s = f" · med_intron={med_gap:.0f}t" if med_gap is not None else ""
            lines.append(f"  - 3D Folded Contacts: `{c3}`{lift_s}{gap_s}")

    if comparisons:
        lines.extend([
            "",
            "## 3. Cross-Model Fingerprint Distances",
            "",
            "| Model A | Model B | Combined Dist | Cosine Sim | Prism JS (bits) | Top Behavioral Divergences |",
            "|---|---|---:|---:|---:|---|",
        ])
        for c in comparisons:
            divs = "; ".join(c.get("top_divergences") or ()) or "—"
            lines.append(
                f"| `{c['model_a']}` | `{c['model_b']}` | `{c['combined_distance']:.3f}` | "
                f"`{c['cosine_similarity']:.3f}` | `{c['prism_js_divergence']:.3f}` | {divs} |"
            )

    if drift_reports:
        lines.extend([
            "",
            "## 4. Temporal Drift Tracking",
            "",
            "| Model | Road | Mode | Trips | Verdict | Max Dist | Road-Mix JS | Key Shifts |",
            "|---|---|---|---:|---|---:|---:|---|",
        ])
        for dr in drift_reports:
            shifts: list[str] = []
            for tr in dr.get("transitions") or ():
                if tr.get("top_divergences"):
                    shifts.append(f"{tr['from']}->{tr['to']}: " + ", ".join(tr["top_divergences"][:2]))
            lines.append(
                f"| `{dr['model']}` | `{dr.get('road', 'all')}` | `{dr['mode']}` | {dr['trips_evaluated']} | "
                f"**{dr['verdict']}** | `{dr.get('max_combined_distance', 0.0):.3f}` | "
                f"`{dr.get('max_road_mix_js', 0.0):.3f}` | {'; '.join(shifts) or '—'} |"
            )

    if loocv and loocv.get("evaluated", 0) > 0:
        strat = "road-stratified" if loocv.get("stratified_by_road") else "unstratified"
        lines.extend([
            "",
            "## 5. Leave-One-Out Driver Attribution Proof",
            "",
            f"- **Accuracy ({strat}):** `{loocv['correct']}/{loocv['evaluated']}` (**{loocv['accuracy_pct']}%**) across `{', '.join(loocv['models'])}`.",
        ])
        for m, stats in sorted((loocv.get("per_model") or {}).items()):
            lines.append(f"  - `{m}`: `{stats['correct']}/{stats['total']}`")
        if loocv.get("per_road"):
            r_str = ", ".join(
                f"`{r}`: `{st['correct']}/{st['total']}`"
                for r, st in sorted(loocv["per_road"].items())
            )
            lines.append(f"- **By Road:** {r_str}")

    return "\n".join(lines) + "\n"

"""Board event I/O, worktree ownership diffing, and relay baton aggregation for ``prism.tag_team``."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Mapping, Sequence

from prism._safe_io import on_disk
from prism._tag_team_plan import _norm_rel_path
from prism._tag_team_runners import _extract_worker_telemetry
from prism.audit_ledger import summarize_audit_log
from prism.skeleton import estimate_tokens

__all__ = [
    "_BOARD_LOCK",
    "_GIT_WORKTREE_LOCK",
    "_is_inside_git_repo",
    "_append_board",
    "_git_worktree_changed_files",
    "_slice_latest_run_events",
    "build_relay_baton",
    "inspect_tag_team_status",
]

def _is_inside_git_repo(path: str | Path) -> bool:
    cur = Path(path).resolve()
    for p in (cur, *cur.parents):
        if Path(on_disk(p / ".git")).exists():
            return True
    return False


_BOARD_LOCK = threading.Lock()
_GIT_WORKTREE_LOCK = threading.Lock()


def _append_board(board_path: Path, event: Mapping[str, Any]) -> None:
    line = json.dumps(dict(event), separators=(",", ":"), ensure_ascii=False) + "\n"
    board_path = Path(on_disk(board_path))
    with _BOARD_LOCK:
        board_path.parent.mkdir(parents=True, exist_ok=True)
        with open(board_path, "a", encoding="utf-8") as fh:
            fh.write(line)


def _git_worktree_changed_files(cwd: str, *, base_ref: str = "") -> list[str]:
    """Return uncommitted (porcelain v1 -z) and optional branch-committed changed files."""
    changed: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        norm = _norm_rel_path(p)
        if norm and norm not in seen:
            seen.add(norm)
            changed.append(norm)

    try:
        p1 = subprocess.run(
            ["git", "-C", cwd, "status", "--porcelain=v1", "-z"],
            capture_output=True,
            text=False,
            timeout=10,
        )
        if p1.returncode == 0 and p1.stdout:
            tokens = p1.stdout.split(b"\x00")
            i = 0
            while i < len(tokens):
                rec = tokens[i]
                if len(rec) >= 4:
                    xy = rec[:2].decode("ascii", errors="replace")
                    path_str = rec[3:].decode("utf-8", errors="replace")
                    _add(path_str)
                    # Renames/copies emit an extra NUL-terminated source path right after
                    if ("R" in xy or "C" in xy) and (i + 1) < len(tokens):
                        _add(tokens[i + 1].decode("utf-8", errors="replace"))
                        i += 1
                i += 1
        if base_ref:
            p2 = subprocess.run(
                ["git", "-C", cwd, "diff", "--no-renames", "--name-only", "-z", f"{base_ref}..HEAD"],
                capture_output=True,
                text=False,
                timeout=10,
            )
            if p2.returncode == 0 and p2.stdout:
                for raw_p in p2.stdout.split(b"\x00"):
                    if raw_p:
                        _add(raw_p.decode("utf-8", errors="replace"))
    except (OSError, subprocess.SubprocessError):
        return changed
    return changed


def _slice_latest_run_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return events belonging to the latest `plan` run in `board.jsonl` (preserving legacy boards)."""
    last_plan_idx = -1
    for idx, ev in enumerate(events):
        if ev.get("event") == "plan":
            last_plan_idx = idx
    if last_plan_idx <= 0:
        return list(events)
    return list(events[last_plan_idx:])


def build_relay_baton(state_dir: str | Path) -> dict[str, Any]:
    """Aggregate a Tag-Team run's `board.jsonl` into a compact `<600`-tok handoff baton.

    Checks Ch. 10 disjoint write integrity AND post-run write-scope compliance against each
    worker's `owned_paths`, sums live Claude/Codex token/cache/cost telemetry accurately
    (including `cache_creation_tokens` in denominator and normalized Codex uncached vs
    cached input tokens), and writes `baton.md` + `baton.json`.
    """
    sdir = Path(state_dir)
    board_path = sdir / "board.jsonl"
    if not Path(on_disk(board_path)).is_file():
        raise FileNotFoundError(f"Tag-Team board not found: {board_path}")

    all_events = [json.loads(ln) for ln in Path(on_disk(board_path)).read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = _slice_latest_run_events(all_events)
    plan_ev = next((e for e in events if e.get("event") == "plan"), {})
    raw_done_evs = [e for e in events if e.get("event") == "worker_done"]

    # Audacity `UndoPush::CONSOLIDATE`: sum telemetry across all attempts while folding
    # consecutive retry events for the same `worker_id` into one latest net baton row.
    tot_in = 0
    tot_cache_read = 0
    tot_cache_create = 0
    tot_out = 0
    tot_cost = 0.0
    runners_seen: set[str] = set()
    attempts_by_wid: dict[str, int] = {}
    latest_done_by_wid: dict[str, dict[str, Any]] = {}
    wid_order: list[str] = []
    for ev in raw_done_evs:
        wid = str(ev.get("worker_id", ""))
        if wid not in latest_done_by_wid:
            wid_order.append(wid)
        attempts_by_wid[wid] = attempts_by_wid.get(wid, 0) + 1
        latest_done_by_wid[wid] = ev
        w_tel = _extract_worker_telemetry(ev)
        if w_tel:
            r_name = str(w_tel.get("runner") or ("codex" if ev.get("codex_telemetry") else "claude"))
            runners_seen.add(r_name)
        tot_in += int(w_tel.get("input_tokens", 0) or 0)
        tot_cache_read += int(w_tel.get("cache_read_tokens", 0) or 0)
        tot_cache_create += int(w_tel.get("cache_creation_tokens", 0) or 0)
        tot_out += int(w_tel.get("output_tokens", 0) or 0)
        tot_cost += float(w_tel.get("total_cost_usd", 0.0) or 0.0)

    # OpenMC slot-addressed merge: order by (stage, worker_id), NEVER board arrival order,
    # so reruns emit a byte-identical `baton.md` (keeps the downstream KV prefix cache warm).
    def _slot(wid: str) -> tuple[int, str]:
        try:
            return (int(latest_done_by_wid[wid].get("stage", 0) or 0), wid)
        except (TypeError, ValueError):
            return (0, wid)

    done_evs = [latest_done_by_wid[w] for w in sorted(wid_order, key=_slot)]
    consolidated_retries = sum(max(0, c - 1) for c in attempts_by_wid.values())

    file_writers: dict[str, list[str]] = {}
    out_of_scope: dict[str, list[str]] = {}
    unverified_writable: list[str] = []
    worker_rows: list[dict[str, Any]] = []
    plan_writable = plan_ev.get("readonly") is False

    for ev in done_evs:
        wid = str(ev.get("worker_id", ""))
        wt = ev.get("worktree")
        base_sha = str(ev.get("base_sha", ""))
        owned = {_norm_rel_path(p) for p in (ev.get("owned_paths") or ())}
        if "changed_files" in ev and isinstance(ev["changed_files"], list):
            dirty = [_norm_rel_path(p) for p in ev["changed_files"]]
        elif wt and os.path.isdir(wt):
            dirty = _git_worktree_changed_files(wt, base_ref=base_sha)
            if folder := _norm_rel_path(str(ev.get("folder") or "")).rstrip("/"):  # git names files from the top of the repository, the plan from there
                prefix = f"{folder}/"
                dirty = [f[len(prefix):] if f.startswith(prefix) else "../" * prefix.count("/") + f for f in dirty]
        else:
            dirty = []
            if plan_writable and ev.get("ok"):
                unverified_writable.append(wid)
        for f in dirty:
            file_writers.setdefault(f, []).append(wid)
            if owned and f not in owned:
                out_of_scope.setdefault(wid, []).append(f)
        w_tel = _extract_worker_telemetry(ev)
        worker_rows.append(
            {
                "worker_id": wid,
                "stage": _slot(wid)[0],
                "attempts": attempts_by_wid.get(wid, 1),
                "ok": bool(ev.get("ok", False)),
                "exit_code": int(ev.get("exit_code", -1)),
                "duration_s": float(ev.get("duration_s", 0.0)),
                "session_id": str(w_tel.get("session_id") or w_tel.get("thread_id") or ""),
                "cache_hit_pct": float(w_tel.get("cache_hit_pct", 0.0)),
                "cost_usd": float(w_tel.get("total_cost_usd", 0.0)),
                "worktree": wt,
                "dirty_files": dirty,
                "summary": str(ev.get("summary_excerpt", ""))[:260],
            }
        )

    overlaps = {f: ws for f, ws in sorted(file_writers.items()) if len(ws) >= 2}
    out_of_scope = dict(sorted(out_of_scope.items()))
    try:
        expected_workers = int(plan_ev.get("workers", 0) or 0)
    except (TypeError, ValueError):
        expected_workers = 0
    missing_worker_count = max(0, expected_workers - len(worker_rows))
    denom = tot_in + tot_cache_read + tot_cache_create
    agg_cache_pct = round(100.0 * tot_cache_read / denom, 1) if denom > 0 else 0.0

    plan_runner = str(plan_ev.get("runner") or "")
    if runners_seen == {"codex"} or (not runners_seen and plan_runner == "codex"):
        tel_label = "CODEX TELEMETRY"
    elif plan_runner == "triad" and runners_seen == {"claude", "codex"}:
        tel_label = "TRIAD TELEMETRY (claude+codex)"
    elif not runners_seen or runners_seen == {"claude"}:
        tel_label = "CLAUDE TELEMETRY"
    else:
        tel_label = "RUNNER TELEMETRY"

    if overlaps:
        disjoint_status = f"COLLISION on {sorted(overlaps)}"
    elif unverified_writable:
        disjoint_status = f"UNVERIFIED (writable without isolated worktree: {unverified_writable})"
    else:
        disjoint_status = "CLEAN (0 overlaps)"

    lines = [
        f"# PRISM TAG-TEAM RELAY BATON | run={plan_ev.get('run_id', sdir.name)} | workers={len(worker_rows)}",
        f"# BRIEF COMPRESSION: {plan_ev.get('raw_tokens', 0):,} raw -> {plan_ev.get('brief_tokens', 0):,} brief",
        f"# {tel_label}: in={tot_in:,} cache_create={tot_cache_create:,} cache_read={tot_cache_read:,} ({agg_cache_pct:.1f}% hit) out={tot_out:,} cost=${tot_cost:.4f}",
        f"# CH.10 DISJOINT CHECK: {disjoint_status}",
    ]
    if out_of_scope:
        lines.append(f"# OWNERSHIP SCOPE VIOLATION: {out_of_scope}")
    if missing_worker_count:
        lines.append(
            f"# LOST WORKERS: {missing_worker_count} of {expected_workers} planned workers never reported worker_done"
        )
    for r in worker_rows:
        sid_s = f" resume={r['session_id'][:12]}" if r["session_id"] else ""
        dirty_s = f" dirty={len(r['dirty_files'])}" if r["dirty_files"] else ""
        lines.append(
            f"- [{'OK' if r['ok'] else 'FAIL'}] {r['worker_id']} ({r['duration_s']}s{sid_s}{dirty_s}): {r['summary']}"
        )
    baton_md = "\n".join(lines) + "\n"
    baton_obj: dict[str, Any] = {
        "ok": (
            all(r["ok"] for r in worker_rows)
            and not overlaps
            and not out_of_scope
            and not missing_worker_count
            and not unverified_writable
        ),
        "run_id": plan_ev.get("run_id", sdir.name),
        "workers": worker_rows,
        "expected_workers": expected_workers,
        "missing_worker_count": missing_worker_count,
        "consolidated_retries": consolidated_retries,
        "overlapping_writes": overlaps,
        "out_of_scope_writes": out_of_scope,
        "unverified_writable_workers": unverified_writable,
        "telemetry": {
            "input_tokens": tot_in,
            "cache_creation_tokens": tot_cache_create,
            "cache_read_tokens": tot_cache_read,
            "output_tokens": tot_out,
            "cache_hit_pct": agg_cache_pct,
            "total_cost_usd": round(tot_cost, 6),
        },
        "baton_tokens": estimate_tokens(baton_md),
        "baton_md": baton_md,
    }
    Path(on_disk(sdir / "baton.md")).write_text(baton_md, encoding="utf-8")
    Path(on_disk(sdir / "baton.json")).write_text(json.dumps(baton_obj, indent=2) + "\n", encoding="utf-8")
    return baton_obj


def inspect_tag_team_status(state_dir: str | Path) -> dict[str, Any]:
    """Read-only live status inspector for a Tag-Team run's `board.jsonl`."""
    sdir = Path(state_dir)
    board_path = sdir / "board.jsonl"
    if not Path(on_disk(board_path)).is_file():
        raise FileNotFoundError(f"Tag-Team board not found: {board_path}")
    all_events = [json.loads(ln) for ln in Path(on_disk(board_path)).read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = _slice_latest_run_events(all_events)
    plan_ev = next((e for e in events if e.get("event") == "plan"), {})
    started = {e["worker_id"]: e for e in events if e.get("event") == "worker_start"}
    done = {e["worker_id"]: e for e in events if e.get("event") == "worker_done"}
    summary = next((e for e in reversed(events) if e.get("event") == "summary"), None)
    workers = []
    for wid in sorted(set(started) | set(done)):
        st_ev = started.get(wid, {})
        dn_ev = done.get(wid)
        w_tel = _extract_worker_telemetry(dn_ev) if dn_ev else None
        workers.append(
            {
                "worker_id": wid,
                "state": ("done" if dn_ev["ok"] else "failed") if dn_ev else "running",
                "cwd": st_ev.get("cwd"),
                "duration_s": dn_ev.get("duration_s") if dn_ev else None,
                "runner_telemetry": w_tel or None,
                "claude_telemetry": dn_ev.get("claude_telemetry") if dn_ev else None,
                "codex_telemetry": dn_ev.get("codex_telemetry") if dn_ev else None,
            }
        )
    return {
        "ok": True,
        "run_id": plan_ev.get("run_id", sdir.name),
        "finished": summary is not None,
        "all_ok": bool(summary.get("ok")) if summary else None,
        "workers": workers,
    }


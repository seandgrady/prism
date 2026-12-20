"""Tamper-Evident SHA-256 Hash-Chained Audit Ledger for Prism Driver Choices (`prism.audit.v1`).

Every Prism MCP tool call (and optional host/knob audit event) is recorded as one
append-only JSONL frame carrying:
  - Sanitized driver identity (`model`, `agent`, `client_name`, `client_version`, `visibility`)
  - Sanitized decision choices (ZERO raw source code, ZERO prompt prose, ZERO raw paths/secrets;
    paths and tasks are represented only by counts, extensions, lengths, and 8-hex SHA-256 tags)
  - Canonical Prism Driver Notation (`PDN/1`) maneuver sentence
  - Vehicle outcome & compression/latency telemetry
  - Monotonic `seq` + `prev_sha256` -> `entry_sha256` tamper-evident hash chain

Security / Blue-Team properties:
  - Refuses symlinks (`O_NOFOLLOW` where available + explicit `is_symlink()` check)
  - Owner-only `0o600` file permissions on creation
  - Process-local `RLock` + an exclusive lock between processes around read-tail + append
    (`fcntl.flock`, or `msvcrt.locking` on Windows)
  - Pure Python stdlib (depends only on leaf module `prism.driver_lang`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import datetime
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

from prism._safe_io import on_disk, open_text
from prism.driver_lang import (
    DriverManeuver,
    DriverTrip,
    MAP_VERBS,
    hash_target_paths,
    maneuver_from_tool_call,
    parse_maneuver,
)

__all__ = [
    "AUDIT_SCHEMA",
    "GENESIS_HASH",
    "AuditChainVerification",
    "PrismAuditLedger",
    "compute_entry_hash",
    "sanitize_tool_choices",
    "verify_audit_chain",
    "load_audit_entries",
    "summarize_audit_log",
]

AUDIT_SCHEMA = "prism.audit.v1"
GENESIS_HASH = "GENESIS"


_LOCK_BYTE = 0x7FFFFFFE  # Windows locks bytes, and others cannot read a locked one, so lock one far past the end


def _lock_file(fd: int) -> None:
    """Wait for the ledger, which other servers may be writing too."""
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    give_up = time.monotonic() + 10
    while True:
        os.lseek(fd, _LOCK_BYTE, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            if time.monotonic() > give_up:
                raise
            time.sleep(0.002)


def _unlock_file(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    else:
        os.lseek(fd, _LOCK_BYTE, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:8]


def compute_entry_hash(entry_without_hash: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over an audit entry (excluding `entry_sha256`)."""
    body = {k: v for k, v in entry_without_hash.items() if k != "entry_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sanitize_tool_choices(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    maneuver: DriverManeuver,
) -> dict[str, Any]:
    """Extract strictly metadata-only driver choices (zero raw code, prose, or full paths)."""
    args = dict(arguments) if isinstance(arguments, Mapping) else {}
    paths: list[str] = []
    raw_paths = args.get("paths")
    if isinstance(raw_paths, (list, tuple)):
        paths = [str(p).strip() for p in raw_paths if isinstance(p, str) and p.strip()]
    for key in ("path", "file_path", "Path", "TargetFile"):
        v = args.get(key)
        if isinstance(v, str) and v.strip() and not paths:
            paths = [v.strip()]
            break

    choices: dict[str, Any] = {
        "file_count": maneuver.file_count,
        "extensions": list(maneuver.extensions),
        "path_hashes_8": list(maneuver.path_hashes or hash_target_paths(paths)),
        "tuned_knobs": list(maneuver.tuned_knobs),
    }

    task = args.get("task")
    if isinstance(task, str) and task.strip():
        choices["has_task"] = True
        choices["task_chars"] = len(task.strip())
        choices["task_sha256_8"] = _short_hash(task.strip())
    elif maneuver.verb in ("SKL", "PKT", "SES"):
        choices["has_task"] = False

    # Control-specific explicit scalar/boolean choices
    for k in (
        "max_tokens",
        "budget_tokens",
        "passthrough_below_tokens",
        "mode",
        "op",
        "kind",
        "depth",
        "closure",
        "audit",
        "include_constants",
        "allow_large",
        "include_full_prompt",
        "position_independent",
        "k",
        "top_n",
    ):
        if k in args and args[k] is not None:
            val = args[k]
            if isinstance(val, (bool, int, float, str)):
                choices[k] = val if not isinstance(val, str) else val[:32]

    for list_k, out_k in (
        ("sidechain_key_ids", "sidechain_count"),
        ("event_ids", "event_id_count"),
        ("lines", "line_range_count"),
        ("hydrate_ids", "hydrate_id_count"),
        ("focus_cue_ids", "focus_cue_count"),
    ):
        lv = args.get(list_k)
        if isinstance(lv, (list, tuple)):
            choices[out_k] = len(lv)

    bg = args.get("band_gains")
    if isinstance(bg, Mapping) and bg:
        choices["band_gain_keys"] = sorted(str(k)[:24] for k in bg.keys())[:16]

    if isinstance(args.get("text"), str):
        choices["inline_text_chars"] = len(args["text"])
    if isinstance(args.get("note"), str) and args["note"].strip():
        choices["note_chars"] = len(args["note"].strip())

    return choices


@dataclass(frozen=True)
class AuditChainVerification:
    """Result of verifying a `prism.audit.v1` SHA-256 hash-chained ledger."""

    ok: bool
    path: str
    entry_count: int
    valid_links: int
    head_sha256: str
    first_ts: str = ""
    last_ts: str = ""
    models: tuple[str, ...] = ()
    broken_at_seq: int | None = None
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "entry_count": self.entry_count,
            "valid_links": self.valid_links,
            "head_sha256": self.head_sha256,
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "models": list(self.models),
            "broken_at_seq": self.broken_at_seq,
            "errors": list(self.errors),
        }


class PrismAuditLedger:
    """Append-only, 0600, SHA-256 hash-chained black-box ledger for Prism tool calls."""

    def __init__(
        self,
        path: str | Path,
        *,
        model: str = "",
        agent: str = "",
        session_id: str = "",
        client_name: str = "",
        client_version: str = "",
        visibility: str = "mcp_blackbox",
    ) -> None:
        self.path = Path(os.path.expanduser(str(path)))
        if self.path.is_symlink():
            raise ValueError(f"Refusing to write audit ledger through symlink: {self.path}")
        self.model = str(model or "").strip()
        self.agent = str(agent or "").strip()
        self.session_id = str(session_id or "").strip()
        self.client_name = str(client_name or "").strip()
        self.client_version = str(client_version or "").strip()
        self.visibility = str(visibility or "mcp_blackbox").strip()
        self._lock = threading.RLock()
        self._seen_map_call = False
        self._write_errors = 0

    @property
    def write_errors(self) -> int:
        return self._write_errors

    def set_client_info(self, name: str = "", version: str = "") -> None:
        """Record MCP `initialize.params.clientInfo` when handshake arrives."""
        with self._lock:
            if name:
                self.client_name = str(name).strip()[:64]
            if version:
                self.client_version = str(version).strip()[:64]

    def _effective_driver(self) -> dict[str, str]:
        model = self.model or self.agent or self.client_name or "unknown"
        agent = self.agent or self.client_name or "unknown"
        return {
            "model": model,
            "agent": agent,
            "client_name": self.client_name,
            "client_version": self.client_version,
            "visibility": self.visibility,
        }

    def _read_tail_state(self, fobj: Any) -> tuple[int, str]:
        """Read current `(last_seq, last_entry_sha256)` under exclusive file lock."""
        fobj.seek(0)
        last_line = ""
        line_count = 0
        for raw in fobj:
            s = raw.strip()
            if s:
                last_line = s
                line_count += 1
        if not last_line:
            return 0, GENESIS_HASH
        try:
            prev = json.loads(last_line)
            if isinstance(prev, dict) and isinstance(prev.get("entry_sha256"), str):
                prev_seq = int(prev.get("seq") or line_count)
                return prev_seq, prev["entry_sha256"]
        except (ValueError, TypeError):
            pass
        return line_count, hashlib.sha256(last_line.encode("utf-8", errors="replace")).hexdigest()

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        response: Mapping[str, Any] | None = None,
        *,
        is_error: bool = False,
        error_text: str = "",
        elapsed_ms: int | None = None,
        session_id: str = "",
        model: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Encode and atomically append one hash-chained audit record."""
        with self._lock:
            mv = maneuver_from_tool_call(
                tool_name,
                arguments,
                response,
                is_error=is_error,
                error_text=error_text,
                elapsed_ms=elapsed_ms,
                prior_mapped=self._seen_map_call,
                prism_available=True,
                ts=_utc_now_iso(),
            )
            if mv.verb in MAP_VERBS and not mv.is_error:
                self._seen_map_call = True

            driver = self._effective_driver()
            if model:
                driver["model"] = str(model).strip()
            if agent:
                driver["agent"] = str(agent).strip()

            choices = sanitize_tool_choices(tool_name, arguments, mv)
            entry_body: dict[str, Any] = {
                "schema": AUDIT_SCHEMA,
                "seq": 0,  # filled under lock
                "ts": mv.ts,
                "session_id": str(session_id or self.session_id),
                "driver": driver,
                "tool": str(tool_name),
                "verb": mv.verb,
                "modifiers": list(mv.modifiers),
                "choices": choices,
                "outcome": mv.outcome,
                "telemetry": {
                    "raw_tokens": mv.raw_tokens,
                    "out_tokens": mv.out_tokens,
                    "ratio": mv.ratio,
                    "elapsed_ms": mv.elapsed_ms,
                    "error_code": mv.error_code,
                },
                "pdn": mv.encode(include_telemetry=True),
                "prev_sha256": GENESIS_HASH,  # filled under lock
            }
            return self._append_entry_locked(entry_body)

    def _append_entry_locked(self, entry_body: dict[str, Any]) -> dict[str, Any]:
        file = Path(on_disk(self.path))
        if file.is_symlink():
            self._write_errors += 1
            raise ValueError(f"Refusing to write audit ledger through symlink: {self.path}")
        file.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(file, flags, 0o600)
        locked = False
        try:
            if os.name != "nt":  # Windows has no owner-only mode, and before Python 3.13 no chmod for an open file
                try:
                    os.chmod(fd, 0o600)
                except OSError:
                    pass
            _lock_file(fd)
            locked = True
            with os.fdopen(fd, "r+", encoding="utf-8", closefd=False) as fobj:
                last_seq, prev_hash = self._read_tail_state(fobj)
                entry_body["seq"] = last_seq + 1
                entry_body["prev_sha256"] = prev_hash
                entry_body["entry_sha256"] = compute_entry_hash(entry_body)
                line = json.dumps(entry_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                fobj.seek(0, os.SEEK_END)
                fobj.write(line + "\n")
                fobj.flush()
                try:
                    os.fsync(fd)
                except OSError:
                    pass
            return dict(entry_body)
        except Exception:
            self._write_errors += 1
            raise
        finally:
            if locked:
                try:
                    _unlock_file(fd)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass


def load_audit_entries(path: str | Path) -> list[dict[str, Any]]:
    """Read all non-empty JSON entries from a `prism.audit.v1` JSONL ledger."""
    p = Path(path)
    if not Path(on_disk(p)).is_file():
        return []
    entries: list[dict[str, Any]] = []
    with open_text(p) as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            entries.append(json.loads(s))
    return entries


def verify_audit_chain(path: str | Path) -> AuditChainVerification:
    """Verify hash-chain continuity, monotonic sequencing, and PDN validity of an audit ledger."""
    p = Path(path)
    if not Path(on_disk(p)).is_file():
        return AuditChainVerification(
            ok=False,
            path=str(p),
            entry_count=0,
            valid_links=0,
            head_sha256=GENESIS_HASH,
            errors=(f"Audit ledger does not exist: {p}",),
        )

    expected_prev = GENESIS_HASH
    expected_seq = 1
    valid_links = 0
    entry_count = 0
    broken_at: int | None = None
    errors: list[str] = []
    first_ts = ""
    last_ts = ""
    models: set[str] = set()

    with open_text(p) as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            entry_count += 1
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: malformed JSON ({exc.msg})")
                if broken_at is None:
                    broken_at = expected_seq
                expected_seq += 1
                continue

            if not isinstance(rec, dict):
                errors.append(f"line {line_no}: expected JSON object")
                if broken_at is None:
                    broken_at = expected_seq
                expected_seq += 1
                continue

            seq = rec.get("seq")
            schema = rec.get("schema")
            prev_hash = rec.get("prev_sha256")
            entry_hash = rec.get("entry_sha256")
            ts = str(rec.get("ts") or "")
            if ts:
                if not first_ts:
                    first_ts = ts
                last_ts = ts
            drv = rec.get("driver")
            if isinstance(drv, Mapping) and drv.get("model"):
                models.add(str(drv["model"]))

            link_ok = True
            if schema != AUDIT_SCHEMA:
                errors.append(f"seq {seq}: unexpected schema {schema!r}")
                link_ok = False
            if seq != expected_seq:
                errors.append(f"line {line_no}: expected seq {expected_seq}, got {seq!r}")
                link_ok = False
            if prev_hash != expected_prev:
                errors.append(f"seq {seq}: prev_sha256 mismatch (chain broken)")
                link_ok = False
            recomputed = compute_entry_hash(rec)
            if entry_hash != recomputed:
                errors.append(f"seq {seq}: entry_sha256 mismatch (payload tampered)")
                link_ok = False

            pdn_str = rec.get("pdn")
            if not isinstance(pdn_str, str) or not pdn_str:
                errors.append(f"seq {seq}: missing PDN string")
                link_ok = False
            else:
                try:
                    parsed = parse_maneuver(pdn_str)
                    if parsed.verb != rec.get("verb") or parsed.outcome != rec.get("outcome"):
                        errors.append(f"seq {seq}: PDN verb/outcome disagrees with structured fields")
                        link_ok = False
                except ValueError as exc:
                    errors.append(f"seq {seq}: invalid PDN ({exc})")
                    link_ok = False

            if link_ok:
                valid_links += 1
            elif broken_at is None:
                broken_at = int(seq) if isinstance(seq, int) else expected_seq

            expected_prev = str(entry_hash) if isinstance(entry_hash, str) else ""
            expected_seq += 1

    return AuditChainVerification(
        ok=(len(errors) == 0 and entry_count > 0),
        path=str(p),
        entry_count=entry_count,
        valid_links=valid_links,
        head_sha256=expected_prev,
        first_ts=first_ts,
        last_ts=last_ts,
        models=tuple(sorted(models)),
        broken_at_seq=broken_at,
        errors=tuple(errors[:32]),
    )


def summarize_audit_log(path: str | Path) -> dict[str, Any]:
    """Produce a compact worker/session summary from a `prism.audit.v1` JSONL ledger."""
    ver = verify_audit_chain(path)
    if ver.entry_count == 0:
        return {
            "exists": Path(on_disk(path)).is_file(),
            "chain_verified": False,
            "prism_mcp_calls": 0,
            "head_sha256": GENESIS_HASH,
            "control_mix": {},
            "pdn_trip": "",
        }
    entries = load_audit_entries(path)
    maneuvers: list[DriverManeuver] = []
    verb_counts: Counter[str] = Counter()
    errors_n = 0
    model = ""
    agent = ""
    for rec in entries:
        drv = rec.get("driver") if isinstance(rec.get("driver"), Mapping) else {}
        if not model and drv.get("model"):
            model = str(drv["model"])
        if not agent and drv.get("agent"):
            agent = str(drv["agent"])
        pdn_s = str(rec.get("pdn") or "")
        if pdn_s:
            try:
                mv = parse_maneuver(pdn_s)
                maneuvers.append(mv)
                verb_counts[mv.verb] += 1
                if mv.is_error:
                    errors_n += 1
            except ValueError:
                pass
    trip = DriverTrip(
        trip_id=Path(path).stem,
        model=model or "unknown",
        agent=agent or "unknown",
        visibility="mcp_blackbox",
        source=Path(path).name,
        started_at=ver.first_ts,
        ended_at=ver.last_ts,
        maneuvers=tuple(maneuvers),
    )
    return {
        "exists": True,
        "chain_verified": ver.ok,
        "prism_mcp_calls": len(maneuvers),
        "prism_errors": errors_n,
        "head_sha256": ver.head_sha256,
        "control_mix": dict(sorted(verb_counts.items())),
        "idioms": trip.detect_idioms(),
        "pdn_trip": trip.encode_trip(prism_only=True, rle=True, include_telemetry=False),
    }

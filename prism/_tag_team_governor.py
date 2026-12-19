"""OpenCL memory-tier contracts, worktree transaction scope, and rate governance for ``prism.tag_team``."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Mapping, Protocol, Sequence

__all__ = [
    "CL_MEM_READ_ONLY",
    "CL_MEM_WRITE_ONLY",
    "CL_MEM_HOST_NO_ACCESS",
    "WorkerKernelContract",
    "WorktreeTransactionScope",
    "validate_resource_hazards",
    "read_new_board_events",
    "GovernorClock",
    "SystemGovernorClock",
    "GovernorDecision",
    "_GovernorGate",
    "RateGovernor",
    "FenceTracker",
    "should_cache_verdict",
    "LineageSplitBudget",
    "front_load_shard_weights",
    "binpack_clusters",
    "should_run_inline",
    "Fixup",
    "KillerCaseRegistry",
    "_PRISM_PACKAGE_ROOT",
]

# OpenCL-inspired explicit memory-tier access flags (PoCL `clCreateBuffer.c:71-100`)
CL_MEM_READ_ONLY = "CL_MEM_READ_ONLY"
CL_MEM_WRITE_ONLY = "CL_MEM_WRITE_ONLY"
CL_MEM_HOST_NO_ACCESS = "CL_MEM_HOST_NO_ACCESS"


@dataclass(frozen=True)
class WorkerKernelContract:
    """Stateless OpenCL-style kernel argument & memory-tier binding for a worker."""

    worker_id: str
    stage: int
    read_only_paths: tuple[str, ...] = ()      # CL_MEM_READ_ONLY (__constant / parallel-safe)
    write_only_paths: tuple[str, ...] = ()     # CL_MEM_WRITE_ONLY (exclusive write slice)
    host_no_access_globs: tuple[str, ...] = ("*.raw.log", "test_*.log")  # stays worker-local


def validate_resource_hazards(
    contracts: Sequence[WorkerKernelContract],
) -> dict[str, Any]:
    """Godot `RenderingDeviceGraph::ResourceTracker`-style read/write hazard check.

    - Multiple `CL_MEM_READ_ONLY` slices on the same stage are parallel-safe (0 barriers).
    - Overlapping `CL_MEM_WRITE_ONLY` on the same stage is a write-write (WAW) hazard.
    - A `CL_MEM_WRITE_ONLY` overlapping a peer's `CL_MEM_READ_ONLY` on the same stage
      is a read/write (RAW/WAR) hazard requiring a stage transition barrier.
    """
    by_stage: dict[int, list[WorkerKernelContract]] = {}
    for c in contracts:
        by_stage.setdefault(c.stage, []).append(c)

    waw_hazards: list[dict[str, Any]] = []
    raw_war_hazards: list[dict[str, Any]] = []
    for stage, group in sorted(by_stage.items()):
        writers: dict[str, list[str]] = {}
        readers: dict[str, list[str]] = {}
        for c in group:
            for p in c.write_only_paths:
                norm = p.replace("\\", "/").lstrip("./")
                writers.setdefault(norm, []).append(c.worker_id)
            for p in c.read_only_paths:
                norm = p.replace("\\", "/").lstrip("./")
                readers.setdefault(norm, []).append(c.worker_id)
        for p, ws in sorted(writers.items()):
            if len(ws) >= 2:
                waw_hazards.append({"stage": stage, "path": p, "workers": sorted(ws), "kind": "WAW"})
            peer_readers = [r for r in readers.get(p, ()) if any(w != r for w in ws)]
            if peer_readers:
                raw_war_hazards.append(
                    {"stage": stage, "path": p, "writers": sorted(ws), "readers": sorted(peer_readers), "kind": "RAW_WAR"}
                )

    return {
        "ok": not waw_hazards and not raw_war_hazards,
        "waw_hazards": waw_hazards,
        "raw_war_hazards": raw_war_hazards,
        "barriers_required": len(waw_hazards) + len(raw_war_hazards),
    }


class WorktreeTransactionScope:
    """Audacity `TransactionScope.h`-style RAII rollback-by-default worktree guard.

    Records ``base_sha`` on enter. Unless ``commit()`` is explicitly called before
    exit, automatically restores the worktree to ``base_sha`` (`git reset --hard`
    + `git clean -fd`) on failure/timeout so half-edited trees never leak.
    """

    def __init__(self, worktree_path: str | Path, *, base_sha: str = "", enabled: bool = True) -> None:
        self.worktree_path = Path(worktree_path)
        self.base_sha = base_sha
        self.enabled = enabled
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "WorktreeTransactionScope":
        if self.enabled and not self.base_sha and self.worktree_path.is_dir():
            p = subprocess.run(
                ["git", "-C", str(self.worktree_path), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if p.returncode == 0:
                self.base_sha = p.stdout.strip()
        return self

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> bool:
        if not self.enabled or not self.worktree_path.is_dir():
            return False
        target = self.base_sha or "HEAD"
        r1 = subprocess.run(
            ["git", "-C", str(self.worktree_path), "reset", "--hard", target],
            capture_output=True,
            text=True,
            timeout=15,
        )
        r2 = subprocess.run(
            ["git", "-C", str(self.worktree_path), "clean", "-fd"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.rolled_back = r1.returncode == 0 and r2.returncode == 0
        return self.rolled_back

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.enabled and not self.committed:
            self.rollback()


def read_new_board_events(
    state_dir: str | Path,
    *,
    since_seq: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Audacity `DynamicRangeProcessorHistory::GetViewOnNewPackets` cursor reader.

    Returns ``(new_events, next_seq)`` reading only board lines after ``since_seq``
    so the coordinator never re-ingests old board entries.
    """
    board_path = Path(state_dir) / "board.jsonl"
    if not board_path.is_file():
        return [], since_seq
    lines = [ln for ln in board_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    start = max(0, int(since_seq))
    new_evs: list[dict[str, Any]] = []
    for idx in range(start, len(lines)):
        rec = json.loads(lines[idx])
        rec["_seq"] = idx + 1
        new_evs.append(rec)
    return new_evs, len(lines)

# ---------------------------------------------------------------------------
# v3: RateGovernor, fences, sharding helpers, Fixup & killer cases (pure stdlib)
# ---------------------------------------------------------------------------


class GovernorClock(Protocol):
    """Injected time source: the governor never touches `time` directly."""

    def now(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


# The governor's one real sleep goes through this alias, so a test can forbid it
# without patching the global `time.sleep` that the stdlib (subprocess) relies on.
_sleep = time.sleep


class SystemGovernorClock:
    """Real-time `GovernorClock` for production use (tests inject a synthetic clock)."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            _sleep(seconds)


@dataclass(frozen=True)
class GovernorDecision:
    """Outcome of `RateGovernor.acquire`; pass `probe` (and `probe_token`) back into `record(...)`."""

    allowed: bool
    reason: str
    wait_s: float = 0.0
    probe: bool = False
    bucket: str = ""
    probe_token: int = 0


@dataclass
class _GovernorGate:
    state: str = "closed"  # closed | open | half_open
    open_until: float = 0.0
    consecutive_opens: int = 0
    probe_in_flight: bool = False
    probe_started: float = 0.0
    probe_token: int = 0
    remaining: int | None = None
    reset_at: float = 0.0


_GATE_SEVERITY = {"closed": 0, "half_open": 1, "open": 2}
_PERMANENT_FAILURE_STATUSES = frozenset({400, 401, 403})


class RateGovernor:
    """Clock-injected rate-limit governor: shared buckets, single half-open probe, forbidden cache.

    * Routes `(provider, model)` start on a provisional bucket; `learn_bucket` (or
      `record(..., bucket_hash=...)`) merges them onto the learned upstream bucket so every
      route sharing one upstream quota shares one limit state.
    * A `429` opens the bucket gate (or the global gate with `global_scope=True`). Once the
      pause expires the gate is half-open and exactly ONE probe request is let through; its
      outcome closes or re-opens the gate. A probe whose outcome is never recorded is
      re-issued after `probe_timeout_s`.
    * `essential=False` traffic is shed first: it never passes an open gate, may only take
      the probe slot `nonessential_probe_delay_s` after the pause expired, and is refused
      while a bucket's known `remaining` quota is at or below `essential_reserve`.
    * `400`/`401`/`403` are remembered per `subject_key` for `forbidden_ttl_s`.
    """

    def __init__(
        self,
        clock: GovernorClock | None = None,
        *,
        forbidden_ttl_s: float = 900.0,
        base_pause_s: float = 5.0,
        max_pause_s: float = 300.0,
        probe_timeout_s: float = 60.0,
        probe_poll_s: float = 1.0,
        nonessential_probe_delay_s: float = 5.0,
        essential_reserve: int = 0,
    ) -> None:
        self.clock: GovernorClock = clock if clock is not None else SystemGovernorClock()
        self.forbidden_ttl_s = float(forbidden_ttl_s)
        self.base_pause_s = float(base_pause_s)
        self.max_pause_s = float(max_pause_s)
        self.probe_timeout_s = float(probe_timeout_s)
        self.probe_poll_s = float(probe_poll_s)
        self.nonessential_probe_delay_s = float(nonessential_probe_delay_s)
        self.essential_reserve = int(essential_reserve)
        self._lock = threading.Lock()
        self._routes: dict[tuple[str, str], str] = {}
        self._gates: dict[str, _GovernorGate] = {}
        self._global = _GovernorGate()
        self._forbidden: dict[str, tuple[float, int]] = {}

    # -- bucket mapping -----------------------------------------------------
    @staticmethod
    def _provisional_key(provider: str, model: str) -> str:
        return f"provisional:{provider}:{model}"

    def _bucket_key_locked(self, provider: str, model: str) -> str:
        route = (str(provider), str(model))
        key = self._routes.get(route)
        if key is None:
            key = self._provisional_key(*route)
            self._routes[route] = key
        self._gates.setdefault(key, _GovernorGate())
        return key

    def bucket_key(self, provider: str, model: str) -> str:
        with self._lock:
            return self._bucket_key_locked(provider, model)

    def _learn_locked(self, provider: str, model: str, bucket_hash: str) -> str:
        old_key = self._bucket_key_locked(provider, model)
        new_key = f"bucket:{bucket_hash}"
        if old_key == new_key:
            return new_key
        old = self._gates[old_key]
        new = self._gates.get(new_key)
        if new is None:
            new = self._gates[new_key] = _GovernorGate()
            fresh = True
        else:
            fresh = False
        # Merge most-restrictive state so a learned mapping can never loosen a limit.
        if fresh or _GATE_SEVERITY[old.state] > _GATE_SEVERITY[new.state]:
            new.state = old.state
            new.probe_in_flight = old.probe_in_flight
            new.probe_started = old.probe_started
        new.open_until = max(new.open_until, old.open_until)
        new.consecutive_opens = max(new.consecutive_opens, old.consecutive_opens)
        if old.remaining is not None:
            new.remaining = old.remaining if new.remaining is None else min(new.remaining, old.remaining)
            new.reset_at = max(new.reset_at, old.reset_at)
        self._routes[(str(provider), str(model))] = new_key
        if old_key not in self._routes.values():
            del self._gates[old_key]
        return new_key

    def learn_bucket(self, provider: str, model: str, bucket_hash: str) -> str:
        """Map a provisional route onto its learned upstream bucket; returns the bucket key."""
        with self._lock:
            return self._learn_locked(provider, model, str(bucket_hash))

    # -- gate mechanics -----------------------------------------------------
    def _check_gate_locked(self, gate: _GovernorGate, now: float, essential: bool) -> tuple[bool, bool, float, str]:
        """Return `(allowed, takes_probe, wait_s, reason)` for one gate."""
        if gate.state == "closed":
            return True, False, 0.0, "ok"
        if gate.state == "open":
            if now < gate.open_until:
                return False, False, gate.open_until - now, "open"
            gate.state = "half_open"
            gate.probe_in_flight = False
        # half_open
        if gate.probe_in_flight and now - gate.probe_started >= self.probe_timeout_s:
            gate.probe_in_flight = False  # lost probe: allow a replacement
        if gate.probe_in_flight:
            return False, False, self.probe_poll_s, "probe_in_flight"
        if not essential:
            ready_at = gate.open_until + self.nonessential_probe_delay_s
            if now < ready_at:
                return False, False, ready_at - now, "non_essential_shed"
        return True, True, 0.0, "probe"

    def _open_gate_locked(self, gate: _GovernorGate, now: float, retry_after_s: float | None) -> None:
        gate.consecutive_opens += 1
        if retry_after_s is not None and retry_after_s > 0:
            pause = float(retry_after_s)
        else:
            pause = min(self.max_pause_s, self.base_pause_s * (2 ** (gate.consecutive_opens - 1)))
        gate.state = "open"
        gate.open_until = max(gate.open_until, now + pause)
        gate.probe_in_flight = False

    @staticmethod
    def _close_gate_locked(gate: _GovernorGate) -> None:
        gate.state = "closed"
        gate.consecutive_opens = 0
        gate.probe_in_flight = False

    # -- public API ---------------------------------------------------------
    def acquire(self, provider: str, model: str, *, subject_key: str = "", essential: bool = True) -> GovernorDecision:
        """Non-blocking admission check. Never sleeps and never performs IO."""
        with self._lock:
            now = self.clock.now()
            key = self._bucket_key_locked(provider, model)
            if subject_key:
                hit = self._forbidden.get(subject_key)
                if hit is not None:
                    if now < hit[0]:
                        return GovernorDecision(False, f"forbidden_{hit[1]}", hit[0] - now, False, key)
                    del self._forbidden[subject_key]
            gate = self._gates[key]
            g_ok, g_probe, g_wait, g_reason = self._check_gate_locked(self._global, now, essential)
            if not g_ok:
                return GovernorDecision(False, f"global_{g_reason}", g_wait, False, key)
            b_ok, b_probe, b_wait, b_reason = self._check_gate_locked(gate, now, essential)
            if not b_ok:
                return GovernorDecision(False, b_reason, b_wait, False, key)
            if not essential and not (g_probe or b_probe) and gate.remaining is not None:
                if now >= gate.reset_at:
                    gate.remaining = None
                elif gate.remaining <= self.essential_reserve:
                    return GovernorDecision(False, "non_essential_shed", gate.reset_at - now, False, key)
            probe_tok = 0
            for g, takes in ((self._global, g_probe), (gate, b_probe)):
                if takes:
                    g.probe_in_flight = True
                    g.probe_started = now
                    g.probe_token += 1
                    probe_tok = max(probe_tok, g.probe_token)
            probe = g_probe or b_probe
            return GovernorDecision(True, "probe" if probe else "ok", 0.0, probe, key, probe_tok)

    def acquire_blocking(
        self,
        provider: str,
        model: str,
        *,
        subject_key: str = "",
        essential: bool = True,
        max_wait_s: float = 600.0,
    ) -> GovernorDecision:
        """Wait on the injected clock until admitted, forbidden, or `max_wait_s` is exhausted."""
        deadline = self.clock.now() + max_wait_s
        while True:
            dec = self.acquire(provider, model, subject_key=subject_key, essential=essential)
            if dec.allowed or dec.reason.startswith("forbidden"):
                return dec
            left = deadline - self.clock.now()
            if left <= 0:
                return dec
            self.clock.sleep(max(0.001, min(dec.wait_s, left)))

    def record(
        self,
        provider: str,
        model: str,
        status: int,
        *,
        subject_key: str = "",
        retry_after_s: float | None = None,
        bucket_hash: str | None = None,
        probe: bool = False,
        probe_token: int | None = None,
        global_scope: bool = False,
        remaining: int | None = None,
        reset_after_s: float | None = None,
    ) -> str:
        """Record a response; returns the resulting bucket state (`closed`/`open`/`half_open`)."""
        status = int(status)
        with self._lock:
            now = self.clock.now()
            key = self._learn_locked(provider, model, str(bucket_hash)) if bucket_hash else self._bucket_key_locked(provider, model)
            gate = self._gates[key]
            if remaining is not None:
                gate.remaining = int(remaining)
                gate.reset_at = now + float(reset_after_s) if reset_after_s is not None else float("inf")
            if status in _PERMANENT_FAILURE_STATUSES and subject_key:
                self._forbidden[subject_key] = (now + self.forbidden_ttl_s, status)
            if status == 429:
                target_g = self._global if global_scope else gate
                if not (probe and probe_token is not None and probe_token != target_g.probe_token):
                    self._open_gate_locked(target_g, now, retry_after_s)
                if probe:
                    other = gate if global_scope else self._global
                    if other.state == "half_open" and (probe_token is None or probe_token == other.probe_token):
                        other.probe_in_flight = False
            elif probe:
                for g in (self._global, gate):
                    if g.state == "half_open" and g.probe_in_flight:
                        if probe_token is not None and probe_token != g.probe_token:
                            continue  # stale probe superseded by a replacement probe
                        if status >= 500:
                            self._open_gate_locked(g, now, None)  # inconclusive: stay protected
                        else:
                            self._close_gate_locked(g)
            return gate.state

    def state(self, provider: str, model: str) -> str:
        """Current bucket state (lazily promotes an expired `open` to `half_open`)."""
        with self._lock:
            gate = self._gates[self._bucket_key_locked(provider, model)]
            if gate.state == "open" and self.clock.now() >= gate.open_until:
                return "half_open"
            return gate.state

    def global_state(self) -> str:
        with self._lock:
            if self._global.state == "open" and self.clock.now() >= self._global.open_until:
                return "half_open"
            return self._global.state

    def is_forbidden(self, subject_key: str) -> bool:
        with self._lock:
            hit = self._forbidden.get(subject_key)
            return hit is not None and self.clock.now() < hit[0]


class FenceTracker:
    """Capture-then-compare write fence: a writer captures `seq`, works, then must still match."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self.refusals_by_writer: dict[str, int] = {}
        self.exceptions_by_writer: dict[str, int] = {}
        self.accepts_by_writer: dict[str, int] = {}

    @property
    def seq(self) -> int:
        return self._seq

    def capture(self) -> int:
        with self._lock:
            return self._seq

    def bump(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def try_accept(self, captured_seq: int, *, writer_id: str) -> bool:
        """True when the write is still current; a stale write is refused and tallied."""
        with self._lock:
            if captured_seq != self._seq:
                self.refusals_by_writer[writer_id] = self.refusals_by_writer.get(writer_id, 0) + 1
                return False
            self.accepts_by_writer[writer_id] = self.accepts_by_writer.get(writer_id, 0) + 1
            return True

    def record_exception(self, writer_id: str) -> int:
        """Tally a writer crash separately from fence refusals."""
        with self._lock:
            n = self.exceptions_by_writer.get(writer_id, 0) + 1
            self.exceptions_by_writer[writer_id] = n
            return n


def should_cache_verdict(
    *,
    truncated: bool = False,
    budget_hit: bool = False,
    sharded_partial: bool = False,
    findings_count: int = 0,
) -> bool:
    """ClamAV `dont_cache_flag`: never cache a clean verdict from an incomplete scan."""
    incomplete = bool(truncated or budget_hit or sharded_partial)
    return not (int(findings_count) == 0 and incomplete)


@dataclass
class LineageSplitBudget:
    """Cumulative fan-out cap shared by a whole spawn lineage (parent + all descendants)."""

    max_splits: int = 8
    used: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def remaining(self) -> int:
        return max(0, self.max_splits - self.used)

    def try_spawn(self, count: int = 1) -> bool:
        """Reserve `count` splits atomically; all-or-nothing."""
        if count < 0:
            raise ValueError("count must be >= 0")
        with self._lock:
            if self.used + count > self.max_splits:
                return False
            self.used += count
            return True


def front_load_shard_weights(total_items: int, n_shards: int) -> list[int]:
    """GROMACS-style front-loaded shard sizes: first ~3/2 of the mean, tail ~1/2, exact sum.

    Sizes fall linearly, are non-increasing, and always sum to `total_items`.
    """
    if n_shards <= 0:
        raise ValueError("n_shards must be >= 1")
    if total_items < 0:
        raise ValueError("total_items must be >= 0")
    if n_shards == 1:
        return [total_items]
    # weight_i = 3/2 - i/(n-1); exact integer arithmetic over denominator 2n(n-1).
    denom = 2 * n_shards * (n_shards - 1)
    sizes: list[int] = []
    fracs: list[tuple[int, int]] = []
    for i in range(n_shards):
        q, r = divmod(total_items * (3 * (n_shards - 1) - 2 * i), denom)
        sizes.append(q)
        fracs.append((-r, i))
    for _, i in sorted(fracs)[: total_items - sum(sizes)]:
        sizes[i] += 1
    return sizes


def binpack_clusters(clusters: Sequence[tuple[str, int]], max_bin_tokens: int) -> list[list[str]]:
    """Spinach-style first-fit-decreasing packing of `(cluster_id, tokens)` into budget bins.

    Deterministic (ties broken by id). A cluster larger than the budget gets its own bin.
    """
    if max_bin_tokens <= 0:
        raise ValueError("max_bin_tokens must be >= 1")
    bins: list[list[str]] = []
    loads: list[int] = []
    for name, tokens in sorted(clusters, key=lambda c: (-int(c[1]), str(c[0]))):
        tokens = max(0, int(tokens))
        for i, load in enumerate(loads):
            if load + tokens <= max_bin_tokens:
                bins[i].append(name)
                loads[i] = load + tokens
                break
        else:
            bins.append([name])
            loads.append(tokens)
    return bins


def should_run_inline(event_count: int, raw_tokens: int, *, min_events: int = 100, min_tokens: int = 1500) -> bool:
    """OSM `<100` floor: work under either minimum is not worth a worker spawn; run it inline."""
    return event_count < min_events or raw_tokens < min_tokens


@dataclass(frozen=True)
class Fixup:
    """`strop`-style structured skip-ahead: at `offset`, skip `advance` units and resume."""

    offset: int
    advance: int
    reason: str
    symbol_id: str = ""

    def __post_init__(self) -> None:
        if self.offset < 0:
            raise ValueError("Fixup.offset must be >= 0")
        if self.advance < 1:
            raise ValueError("Fixup.advance must be >= 1 (a fixup must make progress)")

    @property
    def resume_offset(self) -> int:
        return self.offset + self.advance


class KillerCaseRegistry:
    """Remembers failing cases per task so they run first, before expensive full gates."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tick = 0
        self._cases: dict[str, dict[str, dict[str, Any]]] = {}

    def record_failure(self, case_id: str, payload: Any = None, *, task_id: str = "") -> int:
        """Store/refresh a killer case; returns its cumulative failure count."""
        with self._lock:
            self._tick += 1
            rec = self._cases.setdefault(task_id, {}).setdefault(case_id, {"case_id": case_id, "failures": 0})
            rec["failures"] += 1
            rec["payload"] = payload
            rec["last_seen"] = self._tick
            return rec["failures"]

    def forget(self, case_id: str, *, task_id: str = "") -> bool:
        with self._lock:
            return self._cases.get(task_id, {}).pop(case_id, None) is not None

    def ordered_cases(self, *, task_id: str = "") -> list[dict[str, Any]]:
        """Killer cases for `task_id`: most failures first, then most recently seen."""
        with self._lock:
            recs = [dict(r) for r in self._cases.get(task_id, {}).values()]
        recs.sort(key=lambda r: (-r["failures"], -r["last_seen"], r["case_id"]))
        return [{"case_id": r["case_id"], "payload": r["payload"], "failures": r["failures"]} for r in recs]

    def prioritize(self, case_ids: Sequence[str], *, task_id: str = "") -> list[str]:
        """Full run order: every remembered killer case first, then the rest in given order."""
        killers = [r["case_id"] for r in self.ordered_cases(task_id=task_id)]
        seen = set(killers)
        return killers + [c for c in case_ids if c not in seen and not seen.add(c)]


_PRISM_PACKAGE_ROOT = str(Path(__file__).resolve().parents[1])

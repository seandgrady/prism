"""v3 Tag-Team: RateGovernor, fences, deterministic baton merge, sharding helpers, Fixup."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys
import threading

import pytest

from prism.tag_team import (
    FenceTracker,
    Fixup,
    GovernorClock,
    KillerCaseRegistry,
    LineageSplitBudget,
    RateGovernor,
    binpack_clusters,
    build_relay_baton,
    front_load_shard_weights,
    plan_tag_team,
    run_tag_team,
    should_cache_verdict,
    should_run_inline,
)


class FakeClock:
    """Synthetic clock: `sleep` only advances virtual time."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_s: float) -> None:
        raise AssertionError("real time.sleep called: governor must use the injected clock")

    # Patch only the governor's own alias: `time.sleep` is global, and subprocess polls with it.
    monkeypatch.setattr("prism._tag_team_governor._sleep", _boom)


# ---------------------------------------------------------------- 0. the sleep guard itself
def test_sleep_guard_leaves_stdlib_sleep_alone(tmp_path: Path) -> None:
    # The child closes its pipes and lingers, so subprocess.run(timeout=...) must poll
    # `Popen.wait` with the stdlib's own time.sleep; the guard must not trip on that.
    import subprocess

    script = "import os, time; os.close(1); os.close(2); time.sleep(0.3)"
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=10)
    assert proc.returncode == 0


def test_sleep_guard_still_catches_the_system_governor_clock() -> None:
    from prism.tag_team import SystemGovernorClock

    with pytest.raises(AssertionError, match="injected clock"):
        SystemGovernorClock().sleep(0.5)


# ---------------------------------------------------------------- 1. RateGovernor
def test_governor_clock_protocol_shape() -> None:
    clock: GovernorClock = FakeClock()
    gov = RateGovernor(clock)
    assert gov.clock is clock
    dec = gov.acquire("anthropic", "sonnet")
    assert dec.allowed and dec.reason == "ok" and not dec.probe


def test_governor_429_opens_then_single_half_open_probe_closes() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock)
    assert gov.record("p", "m", 429, retry_after_s=10.0) == "open"

    blocked = gov.acquire("p", "m")
    assert not blocked.allowed and blocked.reason == "open" and blocked.wait_s == pytest.approx(10.0)

    clock.t += 10.0
    assert gov.state("p", "m") == "half_open"
    grants = [gov.acquire("p", "m") for _ in range(6)]
    assert [g.allowed for g in grants] == [True, False, False, False, False, False]
    assert grants[0].probe and grants[0].reason == "probe"
    assert {g.reason for g in grants[1:]} == {"probe_in_flight"}

    # A late non-probe success must NOT settle recovery.
    gov.record("p", "m", 200)
    assert gov.state("p", "m") == "half_open"

    assert gov.record("p", "m", 200, probe=True) == "closed"
    assert all(gov.acquire("p", "m").allowed for _ in range(5))


def test_governor_failed_probe_reopens_with_backoff_and_lost_probe_is_reissued() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock, base_pause_s=5.0, max_pause_s=12.0, probe_timeout_s=60.0)
    gov.record("p", "m", 429)
    clock.t += 5.0
    assert gov.acquire("p", "m").probe
    assert gov.record("p", "m", 429, probe=True) == "open"
    assert gov.acquire("p", "m").wait_s == pytest.approx(10.0)  # 5 * 2**1
    clock.t += 10.0
    assert gov.acquire("p", "m").probe
    assert gov.record("p", "m", 503, probe=True) == "open"  # inconclusive probe stays protected
    assert gov.acquire("p", "m").wait_s == pytest.approx(12.0)  # capped

    clock.t += 12.0
    assert gov.acquire("p", "m").probe  # this probe's outcome is never recorded
    assert not gov.acquire("p", "m").allowed
    clock.t += 60.0
    replacement = gov.acquire("p", "m")
    assert replacement.allowed and replacement.probe
    assert not gov.acquire("p", "m").allowed


def test_governor_non_essential_traffic_stops_first() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock, nonessential_probe_delay_s=5.0, essential_reserve=2)
    gov.record("p", "m", 429, retry_after_s=10.0)
    clock.t += 10.0
    shed = gov.acquire("p", "m", essential=False)
    assert not shed.allowed and shed.reason == "non_essential_shed" and shed.wait_s == pytest.approx(5.0)
    probe = gov.acquire("p", "m", essential=True)
    assert probe.allowed and probe.probe
    gov.record("p", "m", 200, probe=True)

    # Low remaining quota: non-essential is refused while essential still flows.
    gov.record("p", "m", 200, remaining=2, reset_after_s=30.0)
    low = gov.acquire("p", "m", essential=False)
    assert not low.allowed and low.reason == "non_essential_shed" and low.wait_s == pytest.approx(30.0)
    assert gov.acquire("p", "m", essential=True).allowed
    clock.t += 30.0
    assert gov.acquire("p", "m", essential=False).allowed

    # No essential traffic at all: non-essential may probe after the delay (no deadlock).
    gov.record("p", "m", 429, retry_after_s=1.0)
    clock.t += 1.0 + 5.0
    assert gov.acquire("p", "m", essential=False).probe


def test_governor_global_429_pause_allows_exactly_one_probe_across_buckets() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock)
    gov.record("p", "a", 429, retry_after_s=20.0, global_scope=True)
    assert gov.global_state() == "open"
    for model in ("a", "b", "c"):
        dec = gov.acquire("p", model)
        assert not dec.allowed and dec.reason == "global_open"

    clock.t += 20.0
    grants = [gov.acquire("p", m) for m in ("a", "b", "c", "a")]
    assert [g.allowed for g in grants] == [True, False, False, False]
    assert grants[0].probe and grants[1].reason == "global_probe_in_flight"
    gov.record("p", "a", 200, probe=True)
    assert gov.global_state() == "closed"
    assert all(gov.acquire("p", m).allowed for m in ("a", "b", "c"))


def test_governor_provisional_routes_merge_onto_learned_bucket() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock)
    assert gov.bucket_key("p", "opus") != gov.bucket_key("p", "sonnet")

    # Provisional limit state on one route survives the merge and covers the sibling route.
    gov.record("p", "opus", 429, retry_after_s=30.0)
    assert gov.acquire("p", "sonnet").allowed
    assert gov.learn_bucket("p", "opus", "h1") == "bucket:h1"
    gov.record("p", "sonnet", 200, bucket_hash="h1")
    assert gov.bucket_key("p", "opus") == gov.bucket_key("p", "sonnet") == "bucket:h1"
    blocked = gov.acquire("p", "sonnet")
    assert not blocked.allowed and blocked.wait_s == pytest.approx(30.0)

    # One shared probe for the whole merged bucket; its success frees every route.
    clock.t += 30.0
    assert gov.acquire("p", "sonnet").probe
    assert not gov.acquire("p", "opus").allowed
    gov.record("p", "sonnet", 200, probe=True)
    assert gov.acquire("p", "opus").allowed

    # A 429 on either route now throttles both; unrelated buckets are untouched.
    gov.record("p", "opus", 429, retry_after_s=5.0)
    assert not gov.acquire("p", "sonnet").allowed
    assert gov.acquire("p", "haiku").allowed
    assert not any(k.startswith("provisional:p:opus") for k in gov._gates)


def test_governor_permanent_failure_cache_per_subject() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock, forbidden_ttl_s=100.0)
    for i, status in enumerate((400, 401, 403)):
        gov.record("p", "m", status, subject_key=f"bad{i}")
    gov.record("p", "m", 404, subject_key="missing")
    gov.record("p", "m", 500, subject_key="flaky")

    dec = gov.acquire("p", "m", subject_key="bad2")
    assert not dec.allowed and dec.reason == "forbidden_403" and dec.wait_s == pytest.approx(100.0)
    assert gov.is_forbidden("bad0") and gov.is_forbidden("bad1")
    assert not gov.is_forbidden("missing") and not gov.is_forbidden("flaky")
    # Permanent failures are per subject and never trip the shared breaker.
    assert gov.state("p", "m") == "closed"
    assert gov.acquire("p", "m", subject_key="good").allowed

    clock.t += 99.0
    assert not gov.acquire("p", "m", subject_key="bad0").allowed
    clock.t += 1.0
    assert gov.acquire("p", "m", subject_key="bad0").allowed
    assert not gov.is_forbidden("bad0")


def test_governor_acquire_blocking_sleeps_only_on_injected_clock() -> None:
    clock = FakeClock()
    gov = RateGovernor(clock)
    gov.record("p", "m", 429, retry_after_s=7.0)
    dec = gov.acquire_blocking("p", "m")
    assert dec.allowed and dec.probe
    assert clock.sleeps == [pytest.approx(7.0)] and clock.t == pytest.approx(1007.0)

    # Forbidden subjects return immediately; an exhausted wait budget returns the refusal.
    gov.record("p", "m", 200, probe=True)
    gov.record("p", "m", 401, subject_key="s")
    clock.sleeps.clear()
    assert gov.acquire_blocking("p", "m", subject_key="s").reason == "forbidden_401"
    assert clock.sleeps == []
    gov.record("p", "m", 429, retry_after_s=50.0)
    timed_out = gov.acquire_blocking("p", "m", max_wait_s=10.0)
    assert not timed_out.allowed and sum(clock.sleeps) == pytest.approx(10.0)


# ---------------------------------------------------------------- 2. Fences + dont_cache_flag
def test_fence_tracker_capture_then_compare() -> None:
    fence = FenceTracker()
    assert fence.seq == 0
    cap_a = fence.capture()
    cap_b = fence.capture()
    assert fence.try_accept(cap_a, writer_id="a") is True
    assert fence.bump() == 1 and fence.bump() == 2 and fence.seq == 2
    assert fence.try_accept(cap_b, writer_id="b") is False
    assert fence.try_accept(cap_b, writer_id="b") is False
    assert fence.try_accept(fence.capture(), writer_id="b") is True

    fence.record_exception("c")
    assert fence.refusals_by_writer == {"b": 2}
    assert fence.exceptions_by_writer == {"c": 1}
    assert fence.accepts_by_writer == {"a": 1, "b": 1}


@pytest.mark.parametrize("flag", ["truncated", "budget_hit", "sharded_partial"])
def test_should_cache_verdict_dont_cache_flag(flag: str) -> None:
    assert should_cache_verdict() is True
    assert should_cache_verdict(findings_count=3) is True
    assert should_cache_verdict(**{flag: True}) is False
    assert should_cache_verdict(**{flag: True}, findings_count=0) is False
    # A positive finding from a partial scan is still a true positive: cacheable.
    assert should_cache_verdict(**{flag: True}, findings_count=1) is True


# ---------------------------------------------------------------- 3. Deterministic baton + lineage cap
def _done(wid: str, stage: int, **extra: object) -> dict:
    return {
        "event": "worker_done",
        "worker_id": wid,
        "stage": stage,
        "owned_paths": [f"{wid}.py"],
        "changed_files": [f"{wid}.py"],
        "ok": True,
        "exit_code": 0,
        "duration_s": 1.5,
        "summary_excerpt": f"{wid} done",
        **extra,
    }


def _write_board(sdir: Path, events: list[dict]) -> None:
    sdir.mkdir()
    (sdir / "board.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


def test_baton_is_byte_identical_under_reversed_arrival_order(tmp_path: Path) -> None:
    plan_ev = {"event": "plan", "run_id": "r1", "workers": 4, "raw_tokens": 9000, "brief_tokens": 900}
    done = [
        _done("w-b", 1, changed_files=["w-b.py", "shared.py"]),
        _done("w-a", 1, changed_files=["w-a.py", "shared.py"]),
        _done("w-z", 1),
        _done("w-c", 2),
    ]
    _write_board(tmp_path / "fwd", [plan_ev, *done])
    _write_board(tmp_path / "rev", [plan_ev, *reversed(done)])
    fwd = build_relay_baton(tmp_path / "fwd")
    rev = build_relay_baton(tmp_path / "rev")

    md_fwd = (tmp_path / "fwd" / "baton.md").read_bytes()
    assert md_fwd == (tmp_path / "rev" / "baton.md").read_bytes()
    assert (tmp_path / "fwd" / "baton.json").read_bytes() == (tmp_path / "rev" / "baton.json").read_bytes()
    # Stage beats worker_id: w-z (stage 1) sorts before w-c (stage 2).
    assert [r["worker_id"] for r in fwd["workers"]] == ["w-a", "w-b", "w-z", "w-c"]
    assert [r["stage"] for r in rev["workers"]] == [1, 1, 1, 2]
    assert rev["overlapping_writes"] == {"shared.py": ["w-a", "w-b"]}
    assert fwd["missing_worker_count"] == 0 and fwd["expected_workers"] == 4


def test_baton_reports_missing_workers_loudly(tmp_path: Path) -> None:
    plan_ev = {"event": "plan", "run_id": "r2", "workers": 5}
    _write_board(tmp_path / "lost", [plan_ev, _done("w1", 1), _done("w2", 1), _done("w1", 1)])
    baton = build_relay_baton(tmp_path / "lost")
    assert baton["expected_workers"] == 5
    assert baton["missing_worker_count"] == 3  # retries of w1 are not extra workers
    assert baton["ok"] is False
    assert "LOST WORKERS: 3 of 5" in baton["baton_md"]

    # Legacy boards without a plan worker count never report phantom losses.
    _write_board(tmp_path / "legacy", [{"event": "plan", "run_id": "r3"}, _done("w1", 1)])
    legacy = build_relay_baton(tmp_path / "legacy")
    assert legacy["missing_worker_count"] == 0 and legacy["ok"] is True
    assert "LOST WORKERS" not in legacy["baton_md"]


def test_lineage_split_budget_caps_cumulative_fanout() -> None:
    budget = LineageSplitBudget()
    assert budget.max_splits == 8 and budget.remaining == 8
    assert budget.try_spawn(3) is True  # root
    assert budget.try_spawn(4) is True  # a descendant shares the same budget
    assert budget.remaining == 1
    assert budget.try_spawn(2) is False  # all-or-nothing: nothing reserved
    assert budget.remaining == 1
    assert budget.try_spawn(1) is True
    assert budget.remaining == 0 and budget.try_spawn(1) is False
    assert budget.try_spawn(0) is True
    with pytest.raises(ValueError):
        budget.try_spawn(-1)
    assert LineageSplitBudget(max_splits=2).try_spawn(3) is False


# ---------------------------------------------------------------- 4. Sharding / binpack / inline / cancel
def test_front_load_shard_weights_three_halves_head_and_exact_sum() -> None:
    w = front_load_shard_weights(1000, 5)
    assert w == [300, 250, 200, 150, 100]  # head = 3/2 * 200, tail = 1/2 * 200
    assert front_load_shard_weights(7, 1) == [7]
    assert front_load_shard_weights(0, 3) == [0, 0, 0]
    for total in (0, 1, 2, 5, 17, 99, 100, 1001, 12345):
        for n in range(1, 13):
            sizes = front_load_shard_weights(total, n)
            assert len(sizes) == n and sum(sizes) == total
            assert sizes == sorted(sizes, reverse=True) and min(sizes) >= 0
            if n > 1 and total >= 20 * n:
                target = total / n
                assert abs(sizes[0] - 1.5 * target) <= 1
                assert sizes[-1] <= 0.5 * target + 1
    with pytest.raises(ValueError):
        front_load_shard_weights(10, 0)
    with pytest.raises(ValueError):
        front_load_shard_weights(-1, 2)


def test_binpack_clusters_first_fit_decreasing() -> None:
    clusters = [("a", 400), ("b", 700), ("c", 300), ("d", 600), ("e", 200), ("f", 800)]
    bins = binpack_clusters(clusters, 1000)
    assert bins == [["f", "e"], ["b", "c"], ["d", "a"]]
    sizes = dict(clusters)
    assert all(sum(sizes[n] for n in b) <= 1000 for b in bins)
    assert sorted(n for b in bins for n in b) == sorted(sizes)
    # Deterministic regardless of input order; oversized clusters get a bin of their own.
    assert binpack_clusters(list(reversed(clusters)), 1000) == bins
    assert binpack_clusters([("big", 5000), ("s1", 10), ("s2", 10)], 100) == [["big"], ["s1", "s2"]]
    assert binpack_clusters([], 100) == []
    with pytest.raises(ValueError):
        binpack_clusters(clusters, 0)


def test_should_run_inline_floor() -> None:
    assert should_run_inline(99, 50_000) is True
    assert should_run_inline(5000, 1499) is True
    assert should_run_inline(100, 1500) is False
    assert should_run_inline(10, 10, min_events=5, min_tokens=5) is False
    assert should_run_inline(150, 2000, min_events=200) is True


def _two_stage_plan(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("a.py", "b.py"):
        (repo / name).write_text(f"def f_{name[0]}():\n    return 1\n", encoding="utf-8")
    plan = plan_tag_team(root=repo, targets=["a.py", "b.py"], task="audit", workers=2, budget_per_worker=1000)
    assert len(plan.workers) >= 2
    for i, w in enumerate(plan.workers):
        w.stage = 1 if i == 0 else 2
    return plan


def test_run_tag_team_cancel_event_returns_partial_results(tmp_path: Path) -> None:
    plan = _two_stage_plan(tmp_path)
    cancel = threading.Event()
    flag = tmp_path / "started.flag"
    go = tmp_path / "go.flag"
    # The stage-1 worker announces itself, then blocks until the cancel has been set mid-run.
    script = (
        "import sys, time, pathlib; sys.stdin.read(); pathlib.Path(sys.argv[1]).write_text('x'); "
        "[time.sleep(0.01) for _ in iter(lambda: pathlib.Path(sys.argv[2]).exists(), True)]; print('VERDICT: HOLDS')"
    )
    cmd = f'{sys.executable} -c "{script}" {flag} {go}'

    def _trip() -> None:
        while not flag.exists():
            cancel.wait(0.01)
        cancel.set()
        go.write_text("x", encoding="utf-8")

    t = threading.Thread(target=_trip, daemon=True)
    t.start()
    res = run_tag_team(plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "st", cancel_event=cancel)
    t.join(timeout=5)

    first = plan.workers[0].worker_id
    assert res["cancelled"] is True and res["ok"] is False
    assert res["completed_workers"] == [first]
    assert [r["worker_id"] for r in res["results"]] == [first] and res["results"][0]["ok"] is True
    assert res["halted_stage"] is None
    events = [json.loads(ln) for ln in Path(res["board_path"]).read_text(encoding="utf-8").splitlines()]
    assert [e["worker_id"] for e in events if e["event"] == "worker_start"] == [first]
    assert events[-1]["event"] == "summary" and events[-1]["cancelled"] is True
    baton = json.loads((tmp_path / "st" / "baton.json").read_text(encoding="utf-8"))
    assert baton["missing_worker_count"] == len(plan.workers) - 1


def test_run_tag_team_pre_set_cancel_and_uncancelled_default(tmp_path: Path) -> None:
    plan = _two_stage_plan(tmp_path)
    cmd = f"{sys.executable} -c \"import sys; sys.stdin.read(); print('VERDICT: HOLDS')\""
    pre = threading.Event()
    pre.set()
    res = run_tag_team(plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "pre", cancel_event=pre)
    assert res["cancelled"] is True and res["completed_workers"] == [] and res["results"] == []

    full = run_tag_team(
        plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "full", cancel_event=threading.Event()
    )
    assert full["ok"] is True and full["cancelled"] is False
    assert sorted(full["completed_workers"]) == sorted(w.worker_id for w in plan.workers)
    board = [json.loads(ln) for ln in Path(full["board_path"]).read_text(encoding="utf-8").splitlines()]
    assert all("stage" in e for e in board if e["event"] == "worker_done")


# ---------------------------------------------------------------- 5. Fixup + killer cases
def test_fixup_is_frozen_and_must_advance() -> None:
    fx = Fixup(offset=120, advance=8, reason="unterminated string")
    assert (fx.offset, fx.advance, fx.reason, fx.symbol_id) == (120, 8, "unterminated string", "")
    assert fx.resume_offset == 128
    assert Fixup(0, 1, "r", symbol_id="mod.py::f").symbol_id == "mod.py::f"
    assert fx == Fixup(120, 8, "unterminated string") and len({fx, Fixup(120, 8, "unterminated string")}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        fx.offset = 1  # type: ignore[misc]
    with pytest.raises(ValueError):
        Fixup(offset=5, advance=0, reason="would loop forever")
    with pytest.raises(ValueError):
        Fixup(offset=-1, advance=1, reason="bad")


def test_killer_case_registry_orders_killers_first() -> None:
    reg = KillerCaseRegistry()
    assert reg.ordered_cases() == []
    assert reg.record_failure("t_slow", {"seed": 1}) == 1
    assert reg.record_failure("t_edge", {"seed": 2}) == 1
    assert reg.record_failure("t_slow", {"seed": 9}) == 2
    assert reg.record_failure("t_new", None) == 1
    reg.record_failure("other", {"x": 1}, task_id="task-b")

    cases = reg.ordered_cases()
    assert [c["case_id"] for c in cases] == ["t_slow", "t_new", "t_edge"]  # most failures, then most recent
    assert cases[0] == {"case_id": "t_slow", "payload": {"seed": 9}, "failures": 2}
    assert [c["case_id"] for c in reg.ordered_cases(task_id="task-b")] == ["other"]

    order = reg.prioritize(["t_a", "t_edge", "t_b", "t_slow", "t_a"])
    assert order == ["t_slow", "t_new", "t_edge", "t_a", "t_b"]
    assert reg.forget("t_new") is True and reg.forget("t_new") is False
    assert [c["case_id"] for c in reg.ordered_cases()] == ["t_slow", "t_edge"]

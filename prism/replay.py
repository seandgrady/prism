"""Zero-dependency Counterfactual Prompt-Token Replay & Live Debugger (`prism.replay`).

Replays any historical git commit inside isolated, detached, zero-.env worktrees across
multiple controlled Prompt Arms (e.g., Raw Historical Prompt vs. 4-Part Signal-Dense Prompt
vs. 4-Part + Prism Skeleton + Live Watchdog), streaming live turn telemetry through
`prism.watchdog.TrajectoryWatchdog` and grading each arm mechanically with `--verify-cmd`
plus `prism.prompt_lint` and prose-carrier `vocoder_cross_synth`.

Safety / Blue-Team boundaries:
  - Detached temporary git worktrees only; parent repo and branches are never mutated.
  - Zero `.env` copied into replay worktrees; external API/DB/prod env vars stripped from
    child processes (fail-closed sandbox).
  - Supports Claude Code CLI (`claude -p --output-format stream-json --verbose`), custom
    agent commands, and deterministic `--dry-run` mode.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from prism._safe_io import GIT_PLAIN_DIFF, GIT_PLAIN_NAMES, _is_junction, _utf8_output, ends_quietly, git_prefix, git_problem, on_disk, read_text_file, real_path
from prism._workers import Workers, find_program, resolve_argv, stop_worker
from prism.driver_lang import (
    DriverManeuver,
    DriverTrip,
    MAP_VERBS,
    maneuver_from_tool_call,
    parse_maneuver,
)
from prism.dsp_fx import vocoder_cross_synth
from prism.lambdaphone import focus_repo
from prism.prompt_lint import lint_prompt
from prism.skeleton import (
    compress_skeleton,
    estimate_tokens,
    extract_file_skeleton,
    render_skeleton,
)
from prism.watchdog import TrajectoryWatchdog, WatchdogConfig

__all__ = [
    "OutputSetSpec",
    "ReplayArm",
    "ReplayResult",
    "build_prism_context_block",
    "compute_patch_delta",
    "sanitized_replay_env",
    "run_replay_arm",
    "run_replay_suite",
    "format_comparison_table",
]

# Strip external/prod/paid-key environment variables from child replay runs (fail-closed)
_STRIP_ENV_PREFIXES: tuple[str, ...] = (
    "SAMSARA_",
    "FLY_",
    "NEON_",
    "DATABASE_URL",
    "POSTGRES_",
    "PG",
    "DROPBOX_",
    "LOADTRAXX_",
    "BUSYBUSY_",
    "BB_",
    "FOUNDATION_",
    "B2_",
    "AWS_",
    "GEX_TIMECLOCK_",
    "AUTH_SECRET",
    "GOOGLE_CLIENT_",
    "HCONNECT_",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)


_CLAUDE_ALLOWED_TOOLS: str = (
    "Read,Edit,Write,Glob,Grep,"
    "Bash(pytest:*),Bash(python3 -m pytest:*),Bash(python -m pytest:*),"
    "Bash(git diff:*),Bash(git status:*),"
    "Bash(wc:*),Bash(head:*),Bash(tail:*),Bash(sed -n:*),Bash(grep:*)"
)
if os.name == "nt":  # PowerShell needs rules of its own, though none for reading files or `git diff`
    _CLAUDE_ALLOWED_TOOLS += ",Bash(py -m pytest:*),PowerShell(pytest:*),PowerShell(python -m pytest:*),PowerShell(py -m pytest:*)"


@dataclass(frozen=True)
class OutputSetSpec:
    """One held-out truth horizon / output set (e.g., O0 base, O1 first-pass, O2 skeptic, O3 HEAD)."""

    name: str
    verify_cmd: str
    commit: str = ""
    inject_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReplayArm:
    """One counterfactual treatment arm in a prompt-token ablation."""

    name: str
    prompt: str
    use_prism: bool = False
    prism_paths: tuple[str, ...] = ()
    prism_budget_tokens: int = 1800
    prism_focus_top_k: int = 8
    prism_use_lambdaphone: bool = True
    max_turns: int = 20
    watchdog_abort: bool = False
    watchdog_config: WatchdogConfig | None = None
    model: str = ""
    agent_backend: str = ""
    reset_on_watchdog_trip: bool = False
    watchdog_checkpoint_gate: bool = True
    stage2_max_turns: int = 12
    stage2_backend: str = ""
    stage2_model: str = ""
    stage2_use_prism: bool = True
    stage2_prism_budget_tokens: int = 2200


@dataclass
class ReplayResult:
    arm_name: str
    prompt_tokens: int
    effective_prompt_tokens: int
    lint_grade: str
    lint_score: int
    verify_passed: bool
    verify_exit_code: int
    verify_tail: str
    elapsed_seconds: float
    assistant_turns: int
    tool_turns: int
    rolling_novelty_pct: float
    stuck_tool_loops: int
    watchdog_status: str
    watchdog_reasons: tuple[str, ...]
    watchdog_aborted: bool
    diff_files: tuple[str, ...]
    diff_lines_added: int
    diff_lines_removed: int
    gold_file_jaccard: float | None
    vocoder_excitation_pct: float | None
    vocoder_blind_spots: int | None
    agent_usage: dict[str, Any]
    state_packet_reset: str
    output_horizons: dict[str, dict[str, Any]] | None = None
    patch_delta: dict[str, Any] | None = None
    worktree_kept: str = ""
    driver_trace: tuple[dict[str, Any], ...] = ()
    driver_trip_pdn: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "prompt_tokens": self.prompt_tokens,
            "effective_prompt_tokens": self.effective_prompt_tokens,
            "lint_grade": self.lint_grade,
            "lint_score": self.lint_score,
            "verify_passed": self.verify_passed,
            "verify_exit_code": self.verify_exit_code,
            "verify_tail": self.verify_tail,
            "elapsed_seconds": self.elapsed_seconds,
            "assistant_turns": self.assistant_turns,
            "tool_turns": self.tool_turns,
            "rolling_novelty_pct": self.rolling_novelty_pct,
            "stuck_tool_loops": self.stuck_tool_loops,
            "watchdog_status": self.watchdog_status,
            "watchdog_reasons": list(self.watchdog_reasons),
            "watchdog_aborted": self.watchdog_aborted,
            "diff_files": list(self.diff_files),
            "diff_lines_added": self.diff_lines_added,
            "diff_lines_removed": self.diff_lines_removed,
            "gold_file_jaccard": self.gold_file_jaccard,
            "vocoder_excitation_pct": self.vocoder_excitation_pct,
            "vocoder_blind_spots": self.vocoder_blind_spots,
            "agent_usage": self.agent_usage,
            "state_packet_reset": self.state_packet_reset,
            "output_horizons": self.output_horizons or {},
            "patch_delta": self.patch_delta or {},
            "worktree_kept": self.worktree_kept,
            "driver_trace": list(self.driver_trace),
            "driver_trip_pdn": self.driver_trip_pdn,
        }


def sanitized_replay_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a fail-closed environment dict with prod/external credentials removed."""
    src = dict(os.environ if base_env is None else base_env)
    out = {}
    for k, v in src.items():
        ku = k.upper()
        if any(ku.startswith(pfx) for pfx in _STRIP_ENV_PREFIXES):
            continue
        out[k] = v
    out["PRISM_REPLAY_SANDBOX"] = "1"
    return out


def _allocate_proportional_char_budgets(
    lengths: Mapping[str, int],
    max_chars: int,
) -> dict[str, int]:
    """Water-filling proportional per-file char allocation (eliminates multi-file spatial aliasing).

    Guarantees every file receives a fair baseline slice so tight budgets trim bodies evenly
    across all files instead of linearly truncating tail files off the map.
    """
    if not lengths:
        return {}
    total = sum(lengths.values())
    if total <= max_chars:
        return dict(lengths)
    alloc: dict[str, int] = {}
    remaining = max_chars
    unfilled = dict(lengths)
    # Give every file a guaranteed minimum floor before distributing surplus proportionally
    floor = max(120, max_chars // max(1, 2 * len(unfilled)))
    for k in list(unfilled):
        take = min(unfilled[k], floor)
        alloc[k] = take
        remaining -= take
        if take >= unfilled[k]:
            del unfilled[k]
    while unfilled and remaining > 0:
        rem_need = sum(unfilled[k] - alloc[k] for k in unfilled)
        if rem_need <= 0:
            break
        progressed = False
        for k in list(unfilled):
            need = unfilled[k] - alloc[k]
            share = max(1, int(remaining * (need / rem_need)))
            give = min(need, share, remaining)
            if give <= 0:
                continue
            alloc[k] += give
            remaining -= give
            progressed = True
            if alloc[k] >= unfilled[k]:
                del unfilled[k]
        if not progressed:
            break
    return alloc


def build_prism_context_block(
    worktree: Path,
    rel_paths: Sequence[str],
    *,
    task: str,
    budget_tokens: int = 1800,
) -> tuple[str, int, int]:
    """Pre-compress target files inside `worktree` via Prism Skeleton with proportional per-file budgeting."""
    sources: dict[str, str] = {}
    per_file_rendered: dict[str, str] = {}
    for rp in rel_paths:
        fp = real_path(worktree / rp)
        try:
            fp.relative_to(real_path(worktree))
        except ValueError:
            continue
        if not Path(on_disk(fp)).is_file():
            continue
        txt = read_text_file(fp)
        file_events = extract_file_skeleton(txt, rp)
        if not file_events:
            continue
        sources[rp] = txt
        comp_f = compress_skeleton(file_events, task=task)
        per_file_rendered[rp] = render_skeleton(comp_f, {rp: txt})
    if not per_file_rendered:
        return "", 0, 0
    raw_tok = sum(estimate_tokens(t) for t in sources.values())
    max_chars = max(512, budget_tokens * 4)
    budgets = _allocate_proportional_char_budgets(
        {rp: len(txt) for rp, txt in per_file_rendered.items()}, max_chars
    )
    chunks: list[str] = []
    for rp, body in per_file_rendered.items():
        lim = budgets.get(rp, len(body))
        if len(body) > lim:
            cut = body[:lim]
            if "\n" in cut:
                cut = cut.rsplit("\n", 1)[0]
            body = cut + f"\n# ... ({rp} trimmed to proportional budget; read exact lines on demand)\n"
        chunks.append(body)
    rendered = "\n".join(chunks)
    comp_tok = estimate_tokens(rendered)
    block = (
        "\n\n--- PRISM PRE-COMPRESSED CODE MAP "
        f"({raw_tok:,} raw tok -> {comp_tok:,} tok, {raw_tok / max(1, comp_tok):.2f}x, "
        f"{len(per_file_rendered)} files balanced) ---\n"
        + rendered
    )
    return block, raw_tok, comp_tok


def _git_diff_stats(worktree: Path) -> tuple[str, tuple[str, ...], int, int]:
    diff_txt = subprocess.check_output(
        [*GIT_PLAIN_NAMES, "-C", str(worktree), *GIT_PLAIN_DIFF],
        encoding="utf-8",
        errors="replace",
    )
    # Include untracked files list for awareness
    untracked = subprocess.check_output(
        [*GIT_PLAIN_NAMES, "-C", str(worktree), "ls-files", "--others", "--exclude-standard"],
        encoding="utf-8",
        errors="replace",
    ).splitlines()
    files: list[str] = []
    ins = dels = 0
    for ln in diff_txt.splitlines():
        if ln.startswith("+++ b/"):
            fp = ln[6:].strip()
            if fp not in files:
                files.append(fp)
        elif ln.startswith("+") and not ln.startswith("+++"):
            ins += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            dels += 1
    for u in untracked:
        if u and u not in files:
            files.append(u)
    return diff_txt, tuple(files), ins, dels


_DIFF_SYM_RX = re.compile(
    r"^[+-]\s*(?:def|async\s+def|class)\s+([A-Za-z_][A-Za-z0-9_]{1,48})\b",
    re.MULTILINE,
)
_PYTEST_FAIL_NODE_RX = re.compile(r"^FAILED\s+([^\s]+)(?:\s+-\s+(.*))?$", re.MULTILINE)
_PYTEST_SUMMARY_RX = re.compile(r"(\d+)\s+(passed|failed|error|errors)\b")
_API_COUPLING_ERR_RX = re.compile(
    r"\b(?:ImportError|ModuleNotFoundError|AttributeError|NameError|"
    r"TypeError:.*(?:unexpected keyword|missing \d+ required|takes \d+ positional))\b"
)


def _is_code_path(fp: str) -> bool:
    return (
        not fp.startswith(("docs/", "tests/", "test_"))
        and not fp.endswith((".md", ".txt", ".rst"))
        and "/tests/" not in fp
    )


def compute_patch_delta(
    repo: Path,
    base_commit: str,
    gold_commit: str,
    arm_diff_txt: str,
    arm_diff_files: Sequence[str],
) -> dict[str, Any]:
    """Compute the 4-quadrant delta between what an arm produced vs. the landed gold commit."""
    if not gold_commit:
        return {}
    try:
        gold_diff = subprocess.check_output(
            [*GIT_PLAIN_NAMES, "-C", str(repo), *GIT_PLAIN_DIFF, base_commit, gold_commit],
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError:
        return {}

    gold_files = {
        ln[6:].strip()
        for ln in gold_diff.splitlines()
        if ln.startswith("+++ b/") and _is_code_path(ln[6:].strip())
    }
    arm_files = {fp for fp in arm_diff_files if _is_code_path(fp)}

    gold_syms = set(_DIFF_SYM_RX.findall(gold_diff))
    arm_syms = set(_DIFF_SYM_RX.findall(arm_diff_txt))

    gold_churn = sum(
        1 for ln in gold_diff.splitlines()
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
    )
    arm_churn = sum(
        1 for ln in arm_diff_txt.splitlines()
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
    )

    return {
        "got_and_needed_files": sorted(gold_files & arm_files),
        "did_not_get_files": sorted(gold_files - arm_files),
        "got_and_not_needed_files": sorted(arm_files - gold_files),
        "got_and_needed_symbols": sorted(gold_syms & arm_syms),
        "did_not_get_symbols": sorted(gold_syms - arm_syms),
        "got_and_not_needed_symbols": sorted(arm_syms - gold_syms),
        "gold_churn_lines": gold_churn,
        "arm_churn_lines": arm_churn,
        "churn_ratio_vs_gold": round(arm_churn / max(1, gold_churn), 2),
    }


_CHECK_SECONDS = 180


def _run_check(command: str, cwd: Path, env: Mapping[str, str]) -> tuple[int, str]:
    """Run a check through the shell. Past the limit, stop it and everything it started, and count it as failed."""
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(cwd),
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=_CHECK_SECONDS)
        return proc.returncode, out
    except subprocess.TimeoutExpired as exc:
        stop_worker(proc)
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired as exc2:
            raw = exc2.output if exc2.output is not None else exc.output
            out = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
        except (OSError, ValueError):
            raw = exc.output
            out = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
        return 124, f"{out}\nstopped after {_CHECK_SECONDS} seconds"
    except BaseException:
        stop_worker(proc)
        try:
            proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass
        raise


def _evaluate_output_set(
    repo: Path,
    wt_dir: Path,
    spec: OutputSetSpec,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Evaluate one held-out output horizon (`O0`, `O1`, `O2`, ...) cleanly without mutating arm edits."""
    backups: dict[Path, bytes | None] = {}
    try:
        if spec.commit and spec.inject_files:
            for tfp in spec.inject_files:
                out_p = Path(on_disk(wt_dir / tfp))
                backups[out_p] = out_p.read_bytes() if out_p.exists() else None
                content = _file_at(repo, spec.commit, tfp)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(content)

        exit_code, out = _run_check(spec.verify_cmd, wt_dir, env)
        counts: dict[str, int] = {"passed": 0, "failed": 0, "errors": 0}
        for num_s, kind in _PYTEST_SUMMARY_RX.findall(out):
            k = "errors" if kind.startswith("error") else kind
            counts[k] = int(num_s)

        failed_nodes: list[str] = []
        coupling_fails: list[str] = []
        behavioral_fails: list[str] = []
        for node, reason in _PYTEST_FAIL_NODE_RX.findall(out):
            failed_nodes.append(node)
            if _API_COUPLING_ERR_RX.search(reason or ""):
                coupling_fails.append(node)
            else:
                behavioral_fails.append(node)

        tail_lines = [ln for ln in out.splitlines() if ln.strip()][-4:]
        return {
            "passed": exit_code == 0,
            "exit_code": exit_code,
            "tests_passed": counts["passed"],
            "tests_failed": counts["failed"] + counts["errors"],
            "failed_tests": failed_nodes[:12],
            "behavioral_fails": behavioral_fails[:12],
            "api_coupling_fails": coupling_fails[:12],
            "tail": " | ".join(tail_lines)[:240],
        }
    finally:
        for out_p, orig in backups.items():
            if orig is None:
                out_p.unlink(missing_ok=True)
            else:
                out_p.write_bytes(orig)


def _file_at(repo: Path, commit: str, path: str) -> bytes:
    """A file of a commit. Its path starts at ``repo``, which can be a folder of a larger repository."""
    rel = str(path).replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    # Without the "--" git looks for a file called "HEAD:..." first, which Windows can refuse as too long
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{git_prefix(repo)}{rel}", "--"])


def _gold_files(repo: Path, gold_commit: str) -> set[str]:
    if not gold_commit:
        return set()
    try:
        out = subprocess.check_output(
            [*GIT_PLAIN_NAMES, "-C", str(repo), "show", "--relative", "--name-only", "--format=", gold_commit],
            encoding="utf-8",
            errors="replace",
        )
        return {ln.strip() for ln in out.splitlines() if ln.strip()}
    except subprocess.CalledProcessError:
        return set()


def _remove_tree(root: Path) -> None:
    """Delete a folder, making read-only entries writable without ever following symlinks or junctions."""
    root = Path(on_disk(root, below=True))
    root_abs = Path(os.path.abspath(root))

    def _make_writable(p: str) -> None:
        if not p:
            return
        p_abs = Path(os.path.abspath(p))
        if not p_abs.is_relative_to(root_abs) or os.path.islink(p) or _is_junction(p):
            return
        mode = 0o700 if os.path.isdir(p) else (stat.S_IWRITE | stat.S_IREAD)
        os.chmod(p, mode)

    def retry(delete: Any, path: str, _error: Any) -> None:
        try:
            _make_writable(os.path.dirname(path))
            _make_writable(path)
            delete(path)
        except OSError:
            pass

    for _ in range(2):
        if not root.exists() and not root.is_symlink():
            return
        if sys.version_info >= (3, 12):
            shutil.rmtree(root, onexc=retry)
        else:
            shutil.rmtree(root, onerror=retry)


def _materialize_hermetic_snapshot(
    repo: Path,
    base_commit: str,
    dest: Path,
    *,
    strip_paths: Sequence[str] = (".claude/settings.json", ".claude/settings.local.json"),
) -> None:
    """Create a hermetic 1-commit git snapshot at `base_commit` with ZERO future git history.

    Using `git archive` + fresh `git init` physically eliminates git-history leakage
    (agents cannot run `git log`/`git show`/`git restore` against future branches or
    gold commits in the parent repo's object store).
    """
    dest.mkdir(parents=True, exist_ok=True)
    tar_path = dest.parent / "snapshot.tar"
    _filter_err = getattr(tarfile, "FilterError", tarfile.TarError)
    try:
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", "-o", str(tar_path), base_commit],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
        )
        try:
            with tarfile.open(tar_path, "r") as tf:
                folder = on_disk(dest, below=True)
                members = tf.getmembers()
                for member in members:
                    member.name = member.name.replace("/", os.sep)  # Windows' form for long paths takes no slash
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(folder, members=members, filter="data")
                else:
                    dest_real = real_path(dest)
                    safe_members = []
                    for member in members:
                        if member.issym() or member.islnk():
                            raise RuntimeError(f"Refusing link member in git archive snapshot: {member.name!r}")
                        m_path = Path(member.name)
                        if m_path.is_absolute():
                            raise RuntimeError(f"Refusing absolute member in git archive snapshot: {member.name!r}")
                        target_real = real_path(dest_real / m_path)
                        try:
                            target_real.relative_to(dest_real)
                        except ValueError as exc:
                            raise RuntimeError(f"Refusing escaping member in git archive snapshot: {member.name!r}") from exc
                        if member.isfile() or member.isdir():
                            safe_members.append(member)
                    tf.extractall(folder, members=safe_members)
        except (_filter_err, tarfile.TarError) as exc:
            raise RuntimeError(f"Failed to extract hermetic git archive snapshot for {base_commit}: {exc}") from exc
    finally:
        tar_path.unlink(missing_ok=True)

    for sp in strip_paths:
        target = real_path(dest / sp)
        try:
            target.relative_to(real_path(dest))
        except ValueError:
            continue
        target = Path(on_disk(target, below=True))
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink(missing_ok=True)

    subprocess.run(["git", "-c", "init.templateDir=", "-C", str(dest), "init", "-q"], check=True)
    for key, value in (
        ("user.email", "replay@prism.local"),
        ("user.name", "Prism Replay"),
        ("commit.gpgsign", "false"),  # the person's key is not for this user
        ("core.hooksPath", "/dev/null"),  # nor are their hooks
        ("core.longpaths", "true"),  # the copy lies deeper than the repository, and Windows' git stops at 260 characters
    ):
        subprocess.run(["git", "-C", str(dest), "config", key, value], check=True)
    subprocess.run(["git", "-C", str(dest), "add", "-f", "-A"], check=True)
    subprocess.run(["git", "-C", str(dest), "commit", "-q", "--no-verify", "-m", "prism replay base"], check=True)


def _update_live_usage(
    usage_out: dict[str, Any],
    per_msg_usage: dict[str, dict[str, int]],
    msg_key: str,
    raw_usage: Mapping[str, Any],
    *,
    source: str,
) -> None:
    """Track per-turn token usage live so aborts/timeouts still preserve exact token telemetry."""
    if not raw_usage:
        return
    in_t = int(raw_usage.get("input_tokens") or 0)
    cc_t = int(raw_usage.get("cache_creation_input_tokens") or 0)
    cr_t = int(raw_usage.get("cache_read_input_tokens") or raw_usage.get("cache_read_tokens") or 0)
    out_t = int(raw_usage.get("output_tokens") or 0)
    thk_t = int(raw_usage.get("thinking_tokens") or 0)

    prev = per_msg_usage.get(msg_key)
    if prev is None:
        per_msg_usage[msg_key] = {
            "input_tokens": in_t,
            "cache_creation_input_tokens": cc_t,
            "cache_read_input_tokens": cr_t,
            "output_tokens": out_t,
            "thinking_tokens": thk_t,
        }
    else:
        prev["input_tokens"] = max(prev["input_tokens"], in_t)
        prev["cache_creation_input_tokens"] = max(prev["cache_creation_input_tokens"], cc_t)
        prev["cache_read_input_tokens"] = max(prev["cache_read_input_tokens"], cr_t)
        prev["output_tokens"] = max(prev["output_tokens"], out_t)
        prev["thinking_tokens"] = max(prev["thinking_tokens"], thk_t)

    tot_in = sum(v["input_tokens"] for v in per_msg_usage.values())
    tot_cc = sum(v["cache_creation_input_tokens"] for v in per_msg_usage.values())
    tot_cr = sum(v["cache_read_input_tokens"] for v in per_msg_usage.values())
    tot_out = sum(v["output_tokens"] for v in per_msg_usage.values())
    tot_thk = sum(v["thinking_tokens"] for v in per_msg_usage.values())
    peak_ctx = max(
        (v["input_tokens"] + v["cache_creation_input_tokens"] + v["cache_read_input_tokens"])
        for v in per_msg_usage.values()
    )
    usage_out.update(
        {
            "input_tokens": tot_in,
            "cache_creation_input_tokens": tot_cc,
            "cache_read_input_tokens": tot_cr,
            "output_tokens": tot_out,
            "peak_context_tokens": max(int(usage_out.get("peak_context_tokens") or 0), peak_ctx),
            "usage_source": source,
        }
    )
    if tot_thk:
        usage_out["thinking_tokens"] = tot_thk


def _record_replay_maneuver(
    driver_trace: list[dict[str, Any]] | None,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    is_error: bool = False,
    error_text: str = "",
    prism_available: bool = False,
) -> None:
    if driver_trace is None:
        return
    prior_mapped = any(rec.get("verb") in MAP_VERBS for rec in driver_trace)
    mv = maneuver_from_tool_call(
        tool_name,
        arguments,
        None if is_error else {"ok": True},
        is_error=is_error,
        error_text=error_text,
        prior_mapped=prior_mapped,
        prism_available=prism_available,
        seq=len(driver_trace) + 1,
    )
    driver_trace.append(mv.to_dict())


def _parse_claude_stream_line(
    line: str,
    wd: TrajectoryWatchdog,
    arm_name: str,
    usage_out: dict[str, Any],
    seen_msg_ids: set[str],
    per_msg_usage: dict[str, dict[str, int]],
    *,
    verbose: bool,
    driver_trace: list[dict[str, Any]] | None = None,
    prism_available: bool = False,
) -> tuple[bool, str]:
    """Feed one `claude -p --output-format stream-json --verbose` event into Watchdog."""
    line = line.strip()
    if not line or not line.startswith("{"):
        return False, ""
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return False, ""

    etype = ev.get("type")
    if etype == "assistant":
        msg = ev.get("message") or {}
        if msg.get("model") and not usage_out.get("resolved_model"):
            usage_out["resolved_model"] = str(msg["model"])
        mid = str(msg.get("id") or "")
        mu = msg.get("usage") or {}
        if mu:
            ukey = mid if mid else f"anon_{len(per_msg_usage)}"
            _update_live_usage(usage_out, per_msg_usage, ukey, mu, source="assistant_stream")
        content = msg.get("content") or []
        texts = []
        tools = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            bt = blk.get("type")
            if bt == "text" and blk.get("text"):
                texts.append(str(blk["text"]))
            elif bt == "tool_use":
                tname = str(blk.get("name") or "tool")
                inp = blk.get("input") or {}
                hint = wd.relative(str(inp.get("file_path") or inp.get("path") or inp.get("command") or ""))[:48]
                tools.append(f"{tname}({hint})" if hint else tname)
                _record_replay_maneuver(
                    driver_trace,
                    tname,
                    inp if isinstance(inp, dict) else None,
                    prism_available=prism_available or tname.startswith("mcp__prism__"),
                )
        body = "\n".join(texts) + (("\n[tools: " + ", ".join(tools) + "]") if tools else "")
        # Deduplicate repeated stream-json chunks sharing the same Anthropic message.id
        if mid and mid in seen_msg_ids:
            if verbose and tools:
                print(f"    [{arm_name} | cont] {', '.join(tools[:2])}", flush=True)
            return False, ""
        if mid:
            seen_msg_ids.add(mid)
        v = wd.observe("assistant", body)
        if verbose:
            tag = ", ".join(tools[:2]) if tools else (texts[0].replace("\n", " ")[:48] if texts else "...")
            print(
                f"  [{arm_name} | T{v.assistant_turns:02d}] ctx={v.context_tokens:>6,}t | "
                f"cum={v.cumulative_input_tokens:>8,}t | nov={v.rolling_novelty_pct:>5.1f}% | "
                f"stuck={v.stuck_tool_loops} | {v.status.upper():<4} | {tag}",
                flush=True,
            )
        return (v.status == "trip"), ", ".join(v.reasons)

    if etype == "user":
        msg = ev.get("message") or {}
        content = msg.get("content") or []
        tool_chunks = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_result":
                raw_c = blk.get("content")
                if isinstance(raw_c, str):
                    tool_chunks.append(raw_c)
                elif isinstance(raw_c, list):
                    tool_chunks.append(
                        "\n".join(str(x.get("text") or "") for x in raw_c if isinstance(x, dict))
                    )
        if tool_chunks:
            v = wd.observe("tool", "\n".join(tool_chunks))
            return (v.status == "trip"), ", ".join(v.reasons)

    if etype == "result":
        u = ev.get("usage") or {}
        usage_out.update(
            {
                "input_tokens": u.get("input_tokens", usage_out.get("input_tokens", 0)),
                "cache_creation_input_tokens": u.get(
                    "cache_creation_input_tokens", usage_out.get("cache_creation_input_tokens", 0)
                ),
                "cache_read_input_tokens": u.get(
                    "cache_read_input_tokens", usage_out.get("cache_read_input_tokens", 0)
                ),
                "output_tokens": u.get("output_tokens", usage_out.get("output_tokens", 0)),
                "total_cost_usd": ev.get("total_cost_usd"),
                "num_turns": ev.get("num_turns"),
                "subtype": ev.get("subtype"),
                "is_error": ev.get("is_error", False),
                "usage_source": "result",
            }
        )
    return False, ""


def _parse_agy_stream_line(
    line: str,
    wd: TrajectoryWatchdog,
    arm_name: str,
    usage_out: dict[str, Any],
    agy_state: dict[str, Any],
    per_msg_usage: dict[str, dict[str, int]],
    *,
    verbose: bool,
    driver_trace: list[dict[str, Any]] | None = None,
    prism_available: bool = False,
) -> tuple[bool, str]:
    """Feed one `agy -p --output-format stream-json` NDJSON event into Watchdog."""
    line = line.strip()
    if not line or not line.startswith("{"):
        return False, ""
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return False, ""

    evt = ev.get("event")
    if evt == "init":
        init_info = ev.get("init") or {}
        if init_info.get("model"):
            usage_out.setdefault("resolved_model", init_info["model"])
        return False, ""

    if evt == "step_update":
        su = ev.get("step_update") or {}
        idx = su.get("step_index")
        stype = su.get("step_type")
        state = su.get("state")
        text_map: dict[Any, list[str]] = agy_state.setdefault("text_by_step", {})
        done_steps: set[Any] = agy_state.setdefault("done_steps", set())
        if su.get("text_delta"):
            text_map.setdefault(idx, []).append(str(su["text_delta"]))
        if state != "DONE" or idx in done_steps:
            return False, ""
        done_steps.add(idx)

        if stype == "agent_response":
            u = su.get("usage") or {}
            if u:
                _update_live_usage(usage_out, per_msg_usage, f"step_{idx}", u, source="step_stream")
            txt = "".join(text_map.get(idx, ())).strip()
            v = wd.observe("assistant", txt or f"(agent_step_{idx})")
            if verbose:
                tag = txt.replace("\n", " ")[:54] if txt else "(planning / tool call)"
                print(
                    f"  [{arm_name} | T{v.assistant_turns:02d}] ctx={v.context_tokens:>6,}t | "
                    f"cum={v.cumulative_input_tokens:>8,}t | nov={v.rolling_novelty_pct:>5.1f}% | "
                    f"stuck={v.stuck_tool_loops} | {v.status.upper():<4} | {tag}",
                    flush=True,
                )
            return (v.status == "trip"), ", ".join(v.reasons)

        if stype == "tool":
            tinfo = su.get("tool_info") or {}
            tname = str(su.get("tool_name") or tinfo.get("name") or "tool")
            params = tinfo.get("parameters") or {}
            raw_hint = str(
                params.get("Path")
                or params.get("TargetFile")
                or params.get("file_path")
                or params.get("CommandLine")
                or ""
            )
            path_hint = wd.relative(raw_hint)[:80]
            out_str = str(tinfo.get("output") or "").strip()
            low_out = out_str.lower()
            is_edit = tname in (
                "edit_file",
                "write_file",
                "replace_file_content",
                "multi_replace_file_content",
                "write_to_file",
            )
            if is_edit and "error" not in low_out and "fail" not in low_out:
                obs = f"Updated {path_hint}: {out_str}"
            elif tname in ("read_file", "view_file"):
                sl = params.get("StartLine") or params.get("start_line")
                el = params.get("EndLine") or params.get("end_line")
                span = f" L{sl}-{el}" if (sl is not None or el is not None) else ""
                obs = f"Read {path_hint}{span}: {out_str}"
            else:
                obs = f"{tname}({path_hint}): {out_str}" if path_hint else f"{tname}: {out_str}"
            v = wd.observe("tool", obs)
            _record_replay_maneuver(
                driver_trace,
                tname,
                params if isinstance(params, dict) else None,
                is_error=("error" in low_out and "0 error" not in low_out),
                error_text=out_str[:120] if "error" in low_out else "",
                prism_available=prism_available or tname.startswith("prism_"),
            )
            if verbose:
                print(f"    [{arm_name} | tool] {tname}({path_hint[:46]})", flush=True)
            return (v.status == "trip"), ", ".join(v.reasons)
        return False, ""

    if evt == "result":
        res = ev.get("result") or {}
        u = res.get("usage") or {}
        usage_out.update(
            {
                "input_tokens": u.get("input_tokens", usage_out.get("input_tokens", 0)),
                "cache_read_input_tokens": u.get(
                    "cache_read_tokens",
                    u.get("cache_read_input_tokens", usage_out.get("cache_read_input_tokens", 0)),
                ),
                "output_tokens": u.get("output_tokens", usage_out.get("output_tokens", 0)),
                "thinking_tokens": u.get("thinking_tokens", usage_out.get("thinking_tokens", 0)),
                "num_turns": res.get("num_turns"),
                "status": res.get("status"),
                "duration_seconds": res.get("duration_seconds"),
                "usage_source": "result",
            }
        )
    return False, ""


_CODEX_SHELLS: frozenset[str] = frozenset(
    {"sh", "bash", "zsh", "dash", "ash", "ksh", "fish", "pwsh", "powershell", "cmd"}
)
_WINDOWS_SHELLS: frozenset[str] = frozenset({"pwsh", "powershell", "cmd"})

_QUOTED_RX = re.compile(r'''"(?:[^"\\]|\\.)*"?|'[^']*'?''')


def _next_shell_token(command: str, pos: int) -> tuple[str, int] | None:
    """Read one shell prefix token from ``pos``, honoring quotes in strict O(N) time."""
    n = len(command)
    while pos < n and command[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    start = pos
    while pos < n and not command[pos].isspace():
        ch = command[pos]
        if ch == "'":
            end = command.find("'", pos + 1)
            if end < 0:
                return None
            pos = end + 1
        elif ch == '"':
            pos += 1
            while pos < n and command[pos] != '"':
                pos += 2 if command[pos] == "\\" and pos + 1 < n else 1
            if pos >= n:
                return None
            pos += 1
        else:
            pos += 1
    return command[start:pos], pos


def _strip_outer_quotes(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
        return tok[1:-1]
    return tok


def _typed_command(command: str) -> str:
    """The command without the shell around it, with which Codex reports it. On Windows that is a path of about 60 characters."""
    first = _next_shell_token(command, 0)
    if first is None:
        return command
    head_tok, pos = first
    try:
        head_parts = shlex.split(head_tok, posix="\\" not in _QUOTED_RX.sub("", head_tok))
    except ValueError:
        return command
    if not head_parts:
        return command
    exe = re.split(r"[\\/]", _strip_outer_quotes(head_parts[0]))[-1].lower().removesuffix(".exe")
    if exe not in _CODEX_SHELLS:
        return command

    while pos < len(command):
        nxt = _next_shell_token(command, pos)
        if nxt is None:
            return command
        tok, pos = nxt
        if tok.lower() in ("-command", "/c", "-lc", "-c"):
            tail = command[pos:].lstrip()
            if not tail:
                return command
            # Codex quotes each word with a backslash in it and doubles the backslash.
            # Check only the payload after the switch so an unquoted Windows shell path
            # does not disable POSIX decoding of a quoted payload, and POSIX shells
            # always decode backslash escapes.
            posix_tail = exe not in _WINDOWS_SHELLS or "\\" not in _QUOTED_RX.sub("", tail)
            try:
                rest = shlex.split(tail, posix=posix_tail)
            except ValueError:
                return command
            if not rest:
                return command
            return _strip_outer_quotes(rest[0]) if len(rest) == 1 and not posix_tail else " ".join(rest)
    return command


def _parse_codex_stream_line(
    line: str,
    wd: TrajectoryWatchdog,
    arm_name: str,
    usage_out: dict[str, Any],
    codex_state: dict[str, Any],
    *,
    verbose: bool,
    driver_trace: list[dict[str, Any]] | None = None,
    prism_available: bool = False,
) -> tuple[bool, str]:
    """Feed one `codex exec --json` NDJSON event into Watchdog and live usage telemetry."""
    line = line.strip()
    if not line or not line.startswith("{"):
        return False, ""
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return False, ""

    etype = str(ev.get("type") or "")
    if etype == "thread.started":
        tid = ev.get("thread_id")
        if tid:
            usage_out["thread_id"] = str(tid)
        return False, ""

    if etype == "turn.started":
        codex_state["turns_started"] = int(codex_state.get("turns_started", 0)) + 1
        return False, ""

    if etype == "item.completed":
        item = ev.get("item") or {}
        if not isinstance(item, dict):
            return False, ""
        itype = str(item.get("type") or "")
        if itype == "agent_message":
            txt = str(item.get("text") or "").strip()
            phase = str(item.get("phase") or "")
            if txt:
                v = wd.observe("assistant", txt)
                if verbose:
                    tag = txt.replace("\n", " ")[:54]
                    p_lbl = f":{phase}" if phase else ""
                    print(
                        f"  [{arm_name} | T{v.assistant_turns:02d}{p_lbl}] ctx={v.context_tokens:>6,}t | "
                        f"nov={v.rolling_novelty_pct:>5.1f}% | {v.status.upper():<4} | {tag}",
                        flush=True,
                    )
                return (v.status == "trip"), ", ".join(v.reasons)
        elif itype == "command_execution":
            cmd_str = wd.relative(_typed_command(str(item.get("command") or "")))[:64]
            out_s = str(item.get("aggregated_output") or "")[:240]
            _record_replay_maneuver(
                driver_trace,
                "command_execution",
                {"command": cmd_str},
                is_error=bool(item.get("exit_code") not in (None, 0)),
                prism_available=prism_available,
            )
            v = wd.observe("tool", f"cmd({cmd_str}): {out_s}")
            return (v.status == "trip"), ", ".join(v.reasons)
        elif itype == "file_change":
            changes = item.get("changes") or []
            paths = [str(c.get("path") or "") for c in changes if isinstance(c, dict)]
            _record_replay_maneuver(
                driver_trace,
                "file_change",
                {"paths": paths},
                prism_available=prism_available,
            )
            v = wd.observe("tool", f"Updated {', '.join(paths[:6])}")
            return (v.status == "trip"), ", ".join(v.reasons)
        elif itype == "mcp_tool_call":
            srv = str(item.get("server") or "mcp")
            tname = str(item.get("tool") or "tool")
            raw_args = item.get("arguments") if isinstance(item.get("arguments"), dict) else None
            _record_replay_maneuver(
                driver_trace,
                f"{srv}.{tname}",
                raw_args,
                is_error=str(item.get("status") or "") not in ("", "completed", "ok"),
                prism_available=prism_available or (srv == "prism"),
            )
            v = wd.observe("tool", f"{srv}.{tname}")
            return (v.status == "trip"), ", ".join(v.reasons)
        return False, ""

    if etype == "turn.completed":
        codex_state["turns_completed"] = int(codex_state.get("turns_completed", 0)) + 1
        u = ev.get("usage") or {}
        if isinstance(u, dict):
            # Codex turn.completed.usage is cumulative across turns; cached_input_tokens is a subset of input_tokens
            total_in = int(u.get("input_tokens") or 0)
            cached_in = min(total_in, int(u.get("cached_input_tokens") or 0))
            uncached_in = max(0, total_in - cached_in)
            out_tok = int(u.get("output_tokens") or 0)
            usage_out.update(
                {
                    "input_tokens": uncached_in,
                    "cache_read_input_tokens": cached_in,
                    "output_tokens": out_tok,
                    "peak_context_tokens": max(int(usage_out.get("peak_context_tokens") or 0), total_in),
                    "num_turns": codex_state["turns_completed"],
                    "usage_source": "codex_turn_completed",
                }
            )
        return False, ""

    if etype in ("error", "turn.failed"):
        usage_out["is_error"] = True
        msg = ev.get("message") or (ev.get("error") or {}).get("message") if isinstance(ev.get("error"), dict) else ev.get("error")
        if msg:
            usage_out["error"] = str(msg)[:240]
        return False, ""

    return False, ""


def _worktree_has_diff(wt_dir: Path) -> bool:
    """Fast check whether the working tree has any modified or untracked code edits."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(wt_dir), "status", "--porcelain"],
            encoding="utf-8",
            errors="replace",
        )
        return bool(out.strip())
    except subprocess.CalledProcessError:
        return False


def _build_stage2_reset_prompt(
    original_prompt: str,
    stage1_packet: str,
    wt_dir: Path,
    *,
    prism_paths: Sequence[str] = (),
    use_prism: bool = True,
    prism_budget_tokens: int = 2200,
) -> str:
    """Build a fresh-context Stage-2 continuation prompt from Stage 1's State-Packet Reset + optional Prism map."""
    try:
        diff_stat = subprocess.check_output(
            [*GIT_PLAIN_NAMES, "-C", str(wt_dir), *GIT_PLAIN_DIFF, "--stat"], encoding="utf-8", errors="replace"
        ).strip()
    except subprocess.CalledProcessError:
        diff_stat = ""
    stat_block = diff_stat if diff_stat else "(no files modified yet)"
    prism_block = ""
    if use_prism and prism_paths:
        pblk, _, _ = build_prism_context_block(
            wt_dir, prism_paths, task=original_prompt, budget_tokens=prism_budget_tokens
        )
        prism_block = pblk
    return (
        "FRESH CONTEXT CONTINUATION AFTER WATCHDOG RESET.\n"
        "A prior attempt hit its turn/loop budget and was frozen. Its verified edits remain in the working tree.\n\n"
        f"{stage1_packet}\n\n"
        f"CURRENT WORKING-TREE DIFF STAT:\n{stat_block}\n\n"
        "ORIGINAL TASK SPECIFICATION:\n"
        f"{original_prompt}\n"
        f"{prism_block}\n\n"
        "RULES FOR STAGE 2: Inspect the existing git diff first (do NOT repeat old exploratory reads), "
        "fix any remaining gaps cleanly, run the verification tests, and finish concisely."
    )


def _run_backend_stage(
    *,
    backend: str,
    model: str,
    prompt: str,
    max_turns: int,
    wt_dir: Path,
    env: Mapping[str, str],
    wd: TrajectoryWatchdog,
    arm_label: str,
    watchdog_abort: bool,
    checkpoint_gate: bool = False,
    custom_agent_cmd: Sequence[str] | None,
    workers: Workers,
    timeout_seconds: int,
    verbose: bool,
    driver_trace: list[dict[str, Any]] | None = None,
    prism_available: bool = False,
) -> tuple[dict[str, Any], bool, str]:
    """Execute one agent session against `wt_dir` and stream telemetry into `wd`."""
    usage_out: dict[str, Any] = {"backend": backend}
    if model:
        usage_out["model"] = model
    seen_msg_ids: set[str] = set()
    per_msg_usage: dict[str, dict[str, int]] = {}
    agy_state: dict[str, Any] = {}
    aborted = False
    trip_reason = ""
    deferred_logged = False
    hard_turn_cap = (
        max(max_turns + 1, int(math.ceil(max_turns * 1.5))) if checkpoint_gate else max_turns
    )

    def _check_abort(tripped: bool, reason: str) -> tuple[bool, str]:
        nonlocal deferred_logged
        if not (tripped and watchdog_abort):
            return False, ""
        if not checkpoint_gate:
            return True, reason
        has_diff = _worktree_has_diff(wt_dir)
        allow, gate_note = wd.should_reset(has_diff=has_diff)
        if allow:
            return True, gate_note or reason
        usage_out["checkpoint_gate_deferred"] = True
        usage_out["checkpoint_gate_note"] = gate_note
        if verbose and not deferred_logged:
            print(
                f"  [{arm_label}] checkpoint gate deferred reset ({gate_note}; clean read phase, diff=0)",
                flush=True,
            )
            deferred_logged = True
        return False, ""

    def _drain_pipe_bg(stream: Any) -> None:
        if stream is None:
            return

        def _eat() -> None:
            try:
                while stream.read(4096):
                    pass
            except Exception:
                pass

        threading.Thread(target=_eat, daemon=True).start()

    def _send_prompt_bg(stream: Any) -> None:
        """Give a tool its prompt on stdin: Windows takes no command line over 32,767 characters."""
        if stream is None:
            return

        def _write() -> None:
            try:
                with stream:
                    stream.write(prompt.encode("utf-8", errors="replace"))
            except (OSError, ValueError):
                pass  # the tool ended before it had read everything

        threading.Thread(target=_write, daemon=True).start()

    def _iter_lines_deadline(proc_obj: subprocess.Popen[bytes], dl: float) -> Any:
        """The worker's output line by line, then None if the deadline passed first."""
        stdout = proc_obj.stdout
        assert stdout is not None
        chunks: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        stop_pump = threading.Event()

        def _pump() -> None:  # a thread, because select() cannot wait on a pipe on Windows
            chunk = b"."
            while chunk and not stop_pump.is_set():
                try:
                    chunk = stdout.read1(4096)
                except (OSError, ValueError):
                    chunk = b""
                if stop_pump.is_set():
                    break
                chunks.put(chunk)

        threading.Thread(target=_pump, daemon=True).start()
        buf = b""
        ended = False
        try:
            while True:
                while b"\n" in buf:
                    raw_ln, buf = buf.split(b"\n", 1)
                    yield (raw_ln + b"\n").decode("utf-8", errors="replace")
                rem = dl - time.monotonic()
                if rem <= 0:
                    yield None
                    return
                try:
                    chunk = chunks.get(timeout=min(0.25, rem))
                except queue.Empty:
                    if not ended:
                        ended = proc_obj.poll() is not None
                        continue
                    chunk = b""  # it ended and went quiet, though something it started still holds the pipe
                if not chunk:
                    if buf:
                        yield buf.decode("utf-8", errors="replace")
                    return
                buf += chunk
        finally:
            stop_pump.set()

    def _end(proc_obj: subprocess.Popen[bytes]) -> None:
        """Stop a worker early. On Windows that has to reach what it started too: an npm tool is a program behind another."""
        if os.name == "nt":
            stop_worker(proc_obj)
        else:
            proc_obj.terminate()

    def _finish_proc(
        proc_obj: subprocess.Popen[bytes],
        dl: float,
        was_aborted: bool,
        reason: str,
    ) -> tuple[bool, str]:
        if not was_aborted:
            rem = max(0.05, dl - time.monotonic())
            try:
                proc_obj.wait(timeout=rem)
                return was_aborted, reason
            except subprocess.TimeoutExpired:
                was_aborted = True
                reason = f"timeout:{timeout_seconds}s"
                _end(proc_obj)
        try:
            proc_obj.wait(timeout=15)
        except subprocess.TimeoutExpired:
            stop_worker(proc_obj)
            try:
                proc_obj.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        return was_aborted, reason

    if custom_agent_cmd:
        cmd = list(custom_agent_cmd)
        proc = workers.start(
            resolve_argv(cmd),
            cwd=str(wt_dir),
            env={**env, "PRISM_REPLAY_PROMPT": prompt},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,
        )
        assert proc.stdout is not None
        deadline = time.monotonic() + timeout_seconds
        for ln in _iter_lines_deadline(proc, deadline):
            if ln is None:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
            tripped, reason = _parse_claude_stream_line(
                ln,
                wd,
                arm_label,
                usage_out,
                seen_msg_ids,
                per_msg_usage,
                verbose=verbose,
                driver_trace=driver_trace,
                prism_available=prism_available,
            )
            if not ln.strip().startswith("{") and ln.strip():
                v = wd.observe("assistant", ln.strip())
                if v.status == "trip":
                    tripped, reason = True, ", ".join(v.reasons)
            do_abort, final_reason = _check_abort(tripped, reason)
            if do_abort:
                aborted = True
                trip_reason = final_reason
                _end(proc)
                break
            if time.monotonic() > deadline:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
        aborted, trip_reason = _finish_proc(proc, deadline, aborted, trip_reason)
        return usage_out, aborted, trip_reason

    if backend == "claude":
        claude_bin = find_program("claude")
        if not claude_bin:
            raise FileNotFoundError("`claude` CLI not found on PATH.")
        cmd = [
            claude_bin,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "acceptEdits",
            "--allowedTools",
            _CLAUDE_ALLOWED_TOOLS,
            "--max-turns",
            str(hard_turn_cap),
        ]
        if model:
            cmd.extend(["--model", model])
        proc = workers.start(
            resolve_argv(cmd),
            cwd=str(wt_dir),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
        )
        assert proc.stdout is not None
        _send_prompt_bg(proc.stdin)
        _drain_pipe_bg(proc.stderr)
        deadline = time.monotonic() + timeout_seconds
        for ln in _iter_lines_deadline(proc, deadline):
            if ln is None:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
            tripped, reason = _parse_claude_stream_line(
                ln,
                wd,
                arm_label,
                usage_out,
                seen_msg_ids,
                per_msg_usage,
                verbose=verbose,
                driver_trace=driver_trace,
                prism_available=prism_available,
            )
            do_abort, final_reason = _check_abort(tripped, reason)
            if do_abort:
                aborted = True
                trip_reason = final_reason
                _end(proc)
                break
            if time.monotonic() > deadline:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
        aborted, trip_reason = _finish_proc(proc, deadline, aborted, trip_reason)
        return usage_out, aborted, trip_reason

    if backend == "agy":
        agy_bin = find_program("agy")
        if not agy_bin:
            raise FileNotFoundError("`agy` CLI not found on PATH.")
        cmd = [
            agy_bin,
            "-p",
            "Do the task provided on stdin.",
            "--output-format",
            "stream-json",
            "--mode",
            "auto",
            "--sandbox",
            "--disable-slash-commands",
            "--print-timeout",
            f"{max(30, int(timeout_seconds))}s",
        ]
        if model:
            cmd.extend(["--model", model])
        proc = workers.start(
            resolve_argv(cmd),
            cwd=str(wt_dir),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
        )
        assert proc.stdout is not None
        _send_prompt_bg(proc.stdin)
        _drain_pipe_bg(proc.stderr)
        deadline = time.monotonic() + timeout_seconds
        for ln in _iter_lines_deadline(proc, deadline):
            if ln is None:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
            tripped, reason = _parse_agy_stream_line(
                ln,
                wd,
                arm_label,
                usage_out,
                agy_state,
                per_msg_usage,
                verbose=verbose,
                driver_trace=driver_trace,
                prism_available=prism_available,
            )
            do_abort, final_reason = _check_abort(tripped, reason)
            if do_abort:
                aborted = True
                trip_reason = final_reason
                _end(proc)
                break
            # Hard turn guard for `agy` (respects checkpoint_gate ceiling)
            if wd.verdict().assistant_turns >= hard_turn_cap:
                aborted = True
                trip_reason = f"max_turns:{hard_turn_cap}"
                _end(proc)
                break
            if time.monotonic() > deadline:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
        aborted, trip_reason = _finish_proc(proc, deadline, aborted, trip_reason)
        return usage_out, aborted, trip_reason

    if backend == "codex":
        codex_bin = find_program("codex")
        if not codex_bin:
            raise FileNotFoundError("`codex` CLI not found on PATH.")
        codex_model = model or "gpt-6.3-astra"
        cmd = [
            codex_bin,
            "exec",
            "--json",
            "--color",
            "never",
            "--ignore-user-config",
            "--sandbox",
            "workspace-write",
            "-c",
            'approval_policy="never"',
            "-m",
            codex_model,
            "-",
        ]
        codex_state: dict[str, Any] = {}
        proc = workers.start(
            resolve_argv(cmd),
            cwd=str(wt_dir),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
        )
        assert proc.stdout is not None
        _send_prompt_bg(proc.stdin)
        _drain_pipe_bg(proc.stderr)
        deadline = time.monotonic() + timeout_seconds
        for ln in _iter_lines_deadline(proc, deadline):
            if ln is None:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
            tripped, reason = _parse_codex_stream_line(
                ln,
                wd,
                arm_label,
                usage_out,
                codex_state,
                verbose=verbose,
                driver_trace=driver_trace,
                prism_available=prism_available,
            )
            do_abort, final_reason = _check_abort(tripped, reason)
            if do_abort:
                aborted = True
                trip_reason = final_reason
                _end(proc)
                break
            if wd.verdict().assistant_turns >= hard_turn_cap:
                aborted = True
                trip_reason = f"max_turns:{hard_turn_cap}"
                _end(proc)
                break
            if time.monotonic() > deadline:
                aborted = True
                trip_reason = f"timeout:{timeout_seconds}s"
                _end(proc)
                break
        aborted, trip_reason = _finish_proc(proc, deadline, aborted, trip_reason)
        return usage_out, aborted, trip_reason

    raise ValueError(f"Unsupported agent_backend: {backend!r}")


def run_replay_arm(
    repo: Path,
    base_commit: str,
    arm: ReplayArm,
    *,
    verify_cmd: str = "",
    gold_commit: str = "",
    gold_test_files: Sequence[str] = (),
    output_sets: Sequence[OutputSetSpec] = (),
    strip_paths: Sequence[str] = (".claude/settings.json", ".claude/settings.local.json"),
    agent_backend: str = "claude",
    custom_agent_cmd: Sequence[str] | None = None,
    dry_run: bool = False,
    keep_worktree: bool = False,
    timeout_seconds: int = 300,
    verbose: bool = True,
) -> ReplayResult:
    """Execute one isolated counterfactual prompt arm in a hermetic 1-commit git snapshot."""
    repo = repo.resolve()
    lint_res = lint_prompt(arm.prompt)
    prompt_tok = lint_res["tokens"]

    tmp_root = Path(tempfile.mkdtemp(prefix=f"prism_replay_{re.sub(r'[^a-zA-Z0-9_-]', '_', arm.name)}_"))
    wt_dir = tmp_root / "wt"
    env = sanitized_replay_env()
    workers = Workers()
    t0 = time.monotonic()

    try:
        _materialize_hermetic_snapshot(repo, base_commit, wt_dir, strip_paths=strip_paths)

        # Optionally inject Prism pre-compressed skeleton block on Turn 1
        # (auto-focusing via v14 N-Lambdaphone when prism_paths is omitted or contains directories)
        effective_prompt = arm.prompt
        prism_meta: dict[str, Any] = {}
        if arm.use_prism:
            resolved_prism_paths: list[str] = []
            needs_focus = not arm.prism_paths
            for rp in arm.prism_paths:
                cand_p = real_path(wt_dir / rp)
                try:
                    cand_p.relative_to(real_path(wt_dir))
                except ValueError:
                    continue
                cand_p = Path(on_disk(cand_p))
                if cand_p.is_dir():
                    needs_focus = True
                elif cand_p.is_file():
                    resolved_prism_paths.append(rp)

            if needs_focus and arm.prism_use_lambdaphone:
                top_k = max(1, int(arm.prism_focus_top_k))
                focus_res = focus_repo(wt_dir, arm.prompt, top_k=top_k)
                seen_p = set(resolved_prism_paths)
                for hit in focus_res.hits:
                    if len(resolved_prism_paths) >= max(top_k, len(seen_p)):
                        break
                    if hit.path not in seen_p:
                        seen_p.add(hit.path)
                        resolved_prism_paths.append(hit.path)
                prism_meta["prism_focused_paths"] = list(resolved_prism_paths)
                prism_meta["prism_focus_channels"] = list(focus_res.active_channels)
                prism_meta["prism_focus_scanned"] = focus_res.total_files

            if resolved_prism_paths:
                pblock, raw_t, comp_t = build_prism_context_block(
                    wt_dir, resolved_prism_paths, task=arm.prompt, budget_tokens=arm.prism_budget_tokens
                )
                if pblock:
                    effective_prompt = arm.prompt + pblock
                    prism_meta["prism_raw_tokens"] = raw_t
                    prism_meta["prism_skeleton_tokens"] = comp_t
        eff_tok = estimate_tokens(effective_prompt)

        wd = TrajectoryWatchdog(
            config=arm.watchdog_config or WatchdogConfig(max_assistant_turns=arm.max_turns),
            goal=arm.prompt[:180],
            folder=wt_dir,
        )
        wd.observe("user", effective_prompt)
        usage_out: dict[str, Any] = dict(prism_meta)
        driver_trace: list[dict[str, Any]] = []
        aborted = False
        abort_reason = ""
        effective_backend = arm.agent_backend or agent_backend
        stage1_packet = ""
        stage2_wd: TrajectoryWatchdog | None = None

        if verbose:
            print(
                f"\n=== REPLAY ARM `{arm.name}` | base={base_commit[:10]} (hermetic) | "
                f"backend={effective_backend}{(':' + arm.model) if arm.model else ''} | "
                f"prompt={prompt_tok}t (eff={eff_tok}t) | lint={lint_res['grade']}({lint_res['score']}) "
                f"| prism={arm.use_prism} | dry_run={dry_run} ===",
                flush=True,
            )

        if not dry_run:
            s1_usage, s1_aborted, s1_reason = _run_backend_stage(
                backend=effective_backend,
                model=arm.model,
                prompt=effective_prompt,
                max_turns=arm.max_turns,
                wt_dir=wt_dir,
                env=env,
                wd=wd,
                arm_label=arm.name,
                watchdog_abort=arm.watchdog_abort or arm.reset_on_watchdog_trip,
                checkpoint_gate=arm.watchdog_checkpoint_gate,
                custom_agent_cmd=custom_agent_cmd,
                workers=workers,
                timeout_seconds=timeout_seconds,
                verbose=verbose,
                driver_trace=driver_trace,
                prism_available=arm.use_prism,
            )
            usage_out.update(s1_usage)
            aborted = s1_aborted
            abort_reason = s1_reason
            # Build concrete verified summary from diff stat so Line 2 is never hollow
            _, s1_diff_files, s1_ins, s1_dels = _git_diff_stats(wt_dir)
            s1_verified_override = (
                f"Modified {', '.join(s1_diff_files[:4])} (+{s1_ins}/-{s1_dels})"
                if s1_diff_files
                else ""
            )
            stage1_packet = wd.state_packet_reset(verified_summary=s1_verified_override)

            # Stage-2 Watchdog State-Packet Reset Recovery (fresh context window on same worktree)
            if arm.reset_on_watchdog_trip and s1_aborted:
                s2_backend = arm.stage2_backend or effective_backend
                s2_model = arm.stage2_model or arm.model
                s2_prism_paths = arm.prism_paths or tuple(
                    fp for fp in wd.verdict().touched_files if Path(on_disk(wt_dir / fp)).is_file()
                )[:6]
                if arm.stage2_use_prism and not s2_prism_paths and arm.prism_use_lambdaphone:
                    s2_focus = focus_repo(wt_dir, arm.prompt, top_k=max(1, int(arm.prism_focus_top_k)))
                    s2_prism_paths = tuple(h.path for h in s2_focus.hits)
                s2_prompt = _build_stage2_reset_prompt(
                    arm.prompt,
                    stage1_packet,
                    wt_dir,
                    prism_paths=s2_prism_paths,
                    use_prism=arm.stage2_use_prism,
                    prism_budget_tokens=arm.stage2_prism_budget_tokens,
                )
                stage2_wd = TrajectoryWatchdog(
                    config=WatchdogConfig(max_assistant_turns=arm.stage2_max_turns),
                    goal=arm.prompt[:180],
                    folder=wt_dir,
                )
                stage2_wd.observe("user", s2_prompt)
                if verbose:
                    print(
                        f"  >>> [{arm.name}] WATCHDOG TRIP ({s1_reason}) -> STAGE-2 FRESH RESET "
                        f"({s2_backend}{(':' + s2_model) if s2_model else ''}, max_turns={arm.stage2_max_turns}) <<<",
                        flush=True,
                    )
                s2_usage, s2_aborted, s2_reason = _run_backend_stage(
                    backend=s2_backend,
                    model=s2_model,
                    prompt=s2_prompt,
                    max_turns=arm.stage2_max_turns,
                    wt_dir=wt_dir,
                    env=env,
                    wd=stage2_wd,
                    arm_label=f"{arm.name}:S2",
                    watchdog_abort=False,
                    custom_agent_cmd=custom_agent_cmd,
                    workers=workers,
                    timeout_seconds=timeout_seconds,
                    verbose=verbose,
                    driver_trace=driver_trace,
                    prism_available=arm.stage2_use_prism,
                )
                # Combine Stage 1 + Stage 2 telemetry cleanly while keeping stage breakdowns
                for k in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                    "output_tokens",
                    "thinking_tokens",
                ):
                    v1 = int(s1_usage.get(k) or 0)
                    v2 = int(s2_usage.get(k) or 0)
                    if v1 or v2:
                        usage_out[k] = v1 + v2
                c1 = s1_usage.get("total_cost_usd")
                c2 = s2_usage.get("total_cost_usd")
                if c1 is not None or c2 is not None:
                    usage_out["total_cost_usd"] = round(float(c1 or 0.0) + float(c2 or 0.0), 6)
                usage_out["peak_context_tokens"] = max(
                    int(s1_usage.get("peak_context_tokens") or 0),
                    int(s2_usage.get("peak_context_tokens") or 0),
                )
                usage_out["reset_triggered"] = True
                usage_out["stage1_trip_reason"] = s1_reason
                usage_out["stage1_turns"] = wd.verdict().assistant_turns
                usage_out["stage2_turns"] = stage2_wd.verdict().assistant_turns
                usage_out["stage2_aborted"] = s2_aborted
                usage_out["stage2_reason"] = s2_reason
                usage_out["stage1_usage"] = s1_usage
                usage_out["stage2_usage"] = s2_usage
                aborted = s2_aborted
                abort_reason = s2_reason

        # Inspect diff produced by the arm (before injecting held-out gold test files!)
        diff_txt, diff_files, ins, dels = _git_diff_stats(wt_dir)

        # 4-Quadrant Patch Delta against gold_commit (before injecting test files)
        patch_delta = compute_patch_delta(repo, base_commit, gold_commit, diff_txt, diff_files)

        # Evaluate multi-horizon output sets (O0, O1, O2, O3...) if specified
        horizon_results: dict[str, dict[str, Any]] = {}
        if output_sets:
            for ospec in output_sets:
                horizon_results[ospec.name] = _evaluate_output_set(repo, wt_dir, ospec, env)

        # Inject held-out gold test files from parent repo ONLY AFTER the agent finishes
        if gold_commit and gold_test_files:
            for tfp in gold_test_files:
                content = _file_at(repo, gold_commit, tfp)
                out_p = Path(on_disk(wt_dir / tfp))
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(content)

        # Gold commit file overlap
        gold_j: float | None = None
        if gold_commit:
            gf = _gold_files(repo, gold_commit)
            df = set(diff_files)
            if gf or df:
                gold_j = round(len(gf & df) / max(1, len(gf | df)), 3)

        # Prose-carrier vocoder truth audit of prompt against produced diff
        voc_exc: float | None = None
        voc_bs: int | None = None
        if diff_txt.strip():
            d_evs = extract_file_skeleton(diff_txt, f"{arm.name}.diff")
            p_evs = extract_file_skeleton(arm.prompt, f"{arm.name}.md")
            voc = vocoder_cross_synth(
                f"{arm.name}.diff",
                diff_txt,
                d_evs,
                {f"{arm.name}.md": arm.prompt},
                p_evs,
                task=arm.name,
                budget_tokens=1200,
                carrier_mode="prose",
            )
            pa = voc.get("prose_audit") or {}
            voc_exc = pa.get("prompt_excitation_pct")
            voc_bs = pa.get("prompt_blind_spot_count")

        # Run mechanical verification command in isolated worktree (or derive from final output_set)
        verify_passed = False
        verify_rc = -1
        verify_tail = "(skipped)"
        if verify_cmd.strip():
            verify_rc, verify_out = _run_check(verify_cmd, wt_dir, env)
            verify_passed = verify_rc == 0
            tail_lines = [ln for ln in verify_out.splitlines() if ln.strip()][-4:]
            verify_tail = " | ".join(tail_lines)[:240]
        elif horizon_results:
            last_h = list(horizon_results.values())[-1]
            verify_passed = bool(last_h["passed"])
            verify_rc = int(last_h["exit_code"])
            verify_tail = str(last_h["tail"])

        v = wd.verdict()
        total_asst_turns = v.assistant_turns + (stage2_wd.verdict().assistant_turns if stage2_wd else 0)
        total_tool_turns = v.tool_turns + (stage2_wd.verdict().tool_turns if stage2_wd else 0)
        final_nov = stage2_wd.verdict().rolling_novelty_pct if stage2_wd else v.rolling_novelty_pct
        final_stuck = v.stuck_tool_loops + (stage2_wd.verdict().stuck_tool_loops if stage2_wd else 0)
        final_status = stage2_wd.verdict().status if stage2_wd else v.status
        final_reasons = (
            tuple(v.reasons) + (("reset_stage2_completed",) if not aborted else ("reset_stage2_aborted",))
            if stage2_wd
            else v.reasons
        )
        if aborted and abort_reason and abort_reason not in final_reasons:
            final_reasons = tuple(final_reasons) + (abort_reason,)
        elapsed = round(time.monotonic() - t0, 2)
        resolved_model = str(usage_out.get("resolved_model") or arm.model or effective_backend)
        parsed_mvs: list[DriverManeuver] = []
        for rec in driver_trace:
            pdn_s = str(rec.get("pdn") or "")
            if pdn_s:
                try:
                    parsed_mvs.append(parse_maneuver(pdn_s))
                except ValueError:
                    pass
        trip_pdn = ""
        if parsed_mvs:
            trip_pdn = DriverTrip(
                trip_id=arm.name,
                model=resolved_model,
                agent=effective_backend,
                visibility="replay_stream",
                source=f"replay:{arm.name}",
                maneuvers=tuple(parsed_mvs),
            ).encode_trip(prism_only=False, rle=True, include_telemetry=False)
        return ReplayResult(
            arm_name=arm.name,
            prompt_tokens=prompt_tok,
            effective_prompt_tokens=eff_tok,
            lint_grade=lint_res["grade"],
            lint_score=lint_res["score"],
            verify_passed=verify_passed,
            verify_exit_code=verify_rc,
            verify_tail=verify_tail,
            elapsed_seconds=elapsed,
            assistant_turns=total_asst_turns,
            tool_turns=total_tool_turns,
            rolling_novelty_pct=final_nov,
            stuck_tool_loops=final_stuck,
            watchdog_status=final_status,
            watchdog_reasons=final_reasons,
            watchdog_aborted=aborted,
            diff_files=diff_files,
            diff_lines_added=ins,
            diff_lines_removed=dels,
            gold_file_jaccard=gold_j,
            vocoder_excitation_pct=voc_exc,
            vocoder_blind_spots=voc_bs,
            agent_usage=usage_out,
            state_packet_reset=stage1_packet or wd.state_packet_reset(),
            output_horizons=horizon_results,
            patch_delta=patch_delta,
            worktree_kept=str(wt_dir) if keep_worktree else "",
            driver_trace=tuple(driver_trace),
            driver_trip_pdn=trip_pdn,
        )
    finally:
        try:
            workers.stop()  # none is left running, unless Ctrl+C or an error ended this early
        finally:
            if not keep_worktree:
                _remove_tree(tmp_root)


def run_replay_suite(
    repo: Path,
    base_commit: str,
    arms: Sequence[ReplayArm],
    *,
    verify_cmd: str = "",
    gold_commit: str = "",
    gold_test_files: Sequence[str] = (),
    output_sets: Sequence[OutputSetSpec] = (),
    strip_paths: Sequence[str] = (".claude/settings.json", ".claude/settings.local.json"),
    agent_backend: str = "claude",
    custom_agent_cmd: Sequence[str] | None = None,
    dry_run: bool = False,
    keep_worktrees: bool = False,
    timeout_seconds: int = 300,
    verbose: bool = True,
) -> list[ReplayResult]:
    return [
        run_replay_arm(
            repo,
            base_commit,
            arm,
            verify_cmd=verify_cmd,
            gold_commit=gold_commit,
            gold_test_files=gold_test_files,
            output_sets=output_sets,
            strip_paths=strip_paths,
            agent_backend=agent_backend,
            custom_agent_cmd=custom_agent_cmd,
            dry_run=dry_run,
            keep_worktree=keep_worktrees,
            timeout_seconds=timeout_seconds,
            verbose=verbose,
        )
        for arm in arms
    ]


def format_comparison_table(results: Sequence[ReplayResult]) -> str:
    hdr = (
        f"{'Arm':<18} {'Lint':<8} {'PrmTok':>6} {'Pass':<5} {'Turns':>5} {'Sec':>6} "
        f"{'Nov%':>5} {'Stuck':>5} {'WD':<4} {'Diff+-':>9} {'GoldJ':>6} {'OutTok':>7} {'CacheR':>8}"
    )
    lines = [hdr, "-" * len(hdr)]
    for r in results:
        u = r.agent_usage or {}
        out_t = u.get("output_tokens", 0)
        cache_r = u.get("cache_read_input_tokens", 0)
        gj = f"{r.gold_file_jaccard:.2f}" if r.gold_file_jaccard is not None else "n/a"
        lines.append(
            f"{r.arm_name:<18} {r.lint_grade}({r.lint_score:>3})  {r.prompt_tokens:>6} "
            f"{'PASS' if r.verify_passed else 'FAIL':<5} {r.assistant_turns:>5} {r.elapsed_seconds:>6.1f} "
            f"{r.rolling_novelty_pct:>5.1f} {r.stuck_tool_loops:>5} {r.watchdog_status.upper():<4} "
            f"+{r.diff_lines_added}/-{r.diff_lines_removed:<4} {gj:>6} {out_t:>7} {cache_r:>8}"
        )
    if any(r.output_horizons for r in results):
        h_names = list(dict.fromkeys(hn for r in results for hn in (r.output_horizons or {})))
        lines.append("")
        lines.append("=== OUTPUT HORIZON MATRIX (O0 -> O1 -> O2...) ===")
        hhdr = f"{'Arm':<18} " + " ".join(f"{hn:<18}" for hn in h_names)
        lines.append(hhdr)
        lines.append("-" * len(hhdr))
        for r in results:
            cells = []
            for hn in h_names:
                h = (r.output_horizons or {}).get(hn)
                if not h:
                    cells.append(f"{'n/a':<18}")
                else:
                    tag = "PASS" if h["passed"] else f"FAIL({h['tests_failed']})"
                    detail = f"{h['tests_passed']}p/{h['tests_failed']}f"
                    cells.append(f"{tag + ' ' + detail:<18}")
            lines.append(f"{r.arm_name:<18} " + " ".join(cells))
    if any(r.patch_delta for r in results):
        lines.append("")
        lines.append("=== 4-QUADRANT PATCH DELTA VS GOLD ===")
        for r in results:
            pd = r.patch_delta or {}
            if not pd:
                continue
            lines.append(
                f"  {r.arm_name:<18} | churn={pd['arm_churn_lines']}/{pd['gold_churn_lines']} ({pd['churn_ratio_vs_gold']}x) "
                f"| missed_files={pd['did_not_get_files'] or ['none']} "
                f"| extra_files={pd['got_and_not_needed_files'] or ['none']} "
                f"| missed_syms={pd['did_not_get_symbols'][:5] or ['none']}"
            )
    return "\n".join(lines)


@ends_quietly
def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    parser = argparse.ArgumentParser(description="Prism Counterfactual Prompt-Token Replay & Live Debugger.")
    parser.add_argument("--spec", type=Path, required=True, help="JSON replay spec file (repo, base_commit, verify_cmd, arms).")
    parser.add_argument("--dry-run", action="store_true", help="Create worktrees, lint prompts, run verify_cmd without calling an LLM.")
    parser.add_argument("--keep-worktrees", action="store_true")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--out-json", type=Path, help="Optional path to save full JSON comparison report.")
    args = parser.parse_args(argv)

    try:
        spec = json.loads(read_text_file(args.spec))
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read {args.spec}: {exc}")
    if not isinstance(spec, dict):
        parser.error(f"cannot read {args.spec}: spec must be a JSON object")
    try:
        repo_val = spec["repo"]
        base_commit = spec["base_commit"]
        if not isinstance(repo_val, str) or not isinstance(base_commit, str):
            raise TypeError("repo and base_commit must be strings")
        gold_commit = spec.get("gold_commit", "")
        if gold_commit is not None and not isinstance(gold_commit, str):
            raise TypeError("gold_commit must be a string")
        raw_arms = spec["arms"]
        if not isinstance(raw_arms, list):
            raise TypeError("arms must be a list")
        repo = Path(repo_val)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"cannot read {args.spec}: invalid spec ({exc})")
    for commit in filter(None, (base_commit, gold_commit)):
        if problem := git_problem(repo, commit):
            parser.error(problem)
    try:
        arms = []
        for a in raw_arms:
            if not isinstance(a, dict):
                raise TypeError("each arm must be a JSON object")
            wd_cfg = None
            if isinstance(a.get("watchdog_config"), dict):
                wc = a["watchdog_config"]
                wd_cfg = WatchdogConfig(
                    max_assistant_turns=int(wc.get("max_assistant_turns", a.get("max_turns", 20))),
                    warn_assistant_turns=int(wc.get("warn_assistant_turns", 15)),
                    stuck_tool_jaccard=float(wc.get("stuck_tool_jaccard", 0.70)),
                    max_stuck_tool_loops=int(wc.get("max_stuck_tool_loops", 2)),
                    min_rolling_novelty_pct=float(wc.get("min_rolling_novelty_pct", 22.0)),
                    novelty_window=int(wc.get("novelty_window", 5)),
                    novelty_min_turns=int(wc.get("novelty_min_turns", 10)),
                    max_cumulative_tokens=int(wc.get("max_cumulative_tokens", 450_000)),
                )
            arms.append(
                ReplayArm(
                    name=a["name"],
                    prompt=a["prompt"],
                    use_prism=bool(a.get("use_prism", False)),
                    prism_paths=tuple(a.get("prism_paths", ())),
                    prism_budget_tokens=int(a.get("prism_budget_tokens", 1800)),
                    max_turns=int(a.get("max_turns", 20)),
                    watchdog_abort=bool(a.get("watchdog_abort", False)),
                    watchdog_config=wd_cfg,
                    model=str(a.get("model", "")),
                    agent_backend=str(a.get("agent_backend", "")),
                    reset_on_watchdog_trip=bool(a.get("reset_on_watchdog_trip", False)),
                    watchdog_checkpoint_gate=bool(a.get("watchdog_checkpoint_gate", True)),
                    stage2_max_turns=int(a.get("stage2_max_turns", 12)),
                    stage2_backend=str(a.get("stage2_backend", "")),
                    stage2_model=str(a.get("stage2_model", "")),
                    stage2_use_prism=bool(a.get("stage2_use_prism", True)),
                    stage2_prism_budget_tokens=int(a.get("stage2_prism_budget_tokens", 2200)),
                )
            )
        out_sets = [
            OutputSetSpec(
                name=o["name"],
                verify_cmd=o["verify_cmd"],
                commit=str(o.get("commit", "")),
                inject_files=tuple(o.get("inject_files", ())),
            )
            for o in spec.get("output_sets", ())
        ]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(f"cannot read {args.spec}: invalid spec ({exc})")
    results = run_replay_suite(
        repo,
        spec["base_commit"],
        arms,
        verify_cmd=spec.get("verify_cmd", ""),
        gold_commit=spec.get("gold_commit", ""),
        gold_test_files=tuple(spec.get("gold_test_files", ())),
        output_sets=out_sets,
        strip_paths=tuple(spec.get("strip_paths", (".claude/settings.json", ".claude/settings.local.json"))),
        agent_backend=spec.get("agent_backend", "claude"),
        dry_run=args.dry_run,
        keep_worktrees=args.keep_worktrees,
        timeout_seconds=args.timeout,
    )
    print("\n=== COUNTERFACTUAL PROMPT-TOKEN COMPARISON ===")
    print(format_comparison_table(results))
    if args.out_json:
        Path(on_disk(args.out_json)).write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

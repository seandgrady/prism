"""Zero-dependency DSP-grounded Tag-Team CLI Orchestrator (`tag-team` / `prism-tag-team`).

Coordinates Gemini <-> Claude <-> Codex (GPT-6.3 Astra) Tag-Team sessions over `prism-mcp`
using Reiss & McPherson DSP primitives from `prism.dsp_fx` and `prism.log_filter` with
100% Python stdlib:

  1. **Auto-Wired Claude & Codex + `prism-mcp`**:
     - Claude (`--mcp-config` + `--strict-mcp-config`): generates a hardened, per-worker
       `prism-mcp` JSON config confined strictly to that worker's isolated worktree/root
       (`3,860 B` / `965` est tok schema — zero third-party MCP bloat), passes
       `--output-format json` + `--exclude-dynamic-system-prompt-sections`, and records exact
       live token usage, cache hit %, cost, and `session_id` (for `claude --resume`) into
       `board.jsonl`.
     - Codex / GPT-6.3 Astra (`codex exec --json`): injects per-worker confined `prism-mcp`
       via inline `-c mcp_servers.prism.*` TOML overrides (saving a companion
       `<worker>.codex.mcp.toml` audit file and disabling extraneous `~/.codex/config.toml`
       servers under `strict_mcp`), enforces `--sandbox read-only|workspace-write` (refusing
       `danger-full-access`), and normalizes cumulative OpenAI JSONL telemetry
       (`thread_id`, uncached vs `cached_input_tokens`, cache hit %, estimated cost) into
       `board.jsonl` and `baton.md`.
  2. **Ch. 9 Ambisonics B-Format + 3D VBAP (`solve_vbap_3d`, `ambisonic_bformat_encode`)**:
     Decomposes target files into a shared omnidirectional `W` core (`@repo_ir`) plus
     orthogonal worker shards (`+Z` Contracts/Tests, `+X` Core Domain, `-Z` FFI/Native,
     `Y` Parity/Diffs) with constant-power weights (`sum g^2 = 1.0`).
  3. **Ch. 7 IMD Cross-Talk Isolation (`measure_imd_crosstalk`, Eq. 7.12-7.15)**:
     Detects non-harmonic high-slew mutation pairs landing in one worker shard and splits
     them into sequential DAG stages to prevent cross-file rule bleed.
  4. **Ch. 10 Multi-Agent Delay-Line Theorem (`p. 247`, Fig. 10.3)**:
     Enforces strictly disjoint write ownership across parallel workers (`min(M, N)`
     isolated zero-`.env` git worktrees, hard-refusing volatile `/tmp/`), plus a
     `tag-team relay` baton generator verifying zero overlapping edits across workers.
  5. **Safe by Default**:
     `plan`, `brief`, `status`, `relay`, and `mcp-config` are strictly read-only
     (`relay` writes only `baton.md`/`baton.json` into the state dir). `relay` exits 0 clean,
     1 baton built but a worker failed/declared FAULT or never reported, 2 no baton,
     3 baton built with a write-integrity breach; `--ok-if-built` maps 1 and 3 to 0.
     `run` defaults to dry-run and only spawns subprocesses when `--exec` is explicitly set.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Protocol, Sequence


from prism._tag_team_baton import (
    _BOARD_LOCK,
    _GIT_WORKTREE_LOCK,
    _append_board,
    _git_worktree_changed_files,
    _is_inside_git_repo,
    _slice_latest_run_events,
    build_relay_baton,
    inspect_tag_team_status,
)
from prism._tag_team_governor import (
    CL_MEM_HOST_NO_ACCESS,
    CL_MEM_READ_ONLY,
    CL_MEM_WRITE_ONLY,
    FenceTracker,
    Fixup,
    GovernorClock,
    GovernorDecision,
    KillerCaseRegistry,
    LineageSplitBudget,
    RateGovernor,
    SystemGovernorClock,
    WorkerKernelContract,
    WorktreeTransactionScope,
    _GovernorGate,
    _PRISM_PACKAGE_ROOT,
    binpack_clusters,
    front_load_shard_weights,
    read_new_board_events,
    should_cache_verdict,
    should_run_inline,
    validate_resource_hazards,
)
from prism._tag_team_plan import (
    _CODE_EXTS,
    _EXACT_TARGET_NAMES,
    _ROLE_SPECS,
    _SKIP_DIR_NAMES,
    _format_plan_table,
    _is_eligible_target_name,
    _norm_rel_path,
    discover_target_paths,
    plan_swarm,
    plan_tag_team,
    render_worker_brief,
)
from prism._tag_team_runners import (
    DEFAULT_CODEX_MODEL,
    SwarmPlan,
    SwarmWorkerPlan,
    TagTeamPlan,
    TagTeamWorkerPlan,
    _ALLOWED_CODEX_SANDBOX_MODES,
    _CODEX_MODEL_ALIASES,
    _CODEX_MODEL_PRICING_PER_1M,
    _CODEX_TAG_TEAM_INSTRUCTIONS,
    _PRISM_MCP_READONLY_TOOLS,
    _TAG_TEAM_SYSTEM_PROMPT,
    _WORKER_FAULT_RE,
    _extract_worker_telemetry,
    _resolve_runner_argv,
    _resolve_triad_models,
    build_claude_argv,
    build_codex_argv,
    build_gemini_argv,
    build_prism_codex_mcp_toml,
    build_prism_mcp_config,
    parse_claude_json_output,
    parse_codex_jsonl_output,
    resolve_codex_model,
    validate_worktree_base,
)
from prism.audit_ledger import summarize_audit_log
from prism.log_filter import compress_log
from prism.security_gate import SecurityError, _matches_deny_list

__all__ = [
    "CL_MEM_READ_ONLY",
    "CL_MEM_WRITE_ONLY",
    "CL_MEM_HOST_NO_ACCESS",
    "WorkerKernelContract",
    "WorktreeTransactionScope",
    "validate_resource_hazards",
    "read_new_board_events",
    "TagTeamWorkerPlan",
    "TagTeamPlan",
    "SwarmWorkerPlan",
    "SwarmPlan",
    "DEFAULT_CODEX_MODEL",
    "resolve_codex_model",
    "build_prism_mcp_config",
    "build_prism_codex_mcp_toml",
    "build_claude_argv",
    "build_codex_argv",
    "parse_claude_json_output",
    "parse_codex_jsonl_output",
    "validate_worktree_base",
    "discover_target_paths",
    "plan_tag_team",
    "plan_swarm",
    "render_worker_brief",
    "run_tag_team",
    "run_swarm",
    "build_relay_baton",
    "inspect_tag_team_status",
    "main",
    "GovernorClock",
    "SystemGovernorClock",
    "GovernorDecision",
    "RateGovernor",
    "FenceTracker",
    "should_cache_verdict",
    "LineageSplitBudget",
    "front_load_shard_weights",
    "binpack_clusters",
    "should_run_inline",
    "Fixup",
    "KillerCaseRegistry",
]


def run_tag_team(
    plan: TagTeamPlan,
    *,
    runner: str = "triad",
    cmd_template: str | None = None,
    execute: bool = False,
    concurrency: int = 3,
    timeout_seconds: int = 300,
    worktree_base: str | Path | None = None,
    state_dir: str | Path | None = None,
    model: str | None = None,
    claude_model: str | None = None,
    codex_model: str | None = None,
    effort: str | None = None,
    permission_mode: str | None = None,
    readonly: bool | None = None,
    max_budget_usd: float | None = None,
    strict_mcp: bool = True,
    ephemeral: bool = False,
    output_schema_path: str | Path | None = None,
    skip_git_repo_check: bool = False,
    rollback_on_fail: bool = False,
    cancel_event: threading.Event | None = None,
    continue_on_fault: bool = False,
) -> dict[str, Any]:
    """Execute (or dry-run) a `TagTeamPlan` with auto-wired `prism-mcp` + live telemetry.

    Defaults to **dry-run** (`execute=False`): zero subprocesses spawned, zero worktrees created.
    - When `runner="triad"` (default): coordinates BOTH `claude` AND `codex` (GPT-6.3 Astra)
      in parallel alongside the orchestrating agent — alternating across multi-worker shards
      or fanning out a single read-only audit shard to BOTH Claude and Astra so Astra is never dropped.
    - When `runner="claude"`, wires `--mcp-config <worker.mcp.json> --strict-mcp-config`
      so Claude only loads the lean `3,860 B` `prism-mcp` schema confined to that worker's root.
    - When `runner="codex"`, wires inline `-c mcp_servers.prism.*` TOML overrides confined
      to that worker's root (defaulting to `gpt-6.3-astra`), disables unrelated `~/.codex/config.toml`
      MCP servers under `strict_mcp=True`, writes `<worker>.codex.mcp.toml`, and parses
      `codex exec --json` JSONL telemetry into `board.jsonl`.

    Stage N+1 runs only if every Stage N worker succeeded, and a worker that reports
    `verdict: FAULT` counts as failed. `continue_on_fault=True` (opt-in, for review/bug-hunt
    runs) lets later stages run when a stage's only failures are clean FAULT verdicts; a crash,
    timeout or runner error still halts. The run stays `ok=False` either way.
    """
    wt_root: Path | None = validate_worktree_base(worktree_base, repo_root=plan.root) if worktree_base is not None else None
    eff_readonly = bool(readonly) if readonly is not None else (wt_root is None and permission_mode in (None, "plan", "dontAsk"))
    eff_perm = permission_mode or ("acceptEdits" if wt_root is not None else "dontAsk")
    # Under strict_mcp=True, Codex uses --ignore-user-config directly (no redundant user-config disables needed).
    codex_disable_mcps: tuple[str, ...] = ()
    if runner == "triad":
        eff_claude_model, eff_codex_model = _resolve_triad_models(model, claude_model, codex_model)
    elif runner == "codex":
        eff_claude_model = None
        eff_codex_model = resolve_codex_model(codex_model or model)
    else:
        eff_claude_model = claude_model or model
        eff_codex_model = resolve_codex_model(codex_model)

    exec_workers: list[tuple[TagTeamWorkerPlan, str]]
    if runner == "triad":
        if len(plan.workers) == 1 and eff_readonly:
            w0 = plan.workers[0]
            exec_workers = [
                (replace(w0, worker_id=f"{w0.worker_id}-claude"), "claude"),
                (replace(w0, worker_id=f"{w0.worker_id}-codex"), "codex"),
            ]
        else:
            exec_workers = [
                (w, "claude" if (idx % 2 == 0) else "codex")
                for idx, w in enumerate(plan.workers)
            ]
    else:
        exec_workers = [(w, runner) for w in plan.workers]

    def _preview_for(w_runner: str) -> list[str]:
        eff_skip_git = bool(skip_git_repo_check) or (
            w_runner == "codex" and eff_readonly and not _is_inside_git_repo(plan.root)
        )
        return _resolve_runner_argv(
            w_runner,
            cmd_template=cmd_template,
            mcp_config_path="<state_dir>/<worker_id>.mcp.json" if w_runner == "claude" else None,
            allowed_roots=[plan.root] if w_runner == "codex" else None,
            strict_mcp=strict_mcp,
            disable_mcp_servers=codex_disable_mcps,
            session_name=f"{plan.run_id}:<worker_id>",
            model=eff_codex_model if w_runner == "codex" else eff_claude_model,
            effort=effort,
            permission_mode=eff_perm,
            readonly=eff_readonly,
            max_budget_usd=max_budget_usd,
            ephemeral=ephemeral,
            output_schema_path=output_schema_path,
            skip_git_repo_check=eff_skip_git,
        )

    sample_mcp_cfg = build_prism_mcp_config([plan.root])
    sample_codex_toml = build_prism_codex_mcp_toml([plan.root]) if runner in ("codex", "triad") else None
    if runner == "triad":
        preview_by_runner = {"claude": _preview_for("claude"), "codex": _preview_for("codex")}
        preview_argv: Any = preview_by_runner
    else:
        preview_by_runner = {runner: _preview_for(runner)}
        preview_argv = preview_by_runner[runner]

    if not execute:
        dry_res: dict[str, Any] = {
            "ok": True,
            "mode": "dry_run",
            "run_id": plan.run_id,
            "runner": runner,
            "model": (
                {"claude": eff_claude_model, "codex": eff_codex_model}
                if runner == "triad"
                else (eff_codex_model if runner == "codex" else eff_claude_model)
            ),
            "runner_argv_preview": preview_argv,
            "prism_mcp_config_preview": sample_mcp_cfg,
            "worktree_base": str(wt_root) if wt_root else None,
            "permission_mode": eff_perm,
            "delay_lines_required": plan.delay_lines_required,
            "raw_tokens_total": plan.raw_tokens_total,
            "brief_tokens_total": plan.brief_tokens_total,
            "compression_ratio": plan.compression_ratio,
            "savings_pct": plan.savings_pct,
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "runner": w_runner,
                    "model": eff_codex_model if w_runner == "codex" else eff_claude_model,
                    "stage": w.stage,
                    "role": w.role,
                    "owned_paths": w.owned_paths,
                    "brief_tokens": w.brief_tokens,
                    "cmd": preview_by_runner[w_runner],
                }
                for w, w_runner in exec_workers
            ],
        }
        if runner == "triad":
            dry_res["triad_runners"] = sorted({w_runner for _, w_runner in exec_workers})
        if sample_codex_toml is not None:
            dry_res["codex_mcp_toml_preview"] = sample_codex_toml
        return dry_res

    base_state = Path(state_dir) if state_dir is not None else (Path(plan.root) / ".prism_tag_team" / plan.run_id)
    base_state.mkdir(parents=True, exist_ok=True)
    board_path = base_state / "board.jsonl"
    _append_board(
        board_path,
        {
            "ts": time.time(),
            "event": "plan",
            "run_id": plan.run_id,
            "runner": runner,
            "readonly": eff_readonly,
            "workers": len(exec_workers),
            "delay_lines": plan.delay_lines_required,
            "raw_tokens": plan.raw_tokens_total,
            "brief_tokens": plan.brief_tokens_total,
        },
    )

    fault_only_ids: set[str] = set()  # workers that ran cleanly and reported `verdict: FAULT`

    def _run_one(w: TagTeamWorkerPlan, w_runner: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        cwd = plan.root
        wt_path: Path | None = None
        wt_created = False
        base_sha = ""
        worker_tel: dict[str, Any] | None = None
        summary_excerpt = ""
        audit_log_path = base_state / f"{w.worker_id}.prism_audit.jsonl"
        w_model = eff_codex_model if w_runner == "codex" else eff_claude_model

        def _finish(res_dict: dict[str, Any]) -> dict[str, Any]:
            res_dict.setdefault("runner", w_runner)
            res_dict.setdefault("model", w_model)
            if rollback_on_fail and not res_dict.get("ok") and wt_created and wt_path is not None and wt_path.is_dir():
                tx = WorktreeTransactionScope(wt_path, base_sha=base_sha, enabled=True)
                res_dict["rolled_back"] = tx.rollback()
            prism_audit_summary: dict[str, Any] | None = None
            if audit_log_path.is_file():
                try:
                    prism_audit_summary = summarize_audit_log(audit_log_path)
                    res_dict["prism_audit"] = prism_audit_summary
                except Exception:
                    prism_audit_summary = None
            board_rec: dict[str, Any] = {
                "ts": time.time(),
                "event": "worker_done",
                "run_id": plan.run_id,
                "worker_id": w.worker_id,
                "runner": w_runner,
                "model": w_model,
                "stage": w.stage,
                "owned_paths": w.owned_paths,
                "base_sha": base_sha,
                "ok": res_dict["ok"],
                "exit_code": res_dict["exit_code"],
                "duration_s": res_dict["duration_s"],
                "worktree": res_dict.get("worktree"),
                "rolled_back": bool(res_dict.get("rolled_back", False)),
                "summary_excerpt": summary_excerpt,
            }
            if prism_audit_summary is not None:
                board_rec["prism_audit"] = prism_audit_summary
            if worker_tel is not None:
                tel_clean = {k: v for k, v in worker_tel.items() if k != "result_text"}
                if prism_audit_summary is not None:
                    tel_clean["prism_mcp_calls"] = max(
                        int(tel_clean.get("prism_mcp_calls") or 0),
                        int(prism_audit_summary.get("prism_mcp_calls") or 0),
                    )
                    tel_clean["prism_pdn_trip"] = prism_audit_summary.get("pdn_trip", "")
                    tel_clean["prism_audit_head_sha256"] = prism_audit_summary.get("head_sha256", "")
                board_rec["runner_telemetry"] = tel_clean
                if w_runner == "claude":
                    board_rec["claude_telemetry"] = tel_clean
                elif w_runner == "codex":
                    board_rec["codex_telemetry"] = tel_clean
            _append_board(board_path, board_rec)
            return res_dict

        if wt_root is not None:
            try:
                with _GIT_WORKTREE_LOCK:
                    wt_root.mkdir(parents=True, exist_ok=True)
                    cand_wt = wt_root / f"{plan.run_id}-{w.worker_id}"
                    branch = f"tag-team/{plan.run_id}/{w.worker_id}"
                    sha_p = subprocess.run(["git", "-C", plan.root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
                    if sha_p.returncode == 0:
                        base_sha = sha_p.stdout.strip()
                    wt_proc = subprocess.run(
                        ["git", "-C", plan.root, "worktree", "add", "-b", branch, str(cand_wt), "HEAD"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
            except Exception as exc:
                summary_excerpt = f"worktree add error: {type(exc).__name__}: {exc}"[:240]
                return _finish({
                    "worker_id": w.worker_id,
                    "stage": w.stage,
                    "role": w.role,
                    "owned_paths": w.owned_paths,
                    "worktree": None,
                    "ok": False,
                    "exit_code": 1,
                    "error": summary_excerpt,
                    "duration_s": round(time.perf_counter() - t0, 2),
                })
            if wt_proc.returncode != 0:
                summary_excerpt = f"worktree add failed: {(wt_proc.stderr or wt_proc.stdout).strip()[:240]}"
                return _finish({
                    "worker_id": w.worker_id,
                    "stage": w.stage,
                    "role": w.role,
                    "owned_paths": w.owned_paths,
                    "worktree": None,
                    "ok": False,
                    "exit_code": wt_proc.returncode,
                    "error": summary_excerpt,
                    "duration_s": round(time.perf_counter() - t0, 2),
                })
            wt_path = cand_wt
            wt_created = True
            cwd = str(wt_path)

        mcp_cfg_path: Path | None = None
        worker_session_label = f"{plan.run_id}:{w.worker_id}"
        if w_runner == "claude":
            mcp_cfg = build_prism_mcp_config(
                [cwd],
                audit_log=audit_log_path,
                audit_model=w_model or "",
                audit_agent="claude",
                audit_session=worker_session_label,
            )
            mcp_cfg_path = base_state / f"{w.worker_id}.mcp.json"
            mcp_cfg_path.write_text(json.dumps(mcp_cfg, indent=2) + "\n", encoding="utf-8")
        elif w_runner == "codex":
            mcp_cfg_path = base_state / f"{w.worker_id}.codex.mcp.toml"
            mcp_cfg_path.write_text(
                build_prism_codex_mcp_toml(
                    [cwd],
                    audit_log=audit_log_path,
                    audit_model=eff_codex_model,
                    audit_agent="codex",
                    audit_session=worker_session_label,
                ),
                encoding="utf-8",
            )

        eff_skip_git = bool(skip_git_repo_check) or (
            w_runner == "codex" and eff_readonly and not _is_inside_git_repo(cwd)
        )
        worker_argv = _resolve_runner_argv(
            w_runner,
            cmd_template=cmd_template,
            mcp_config_path=mcp_cfg_path if w_runner == "claude" else None,
            allowed_roots=[cwd] if w_runner == "codex" else None,
            strict_mcp=strict_mcp,
            disable_mcp_servers=codex_disable_mcps,
            session_name=worker_session_label,
            model=w_model,
            effort=effort,
            permission_mode=eff_perm,
            readonly=eff_readonly,
            max_budget_usd=max_budget_usd,
            ephemeral=ephemeral,
            output_schema_path=output_schema_path,
            skip_git_repo_check=eff_skip_git,
            audit_log=audit_log_path if w_runner == "codex" else None,
        )

        (base_state / f"{w.worker_id}.brief.md").write_text(w.brief_text, encoding="utf-8")
        _append_board(board_path, {"ts": time.time(), "event": "worker_start", "worker_id": w.worker_id, "runner": w_runner, "cwd": cwd})

        try:
            proc = subprocess.Popen(
                worker_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                text=True,
                start_new_session=True,
            )
            try:
                stdout_txt, stderr_txt = proc.communicate(input=w.brief_text, timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                # Kill entire process group so prism-mcp grandchild never holds pipes open
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    part_out, part_err = proc.communicate(timeout=5)
                except Exception:
                    part_out, part_err = "", ""
                (base_state / f"{w.worker_id}.raw.log").write_text(
                    (part_out or "") + ("\n--- STDERR ---\n" + part_err if part_err else ""),
                    encoding="utf-8",
                )
                # Preserve completed-turn telemetry from partial stdout on timeout so spend is never undercounted
                if w_runner == "claude" and part_out:
                    worker_tel = parse_claude_json_output(part_out)
                elif w_runner == "codex" and part_out:
                    worker_tel = parse_codex_jsonl_output(part_out, model=eff_codex_model)
                summary_excerpt = f"Timed out after {timeout_seconds}s"
                timeout_res: dict[str, Any] = {
                    "worker_id": w.worker_id,
                    "runner": w_runner,
                    "model": w_model,
                    "stage": w.stage,
                    "role": w.role,
                    "owned_paths": w.owned_paths,
                    "worktree": str(wt_path) if wt_path else None,
                    "ok": False,
                    "exit_code": 124,
                    "error": summary_excerpt,
                    "duration_s": round(time.perf_counter() - t0, 2),
                }
                if worker_tel is not None:
                    tel_clean = {k: v for k, v in worker_tel.items() if k != "result_text"}
                    timeout_res["runner_telemetry"] = tel_clean
                    if w_runner == "claude":
                        timeout_res["claude_telemetry"] = tel_clean
                    elif w_runner == "codex":
                        timeout_res["codex_telemetry"] = tel_clean
                return _finish(timeout_res)

            if w_runner == "claude":
                worker_tel = parse_claude_json_output(stdout_txt or "")
            elif w_runner == "codex":
                worker_tel = parse_codex_jsonl_output(stdout_txt or "", model=eff_codex_model)
            raw_out = (
                worker_tel["result_text"]
                if (worker_tel and worker_tel.get("result_text"))
                else ((stdout_txt or "") + ("\n--- STDERR ---\n" + stderr_txt if stderr_txt else ""))
            )
            (base_state / f"{w.worker_id}.raw.log").write_text(
                (stdout_txt or "") + ("\n--- STDERR ---\n" + stderr_txt if stderr_txt else ""),
                encoding="utf-8",
            )
            comp_log = compress_log(raw_out, kind="auto", max_tokens=600)
            summary_excerpt = " ".join(comp_log["output"].splitlines()[:3])[:260]
            missing_structured = w_runner in ("claude", "codex") and worker_tel is None
            declared_fault = bool(_WORKER_FAULT_RE.search(raw_out or ""))
            ran_clean = (
                proc.returncode == 0
                and not missing_structured
                and not (worker_tel and worker_tel.get("is_error"))
            )
            worker_ok = ran_clean and not declared_fault
            if ran_clean and declared_fault:
                fault_only_ids.add(w.worker_id)
            res: dict[str, Any] = {
                "worker_id": w.worker_id,
                "runner": w_runner,
                "model": w_model,
                "stage": w.stage,
                "role": w.role,
                "owned_paths": w.owned_paths,
                "worktree": str(wt_path) if wt_path else None,
                "mcp_config": str(mcp_cfg_path) if mcp_cfg_path else None,
                "ok": worker_ok,
                "verdict": "FAULT" if declared_fault else None,
                "exit_code": proc.returncode,
                "duration_s": round(time.perf_counter() - t0, 2),
                "raw_log_tokens": comp_log["raw_tokens"],
                "compressed_log_tokens": comp_log["compressed_tokens"],
                "log_ratio": comp_log["compression_ratio"],
                "compressed_log": comp_log["output"],
            }
            if worker_tel is not None:
                tel_clean = {k: v for k, v in worker_tel.items() if k != "result_text"}
                res["runner_telemetry"] = tel_clean
                if w_runner == "claude":
                    res["claude_telemetry"] = tel_clean
                elif w_runner == "codex":
                    res["codex_telemetry"] = tel_clean
            return _finish(res)
        except FileNotFoundError:
            summary_excerpt = f"Runner executable not found: {worker_argv[0]!r}"
            return _finish({
                "worker_id": w.worker_id,
                "stage": w.stage,
                "role": w.role,
                "owned_paths": w.owned_paths,
                "worktree": str(wt_path) if wt_path else None,
                "ok": False,
                "exit_code": 127,
                "error": summary_excerpt,
                "duration_s": round(time.perf_counter() - t0, 2),
            })
        except Exception as exc:
            summary_excerpt = f"Worker exception: {type(exc).__name__}: {exc}"[:240]
            return _finish({
                "worker_id": w.worker_id,
                "stage": w.stage,
                "role": w.role,
                "owned_paths": w.owned_paths,
                "worktree": str(wt_path) if wt_path else None,
                "ok": False,
                "exit_code": 1,
                "error": summary_excerpt,
                "duration_s": round(time.perf_counter() - t0, 2),
            })

    results: list[dict[str, Any]] = []
    stages = sorted({w.stage for w, _ in exec_workers})
    max_par = max(1, min(8, concurrency))
    halted_stage: int | None = None

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    def _run_unless_cancelled(item: tuple[TagTeamWorkerPlan, str]) -> dict[str, Any] | None:
        # QGIS-style partial cancel: a queued worker that has not started is skipped outright.
        return None if _is_cancelled() else _run_one(item[0], item[1])

    cancelled = False
    for st in stages:
        if _is_cancelled():
            cancelled = True
            break
        stage_workers = [item for item in exec_workers if item[0].stage == st]
        stage_res: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(max_par, len(stage_workers))) as pool:
            futs = [pool.submit(_run_unless_cancelled, item) for item in stage_workers]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    stage_res.append(res)
        results.extend(stage_res)
        # Only a cancel that actually skipped work counts (a late set after the last stage is a no-op).
        if _is_cancelled() and len(results) < len(exec_workers):
            cancelled = True
            break
        # Gate Stage N+1 on Stage N succeeding (enforces depends_on!); opt-in: a clean FAULT is a finding.
        if not all(r["ok"] or (continue_on_fault and r["worker_id"] in fault_only_ids) for r in stage_res):
            halted_stage = st
            break

    results.sort(key=lambda r: (r["stage"], r["worker_id"]))
    baton = build_relay_baton(base_state)
    all_ok = (len(results) == len(exec_workers)) and all(r["ok"] for r in results) and baton["ok"]
    _append_board(
        board_path,
        {
            "ts": time.time(),
            "event": "summary",
            "run_id": plan.run_id,
            "ok": all_ok,
            "completed": len(results),
            "halted_stage": halted_stage,
            "cancelled": cancelled,
        },
    )
    return {
        "ok": all_ok,
        "mode": "exec",
        "run_id": plan.run_id,
        "board_path": str(board_path),
        "baton_path": str(base_state / "baton.md"),
        "halted_stage": halted_stage,
        "cancelled": cancelled,
        "completed_workers": [r["worker_id"] for r in results],
        "delay_lines_required": plan.delay_lines_required,
        "raw_tokens_total": plan.raw_tokens_total,
        "brief_tokens_total": plan.brief_tokens_total,
        "compression_ratio": plan.compression_ratio,
        "savings_pct": plan.savings_pct,
        "telemetry": baton["telemetry"],
        "overlapping_writes": baton["overlapping_writes"],
        "out_of_scope_writes": baton["out_of_scope_writes"],
        "results": results,
    }


run_swarm = run_tag_team

# `tag-team relay` exit codes. A non-zero code from 0/1/3 still means `baton.md` + `baton.json`
# were written; only 2 means there is no baton.
RELAY_EXIT_CLEAN = 0      # baton built; every planned worker reported OK; writes disjoint and in scope
RELAY_EXIT_WORKERS = 1    # baton built; a worker FAILed (incl. a declared FAULT verdict) or never reported
RELAY_EXIT_NO_BATON = 2   # no baton: board.jsonl missing/unreadable or bad arguments
RELAY_EXIT_WRITES = 3     # baton built; write integrity breach (overlap, out-of-scope, unverified writable)
_RELAY_EXIT_EPILOG = (
    "exit codes: 0 baton built, all workers OK, writes clean; "
    "1 baton built, a worker FAILed/declared FAULT or never reported; "
    "2 no baton (board missing or unreadable); "
    "3 baton built, write integrity breach (overlap, out-of-scope or unverified writes; outranks 1). "
    "--ok-if-built maps 1 and 3 to 0."
)


def _relay_exit_code(baton: Mapping[str, Any]) -> tuple[int, str]:
    """Classify a built baton into a relay exit code plus a one-line reason (empty when clean)."""
    if baton.get("overlapping_writes") or baton.get("out_of_scope_writes") or baton.get("unverified_writable_workers"):
        parts = []
        if baton.get("overlapping_writes"):
            parts.append(f"overlapping writes {sorted(baton['overlapping_writes'])}")
        if baton.get("out_of_scope_writes"):
            parts.append(f"out-of-scope writes by {sorted(baton['out_of_scope_writes'])}")
        if baton.get("unverified_writable_workers"):
            parts.append(f"unverified writable workers {list(baton['unverified_writable_workers'])}")
        return RELAY_EXIT_WRITES, "; ".join(parts)
    failed = [str(r.get("worker_id")) for r in baton.get("workers", ()) if not r.get("ok")]
    missing = int(baton.get("missing_worker_count", 0) or 0)
    if failed or missing or not baton.get("ok", False):
        parts = []
        if failed:
            parts.append(f"workers FAIL: {', '.join(failed)}")
        if missing:
            parts.append(f"{missing} of {baton.get('expected_workers', '?')} planned workers never reported")
        return RELAY_EXIT_WORKERS, "; ".join(parts) or "baton not ok"
    return RELAY_EXIT_CLEAN, ""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tag-team",
        description="Zero-dependency Prism Tag-Team CLI: coordinate Claude + Gemini + Codex (GPT-6.3 Astra) over prism-mcp with Ambisonics/VBAP + IMD isolation.",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", default=".", help="Allowed repository root directory.")
        p.add_argument("--paths", nargs="+", required=True, help="Target files or directories inside --root.")
        p.add_argument("--task", required=True, help="High-level Tag-Team objective.")
        p.add_argument(
            "--workers", type=int, default=3,
            help="Target worker count (1-8, default 3), not an exact count: IMD isolation can split a "
            "shard into extra workers in later stages (e.g. 3 -> 5 workers in 2 stages); `plan` shows the result.",
        )
        p.add_argument("--budget", type=int, default=1600, help="Per-worker brief token budget (default 1600).")
        p.add_argument("--max-rounds", type=int, default=2, help="Per-worker circuit-breaker round cap (default 2).")
        p.add_argument("--max-files", type=int, default=20, help="Max target files discovered inside --paths (default 20).")
        p.add_argument("--focus", dest="focus", action="store_true", default=None, help="Force N-Lambdaphone task focusing over target files.")
        p.add_argument("--no-focus", dest="focus", action="store_false", help="Disable automatic N-Lambdaphone focusing on large directories.")
        p.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_plan = sub.add_parser("plan", help="Dry-run Ambisonics/VBAP spatial sharding + IMD isolation DAG.")
    _add_common(p_plan)
    p_plan.add_argument("--out", default=None, help="Optional path to write Tag-Team plan JSON manifest.")

    p_brief = sub.add_parser("brief", help="Render compressed per-worker Prism briefs (read-only).")
    _add_common(p_brief)
    p_brief.add_argument("--worker", default=None, help="Optional single worker_id to print.")
    p_brief.add_argument("--out-dir", default=None, help="Optional directory to write <worker_id>.brief.md files.")

    p_run = sub.add_parser("run", help="Dispatch Triad (Claude + Codex/GPT-6.3 Astra) or single-runner Tag-Team via prism-mcp (dry-run unless --exec).")
    _add_common(p_run)
    p_run.add_argument(
        "--runner", choices=("triad", "claude", "gemini", "codex", "cmd"), default="triad",
        help="Default triad runs both the claude and codex CLIs, so it needs codex installed; "
        "without codex use --runner claude (single runner).",
    )
    p_run.add_argument("--cmd-template", default=None, help="Custom runner argv (required when --runner=cmd).")
    p_run.add_argument("--model", default=None, help="Model alias/name (Claude: sonnet/opus; Codex: astra/gpt-6.3-astra; Triad: 'opus,astra').")
    p_run.add_argument("--claude-model", default=None, help="Triad/Claude model override (e.g. opus, sonnet).")
    p_run.add_argument("--codex-model", default=None, help="Triad/Codex model override (default: astra -> gpt-6.3-astra).")
    p_run.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default=None)
    p_run.add_argument("--permission-mode", choices=("plan", "acceptEdits", "auto", "dontAsk"), default=None)
    p_run.add_argument("--readonly", action="store_true", help="Force read-only tool allowlist / Codex read-only sandbox.")
    p_run.add_argument("--max-budget-usd", type=float, default=None, help="Optional per-worker Claude USD cap.")
    p_run.add_argument("--no-strict-mcp", action="store_true", help="Allow other MCP servers alongside prism-mcp.")
    p_run.add_argument("--ephemeral", action="store_true", help="Codex: pass --ephemeral (do not persist session rollout files).")
    p_run.add_argument("--output-schema", default=None, help="Codex: optional JSON schema file path passed to --output-schema.")
    p_run.add_argument("--skip-git-repo-check", action="store_true", help="Codex: pass --skip-git-repo-check for non-git directories.")
    p_run.add_argument("--exec", dest="execute", action="store_true", help="Actually invoke runner subprocesses.")
    p_run.add_argument(
        "--continue-on-fault", action="store_true",
        help="Review runs: a worker's 'verdict: FAULT' is a finding, so later stages still run "
        "(a crash or timeout still halts; the run still exits 1). Default: any failure halts later stages.",
    )
    p_run.add_argument("--concurrency", type=int, default=3, help="Max parallel workers per stage (default 3).")
    p_run.add_argument("--timeout", type=int, default=300, help="Per-worker timeout in seconds (default 300).")
    p_run.add_argument("--worktree-base", default=None, help="Persistent non-/tmp base dir for isolated zero-.env git worktrees.")
    p_run.add_argument("--state-dir", default=None, help="Directory for board.jsonl, prism-mcp config, logs, and baton.md.")

    p_relay = sub.add_parser(
        "relay", help="Build compact <600-tok Tag-Team handoff baton from a completed run dir.", epilog=_RELAY_EXIT_EPILOG
    )
    p_relay.add_argument("--state-dir", required=True, help="Path to .prism_tag_team/<run_id> containing board.jsonl.")
    p_relay.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_relay.add_argument("--ok-if-built", action="store_true", help="Exit 0 whenever the baton was built (2 still means no baton).")

    p_status = sub.add_parser("status", help="Inspect live/completed Tag-Team status & runner telemetry from board.jsonl.")
    p_status.add_argument("--state-dir", required=True, help="Path to .prism_tag_team/<run_id> containing board.jsonl.")
    p_status.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_mcp = sub.add_parser("mcp-config", help="Print or write a hardened prism-mcp config (JSON for Claude, TOML for Codex).")
    p_mcp.add_argument("--root", action="append", required=True, help="Allowed repo root (repeatable).")
    p_mcp.add_argument("--format", choices=("json", "toml"), default="json", help="Output format: json (Claude) or toml (Codex).")
    p_mcp.add_argument("--out", default=None, help="Optional output file path.")

    args = parser.parse_args(argv)
    try:
        if args.subcmd == "mcp-config":
            if args.format == "toml":
                rendered = build_prism_codex_mcp_toml(args.root)
            else:
                cfg = build_prism_mcp_config(args.root)
                rendered = json.dumps(cfg, indent=2) + "\n"
            if args.out:
                Path(args.out).write_text(rendered, encoding="utf-8")
            else:
                sys.stdout.write(rendered)
            return 0

        if args.subcmd == "relay":
            baton = build_relay_baton(args.state_dir)
            if args.json:
                print(json.dumps(baton, indent=2))
            else:
                sys.stdout.write(baton["baton_md"])
            code, why = _relay_exit_code(baton)
            if code != RELAY_EXIT_CLEAN:
                baton_path = Path(args.state_dir) / "baton.md"
                shown = RELAY_EXIT_CLEAN if args.ok_if_built else code
                sys.stderr.write(f"tag-team relay: baton built at {baton_path} (exit {shown}: {why})\n")
                return shown
            return code

        if args.subcmd == "status":
            st = inspect_tag_team_status(args.state_dir)
            print(json.dumps(st, indent=2))
            return 0

        plan = plan_tag_team(
            root=args.root,
            targets=args.paths,
            task=args.task,
            workers=args.workers,
            budget_per_worker=args.budget,
            max_rounds=args.max_rounds,
            max_files=args.max_files,
            focus=args.focus,
        )
        if args.subcmd == "plan":
            payload = plan.to_dict(include_briefs=False)
            if args.out:
                Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(_format_plan_table(plan))
            return 0

        if args.subcmd == "brief":
            selected = [w for w in plan.workers if not args.worker or w.worker_id == args.worker]
            if not selected:
                sys.stderr.write(f"Unknown worker_id: {args.worker!r}\n")
                return 2
            if args.out_dir:
                out_d = Path(args.out_dir)
                out_d.mkdir(parents=True, exist_ok=True)
                for w in selected:
                    (out_d / f"{w.worker_id}.brief.md").write_text(w.brief_text, encoding="utf-8")
            if args.json:
                print(json.dumps(plan.to_dict(include_briefs=True), indent=2))
            else:
                for w in selected:
                    print(w.brief_text)
                    print("=" * 72)
            return 0

        res = run_tag_team(
            plan,
            runner=args.runner,
            cmd_template=args.cmd_template,
            execute=bool(args.execute),
            concurrency=args.concurrency,
            timeout_seconds=args.timeout,
            worktree_base=args.worktree_base,
            state_dir=args.state_dir,
            model=args.model,
            claude_model=args.claude_model,
            codex_model=args.codex_model,
            effort=args.effort,
            permission_mode=args.permission_mode,
            readonly=True if args.readonly else None,
            max_budget_usd=args.max_budget_usd,
            strict_mcp=not bool(args.no_strict_mcp),
            ephemeral=bool(args.ephemeral),
            output_schema_path=args.output_schema,
            skip_git_repo_check=bool(args.skip_git_repo_check),
            continue_on_fault=bool(args.continue_on_fault),
        )
        if args.json or not args.execute:
            print(json.dumps(res, indent=2))
        else:
            tel = res.get("telemetry", {})
            print(
                f"PRISM TAG-TEAM EXEC | {res['run_id']} | runner={args.runner} | ok={res['ok']} | baton={res['baton_path']} "
                f"| cache_hit={tel.get('cache_hit_pct', 0.0)}% cost=${tel.get('total_cost_usd', 0.0):.4f}"
            )
            for r in res["results"]:
                w_tel = r.get("runner_telemetry") or r.get("claude_telemetry") or r.get("codex_telemetry") or {}
                c_s = f" cache={w_tel.get('cache_hit_pct', 0.0)}% ${w_tel.get('total_cost_usd', 0.0):.4f}" if w_tel else ""
                r_tag = f"[{r.get('runner', args.runner)}]"
                print(
                    f"  [S{r['stage']}]{r_tag:<8} {r['worker_id']:<28} | ok={r['ok']} exit={r['exit_code']} "
                    f"| {r['duration_s']}s{c_s} | log={r.get('raw_log_tokens', 0)}->{r.get('compressed_log_tokens', 0)}t"
                )
        return 0 if res["ok"] else 1
    except (SecurityError, ValueError, FileNotFoundError) as exc:
        sys.stderr.write(f"tag-team error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

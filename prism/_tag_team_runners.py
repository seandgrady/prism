"""Runner argv builders, hardened prism-mcp config generators, and telemetry parsers for ``prism.tag_team``."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence

from prism._safe_io import on_disk
from prism._tag_team_governor import _PRISM_PACKAGE_ROOT
from prism._workers import split_command
from prism.security_gate import SecurityError

__all__ = [
    "DEFAULT_CODEX_MODEL",
    "_TAG_TEAM_SYSTEM_PROMPT",
    "_CODEX_TAG_TEAM_INSTRUCTIONS",
    "_CODEX_MODEL_ALIASES",
    "_CODEX_MODEL_PRICING_PER_1M",
    "_ALLOWED_CODEX_SANDBOX_MODES",
    "_WORKER_FAULT_RE",
    "_PRISM_MCP_READONLY_TOOLS",
    "TagTeamWorkerPlan",
    "TagTeamPlan",
    "SwarmWorkerPlan",
    "SwarmPlan",
    "resolve_codex_model",
    "build_prism_mcp_config",
    "build_prism_codex_mcp_toml",
    "build_claude_argv",
    "build_codex_argv",
    "parse_claude_json_output",
    "parse_codex_jsonl_output",
    "validate_worktree_base",
    "_resolve_runner_argv",
    "_resolve_triad_models",
    "_extract_worker_telemetry",
]

_TAG_TEAM_SYSTEM_PROMPT = (
    "TAG-TEAM PRISM PROTOCOL: prism-mcp is attached strictly to your workspace root. "
    "Use mcp__prism__prism_hydrate (exact event_ids/line ranges), mcp__prism__prism_packet "
    "(skeleton|granular|mid_side|vocoder|ambisonic), and mcp__prism__prism_log before raw full-file reads. "
    "Stay strictly inside OWNED FILES; respect max_rounds=2; end with one compact handoff: "
    "branch, head_sha, diff_stat, oracle_cmd+exit, unchecked, verdict(HOLDS|FAULT)."
)

_CODEX_TAG_TEAM_INSTRUCTIONS = (
    "TAG-TEAM PRISM PROTOCOL: the `prism` MCP server is attached strictly to your workspace root. "
    "Use `prism_hydrate` (exact event_ids/line ranges), `prism_packet` "
    "(skeleton|granular|mid_side|vocoder|ambisonic), and `prism_log` before raw full-file reads. "
    "Stay strictly inside OWNED FILES; respect max_rounds=2; end with one compact handoff: "
    "branch, head_sha, diff_stat, oracle_cmd+exit, unchecked, verdict(HOLDS|FAULT)."
)

DEFAULT_CODEX_MODEL = "gpt-6.3-astra"

_CODEX_MODEL_ALIASES: dict[str, str] = {
    "astra": "gpt-6.3-astra",
    "gpt-6.3-astra": "gpt-6.3-astra",
    "sol": "gpt-6.2-sol",
    "gpt-6.2-sol": "gpt-6.2-sol",
}

# List API rates (USD per 1M tokens): (uncached_input, cached_input, output).
# Used only when Codex CLI JSONL omits an explicit cost figure; unknown models stay 0.0.
_CODEX_MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-6.3-astra": (8.0, 0.40, 40.0),
    "gpt-6.2-sol": (8.0, 0.40, 40.0),
}

_ALLOWED_CODEX_SANDBOX_MODES: frozenset[str] = frozenset({"read-only", "workspace-write"})
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CODEX_MCP_TABLE_RE = re.compile(r"^\s*\[mcp_servers\.([A-Za-z0-9_-]+)\]\s*$")
_WORKER_FAULT_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?verdict\s*[:=]\s*\*{0,2}FAULT\b")


@dataclass
class TagTeamWorkerPlan:
    worker_id: str
    role: str
    axis: str
    stage: int
    depends_on: list[str]
    owned_paths: list[str]
    steer_azimuth_deg: float
    steer_elevation_deg: float
    vbap_power_pct: float
    raw_tokens: int
    brief_tokens: int
    compression_ratio: float
    savings_pct: float
    imd_risk: float
    imd_severity: str
    max_rounds: int = 2
    brief_text: str = ""


@dataclass
class TagTeamPlan:
    run_id: str
    root: str
    task: str
    total_files: int
    workers_requested: int
    delay_lines_required: int
    budget_per_worker: int
    raw_tokens_total: int
    brief_tokens_total: int
    compression_ratio: float
    savings_pct: float
    imd_splits_applied: int
    repo_ir: dict[str, Any]
    bformat_summary: dict[str, Any]
    workers: list[TagTeamWorkerPlan] = field(default_factory=list)
    hinge_contracts: list[dict[str, Any]] = field(default_factory=list)
    evolutionary_ms: dict[str, Any] = field(default_factory=dict)
    lambdaphone_focus: dict[str, Any] = field(default_factory=dict)
    topology: dict[str, Any] = field(default_factory=dict)
    thermo: dict[str, Any] = field(default_factory=dict)
    isomers: dict[str, Any] = field(default_factory=dict)
    kinetics: dict[str, Any] = field(default_factory=dict)
    stoich: dict[str, Any] = field(default_factory=dict)
    psycho: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_briefs: bool = False) -> dict[str, Any]:
        workers_out = []
        for w in self.workers:
            d = asdict(w)
            if not include_briefs:
                d.pop("brief_text", None)
            workers_out.append(d)
        out = {
            "run_id": self.run_id,
            "root": self.root,
            "task": self.task,
            "total_files": self.total_files,
            "workers_requested": self.workers_requested,
            "delay_lines_required": self.delay_lines_required,
            "budget_per_worker": self.budget_per_worker,
            "raw_tokens_total": self.raw_tokens_total,
            "brief_tokens_total": self.brief_tokens_total,
            "compression_ratio": self.compression_ratio,
            "savings_pct": self.savings_pct,
            "imd_splits_applied": self.imd_splits_applied,
            "repo_ir": self.repo_ir,
            "bformat_summary": self.bformat_summary,
            "hinge_contracts": self.hinge_contracts,
            "evolutionary_ms": self.evolutionary_ms,
            "topology": self.topology,
            "thermo": self.thermo,
            "isomers": self.isomers,
            "kinetics": self.kinetics,
            "stoich": self.stoich,
            "psycho": self.psycho,
            "workers": workers_out,
        }
        if self.lambdaphone_focus:
            out["lambdaphone_focus"] = self.lambdaphone_focus
        return out


# Backwards-compatible aliases
SwarmWorkerPlan = TagTeamWorkerPlan
SwarmPlan = TagTeamPlan


def build_prism_mcp_config(
    allowed_roots: Sequence[str | Path],
    *,
    python_exe: str | None = None,
    prism_repo_dir: str | Path | None = None,
    audit_log: str | Path | None = None,
    audit_model: str = "",
    audit_agent: str = "",
    audit_session: str = "",
) -> dict[str, Any]:
    """Generate a hardened `--mcp-config` JSON object confining `prism-mcp` strictly to `allowed_roots`."""
    py = python_exe or sys.executable
    pkg_dir = os.path.realpath(str(prism_repo_dir or _PRISM_PACKAGE_ROOT))
    # Python 3.11+ `-P` prevents placing untrusted target repo `cwd` ahead of PYTHONPATH on sys.path.
    args = (["-P"] if sys.version_info >= (3, 11) else []) + ["-m", "prism.mcp_server"]
    base_len = len(args)
    seen: set[str] = set()
    for r in allowed_roots:
        real_r = os.path.realpath(os.path.expanduser(str(r)))
        if real_r not in seen:
            seen.add(real_r)
            args.extend(["--root", real_r])
    if len(args) == base_len:
        raise ValueError("build_prism_mcp_config requires at least one allowed root.")
    env_map: dict[str, str] = {"PYTHONPATH": pkg_dir}
    if audit_log is not None and str(audit_log).strip():
        env_map["PRISM_AUDIT_LOG"] = str(Path(str(audit_log)).expanduser())
    if audit_model:
        env_map["PRISM_AUDIT_MODEL"] = str(audit_model).strip()
    if audit_agent:
        env_map["PRISM_AUDIT_AGENT"] = str(audit_agent).strip()
    if audit_session:
        env_map["PRISM_AUDIT_SESSION"] = str(audit_session).strip()
    return {
        "mcpServers": {
            "prism": {
                "command": py,
                "args": args,
                "env": env_map,
            }
        }
    }


def _toml_str(value: str) -> str:
    """Serialize a Python string as a valid, injection-safe TOML 1.0 basic string."""
    return json.dumps(str(value), ensure_ascii=False)


def _toml_key(key: str) -> str:
    k = str(key)
    return k if _TOML_BARE_KEY_RE.match(k) else _toml_str(k)


def _toml_str_array(items: Sequence[str]) -> str:
    return "[" + ", ".join(_toml_str(x) for x in items) + "]"


def _toml_inline_table(mapping: Mapping[str, str]) -> str:
    pairs = ", ".join(f"{_toml_key(k)} = {_toml_str(v)}" for k, v in mapping.items())
    return "{ " + pairs + " }" if pairs else "{}"


def resolve_codex_model(model: str | None = None) -> str:
    """Resolve friendly Codex model aliases (defaulting to `gpt-6.3-astra`)."""
    cleaned = (model or "").strip()
    if not cleaned:
        return DEFAULT_CODEX_MODEL
    return _CODEX_MODEL_ALIASES.get(cleaned.lower(), cleaned)


def build_prism_codex_mcp_toml(
    allowed_roots: Sequence[str | Path],
    *,
    python_exe: str | None = None,
    prism_repo_dir: str | Path | None = None,
    audit_log: str | Path | None = None,
    audit_model: str = "",
    audit_agent: str = "",
    audit_session: str = "",
) -> str:
    """Generate a hardened `[mcp_servers.prism]` TOML block confined strictly to `allowed_roots`."""
    srv_cfg = build_prism_mcp_config(
        allowed_roots,
        python_exe=python_exe,
        prism_repo_dir=prism_repo_dir,
        audit_log=audit_log,
        audit_model=audit_model,
        audit_agent=audit_agent,
        audit_session=audit_session,
    )["mcpServers"]["prism"]
    lines = [
        "[mcp_servers.prism]",
        f"command = {_toml_str(srv_cfg['command'])}",
        f"args = {_toml_str_array(srv_cfg['args'])}",
        f"env = {_toml_inline_table(srv_cfg['env'])}",
        "enabled = true",
    ]
    return "\n".join(lines) + "\n"


def _discover_codex_other_mcp_servers(config_path: str | Path | None = None) -> tuple[str, ...]:
    """Read non-`prism` `[mcp_servers.<name>]` names from `~/.codex/config.toml` for strict isolation."""
    cfg_path = Path(config_path) if config_path is not None else (Path.home() / ".codex" / "config.toml")
    if not cfg_path.is_file():
        return ()
    try:
        raw_bytes = cfg_path.read_bytes()
    except OSError:
        return ()
    names: list[str] = []
    try:
        import tomllib  # Python 3.11+ stdlib

        parsed = tomllib.loads(raw_bytes.decode("utf-8", errors="replace"))
        mcp_tbl = parsed.get("mcp_servers")
        if isinstance(mcp_tbl, dict):
            for k in sorted(mcp_tbl):
                if isinstance(k, str) and k != "prism" and _TOML_BARE_KEY_RE.match(k):
                    names.append(k)
        return tuple(names)
    except Exception:
        # Python 3.10 fallback or non-strict TOML
        seen: set[str] = set()
        for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
            m = _CODEX_MCP_TABLE_RE.match(line)
            if m:
                name = m.group(1)
                if name != "prism" and name not in seen:
                    seen.add(name)
                    names.append(name)
        return tuple(sorted(names))


_PRISM_MCP_READONLY_TOOLS: str = (
    "mcp__prism__prism_skeleton,"
    "mcp__prism__prism_hydrate,"
    "mcp__prism__prism_session,"
    "mcp__prism__prism_spectrum,"
    "mcp__prism__prism_packet,"
    "mcp__prism__prism_log,"
    "mcp__prism__prism_binary"
)


_ALLOWED_PERMISSION_MODES: frozenset[str] = frozenset({"plan", "acceptEdits", "auto", "dontAsk"})

# On Windows, Claude Code has PowerShell beside Bash, or in its place without Git Bash. A rule for one doesn't count for the other
_SHELL_TOOLS: str = "Bash,PowerShell" if os.name == "nt" else "Bash"


def build_claude_argv(
    *,
    mcp_config_path: str | Path | None = None,
    strict_mcp: bool = True,
    session_name: str = "",
    model: str | None = None,
    effort: str | None = None,
    permission_mode: str = "plan",
    readonly: bool = False,
    max_budget_usd: float | None = None,
    output_format: str = "json",
    append_system_prompt: str = _TAG_TEAM_SYSTEM_PROMPT,
) -> list[str]:
    """Construct exact `claude -p` argv wired to `prism-mcp` with prompt-cache & telemetry flags."""
    if permission_mode not in _ALLOWED_PERMISSION_MODES:
        raise SecurityError(
            f"Refusing unsupported/unsafe permission_mode {permission_mode!r}; "
            f"allowed: {', '.join(sorted(_ALLOWED_PERMISSION_MODES))}."
        )
    if readonly or permission_mode == "plan":
        allowed = f"{_PRISM_MCP_READONLY_TOOLS},Read,Grep,Glob"
    else:
        allowed = f"{_PRISM_MCP_READONLY_TOOLS},Read,Grep,Glob,Edit,Write,{_SHELL_TOOLS}"
    argv: list[str] = [
        "claude",
        "-p",
        "--output-format", output_format,
        "--permission-mode", permission_mode,
        "--permission-prompts", "none",
        "--allowedTools", allowed,
        "--exclude-dynamic-system-prompt-sections",
    ]
    if session_name:
        argv.extend(["--name", session_name])
    if model:
        argv.extend(["--model", model])
    if effort:
        argv.extend(["--effort", effort])
    if max_budget_usd is not None and max_budget_usd > 0:
        argv.extend(["--max-budget-usd", f"{max(0.01, float(max_budget_usd)):.2f}"])
    if mcp_config_path is not None:
        argv.extend(["--mcp-config", str(mcp_config_path)])
        if strict_mcp:
            argv.append("--strict-mcp-config")
    if append_system_prompt:
        argv.extend(["--append-system-prompt", append_system_prompt])
    return argv


def build_codex_argv(
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    python_exe: str | None = None,
    prism_repo_dir: str | Path | None = None,
    model: str | None = DEFAULT_CODEX_MODEL,
    effort: str | None = None,
    permission_mode: str = "plan",
    readonly: bool = False,
    sandbox: str | None = None,
    strict_mcp: bool = True,
    disable_mcp_servers: Sequence[str] = (),
    ephemeral: bool = False,
    output_schema_path: str | Path | None = None,
    skip_git_repo_check: bool = False,
    developer_instructions: str = _CODEX_TAG_TEAM_INSTRUCTIONS,
    audit_log: str | Path | None = None,
    audit_agent: str = "codex",
    audit_session: str = "",
) -> list[str]:
    """Construct hardened `codex exec --json` argv wired to `prism-mcp` for GPT-6.3 Astra."""
    if permission_mode not in _ALLOWED_PERMISSION_MODES:
        raise SecurityError(
            f"Refusing unsupported/unsafe permission_mode {permission_mode!r}; "
            f"allowed: {', '.join(sorted(_ALLOWED_PERMISSION_MODES))}."
        )
    if sandbox is not None:
        if sandbox not in _ALLOWED_CODEX_SANDBOX_MODES:
            raise SecurityError(
                f"Refusing unsupported/unsafe Codex sandbox mode {sandbox!r}; "
                f"allowed: {', '.join(sorted(_ALLOWED_CODEX_SANDBOX_MODES))}."
            )
        eff_sandbox = sandbox
    elif readonly or permission_mode in ("plan", "dontAsk"):
        eff_sandbox = "read-only"
    else:
        eff_sandbox = "workspace-write"

    resolved_model = resolve_codex_model(model)
    argv: list[str] = [
        "codex",
        "exec",
        "--json",
        "--color", "never",
        "--sandbox", eff_sandbox,
        "-c", 'approval_policy="never"',
        "-m", resolved_model,
    ]
    if strict_mcp:
        # Codex CLI 0.177+: ignore $CODEX_HOME/config.toml (strips unrelated user MCPs) while keeping auth.
        argv.append("--ignore-user-config")
    if effort:
        codex_effort = "xhigh" if effort == "max" else str(effort)
        argv.extend(["-c", f"model_reasoning_effort={_toml_str(codex_effort)}"])
    if ephemeral:
        argv.append("--ephemeral")
    if skip_git_repo_check:
        argv.append("--skip-git-repo-check")
    if output_schema_path is not None:
        argv.extend(["--output-schema", str(output_schema_path)])
    if allowed_roots:
        srv_cfg = build_prism_mcp_config(
            allowed_roots,
            python_exe=python_exe,
            prism_repo_dir=prism_repo_dir,
            audit_log=audit_log,
            audit_model=resolved_model,
            audit_agent=audit_agent if audit_log is not None else "",
            audit_session=audit_session if audit_log is not None else "",
        )["mcpServers"]["prism"]
        argv.extend(
            [
                "-c", f"mcp_servers.prism.command={_toml_str(srv_cfg['command'])}",
                "-c", f"mcp_servers.prism.args={_toml_str_array(srv_cfg['args'])}",
                "-c", f"mcp_servers.prism.env={_toml_inline_table(srv_cfg['env'])}",
                "-c", "mcp_servers.prism.enabled=true",
            ]
        )
    for srv_name in disable_mcp_servers:
        clean_name = str(srv_name).strip()
        if clean_name and clean_name != "prism" and _TOML_BARE_KEY_RE.match(clean_name):
            argv.extend(["-c", f"mcp_servers.{clean_name}.enabled=false"])
    if developer_instructions:
        argv.extend(["-c", f"developer_instructions={_toml_str(developer_instructions)}"])
    argv.append("-")
    return argv


def _extract_codex_item_text(item: Mapping[str, Any]) -> str:
    txt = item.get("text")
    if isinstance(txt, str) and txt.strip():
        return txt.strip()
    content = item.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict):
                t = blk.get("text")
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
        if parts:
            return "\n".join(parts)
    return ""


def parse_codex_jsonl_output(
    raw_stdout: str,
    *,
    model: str | None = None,
) -> dict[str, Any] | None:
    """Parse `codex exec --json` JSONL stream into normalized Prism Tag-Team telemetry.

    Important OpenAI/Codex protocol invariants preserved here:
      1. `turn.completed.usage` is cumulative across turns in a session (take final/max,
         never sum across turns).
      2. `cached_input_tokens` is a subset of `input_tokens`; we normalize `input_tokens`
         to **uncached input tokens** so `input_tokens + cache_read_tokens == raw_input_tokens`
         and `build_relay_baton()` never double-counts cached tokens.
      3. `turn.failed`, `error`, or a started session with zero `turn.completed` events sets
         `is_error = True`.
    """
    text = (raw_stdout or "").strip()
    if not text:
        return None

    events: list[dict[str, Any]] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not (s.startswith("{") and s.endswith("}")):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("type"), str):
            events.append(obj)

    if not events:
        return None

    recognized = {
        "thread.started",
        "turn.started",
        "turn.completed",
        "turn.failed",
        "item.started",
        "item.updated",
        "item.completed",
        "error",
    }
    if not any(ev.get("type") in recognized for ev in events):
        return None

    thread_id = ""
    turns_started = 0
    turns_completed = 0
    raw_in_tok = 0
    cached_in_tok = 0
    cache_write_tok = 0
    out_tok = 0
    reasoning_out_tok = 0
    prism_mcp_calls = 0
    mcp_tool_events: list[dict[str, Any]] = []
    agent_messages: list[str] = []
    final_messages: list[str] = []
    error_messages: list[str] = []
    saw_failure = False

    for ev in events:
        etype = ev.get("type", "")
        if etype == "thread.started":
            tid = ev.get("thread_id")
            if isinstance(tid, str) and tid:
                thread_id = tid
        elif etype == "turn.started":
            turns_started += 1
        elif etype == "item.completed":
            item = ev.get("item")
            if isinstance(item, dict):
                itype = item.get("type")
                if itype == "agent_message":
                    msg = _extract_codex_item_text(item)
                    if msg:
                        agent_messages.append(msg)
                        if item.get("phase") == "final_answer":
                            final_messages.append(msg)
                elif itype == "mcp_tool_call":
                    srv_name = str(item.get("server") or "")
                    tool_name = str(item.get("tool") or "")
                    status_s = str(item.get("status") or "")
                    raw_arg = item.get("arguments")
                    arg_keys = sorted(str(k) for k in raw_arg.keys())[:16] if isinstance(raw_arg, Mapping) else []
                    mcp_tool_events.append(
                        {
                            "server": srv_name,
                            "tool": tool_name,
                            "status": status_s,
                            "arg_keys": arg_keys,
                        }
                    )
                    if srv_name == "prism" and status_s == "completed":
                        prism_mcp_calls += 1
        elif etype == "turn.completed":
            turns_completed += 1
            usage = ev.get("usage")
            if isinstance(usage, dict):
                # Cumulative session usage: keep latest/monotonic maximum, never sum across turns
                cur_in = int(usage.get("input_tokens", 0) or 0)
                cur_cached = int(usage.get("cached_input_tokens", 0) or 0)
                cur_write = int(usage.get("cache_write_input_tokens", 0) or 0)
                cur_out = int(usage.get("output_tokens", 0) or 0)
                cur_reason = int(usage.get("reasoning_output_tokens", 0) or 0)
                raw_in_tok = max(raw_in_tok, cur_in)
                cached_in_tok = max(cached_in_tok, cur_cached)
                cache_write_tok = max(cache_write_tok, cur_write)
                out_tok = max(out_tok, cur_out)
                reasoning_out_tok = max(reasoning_out_tok, cur_reason)
        elif etype == "turn.failed":
            saw_failure = True
            err = ev.get("error")
            msg_s = ""
            if isinstance(err, dict) and err.get("message"):
                msg_s = str(err["message"])
            elif isinstance(err, str) and err:
                msg_s = err
            if msg_s and msg_s not in error_messages:
                error_messages.append(msg_s)
        elif etype == "error":
            saw_failure = True
            msg_s = str(ev["message"]) if ev.get("message") else ""
            if msg_s and msg_s not in error_messages:
                error_messages.append(msg_s)

    # Normalize cached_input_tokens (subset of input_tokens) -> uncached input + cache_read + cache_create
    cache_read = min(max(0, cached_in_tok), max(0, raw_in_tok))
    cache_create = min(max(0, cache_write_tok), max(0, raw_in_tok - cache_read))
    uncached_in = max(0, raw_in_tok - cache_read - cache_create)
    cache_hit_pct = round(100.0 * cache_read / raw_in_tok, 1) if raw_in_tok > 0 else 0.0

    resolved_model = resolve_codex_model(model) if model is not None else ""
    rates = _CODEX_MODEL_PRICING_PER_1M.get(resolved_model)
    if rates is not None:
        in_rate, cache_rate, out_rate = rates
        cost_usd = round(
            ((uncached_in + cache_create) * in_rate + cache_read * cache_rate + out_tok * out_rate) / 1_000_000.0,
            6,
        )
        cost_estimated = True
    else:
        cost_usd = 0.0
        cost_estimated = False

    incomplete_stream = (turns_started > turns_completed) or (
        (turns_started > 0 or bool(thread_id)) and turns_completed == 0
    )
    is_error = saw_failure or incomplete_stream
    err_msg = "; ".join(error_messages) if error_messages else (
        "Codex stream ended before turn.completed" if incomplete_stream else ""
    )
    chosen_msgs = final_messages if final_messages else agent_messages
    result_text = "\n\n".join(chosen_msgs) if chosen_msgs else err_msg

    return {
        "runner": "codex",
        "provider": "openai",
        "model": resolved_model,
        "thread_id": thread_id,
        "session_id": thread_id,
        "is_error": is_error,
        "error_message": err_msg,
        "num_turns": turns_completed or turns_started,
        "prism_mcp_calls": prism_mcp_calls,
        "mcp_tool_events": mcp_tool_events,
        "raw_input_tokens": raw_in_tok,
        "input_tokens": uncached_in,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_create,
        "output_tokens": out_tok,
        "reasoning_output_tokens": reasoning_out_tok,
        "cache_hit_pct": cache_hit_pct,
        "total_cost_usd": cost_usd,
        "cost_estimated": cost_estimated,
        "result_text": result_text,
    }


def parse_claude_json_output(raw_stdout: str) -> dict[str, Any] | None:
    """Parse `claude -p --output-format json` telemetry (session_id, usage, cache hit %, cost, result)."""
    text = (raw_stdout or "").strip()
    if not text:
        return None
    # Handle either single JSON object or trailing JSON object line
    obj: Any = None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        for ln in reversed(text.splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    break
                except json.JSONDecodeError:
                    continue
    if not isinstance(obj, dict):
        return None
    if "result" not in obj and "session_id" not in obj and "usage" not in obj:
        return None

    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
    cache_create = int(usage.get("cache_creation_input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    denom = in_tok + cache_read + cache_create
    cache_hit_pct = round(100.0 * cache_read / denom, 1) if denom > 0 else 0.0

    cost_raw = obj.get("total_cost_usd", obj.get("cost_usd", 0.0))
    try:
        cost_usd = round(float(cost_raw or 0.0), 6)
    except (TypeError, ValueError):
        cost_usd = 0.0

    model_usage = obj.get("modelUsage") if isinstance(obj.get("modelUsage"), dict) else {}
    models_seen = sorted(str(k) for k in model_usage.keys() if isinstance(k, str) and k.strip())
    primary_model = models_seen[0] if models_seen else ""

    return {
        "runner": "claude",
        "provider": "anthropic",
        "model": primary_model,
        "models": models_seen,
        "session_id": str(obj.get("session_id", "")),
        "is_error": bool(obj.get("is_error", False)),
        "num_turns": int(obj.get("num_turns", 0) or 0),
        "input_tokens": in_tok,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_create,
        "output_tokens": out_tok,
        "cache_hit_pct": cache_hit_pct,
        "total_cost_usd": cost_usd,
        "result_text": str(obj.get("result", "")),
    }


def validate_worktree_base(
    worktree_base: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Refuse volatile temporary directories (`/tmp`, `/var/tmp`) and paths nested inside `repo_root`."""
    resolved = Path(os.path.realpath(os.path.expanduser(str(worktree_base))))
    volatile_roots = {
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/tmp"),
        Path("/private/var/tmp"),
        Path(os.path.realpath(tempfile.gettempdir())),
    }
    for vroot in volatile_roots:
        if resolved == vroot or vroot in resolved.parents:
            raise SecurityError(
                f"Refusing volatile worktree base {str(resolved)!r}: "
                "use a persistent sibling directory (never /tmp or system tempdir)."
            )
    if repo_root is not None:
        real_repo = Path(os.path.realpath(os.path.expanduser(str(repo_root))))
        for parent in (real_repo, *real_repo.parents):
            try:
                if Path(on_disk(parent / ".git")).exists():
                    real_repo = parent
                    break
            except OSError:
                continue
        nested = resolved == real_repo or real_repo in resolved.parents
        if not nested:
            for cand in (resolved, *resolved.parents):
                try:
                    if cand.samefile(real_repo):
                        nested = True
                        break
                except OSError:
                    continue
        if nested:
            raise SecurityError(
                f"Refusing worktree base nested inside repo root {str(real_repo)!r}: "
                "use a persistent sibling directory outside the repository."
            )
    return resolved


def build_gemini_argv(prompt: str | None = None) -> list[str]:
    """Build argv for invoking the Gemini CLI runner. The brief comes on stdin, but `-p` stops without a value."""
    return ["gemini", "-p", str(prompt or "Do the task provided on stdin.")]


def _resolve_runner_argv(
    runner: str,
    *,
    cmd_template: str | None = None,
    mcp_config_path: str | Path | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
    strict_mcp: bool = True,
    disable_mcp_servers: Sequence[str] = (),
    session_name: str = "",
    model: str | None = None,
    effort: str | None = None,
    permission_mode: str = "plan",
    readonly: bool = False,
    max_budget_usd: float | None = None,
    ephemeral: bool = False,
    output_schema_path: str | Path | None = None,
    skip_git_repo_check: bool = False,
    audit_log: str | Path | None = None,
) -> list[str]:
    if runner == "claude":
        return build_claude_argv(
            mcp_config_path=mcp_config_path,
            strict_mcp=strict_mcp,
            session_name=session_name,
            model=model,
            effort=effort,
            permission_mode=permission_mode,
            readonly=readonly,
            max_budget_usd=max_budget_usd,
        )
    if runner == "gemini":
        return build_gemini_argv()
    if runner == "codex":
        return build_codex_argv(
            allowed_roots=allowed_roots,
            model=model or DEFAULT_CODEX_MODEL,
            effort=effort,
            permission_mode=permission_mode,
            readonly=readonly,
            strict_mcp=strict_mcp,
            disable_mcp_servers=disable_mcp_servers if strict_mcp else (),
            ephemeral=ephemeral,
            output_schema_path=output_schema_path,
            skip_git_repo_check=skip_git_repo_check,
            audit_log=audit_log,
            audit_agent="codex",
            audit_session=session_name,
        )
    if runner == "cmd":
        if not cmd_template or not cmd_template.strip():
            raise ValueError("--cmd-template is required when --runner=cmd.")
        argv = split_command(cmd_template)
        if not argv:
            raise ValueError("--cmd-template parsed to empty command.")
        return argv
    raise ValueError(f"Unsupported runner {runner!r}; choose from: claude, gemini, codex, cmd.")


def _extract_worker_telemetry(ev: Mapping[str, Any]) -> dict[str, Any]:
    """Return normalized per-worker telemetry dict across Claude, Codex, and legacy boards."""
    for key in ("runner_telemetry", "claude_telemetry", "codex_telemetry"):
        val = ev.get(key)
        if isinstance(val, dict) and val:
            return val
    return {}


def _resolve_triad_models(
    model: str | None,
    claude_model: str | None,
    codex_model: str | None,
) -> tuple[str | None, str]:
    """Resolve `(claude_model, codex_model)` for `runner='triad'` (defaulting Codex to GPT-6.3 Astra)."""
    cm = claude_model
    xm = codex_model
    if model:
        if "," in model:
            left, right = [p.strip() or None for p in model.split(",", 1)]
            cm = cm or left
            xm = xm or right
        elif model.strip().lower() in ("astra", "gpt-6.3-astra", "sol", "gpt-6.3-sol"):
            xm = xm or model.strip()
        else:
            cm = cm or model.strip()
    return cm, resolve_codex_model(xm)


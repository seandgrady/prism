"""Prism unified CLI (`prism xray`, `prism skeleton`, `prism mcp`, `prism mcp-config`, ...).

Zero external dependencies (100% Python stdlib).
Designed for a 60-second "AHA" onboarding experience on any local repository:

    prism xray .                  # Compression ratio, dependency cycles, untested hubs & scars
    prism xray . --llm --json     # Include LLM eval/dataset scar audit + machine-readable JSON
    prism xray . --fail-on-critical  # CI pre-flight gate (non-zero exit on critical scars)
    prism skeleton src/ --task "auth"
    prism mcp --root .            # Launch <1k-token 7-tool stdio MCP server
    prism mcp-config              # Print ready-to-paste Claude Code / Cursor / VS Code / Antigravity config
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
import time
from typing import Any, Mapping, Sequence

from prism._safe_io import _first_names, _is_missing_path_error, _notes_folders, _require_path, _utf8_output, ends_quietly, git_problem, on_disk, read_text_file, real_path, walk_folders
from prism.autocomplete import scan_non_atomic_writes, scan_policy_scars
from prism.defects import SCANNED_SUFFIXES, assess_security_posture, scan_python_defects
from prism.eidophone import _SUPPORTED_GRAPH_EXTS
from prism.guard_tallies import GuardLedger
from prism.lambdaphone import focus_repo
from prism.lang_registry import PROGRAM_SUFFIXES
from prism.llm_anatomy import (
    audit_triad_repo_spectral,
    audit_yaml_task_saturation,
    extract_llm_skeleton,
    measure_compression_density,
    scan_dataset_pipeline_scars,
    scan_eval_grader_scars,
)
from prism.skeleton import SUPPORTED_SKELETON_SUFFIXES

__all__ = [
    "run_repo_xray",
    "format_xray_report",
    "render_mcp_config",
    "xray_main",
    "main",
]

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "target",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "vendor",
        ".prism_hub",
        ".prism_tag_team",
    }
)

_XRAY_EXTS: frozenset[str] = frozenset(SUPPORTED_SKELETON_SUFFIXES) | {".cu", ".cuh", ".yaml", ".yml"}
_LLM_HINT_MARKERS: tuple[str, ...] = (
    "lm_eval",
    "eval_harness",
    "exact_match",
    "humaneval",
    "swebench",
    "swe_bench",
    "livecodebench",
    "inspect_ai",
    "datatrove",
    "dolma",
    "minhash",
    "decontaminat",
    "tokenizer",
    "chat_template",
    "grpo",
    "rlhf",
    "sft",
    "mixture_of_experts",
    "pii_redac",
    "synthetic_data",
)


_XRAY_MAX_BYTES = 260_000


def _nothing_left_out() -> dict[str, Any]:
    return {"over_the_limit": 0, "too_large": [], "unreadable": []}


def _left_out_line(left_out: Mapping[str, Any], limit: str = "--max-files") -> str:
    """What a report doesn't cover, or "". Without it, "Clean" passes for the whole project."""
    over = int(left_out.get("over_the_limit") or 0)
    too_large = left_out.get("too_large") or ()
    unreadable = left_out.get("unreadable") or ()
    parts = [f"{over:,} {'file' if over == 1 else 'files'} over the limit ({limit})"] if over else []
    for files, why in ((too_large, f"over {_XRAY_MAX_BYTES // 1000} KB"), (unreadable, "can't be read")):
        if files:
            parts.append(f"{_first_names(files)} ({why})")
    return f"Not looked at: {' · '.join(parts)}" if parts else ""


def _collect_xray_sources(
    root: Path,
    *,
    max_files: int = 400,
    max_file_bytes: int = _XRAY_MAX_BYTES,
    left_out: dict[str, Any] | None = None,
) -> dict[str, str]:
    """The files to look at, at most ``max_files`` from all over the project. ``left_out`` notes what it passes over."""
    left = _nothing_left_out() if left_out is None else left_out
    cands: list[Path] = []
    try:
        st_root = Path(on_disk(root)).stat()
    except OSError as exc:
        if _is_missing_path_error(exc):
            return {}
        left["unreadable"].append(root.name or root.as_posix())
        left["too_large"][:] = sorted(set(left["too_large"]))
        left["unreadable"][:] = sorted(set(left["unreadable"]))
        return {}
    if stat.S_ISREG(st_root.st_mode):
        base = root.parent
        sz = st_root.st_size
        if sz > max_file_bytes:
            left["too_large"].append(root.relative_to(base).as_posix())
        elif sz:
            cands = [root]
    else:
        base = root
        for dirpath, dirnames, filenames in walk_folders(root, _notes_folders(left["unreadable"].append, base)):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
            dp = Path(dirpath)
            for fname in sorted(filenames):
                fp = dp / fname
                if fp.suffix.lower() not in _XRAY_EXTS and not fp.name.lower().endswith(".wp.txt"):
                    continue
                try:
                    if Path(on_disk(fp)).is_symlink():
                        continue
                    sz = Path(on_disk(fp)).stat().st_size
                except OSError:
                    left["unreadable"].append(fp.relative_to(base).as_posix())
                    continue
                if sz > max_file_bytes:
                    left["too_large"].append(fp.relative_to(base).as_posix())
                elif sz:
                    cands.append(fp)

    cands.sort(key=lambda p: p.relative_to(base).as_posix())
    if len(cands) > max_files:
        # Prioritize code files over large YAML/MD fan-outs; redistribute unused doc slots back to code.
        code_first = [p for p in cands if p.suffix.lower() not in (".yaml", ".yml", ".md", ".markdown")]
        cfg_docs = [p for p in cands if p.suffix.lower() in (".yaml", ".yml", ".md", ".markdown")]
        chosen: list[Path] = []
        doc_reserve = min(len(cfg_docs), max_files - max(1, int(max_files * 0.75))) if code_first else min(len(cfg_docs), max_files)
        cap_code = max(0, max_files - doc_reserve)
        if len(code_first) <= cap_code:
            chosen.extend(code_first)
        elif cap_code > 0:
            step = max(1, len(code_first) // cap_code)
            chosen.extend(code_first[::step][:cap_code])
        rem = max_files - len(chosen)
        if cfg_docs and rem > 0:
            if len(cfg_docs) <= rem:
                chosen.extend(cfg_docs)
            else:
                step_d = max(1, len(cfg_docs) // rem)
                chosen.extend(cfg_docs[::step_d][:rem])
        left["over_the_limit"] += len(cands) - len(chosen)
        cands = sorted(chosen, key=lambda p: p.relative_to(base).as_posix())

    out: dict[str, str] = {}
    for fp in cands:
        rel = fp.relative_to(base).as_posix()
        try:
            out[rel] = read_text_file(fp)
        except OSError:
            left["unreadable"].append(rel)
    left["too_large"][:] = sorted(set(left["too_large"]))
    left["unreadable"][:] = sorted(set(left["unreadable"]))
    return out


def _detect_llm_repo(root: Path, sources: dict[str, str]) -> bool:
    joined_paths = " ".join(sources.keys()).lower()
    if any(m in joined_paths for m in _LLM_HINT_MARKERS):
        return True
    sample_hits = 0
    for txt in list(sources.values())[:60]:
        low = txt[:1500].lower()
        if any(m in low for m in _LLM_HINT_MARKERS):
            sample_hits += 1
            if sample_hits >= 2:
                return True
    return False


def _find_yaml_tasks_dir(root: Path) -> Path | None:
    for rel in ("lm_eval/tasks", "tasks", "evals/tasks"):
        cand = root / rel
        if Path(on_disk(cand)).is_dir():
            return cand
    return None


def _resolve_guard_ledger(
    root: Path,
    guard_ledger: GuardLedger | str | Path | None,
) -> tuple[GuardLedger | None, dict[str, Any]]:
    """Resolve explicit or default (`<repo>/.prism_hub/guard_ledger.json`) ADR-0017 GuardLedger."""
    if isinstance(guard_ledger, GuardLedger):
        d = guard_ledger.to_dict()
        return guard_ledger, {
            "active": True,
            "source": "in_memory",
            "disqualified_rules": d["disqualified_rules"],
            "tallies_count": len(d["tallies"]),
            "events_recorded": d["events_recorded"],
        }
    if guard_ledger is not None:
        p = Path(guard_ledger).expanduser().resolve()
        loaded = GuardLedger.load_json(p)
        d = loaded.to_dict()
        return loaded, {
            "active": True,
            "source": str(p),
            "disqualified_rules": d["disqualified_rules"],
            "tallies_count": len(d["tallies"]),
            "events_recorded": d["events_recorded"],
        }
    default_p = (root / ".prism_hub" / "guard_ledger.json") if Path(on_disk(root)).is_dir() else None
    if default_p is not None and Path(on_disk(default_p)).is_file():
        try:
            loaded = GuardLedger.load_json(default_p)
            d = loaded.to_dict()
            return loaded, {
                "active": True,
                "source": str(default_p),
                "disqualified_rules": d["disqualified_rules"],
                "tallies_count": len(d["tallies"]),
                "events_recorded": d["events_recorded"],
            }
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            # Fail-visible: report corrupt default ledger instead of silently pretending it is absent
            return None, {
                "active": False,
                "source": str(default_p),
                "error": f"Failed to load guard ledger: {exc}",
                "disqualified_rules": [],
                "tallies_count": 0,
                "events_recorded": 0,
            }
    return None, {
        "active": False,
        "source": None,
        "disqualified_rules": [],
        "tallies_count": 0,
        "events_recorded": 0,
    }


def _not_read(sources: Mapping[str, str], suffixes: frozenset[str]) -> dict[str, int]:
    """Scanned files in the programming languages a part does not read, by ending. Without them, "0 modules" and "Clean" pass for a result."""
    others = PROGRAM_SUFFIXES - suffixes - {".pyi"}
    counts = Counter(ending for path in sources if (ending := Path(path).suffix.lower()) in others)
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def run_repo_xray(
    target: str | Path = ".",
    *,
    max_files: int = 400,
    min_degree: int = 4,
    include_llm: bool | None = None,
    guard_ledger: GuardLedger | str | Path | None = None,
) -> dict[str, Any]:
    """Run a complete, zero-dep, zero-LLM X-Ray on any local directory or repository."""
    t0 = time.monotonic()
    root = real_path(target)
    if not Path(on_disk(root)).exists():
        raise FileNotFoundError(f"Path does not exist: {target}")
    is_folder = Path(on_disk(root)).is_dir()

    active_ledger, ledger_meta = _resolve_guard_ledger(root, guard_ledger)

    left_out = _nothing_left_out()
    sources = _collect_xray_sources(root, max_files=max_files, left_out=left_out)
    events_by_path = {
        p: extract_llm_skeleton(src, p, reclassify_bands=False)
        for p, src in sources.items()
    }
    compression = measure_compression_density(sources, hydrate_sample_n=12, events_by_path=events_by_path)

    # Structural & security scars
    non_atomic = scan_non_atomic_writes(sources, events_by_path, max_findings=10)
    policy_scars = scan_policy_scars(sources, max_findings=10)
    python_not_read: list[str] = []
    ast_defects = scan_python_defects(sources, max_findings=20, guard_ledger=active_ledger, not_read=python_not_read)

    # Dependency graph spectral audit (for directories)
    spectral: dict[str, Any] | None = None
    if is_folder:
        spectral = audit_triad_repo_spectral(
            root,
            slug=root.name,
            max_files=max(max_files, 1000),
            min_degree=min_degree,
            max_open_triads=10,
        )

    llm_active = bool(include_llm) if include_llm is not None else _detect_llm_repo(root, sources)
    eval_scars: list[dict[str, Any]] = []
    dataset_scars: list[dict[str, Any]] = []
    yaml_saturation: dict[str, Any] | None = None
    if llm_active:
        eval_scars = scan_eval_grader_scars(sources, max_findings=25, guard_ledger=active_ledger)
        dataset_scars = scan_dataset_pipeline_scars(sources, max_findings=25)
        if is_folder:
            tdir = _find_yaml_tasks_dir(root)
            if tdir is not None:
                sat = audit_yaml_task_saturation(tdir)
                if sat["total_yaml_tasks"] >= 5:
                    yaml_saturation = sat

    all_scars = [*eval_scars, *dataset_scars, *policy_scars, *non_atomic, *ast_defects]
    security_posture = assess_security_posture(
        sources,
        defects=all_scars,
        dependency_cycles=(spectral["rootless_cycles"]["cycle_count"] if spectral is not None else 0),
        top_hotspots=5,
    ) if sources else None  # no file was read: that is no grade A
    critical_count = sum(1 for s in all_scars if s.get("severity") == "critical")
    high_count = sum(1 for s in all_scars if s.get("severity") == "high")

    return {
        "target": str(root),
        "repo_name": root.name,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "files_scanned": len(sources),
        "files_left_out": left_out,
        "compression": {
            "files_parsed": compression["files_parsed"],
            "total_events": compression["total_events"],
            "raw_tokens": compression["raw_file_tokens"],
            "stub_tokens": compression["stub_skeleton_tokens"],
            "multiband_tokens": compression["multiband_compressed_tokens"],
            "stub_ratio": compression["stub_compression_ratio"],
            "multiband_ratio": compression["multiband_compression_ratio"],
            "boilerplate_reducible_pct": compression["boilerplate_reducible_pct"],
            "hydration_lossless_pct": compression["hydration_lossless_pct"],
            "top_languages": [
                {
                    "language": lang,
                    "files": rec["files"],
                    "raw_tokens": rec["raw_tokens"],
                    "stub_ratio": rec["stub_compression_ratio"],
                }
                for lang, rec in list(compression["per_language"].items())[:6]
            ],
        },
        "architecture": (
            {
                "languages_not_read": _not_read(sources, _SUPPORTED_GRAPH_EXTS),
                "nodes": spectral["nodes_count"],
                "tests": spectral["test_nodes_count"],
                "lcc_size": spectral["lcc_size"],
                "fiedler_value": spectral["fiedler_value"],
                "natural_subsystems_k": spectral["eigengap_k"],
                "dependency_cycles": spectral["rootless_cycles"]["cycle_count"],
                "cycle_nodes": spectral["rootless_cycles"]["cycle_nodes"],
                "top_cycles": spectral["rootless_cycles"]["top_cycles"][:3],
                "load_bearing_core": spectral["global_nodal_spine"][:5],
                "untested_hubs_count": spectral["open_triads_count"],
                "untested_hubs": spectral["open_triads"][:6],
            }
            if spectral is not None
            else None
        ),
        "llm_audit_active": llm_active,
        "scars": {
            "languages_read_in_part": _not_read(sources, frozenset(SCANNED_SUFFIXES)),
            "python_files_not_read": python_not_read,
            "total": len(all_scars),
            "critical": critical_count,
            "high": high_count,
            "eval_grader_scars": eval_scars[:10],
            "dataset_pipeline_scars": dataset_scars[:10],
            "policy_scars": policy_scars[:8],
            "non_atomic_writes": non_atomic[:8],
            "ast_defect_scars": ast_defects[:12],
            "eval_by_type": dict(Counter(s["scar_type"] for s in eval_scars)),
            "dataset_by_type": dict(Counter(s["scar_type"] for s in dataset_scars)),
            "ast_by_type": dict(Counter(s["scar_type"] for s in ast_defects)),
        },
        "security_posture": security_posture,
        "guard_ledger": ledger_meta,
        "yaml_benchmark_saturation": yaml_saturation,
    }


def format_xray_report(report: Mapping[str, Any]) -> str:
    """Render a crisp, plain-English 60-second terminal report from `run_repo_xray`."""
    c = report["compression"]
    a = report.get("architecture")
    s = report["scars"]
    sat = report.get("yaml_benchmark_saturation")

    def _endings(counts: Mapping[str, int]) -> str:
        items = list(counts.items())
        shown = ", ".join(f"{ending} ({n}f)" for ending, n in items[:5])
        extra = len(items) - 5
        return f"{shown} (+{extra} more)" if extra > 0 else shown

    left_out = {**_nothing_left_out(), **(report.get("files_left_out") or {})}
    passed_over = int(left_out["over_the_limit"]) + len(left_out["too_large"]) + len(left_out["unreadable"])
    files = f"{report['files_scanned']} of {report['files_scanned'] + passed_over}" if passed_over else report["files_scanned"]
    lines: list[str] = [
        f"PRISM X-RAY · {report['repo_name']} ({files} files · {report['elapsed_ms']} ms · zero external deps)",
        "=" * 78,
        *([_left_out_line(left_out)] if passed_over else []),
        "",
        "1. TOKEN COMPRESSION (LOSSLESS SKELETON)",
        f"   Raw tokens        : {c['raw_tokens']:,} ({c['total_events']:,} symbols across {c['files_parsed']} files)",
        f"   Stub skeleton     : {c['stub_tokens']:,} tokens ({c['stub_ratio']}x compression · {c['boilerplate_reducible_pct']}% boilerplate reducible)",
        f"   Multiband (12-bin): {c['multiband_tokens']:,} tokens ({c['multiband_ratio']}x compression)",
        f"   Lossless hydration: {c['hydration_lossless_pct']}% exact line-span match verified",
    ]
    if c["top_languages"]:
        lang_str = ", ".join(
            f"{row['language']} {row['stub_ratio']}x ({row['files']}f)"
            for row in c["top_languages"][:5]
        )
        lines.append(f"   Top languages     : {lang_str}")

    if a is not None:
        lines.extend(
            [
                "",
                "2. ARCHITECTURE & DEPENDENCY GRAPH",
                f"   Graph shape       : {a['nodes']} source modules · {a['tests']} test files · {a['lcc_size']}-node core · Fiedler={a['fiedler_value']} (K*={a['natural_subsystems_k']})",
            ]
        )
        if a.get("languages_not_read"):
            lines.append(f"   Not in the graph  : {_endings(a['languages_not_read'])} · it reads Python, JavaScript/TypeScript, C/C++, Rust and Swift")
        lines.append(f"   Dependency cycles : {a['dependency_cycles']} cycle(s) spanning {a['cycle_nodes']} module(s)")
        for cyc in a["top_cycles"]:
            chain = " <-> ".join(cyc["files"][:4])
            if len(cyc["files"]) > 4:
                chain += f" (+{len(cyc['files']) - 4} more)"
            cut = cyc.get("weakest_feedback_edge")
            cut_txt = f" | cut: {cut['src']} -> {cut['dst']}" if cut else ""
            lines.append(f"     - [{cyc['size']} files] {chain}{cut_txt}")
        if a["load_bearing_core"]:
            core_str = ", ".join(f"{x['file']} (deg {x['degree']})" for x in a["load_bearing_core"][:4])
            lines.append(f"   Load-bearing core : {core_str}")
        lines.append(f"   Untested hubs     : {a['untested_hubs_count']} high-coupling module(s) with 0 test reachability")
        for hub in a["untested_hubs"][:5]:
            lines.append(f"     - {hub['file']} (deg {hub['degree']}, {hub['hub_role']})")

    lines.extend(
        [
            "",
            f"3. DETERMINISTIC CODE & AI-STACK SCARS ({s['total']} found: {s['critical']} critical, {s['high']} high)",
        ]
    )
    gl = report.get("guard_ledger") or {}
    if gl.get("error"):
        lines.append(f"   [GUARD-LEDGER WARNING] {gl['error']}")
    elif gl.get("active"):
        dq = gl.get("disqualified_rules") or []
        dq_s = ", ".join(dq) if dq else "none"
        lines.append(
            f"   ADR-0017 Ledger   : {gl.get('tallies_count', 0)} guard rule(s) tracked | disqualified (fail-visible): {dq_s}"
        )
    if s.get("languages_read_in_part"):
        lines.append(f"   Checked in part   : {_endings(s['languages_read_in_part'])} · most of these checks read Python only")
    if unread := s.get("python_files_not_read"):
        more = f" and {len(unread) - 3} more" if len(unread) > 3 else ""
        lines.append(f"   Not checked       : {', '.join(unread[:3])}{more} · Python {sys.version_info[0]}.{sys.version_info[1]} cannot read this")
    if not report["files_scanned"]:
        lines.append("   Nothing checked — no file was read.")
    elif s["total"] == 0:
        lines.append("   Clean — zero deterministic reliability, security, eval, or dataset scars flagged.")
    else:
        shown = 0
        for bucket in ("ast_defect_scars", "eval_grader_scars", "dataset_pipeline_scars", "policy_scars", "non_atomic_writes"):
            for item in s.get(bucket, ()):
                if shown >= 12:
                    break
                sev = str(item.get("severity", "medium")).upper()
                loc = f"{item.get('file', '?')}:{item.get('line', item.get('lines', 1))}"
                lines.append(f"   [{sev:8s}] {item['scar_type']} @ {loc}")
                lines.append(f"              {item['detail']}")
                shown += 1

    posture = report.get("security_posture")
    if posture is not None:
        lines.extend(
            [
                "",
                "4. WHITE-LIGHT SECURITY SPECTRUM POSTURE (6 MAJOR<->MINOR PAIRS + TRUST-BOUNDARY)",
                f"   White-Light grade : {posture['white_light_grade']} ({posture['white_light_score']}/100 — weakest-link composite across all domains)",
                f"   Trust-Boundary    : {posture['trust_boundary_grade']} ({posture['trust_boundary_score']}/100 · {posture['trust_boundary_files']} boundary files · R={posture['trust_boundary_r']} · BND={posture['trust_boundary_bnd_pct']}% · TRU+ERR={posture['trust_boundary_tru_err_pct']}%)",
                f"   Structural/Parser : {posture['structural_integrity_grade']} ({posture['structural_integrity_score']}/100 · Major={posture['major_band_pct']}% / Minor={posture['minor_band_pct']}% · UNIT/INT={posture['unit_band_pct']}% · cycles={posture['dependency_cycles']} · R={posture['pressure_to_bnd_r']})",
            ]
        )
        cpairs = posture.get("chromatic_pairs") or {}
        if cpairs:
            p_str = " | ".join(
                f"{pk} {v['major_token_pct']}/{v['minor_token_pct']}% ({v['status']}, d={v['defects']})"
                for pk, v in cpairs.items()
                if v["status"] != "dark"
            )
            lines.append(f"   Chromatic Pairs   : {p_str}")
        for hs in (posture.get("trust_boundary_hotspots") or posture.get("hotspots") or ())[:3]:
            tag = f"TRUST-IO:{hs['band']}" if hs.get("is_trust_boundary") else hs["band"]
            lines.append(
                f"     - hotspot: {hs['file']} [{tag}] (risk={hs['risk_score']}, R={hs['pressure_to_bnd_r']}, BND={hs['bnd_pct']}%)"
            )

    if sat is not None:
        lines.extend(
            [
                "",
                "5. BENCHMARK SATURATION AUDIT (YAML TASKS)",
                f"   Total YAML tasks  : {sat['total_yaml_tasks']:,}",
                f"   Saturated tasks   : {sat['saturated_yaml_tasks']:,} ({sat['saturated_share_of_total_pct']}% of all YAMLs)",
                f"   Frontier-resistant: {sat['frontier_resistant_yaml_tasks']:,} ({sat['saturated_vs_resistant_pct']}% saturated-to-resistant share)",
            ]
        )

    lines.extend(
        [
            "",
            "Next step: run `prism mcp-config` to attach Prism's <1k-token MCP server to Claude Code / Cursor / VS Code / Antigravity.",
        ]
    )
    return "\n".join(lines)


def _server_command() -> list[str]:
    """Start this install's server without importing anything from the folder it is started in."""
    here = Path(sys.executable).parent
    if os.name == "nt":  # no PATH search: on Windows it starts in the current folder
        places = (here / "prism-mcp.exe", here / "Scripts" / "prism-mcp.exe")
        found = next((str(place) for place in places if place.is_file()), None)
    else:
        found = str(here / "prism-mcp") if (here / "prism-mcp").is_file() else shutil.which("prism-mcp")
    if found:
        return [found]
    return [sys.executable, *(["-P"] if sys.version_info >= (3, 11) else []), "-m", "prism.mcp_server"]


def _quote_for_windows(arg: str) -> str:
    """Quote one argument so cmd and PowerShell both pass it on unchanged."""
    if arg != "--" and re.fullmatch(r"[\w.:\\/-]+", arg):  # PowerShell drops a bare -- before a tool npm installed
        return arg
    if "$" in arg or "`" in arg:  # PowerShell expands $name and backticks inside double quotes
        return "'%s'" % arg.replace("'", "''")
    return '"%s"' % arg.rstrip("\\")


def _paste_line(args: Sequence[str], *, windows: bool | None = None) -> str:
    """The command to paste into a terminal."""
    use_windows = (os.name == "nt") if windows is None else windows
    return " ".join(map(_quote_for_windows, args)) if use_windows else shlex.join(args)


def render_mcp_config(
    root: str | Path | Sequence[str | Path] = ".",
    *,
    client: str = "all",
    audit_log: str | Path | None = None,
) -> str:
    """Render client setup snippets for one workspace or an ordered list of workspaces."""
    roots = [root] if isinstance(root, (str, os.PathLike)) else root
    if not roots:
        raise ValueError("Specify at least one workspace root")
    cmd, *args = _server_command()
    for folder in roots:
        args.extend(["--root", str(real_path(folder))])
    if audit_log:
        args.extend(["--audit-log", str(Path(audit_log).expanduser())])
    claude_cmd = _paste_line(["claude", "mcp", "add", "prism", "--", cmd, *args])
    codex_cmd = _paste_line(["codex", "mcp", "add", "prism", "--", cmd, *args])

    server = {"command": cmd, "args": args}
    mcp_json = json.dumps({"mcpServers": {"prism": server}}, indent=2)
    copilot_json = json.dumps({"mcpServers": {"prism": {"type": "stdio", **server, "tools": ["*"]}}}, indent=2)
    visual_studio_json = json.dumps({"servers": {"prism": {"type": "stdio", **server}}}, indent=2)
    codex_toml = (
        "[mcp_servers.prism]\n"
        f"command = {json.dumps(cmd, ensure_ascii=False)}\n"
        f"args = [{', '.join(json.dumps(a, ensure_ascii=False) for a in args)}]\n"
        "enabled = true"
    )

    if client == "claude":
        return claude_cmd
    if client == "codex":
        return f"{codex_cmd}\n\n# Or add to ~/.codex/config.toml:\n{codex_toml}"
    if client == "vscode":
        return copilot_json
    if client == "visualstudio":
        return visual_studio_json
    if client in ("cursor", "antigravity", "json"):
        return mcp_json
    visual_studio = f"\n# 5. Visual Studio (.vs\\mcp.json in the solution folder)\n{visual_studio_json}\n" if os.name == "nt" else ""
    return (
        "# 1. Claude Code (one-line CLI install)\n"
        f"{claude_cmd}\n\n"
        "# 2. OpenAI Codex CLI (GPT-6.3 Astra)\n"
        f"{codex_cmd}\n\n"
        "#    Or in ~/.codex/config.toml:\n"
        f"{codex_toml}\n\n"
        "# 3. Cursor (.cursor/mcp.json), Antigravity, Windsurf, or Claude Desktop\n"
        f"{mcp_json}\n\n"
        "# 4. VS Code with Copilot (.mcp.json)\n"
        f"{copilot_json}\n"
        f"{visual_studio}"
    )


@ends_quietly
def xray_main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    ap = argparse.ArgumentParser(
        prog="prism xray",
        description="Run a zero-dep 60-second token compression, dependency-cycle, and scar X-Ray.",
    )
    ap.add_argument("path", nargs="?", default=".", help="Repository or folder to scan (default: .)")
    ap.add_argument("--max-files", type=int, default=400, help="Max files to sample (default: 400)")
    ap.add_argument("--min-degree", type=int, default=4, help="Min coupling degree for untested hub alerts")
    ap.add_argument("--llm", action="store_true", help="Force LLM eval & dataset pipeline scar scanners")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    ap.add_argument(
        "--guard-ledger",
        default=None,
        help="Optional ADR-0017 GuardLedger JSON path (auto-loads <repo>/.prism_hub/guard_ledger.json when present)",
    )
    ap.add_argument(
        "--fail-on-critical",
        action="store_true",
        help="Exit with status 1 if any critical scar is detected (CI gate mode)",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)
    _require_path(ap, args.path)

    report = run_repo_xray(
        args.path,
        max_files=max(1, args.max_files),
        min_degree=max(1, args.min_degree),
        include_llm=True if args.llm else None,
        guard_ledger=args.guard_ledger,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_xray_report(report))

    if args.fail_on_critical and report["scars"]["critical"] > 0:
        return 1
    return 0


def _mcp_config_main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="prism mcp-config",
        description="Print ready-to-paste MCP server setup for Claude Code, Codex CLI, Cursor, VS Code, Visual Studio, and Antigravity.",
    )
    ap.add_argument("--root", action="append", help="Workspace root directory (repeatable, defaults to .)")
    ap.add_argument(
        "--client",
        choices=("all", "claude", "codex", "cursor", "vscode", "visualstudio", "antigravity", "json"),
        default="all",
    )
    ap.add_argument(
        "--audit-log",
        default=None,
        help="Optional append-only SHA-256 hash-chained audit ledger path (e.g. .prism_hub/telemetry/mcp_audit.jsonl)",
    )
    args = ap.parse_args(list(argv))
    print(render_mcp_config(args.root or ".", client=args.client, audit_log=args.audit_log))
    seen_roots: set[str] = set()
    for root in args.root or ():
        if root in seen_roots:
            continue
        seen_roots.add(root)
        try:
            mode = os.stat(on_disk(real_path(root))).st_mode
        except ValueError:
            print(f"note: there is no folder {root}, and the server does not start without it", file=sys.stderr)
            continue
        except OSError as exc:
            if _is_missing_path_error(exc):
                print(f"note: there is no folder {root}, and the server does not start without it", file=sys.stderr)
            else:
                print(f"note: cannot access {root}: {exc}", file=sys.stderr)
            continue
        if not stat.S_ISDIR(mode):
            print(f"note: there is no folder {root}, and the server does not start without it", file=sys.stderr)
    return 0


def _timelapse_main(argv: Sequence[str]) -> int:
    from prism.timelapse import (
        format_timelapse_report,
        trace_commit_timelapses,
        trace_security_timelapse,
    )

    ap = argparse.ArgumentParser(
        prog="prism timelapse",
        description="Trace causal git-blame + AST + Prism spectrum lifetime of security fixes.",
    )
    ap.add_argument("repo", nargs="?", default=".", help="Path to local git repository (default: .)")
    ap.add_argument("--file", dest="file_path", help="Relative path to target Python file")
    ap.add_argument("--symbol", help="Target function or Class.method name")
    ap.add_argument(
        "--fix",
        dest="fix_shas",
        action="append",
        default=[],
        help="Security fix commit SHA (repeat for multi-patch chains; auto-discovers symbols if --file/--symbol omitted)",
    )
    ap.add_argument("--max-commits", type=int, default=600, help="Max file commits to trace (default: 600)")
    ap.add_argument("--max-symbols", type=int, default=5, help="Max auto-discovered symbols (default: 5)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    args = ap.parse_args(list(argv))

    problems = [git_problem(args.repo, sha) for sha in args.fix_shas or ["HEAD"]]
    if all(problems):
        ap.error(problems[0])
    if args.file_path and args.symbol:
        try:
            reports = [
                trace_security_timelapse(
                    args.repo,
                    args.file_path,
                    args.symbol,
                    fix_shas=args.fix_shas,
                    max_commits=max(1, args.max_commits),
                )
            ]
        except ValueError as exc:
            ap.error(str(exc))
    elif args.fix_shas:
        reports = trace_commit_timelapses(
            args.repo,
            args.fix_shas,
            max_symbols=max(1, args.max_symbols),
            max_commits=max(1, args.max_commits),
        )
    else:
        ap.error("Provide either (--file and --symbol) or at least one --fix <sha>.")
    if not reports:
        print("No changed Python function to trace.", file=sys.stderr)

    if args.as_json:
        print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))
    else:
        print("\n\n".join(format_timelapse_report(r) for r in reports))
    return 0


def _fingerprint_main(argv: Sequence[str]) -> int:
    from prism.audit_ledger import verify_audit_chain
    from prism.driver_lang import explain_maneuver, parse_trip
    from prism.fingerprints import (
        build_fingerprints_by_model,
        classify_trip_road,
        cluster_trips_blind,
        compare_fingerprints,
        evaluate_leave_one_out,
        format_cluster_report,
        format_fingerprint_report,
        identify_driver,
        ingest_path,
        ingest_sources,
        track_fingerprint_drift,
    )

    ap = argparse.ArgumentParser(
        prog="prism fingerprint",
        description="Auditable Prism Driver Notation (PDN/1) & agent behavioral fingerprinting.",
    )
    sub = ap.add_subparsers(dest="subcmd")

    p_scan = sub.add_parser("scan", help="Scan audit ledgers, worker transcripts, tag-team dirs, or knobs logs")
    p_scan.add_argument("paths", nargs="+", help="Files or directories to ingest")
    p_scan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON payload")
    p_scan.add_argument("--md-out", default="", help="Write Markdown report to this path")
    p_scan.add_argument("--drift-mode", choices=("halves", "day", "window"), default="halves")
    p_scan.add_argument("--road", default="", help="Optional road filter (code_map|binary_audit|knob_deck|host_only|summary_only)")
    p_scan.add_argument("--loocv", action="store_true", help="Run Leave-One-Out driver attribution accuracy check")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 hash chain integrity of a prism.audit.v1 ledger")
    p_ver.add_argument("audit_log", help="Path to JSONL audit ledger")
    p_ver.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON payload")

    p_id = sub.add_parser("identify", help="Attribute a trip log to its nearest known agent fingerprint")
    p_id.add_argument("trip_path", help="Path to single trip log to attribute")
    p_id.add_argument("--against", nargs="+", required=True, help="Reference corpus paths")
    p_id.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON payload")

    p_dec = sub.add_parser("decode", help="Decode and explain a PDN/1 maneuver or trip sentence")
    p_dec.add_argument("expr", help="PDN/1 maneuver or trip string")

    p_clu = sub.add_parser("cluster", help="Unsupervised blind Eidophone Fiedler discovery over trips (zero model labels)")
    p_clu.add_argument("paths", nargs="+", help="Files or directories to ingest")
    p_clu.add_argument("--road", default="", help="Optional road filter (code_map|binary_audit|knob_deck|host_only)")
    p_clu.add_argument("--keep-introns", action="store_true", help="Include raw Bash (SH) turns instead of splicing introns")
    p_clu.add_argument("--no-3d-contacts", action="store_true", help="Disable 3D same-file folded contact edges")
    p_clu.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON payload")

    args = ap.parse_args(list(argv))
    if not args.subcmd:
        ap.print_help()
        return 0
    trip_paths = (args.trip_path,) if getattr(args, "trip_path", None) else ()
    for path in (*getattr(args, "paths", ()), *getattr(args, "against", ()), *trip_paths):
        _require_path(ap, path)

    if args.subcmd == "verify":
        ver = verify_audit_chain(args.audit_log)
        if args.as_json:
            print(json.dumps(ver.to_dict(), indent=2))
        else:
            status = "VERIFIED" if ver.ok else "BROKEN"
            print(
                f"[{status}] {ver.path} | entries={ver.entry_count} | valid_links={ver.valid_links} "
                f"| head={ver.head_sha256[:16]} | models={','.join(ver.models) or 'none'}"
            )
            for err in ver.errors:
                print(f"  ERROR: {err}")
        return 0 if ver.ok else 1

    if args.subcmd == "decode":
        raw_expr = args.expr.strip()
        if raw_expr.startswith("PDN/1["):
            parsed = parse_trip(raw_expr)
            print(f"Trip meta: {parsed['meta']} | steps={len(parsed['maneuvers'])}")
            for i, mv in enumerate(parsed["maneuvers"], start=1):
                print(f"  {i:2d}. {explain_maneuver(mv)}")
        else:
            print(explain_maneuver(raw_expr))
        return 0

    if args.subcmd == "identify":
        probe_trips = ingest_path(args.trip_path)
        if not probe_trips:
            print(f"No trips found in {args.trip_path}", file=sys.stderr)
            return 2
        ref_trips = ingest_sources(args.against)
        refs = build_fingerprints_by_model(ref_trips)
        results = [identify_driver(t, refs) for t in probe_trips]
        if args.as_json:
            print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        else:
            for r in results:
                print(
                    f"Trip {r['trip_id']} -> predicted={r['predicted_model']} "
                    f"(sim={r['top_similarity']}, margin={r['margin_over_second']})"
                )
                print(f"  Probe: {r['probe_fingerprint_code']}")
        return 0

    if args.subcmd == "cluster":
        trips = ingest_sources(args.paths)
        res = cluster_trips_blind(
            trips,
            road=args.road or None,
            drop_introns=not args.keep_introns,
            include_3d_contacts=not args.no_3d_contacts,
        )
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            print(format_cluster_report(res))
        return 0 if res.get("ok") else 1

    # scan
    trips = ingest_sources(args.paths)
    if args.road:
        trips = [t for t in trips if classify_trip_road(t) == args.road]
    fps = build_fingerprints_by_model(trips)
    models_with_mvs = [m for m, fp in sorted(fps.items()) if fp.prism_maneuvers > 0]
    comparisons: list[dict[str, Any]] = []
    for i in range(len(models_with_mvs)):
        for j in range(i + 1, len(models_with_mvs)):
            comparisons.append(compare_fingerprints(fps[models_with_mvs[i]], fps[models_with_mvs[j]]))
    drift_reports = [
        track_fingerprint_drift(trips, m, mode=args.drift_mode, road=args.road or None)
        for m in models_with_mvs
        if fps[m].trips >= 2
    ]
    loocv = evaluate_leave_one_out(trips) if args.loocv else None
    sample_trips: dict[str, str] = {}
    for t in trips:
        if t.model not in sample_trips and t.prism_maneuvers:
            sample_trips[t.model] = t.encode_trip(prism_only=True, rle=True, max_steps=10)

    if args.as_json:
        payload = {
            "trip_count": len(trips),
            "fingerprints": {m: fp.to_dict() for m, fp in fps.items()},
            "comparisons": comparisons,
            "drift": drift_reports,
            "loocv": loocv,
        }
        print(json.dumps(payload, indent=2))
    else:
        md = format_fingerprint_report(
            fps,
            comparisons=comparisons,
            drift_reports=drift_reports,
            loocv=loocv,
            sample_trips=sample_trips,
        )
        if args.md_out:
            Path(on_disk(args.md_out)).write_text(md, encoding="utf-8")
        print(md)
    return 0


def _focus_main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="prism focus",
        description="Focus a cold task query onto top-K files via Prism's 4-channel N-Lambdaphone array.",
    )
    ap.add_argument("repo", nargs="?", default=".", help="Repository or folder to focus (default: .)")
    ap.add_argument("--task", required=True, help="Task description, bug symptom, or search prompt")
    ap.add_argument("--top-k", type=int, default=8, help="Max ranked files to return (default: 8)")
    ap.add_argument("--max-files", type=int, default=2000, help="Max repo files to scan (default: 2000)")
    ap.add_argument("--max-commits", type=int, default=250, help="Max git commits for co-change channel (default: 250)")
    ap.add_argument("--no-git", action="store_true", help="Disable git co-change channel")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    args = ap.parse_args(list(argv))
    _require_path(ap, args.repo, folder=True)

    left_out = _nothing_left_out()
    res = focus_repo(
        args.repo,
        args.task,
        left_out=left_out,
        max_files=max(1, args.max_files),
        use_git_cochange=not bool(args.no_git),
        max_commits=max(1, args.max_commits),
        top_k=max(1, args.top_k),
    )
    if args.as_json:
        print(json.dumps({**res.to_dict(), "files_left_out": left_out}, indent=2))
        return 0

    ch_s = ", ".join(res.active_channels) if res.active_channels else "none"
    print(
        f"PRISM FOCUS (N-Lambdaphone) · {real_path(args.repo).name} "
        f"| {len(res.hits)}/{res.total_files} files | channels=[{ch_s}] | cochange_commits={res.cochange_commits_scanned}"
    )
    err = (res.cochange_error or "").strip()
    if err:
        print(f"  git history not read: {err.splitlines()[0]}")
    if note := _left_out_line(left_out, "--max-files, or 32 MB in all"):
        print(f"  {note}")
    print("=" * 78)
    if not res.hits:
        print("  (no lexical/graph/co-change hits matched this task)")
        return 0
    for h in res.hits:
        parts = " ".join(f"{k}={v:.3f}" for k, v in h.channel_scores.items())
        tag = " [test]" if h.is_test else ""
        print(f"  {h.rank:2d}. {h.score:6.3f}  {h.path}{tag}  ({parts})")
    return 0


def _phase_delta_main(argv: Sequence[str] | None = None) -> int:
    from prism.blind_prime import audit_source_phase_delta, format_phase_delta_report

    parser = argparse.ArgumentParser(
        prog="prism phase-delta",
        description="Audit Name-vs-Prime Phase Delta: compare symbol names against alpha-normalized blind bodies.",
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Files or folders to audit.")
    parser.add_argument("--min-delta", type=float, default=0.0, help="Only report symbols with phase_delta >= MIN_DELTA (default: 0.0).")
    parser.add_argument("--top", type=int, default=25, help="Maximum findings to display in text mode (default: 25).")
    parser.add_argument("--max-files", type=int, default=400, help="Maximum files to look at in each folder (default: 400).")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument("--fail-on-lie", action="store_true", help="Exit 1 if any critical_lie finding is detected.")
    args = parser.parse_args(argv)

    all_findings = []
    left_out = _nothing_left_out()
    for root in args.paths:
        _require_path(parser, root)
        sources = _collect_xray_sources(root, max_files=max(1, args.max_files), left_out=left_out)
        for rel, src in sources.items():
            all_findings.extend(audit_source_phase_delta(src, rel, min_delta=args.min_delta))

    all_findings.sort(key=lambda f: (-f.phase_delta, f.path, f.start_line))
    if args.as_json:
        print(json.dumps({"scanned": len(all_findings), "files_left_out": left_out, "findings": [f.to_dict() for f in all_findings]}, indent=2))
    else:
        print(format_phase_delta_report(all_findings, top_k=args.top))
        if note := _left_out_line(left_out):
            print(f"\n{note}")
    if args.fail_on_lie and any(f.severity == "critical_lie" for f in all_findings):
        return 1
    return 0


def _narrative_main(argv: Sequence[str] | None = None) -> int:
    from prism.narrative import (
        analyze_narrative,
        compare_narratives,
        format_narrative_comparison,
        format_narrative_report,
    )

    parser = argparse.ArgumentParser(
        prog="prism narrative",
        description=(
            "Opt-in zero-dependency prose & literature spectroscopy: blank-line-collapsed "
            "paragraph FFT, blind Graph Laplacian content hubs, quoted-vs-unquoted subtext "
            "phase delta, and 20-bin Fourier phase chords."
        ),
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Prose/literature files to analyze (.txt, .md).")
    parser.add_argument("--segments", type=int, default=8, help="Chronological narrative arc slices (default: 8).")
    parser.add_argument("--hub-vocab", type=int, default=64, help="Vocab cap for blind Graph Laplacian (default: 64).")
    parser.add_argument("--query", default="", help="Optional Granular Cloud motif query across the input file(s).")
    parser.add_argument("--budget", type=int, default=600, help="Token budget for --query Granular Cloud (default: 600).")
    parser.add_argument("--compare", action="store_true", help="Print compact cross-work comparison table for multiple files.")
    parser.add_argument("--no-null", action="store_true", help="Skip shuffled null controls for faster batch runs.")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args(argv)

    reports = []
    sources_map: dict[str, str] = {}
    name_counts: dict[str, int] = {}
    for p in args.paths:
        name_counts[p.name] = name_counts.get(p.name, 0) + 1
    for p in args.paths:
        try:
            is_file = Path(on_disk(p)).is_file()
        except OSError as exc:
            print(f"error: unreadable input path(s): {p} ({type(exc).__name__})", file=sys.stderr)
            return 1
        if not is_file:
            parser.error(f"not a readable file: {p}")
        try:
            text = read_text_file(p)
        except OSError as exc:
            print(f"error: unreadable input path(s): {p} ({type(exc).__name__})", file=sys.stderr)
            return 1
        src_key = str(p) if name_counts.get(p.name, 0) > 1 else p.name
        sources_map[src_key] = text
        reports.append(
            analyze_narrative(
                text,
                title=p.stem.replace("_", " ").replace("-", " ").title(),
                path=str(p),
                segments=max(1, args.segments),
                hub_vocab=max(16, args.hub_vocab),
                include_null=not bool(args.no_null),
            )
        )

    cloud_res = None
    if args.query.strip():
        from prism.synth import granular_cloud

        cloud_res = granular_cloud(
            sources_map,
            args.query.strip(),
            window=1,
            budget_tokens=max(100, args.budget),
            max_grains=12,
        )

    if args.as_json:
        payload: dict[str, Any] = {
            "reports": [r.to_dict() for r in reports],
        }
        if len(reports) > 1 or args.compare:
            payload["comparison"] = compare_narratives(reports)
        if cloud_res is not None:
            payload["granular_cloud"] = cloud_res
        print(json.dumps(payload, indent=2))
        return 0

    if args.compare and len(reports) > 1:
        print(format_narrative_comparison(reports))
    else:
        for idx, r in enumerate(reports):
            if idx > 0:
                print()
            print(format_narrative_report(r))
        if len(reports) > 1:
            print()
            print(format_narrative_comparison(reports))

    if cloud_res is not None:
        print()
        print(cloud_res["cloud"])
    return 0


def _chem_main(argv: Sequence[str] | None = None) -> int:
    from prism.func_chem import analyze_paths_chemistry, format_chemistry_report

    parser = argparse.ArgumentParser(
        prog="prism chem",
        description="Conceptual Physics & Chemistry of Functions: 2D Periodic Table (Compute Atoms x Systems Invariants), blind valences, isomers, reactions, and 3D binary Platonic transport geometry.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--binary", default=None, help="Optional compiled .o/.dylib/.so binary to fuse 3D Platonic transport physics.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--max-rows", type=int, default=40, help="Maximum function rows to display (default: 40).")
    args = parser.parse_args(list(argv) if argv is not None else None)
    for raw_p in args.paths:
        try:
            Path(on_disk(raw_p)).stat()
        except OSError as exc:
            if _is_missing_path_error(exc):
                parser.error(f"path not found: {raw_p}")
            print(f"error: unreadable input path(s): {raw_p} ({type(exc).__name__})", file=sys.stderr)
            return 1
    if args.binary:
        try:
            bin_ok = stat.S_ISREG(Path(on_disk(args.binary)).stat().st_mode)
        except OSError as exc:
            if _is_missing_path_error(exc):
                bin_ok = False
            else:
                print(f"error: unreadable input path(s): {args.binary} ({type(exc).__name__})", file=sys.stderr)
                return 1
        if not bin_ok:
            parser.error(f"not a readable binary file: {args.binary}")
    if args.max_rows < 1:
        parser.error("--max-rows must be >= 1")
    try:
        rep = analyze_paths_chemistry(args.paths, binary_path=args.binary)
    except OSError as exc:
        bad = exc.filename or ", ".join(str(p) for p in args.paths)
        print(f"error: unreadable input path(s): {bad} ({type(exc).__name__})", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_chemistry_report(rep, max_rows=args.max_rows))
    return 0


def _require_paths_accessible(paths: Sequence[str], parser: argparse.ArgumentParser) -> bool:
    for raw_p in paths:
        try:
            Path(on_disk(raw_p)).stat()
        except OSError as exc:
            if _is_missing_path_error(exc):
                parser.error(f"path not found: {raw_p}")
            print(f"error: unreadable input path(s): {raw_p} ({type(exc).__name__})", file=sys.stderr)
            return False
    return True


def _print_unreadable(rep: Mapping[str, Any]) -> None:
    if unreadable := rep.get("unreadable_paths"):
        print(f"\nNot looked at: {_first_names(unreadable)}")


def _topology_main(argv: Sequence[str] | None = None) -> int:
    from prism.harmonics import analyze_paths_topology, format_topology_report

    parser = argparse.ArgumentParser(
        prog="prism topo",
        description="Harmonic Topology & Acoustic Waveguide: Betti numbers, Tarjan cut-sets, Cheeger conductance, impedance seams, and causal group delay.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--top", type=int, default=10, help="Maximum waveguide seams to report (default: 10).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not _require_paths_accessible(args.paths, parser):
        return 1
    if args.top < 1:
        parser.error("--top must be >= 1")
    rep = analyze_paths_topology(args.paths, top_k=args.top)
    if rep["files_analyzed"] == 0 and rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_topology_report(rep))
        _print_unreadable(rep)
    return 0


def _thermo_main(argv: Sequence[str] | None = None) -> int:
    from prism.thermo import analyze_paths_thermo, format_thermo_report

    parser = argparse.ArgumentParser(
        prog="prism thermo",
        description="Statistical Thermodynamics & Information Theory: Shannon entropy, JS divergence, cross-language MI, rate-distortion, Gibbs refactor energy, and Landauer erasure.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--top", type=int, default=10, help="Maximum entries per section to report (default: 10).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not _require_paths_accessible(args.paths, parser):
        return 1
    if args.top < 1:
        parser.error("--top must be >= 1")
    rep = analyze_paths_thermo(args.paths, top_k=args.top)
    if rep["files_analyzed"] == 0 and rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_thermo_report(rep))
        _print_unreadable(rep)
    return 0


def _isomers_main(argv: Sequence[str] | None = None) -> int:
    from prism.isomers import analyze_paths_isomers, format_isomer_report

    parser = argparse.ArgumentParser(
        prog="prism isomers",
        description="Structural Isomers & Chiral Symmetry: 1-WL gauge-equivalent clones, same-formula isomer families, and [guard, sink] commutator order inversions.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--min-ops", type=int, default=5, help="Minimum op count per function to fingerprint (default: 5).")
    parser.add_argument("--top", type=int, default=12, help="Maximum entries per section to report (default: 12).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not _require_paths_accessible(args.paths, parser):
        return 1
    if args.min_ops < 1:
        parser.error("--min-ops must be >= 1")
    if args.top < 1:
        parser.error("--top must be >= 1")
    rep = analyze_paths_isomers(args.paths, min_ops=args.min_ops, top_k=args.top)
    if rep["files_analyzed"] == 0 and rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_isomer_report(rep))
        _print_unreadable(rep)
    return 0


def _typed_id(text: str, *, windows: bool | None = None) -> str:
    """Event ids use ``/`` on every platform, and shells often prefix ``.\\`` or ``./``."""
    out = text.strip()
    use_windows = (os.name == "nt") if windows is None else windows
    if use_windows:
        out = out.replace("\\", "/")
    while out.startswith("./"):
        out = out[2:]
    return out


def _kinetics_main(argv: Sequence[str] | None = None) -> int:
    import math

    from prism.kinetics import analyze_paths_kinetics, format_kinetics_report

    parser = argparse.ArgumentParser(
        prog="prism kinetics",
        description="Reaction Kinetics: Brandes catalysts, Michaelis-Menten bottlenecks, absorbing containment, and BIBO impulse-response blast radius.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--seed", type=str, default="", help="Impulse seed node/function (default: top catalyst).")
    parser.add_argument("--gain", type=float, default=0.85, help="Impulse propagation gain per hop (default: 0.85).")
    parser.add_argument("--top", type=int, default=10, help="Maximum entries per section to report (default: 10).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    for raw_p in args.paths:
        if not Path(on_disk(raw_p)).exists():
            parser.error(f"path not found: {raw_p}")
    if not math.isfinite(args.gain) or args.gain <= 0:
        parser.error("--gain must be finite and > 0")
    if args.top < 1:
        parser.error("--top must be >= 1")
    rep = analyze_paths_kinetics(args.paths, seed=_typed_id(args.seed), gain=args.gain, top_k=args.top)
    if rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if args.seed.strip() and not rep.get("seed_matched", True):
        print(f"error: seed {args.seed.strip()!r} did not match any analyzed symbol", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_kinetics_report(rep))
    return 0


def _stoich_main(argv: Sequence[str] | None = None) -> int:
    from prism.stoich import analyze_paths_stoich, format_stoich_report

    parser = argparse.ArgumentParser(
        prog="prism stoich",
        description="Exact Rational Stoichiometry: Q-nullspace conserved moieties, flux cycles, and acquire/release resource balance.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    for raw_p in args.paths:
        if not Path(on_disk(raw_p)).exists():
            parser.error(f"path not found: {raw_p}")
    rep = analyze_paths_stoich(args.paths)
    if rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if rep.get("parse_errors"):
        print(f"error: failed to parse input path(s): {', '.join(rep['parse_errors'])}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_stoich_report(rep))
    return 0


def _psycho_main(argv: Sequence[str] | None = None) -> int:
    from prism.psycho import analyze_paths_psycho, format_psycho_report

    parser = argparse.ArgumentParser(
        prog="prism psycho",
        description="Psychoacoustic Masking: Bark-band SMR masking, LUFS-style loudness/crest factor, and Fisher-Rao budget fidelity.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--budget", type=int, default=4000, help="Token budget for psychoacoustic allocation (>= 1).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.budget < 1:
        parser.error("--budget must be >= 1")
    for raw_p in args.paths:
        if not Path(on_disk(raw_p)).exists():
            parser.error(f"path not found: {raw_p}")
    rep = analyze_paths_psycho(args.paths, budget_tokens=args.budget)
    if rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_psycho_report(rep))
    return 0


def _field_main(argv: Sequence[str] | None = None) -> int:
    from prism.resonance import analyze_paths_resonance, format_resonance_report

    parser = argparse.ArgumentParser(
        prog="prism field",
        description="Unified Resonance Field: fuse all six scientific axes into a coherence Gram matrix, Jacobi eigen-coherence, and Kuramoto coupled hotspots.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--top-k", type=int, default=12, help="Number of coupled hotspots to report (>= 1).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    for raw_p in args.paths:
        if not Path(on_disk(raw_p)).exists():
            parser.error(f"path not found: {raw_p}")
    rep = analyze_paths_resonance(args.paths, top_k=args.top_k)
    if rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if rep.get("field_errors"):
        err_s = ", ".join(f"{k}={v}" for k, v in sorted(rep["field_errors"].items()))
        print(f"error: resonance field analyzer failure(s): {err_s}", file=sys.stderr)
        if args.json:
            print(json.dumps(rep, indent=2, allow_nan=False))
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_resonance_report(rep))
    return 0


def _fluor_main(argv: Sequence[str] | None = None) -> int:
    from prism.fluor import analyze_paths_fluor, format_fluor_report

    parser = argparse.ArgumentParser(
        prog="prism fluor",
        description="Protein Fluorescence Tagging & Cytometry: epitope fluorophore tagging, FRET coupling, spillover NNLS unmixing, and protein-fold identification.",
    )
    parser.add_argument("paths", nargs="+", help="Source files or directories to analyze.")
    parser.add_argument("--laser", type=str, default="all", help="Laser preset name or excitation wavelength in nm (default: all).")
    parser.add_argument("--r0", type=float, default=12.0, help="Forster radius R0 in source lines (> 0).")
    parser.add_argument("--top-k", type=int, default=12, help="Number of tagged hotspots to report (>= 1).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not math.isfinite(args.r0) or args.r0 <= 0.0:
        parser.error("--r0 must be a finite number > 0")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    for raw_p in args.paths:
        if not Path(on_disk(raw_p)).exists():
            parser.error(f"path not found: {raw_p}")
    try:
        rep = analyze_paths_fluor(args.paths, laser=args.laser, forster_radius=args.r0, top_k=args.top_k)
    except ValueError as exc:
        parser.error(str(exc))
    if rep.get("unreadable_paths"):
        print(f"error: unreadable input path(s): {', '.join(rep['unreadable_paths'])}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, allow_nan=False))
    else:
        print(format_fluor_report(rep))
    return 0


_FURNACE_DEFAULT_ITEMS: tuple[int, ...] = (9, 2, 14, 7, 1, 12, 5, 16, 3, 11, 8, 15, 4, 10, 6, 13)


def _furnace_main(argv: Sequence[str] | None = None, default_mode: str = "ratchet") -> int:
    from prism import furnace as fz

    parser = argparse.ArgumentParser(
        prog="prism furnace",
        description="Acoustic-Focused Thermodynamic Contention Furnace: Gor'kov acoustic focusing, Feynman-Smoluchowski ratchet sort, Pfann zone refining, Wien radiation telemetry, and Gibbs quench.",
    )
    parser.add_argument("paths", nargs="*", help="Optional source files or directories for Gor'kov acoustic focusing or prime-lobe expansion.")
    parser.add_argument("--mode", choices=("ratchet", "zone-refine", "vm", "bench", "acousto", "lobe"), default=None, help=f"Furnace mode (default: {default_mode}).")
    parser.add_argument("--seed", action="append", default=None, help="Seed event_id(s) for --mode lobe expansion (repeatable or comma-separated).")
    parser.add_argument("--knob", type=float, default=0.5, help="Space/time lobe knob in [0.0, 1.0] (0=min cover/max negative space, 0.5=balanced Aufbau, 1=max fission).")
    parser.add_argument("--budget", type=int, default=2400, help="Delta token budget for --mode lobe (>= 0).")
    parser.add_argument("--max-hops", type=int, default=2, help="Max Roche lobe shell hops for --mode lobe (0..6).")
    parser.add_argument("--include-callers", action="store_true", help="Include incoming stiff caller seams in --mode lobe.")
    parser.add_argument("--resonance", action="store_true", help="Include cross-file rare-prime chord resonance twins in --mode lobe.")
    parser.add_argument("--bench", action="store_true", help="Benchmark ratchet & zone-refine against cold-gather baseline transport.")
    parser.add_argument("--program", type=str, default=None, help="Inline Furnace DSL program source.")
    parser.add_argument("--program-file", type=str, default=None, help="Path to a Furnace DSL program file.")
    parser.add_argument("--items", type=str, default=None, help="Comma/space-separated finite numbers (default: deterministic 16-int tape).")
    parser.add_argument("--direction", choices=("asc", "desc"), default="asc", help="Sort direction (default: asc).")
    parser.add_argument("--zone-width", type=int, default=4, help="Pfann molten zone width (>= 2).")
    parser.add_argument("--pulses", type=int, default=5, help="CLASH/ratchet pulses (>= 1 for sort/bench, >= 0 for VM).")
    parser.add_argument("--steps", type=int, default=8, help="CLASH contention steps (>= 1).")
    parser.add_argument("--quench-rate", type=float, default=0.5, help="Gibbs quench rate in (0, 1].")
    parser.add_argument("--max-steps", type=int, default=2048, help="VM fuel limit (>= 1).")
    parser.add_argument("--sizes", type=str, default="16,32,64", help="Comma-separated benchmark sizes (default: 16,32,64).")
    parser.add_argument("--freq-mode", type=str, default="fundamental", help="Standing-wave mode (fundamental, mN, or frequency like 40khz).")
    parser.add_argument("--task", type=str, default="", help="Task text steering Lambdaphone acoustic focus.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.zone_width < 2:
        parser.error("--zone-width must be >= 2")
    if args.pulses < 0:
        parser.error("--pulses must be >= 0")
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if not math.isfinite(args.quench_rate) or not (0.0 < args.quench_rate <= 1.0):
        parser.error("--quench-rate must be a finite number in (0, 1]")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")

    explicit_mode = args.mode
    mode = explicit_mode or default_mode

    if args.program is not None and args.program_file is not None:
        parser.error("--program and --program-file are mutually exclusive")
    if args.paths and (args.program is not None or args.program_file is not None or args.bench or args.items is not None):
        parser.error("positional source paths cannot be combined with --program, --program-file, --bench, or --items")
    if mode == "vm" and args.program is None and args.program_file is None:
        parser.error("--mode vm requires --program or --program-file")

    parsed_seeds: list[str] = []
    if args.seed is not None:
        for raw_s in args.seed:
            for piece in raw_s.split(","):
                piece = _typed_id(piece)
                if piece:
                    parsed_seeds.append(piece)
        if not parsed_seeds:
            parser.error("--seed must provide at least one non-empty event_id")
    if parsed_seeds and explicit_mode is not None and explicit_mode != "lobe":
        parser.error(f"--seed cannot be combined with --mode {explicit_mode}")
    if mode == "lobe" and not parsed_seeds:
        parser.error("--mode lobe requires at least one --seed <event_id>")
    if parsed_seeds and (args.program is not None or args.program_file is not None or args.bench or args.items is not None):
        parser.error("--seed cannot be combined with --program, --program-file, --bench, or --items")

    run_lobe = (mode == "lobe") or bool(parsed_seeds)
    if run_lobe:
        if not math.isfinite(args.knob) or not (0.0 <= args.knob <= 1.0):
            parser.error("--knob must be a finite number in [0.0, 1.0]")
        if args.budget < 0 or args.budget > 1_000_000:
            parser.error("--budget must be in [0, 1000000]")
        if args.max_hops < 0 or args.max_hops > 6:
            parser.error("--max-hops must be in [0, 6]")

    def _emit(rep: Any) -> int:
        if args.json:
            payload = rep if isinstance(rep, Mapping) else rep.to_dict()
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            print(fz.format_furnace_report(rep))
        return 0

    try:
        if run_lobe:
            paths = list(args.paths) or ["."]
            for raw_p in paths:
                if not Path(on_disk(raw_p)).exists():
                    parser.error(f"path not found: {raw_p}")
            rep_l = fz.analyze_paths_lobe(
                paths,
                parsed_seeds,
                delta_budget_tokens=args.budget,
                knob=args.knob,
                max_hops=args.max_hops,
                task=args.task,
                include_callers=args.include_callers,
                include_resonance=args.resonance,
            )
            if rep_l.get("unreadable_paths"):
                print(f"error: unreadable input path(s): {', '.join(rep_l['unreadable_paths'])}", file=sys.stderr)
                return 1
            if rep_l.get("report") is None:
                print("error: no supported source files found for lobe expansion", file=sys.stderr)
                return 1
            missing = rep_l["report"].get("missing_seed_ids") or []
            if missing:
                print(f"warning: unresolved seed_id(s): {', '.join(missing)}", file=sys.stderr)
            return _emit(rep_l)

        if args.paths or (mode == "acousto" and args.program is None and args.program_file is None and not args.bench and args.items is None):
            paths = list(args.paths) or ["."]
            for raw_p in paths:
                if not Path(on_disk(raw_p)).exists():
                    parser.error(f"path not found: {raw_p}")
            rep_a = fz.analyze_paths_focus(paths, freq_mode=args.freq_mode, task=args.task)
            if rep_a.get("unreadable_paths"):
                print(f"error: unreadable input path(s): {', '.join(rep_a['unreadable_paths'])}", file=sys.stderr)
                return 1
            return _emit(rep_a)

        items: list[int | float] = list(_FURNACE_DEFAULT_ITEMS)
        if args.items is not None:
            items = []
            for tok in args.items.replace(",", " ").split():
                try:
                    val: int | float = int(tok)
                except ValueError:
                    try:
                        val = float(tok)
                    except ValueError:
                        parser.error(f"--items: non-numeric value {tok!r}")
                    if not math.isfinite(val):
                        parser.error(f"--items: non-finite value {tok!r}")
                items.append(val)

        if args.program is not None or args.program_file is not None:
            source = args.program
            if args.program_file is not None:
                from prism._safe_io import safe_read_regular_file

                text, _, err = safe_read_regular_file(Path(args.program_file), follow_symlink=True)
                if text is None:
                    print(f"error: cannot read program file {args.program_file}: {err or 'not a regular file'}", file=sys.stderr)
                    return 1
                source = text
            return _emit(fz.run_furnace(source or "", items, max_steps=args.max_steps, direction=args.direction, task=args.task))

        if args.bench or mode == "bench":
            sizes: list[int] = []
            for tok in args.sizes.replace(",", " ").split():
                try:
                    sizes.append(int(tok))
                except ValueError:
                    parser.error(f"--sizes: non-integer value {tok!r}")
            if not sizes:
                parser.error("--sizes must list at least one size")
            return _emit(
                fz.benchmark_contention_sort(
                    items if args.items is not None else None,
                    sizes=sizes,
                    direction=args.direction,
                    zone_width=args.zone_width,
                    pulses=args.pulses,
                    steps=args.steps,
                    quench_rate=args.quench_rate,
                    max_steps=args.max_steps,
                )
            )

        common: dict[str, Any] = {
            "direction": args.direction,
            "pulses": args.pulses,
            "steps": args.steps,
            "quench_rate": args.quench_rate,
            "freq_mode": args.freq_mode,
            "max_steps": args.max_steps,
        }
        if mode == "zone-refine":
            return _emit(fz.run_zone_refine_sort(items, zone_width=args.zone_width, **common))
        return _emit(fz.run_ratchet_sort(items, **common))
    except ValueError as exc:
        parser.error(str(exc))
    return 2


def _primes_main(argv: Sequence[str] | None = None) -> int:
    from prism import primes as pr

    parser = argparse.ArgumentParser(
        prog="prism primes",
        description=(
            "Density-Paged Suspect Prime Engine & Periodic Atomic Table Compression: "
            "map standalone indivisible concepts to 2-byte density-paged primes P=(D<<8)|L "
            "and IUPAC Periodic Table elements (D=0 -> H..Xe, 54 primes) while compressing "
            "composites into unlabeled prime products & formulas."
        ),
    )
    parser.add_argument("paths", nargs="*", help="Source files or directories to compress into a Periodic Prime Table.")
    parser.add_argument("--mode", choices=("jump", "pack"), default="jump", help="Density allocation mode: jump (mass octaves) or pack (tight 8-bit first).")
    parser.add_argument("--no-condense", action="store_true", help="Disable automatic higher-density condensation of reused composite hubs.")
    parser.add_argument("--equations", type=str, default=None, help="Semicolon-separated equations or standalone concepts (e.g. 'F=m*a; E=m*c^2; W=F*d').")
    parser.add_argument("--top", type=int, default=24, help="Max Suspect Primes to display in text report (>= 0).")
    parser.add_argument("--composites", type=int, default=12, help="Max unlabeled composites to sample in text report (>= 0).")
    parser.add_argument("--legend", action="store_true", help="Print only the compact standalone Prime Legend + unlabeled composite stream.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.top < 0:
        parser.error("--top must be >= 0")
    if args.composites < 0:
        parser.error("--composites must be >= 0")
    if args.equations is not None and args.paths:
        parser.error("positional source paths cannot be combined with --equations")

    try:
        if args.equations is not None:
            eq_items = [s.strip() for s in args.equations.split(";") if s.strip()]
            if not eq_items:
                parser.error("--equations must contain at least one equation or concept")
            concepts = pr.extract_equation_concepts(eq_items)
            table = pr.build_periodic_prime_table(
                concepts,
                density_mode=args.mode,
                auto_condense=not args.no_condense,
            )
        else:
            paths = list(args.paths) or ["."]
            for raw_p in paths:
                if not Path(on_disk(raw_p)).exists():
                    parser.error(f"path not found: {raw_p}")
            table = pr.analyze_paths_primes(
                paths,
                density_mode=args.mode,
                auto_condense=not args.no_condense,
            )
            if table.unreadable_paths:
                print(f"error: unreadable input path(s): {', '.join(table.unreadable_paths)}", file=sys.stderr)
                return 1
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    if args.json:
        print(json.dumps(table.to_dict(), indent=2, allow_nan=False))
    elif args.legend:
        print(table.render_compact_legend())
        if table.composites:
            print("---")
            print(table.render_composite_stream(use_formula=True))
    else:
        print(pr.format_prime_report(table, top_n=args.top, show_composites=args.composites))
    return 0


def _print_help() -> None:
    print(
        "Prism — Zero-dependency code skeletonizer, <1k-token MCP server, and codebase/LLM X-Ray.\n\n"
        "Commands:\n"
        "  prism xray [path]        Run 60-second compression, cycle, hub, and scar X-Ray (alias: audit)\n"
        "  prism focus [repo]       Rank top-K files for a task via N-Lambdaphone (BM25 + graph + sibling + git)\n"
        "  prism phase-delta <path> Audit Name-vs-Prime Phase Delta (lying/drifted names vs blind body; alias: drift)\n"
        "  prism chem <paths>       2D Function Physics/Chemistry (Compute Atoms x Invariants + 3D binary Platonic geometry)\n"
        "  prism topo <paths>       Harmonic Topology (Betti, cut-sets, Cheeger, waveguide, group delay; alias: harmonics)\n"
        "  prism thermo <paths>     Info Thermodynamics (entropy, JS/MI, rate-distortion, Gibbs, Landauer; alias: entropy, gibbs)\n"
        "  prism isomers <paths>    Structural Isomers (1-WL gauge clones, isomer families, chiral order; alias: symmetry, clones)\n"
        "  prism kinetics <paths>   Reaction Kinetics (catalysts, bottlenecks, containment, BIBO impulse; alias: blast, impulse)\n"
        "  prism stoich <paths>     Exact Stoichiometry (Q-nullspace conservation, acquire/release balance; alias: balance, conserve)\n"
        "  prism psycho <paths>     Psychoacoustic Masking (Bark SMR masking, crest factor/LRA, Fisher-Rao budget; alias: masking, lufs)\n"
        "  prism field <paths>      Unified Resonance Field (Jacobi eigen-coherence, Kuramoto coupled hotspots; alias: resonance, unified)\n"
        "  prism fluor <paths>      Fluorescence Tagging & Cytometry (FRET, spillover NNLS unmix, protein fold; alias: tag, stain, cytometry)\n"
        "  prism furnace [paths]    Contention Furnace (Gor'kov focus, prime-lobe expand, ratchet/zone-refine; alias: ratchet, anneal, acousto, lobe)\n"
        "  prism primes [paths]     Density-Paged Suspect Primes & Periodic Atomic Table compression (alias: periodic, atoms, suspect)\n"
        "  prism timelapse [repo]   Trace causal git-blame + AST + Prism spectrum lifetime of security fixes\n"
        "  prism fingerprint <cmd>  Auditable PDN/1 driver language, audit verify & agent fingerprints (alias: driver)\n"
        "  prism skeleton <paths>   Print a compact, lossless token skeleton (--task '...', --blind, --flat, --radiation)\n"
        "  prism mcp [--root PATH]  Launch the <1k-token 7-tool stdio MCP server (--audit-log PATH)\n"
        "  prism mcp-config         Print copy-paste MCP config for Claude Code / Cursor / VS Code / Antigravity\n"
        "  prism spl refactor       Freeze tests and verify a product-only branch in SPL\n"
        "  prism log                Compress noisy pytest/compiler/diff logs 10-40x keeping errors\n"
        "  prism narrative <paths>  Opt-in prose/literature spectroscopy (subtext delta, Laplacian hubs, chords)\n"
        "  prism hub                Launch local agent brokerage & Control Deck\n\n"
        "Shortcut: `prism <file_or_dir> [--task '...'] [--blind]` runs `skeleton` directly."
    )


@ends_quietly
def main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("-h", "--help", "help"):
        _print_help()
        return 0
    if raw[0] in ("-V", "--version"):
        from prism.mcp_server import SERVER_VERSION  # the package itself imports this file, so this would be a cycle

        print(f"prism {SERVER_VERSION}")
        return 0

    cmd, rest = raw[0], raw[1:]
    if cmd in ("xray", "audit"):
        return xray_main(rest)
    if cmd == "focus":
        return _focus_main(rest)
    if cmd in ("phase-delta", "drift"):
        return _phase_delta_main(rest)
    if cmd in ("chem", "chemistry"):
        return _chem_main(rest)
    if cmd in ("topo", "topology", "harmonics"):
        return _topology_main(rest)
    if cmd in ("thermo", "entropy", "gibbs"):
        return _thermo_main(rest)
    if cmd in ("isomers", "symmetry", "clones"):
        return _isomers_main(rest)
    if cmd in ("kinetics", "blast", "impulse"):
        return _kinetics_main(rest)
    if cmd in ("stoich", "balance", "conserve"):
        return _stoich_main(rest)
    if cmd in ("psycho", "masking", "lufs"):
        return _psycho_main(rest)
    if cmd in ("field", "resonance", "unified"):
        return _field_main(rest)
    if cmd in ("fluor", "tag", "stain", "cytometry"):
        return _fluor_main(rest)
    if cmd in ("furnace", "ratchet", "anneal", "acousto", "lobe"):
        mode = {"acousto": "acousto", "anneal": "zone-refine", "lobe": "lobe"}.get(cmd, "ratchet")
        return _furnace_main(rest, default_mode=mode)
    if cmd in ("primes", "periodic", "atoms", "suspect"):
        return _primes_main(rest)
    if cmd == "timelapse":
        return _timelapse_main(rest)
    if cmd in ("fingerprint", "driver"):
        return _fingerprint_main(rest)
    if cmd == "mcp-config":
        return _mcp_config_main(rest)
    if cmd == "spl":
        from prism.spl_refactor import main as spl_main
        return spl_main(rest)
    if cmd == "skeleton":
        from prism.skeleton import main as skel_main
        return int(skel_main(rest) or 0)
    if cmd == "mcp":
        from prism.mcp_server import main as mcp_main
        return int(mcp_main(rest) or 0)
    if cmd == "log":
        from prism.log_filter import main as log_main
        return int(log_main(rest) or 0)
    if cmd == "narrative":
        return _narrative_main(rest)
    if cmd == "hub":
        from prism.hub import main as hub_main
        return int(hub_main(rest) or 0)

    # Backward-compatible shortcut: `python -m prism src/ --task "..."`
    from prism.skeleton import main as skel_main
    return int(skel_main(raw) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

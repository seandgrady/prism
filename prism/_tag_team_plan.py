"""Spatial Ambisonics/VBAP target sharding, IMD isolation, and brief rendering for ``prism.tag_team``."""
from __future__ import annotations

from dataclasses import replace
import datetime
import hashlib
import json
import os
from pathlib import Path
import secrets
from typing import Any, Mapping, Sequence

from prism._safe_io import on_disk, real_path, text_of, walk_folders
from prism._tag_team_runners import TagTeamPlan, TagTeamWorkerPlan
from prism.dsp_fx import ambisonic_bformat_encode, build_repo_ir, measure_imd_crosstalk
from prism.lambdaphone import build_git_cochange, focus_lambdaphones
from prism.lang_registry import PROGRAM_SUFFIXES
from prism.mcp_server import PrismMCPServer
from prism.security_gate import SecurityError, _matches_deny_list
from prism.skeleton import estimate_tokens

__all__ = [
    "_CODE_EXTS",
    "_EXACT_TARGET_NAMES",
    "_SKIP_DIR_NAMES",
    "_ROLE_SPECS",
    "_is_eligible_target_name",
    "_norm_rel_path",
    "discover_target_paths",
    "render_worker_brief",
    "plan_tag_team",
    "plan_swarm",
    "_format_plan_table",
]

_CODE_EXTS: frozenset[str] = PROGRAM_SUFFIXES | frozenset(
    {
        ".md", ".ld", ".lds", ".mk", ".kconfig", ".config",
        ".dts", ".dtsi", ".dtso", ".nix", ".bb", ".bbclass", ".spec",
        ".ebuild", ".patch", ".diff", ".yaml", ".yml", ".toml", ".json",
    }
)
_EXACT_TARGET_NAMES: frozenset[str] = frozenset(
    {
        "Makefile", "GNUmakefile", "makefile", "Kbuild",
        "Kconfig", "Config.in", "defconfig", ".config",
        "PKGBUILD", "APKBUILD", "Dockerfile", "Containerfile",
    }
)


def _is_eligible_target_name(filename: str) -> bool:
    low = filename.lower()
    if filename in _EXACT_TARGET_NAMES or low in (".config", "defconfig"):
        return True
    if filename.startswith("Kconfig.") or low.endswith(("_defconfig", "-defconfig")) or low.startswith("config-"):
        return True
    return Path(filename).suffix.lower() in _CODE_EXTS
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", "node_modules", ".venv", "venv", "dist", "build",
        ".prism_swarm", ".prism_tag_team", ".prism_hub", ".claude",
    }
)

def _norm_rel_path(path: str) -> str:
    """Normalize a repo-relative path without stripping leading dots from dotfiles (e.g. `.config/x`)."""
    s = str(path).replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s

_ROLE_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("core-domain", "+X(front-focus)+0Z(domain)", 0.0, 0.0),
    ("contracts-tests", "+X(front-focus)++Z(contracts/tests)", 0.0, 45.0),
    ("ffi-native", "+X(front-focus)+-Z(ffi/native)", 0.0, -45.0),
    ("parity-siblings", "Y(lateral-diff)+0Z(domain)", 60.0, 0.0),
)


def discover_target_paths(
    root: str | Path,
    raw_targets: Sequence[str],
    *,
    max_files: int = 20,
) -> list[str]:
    """Safely expand files or directories within `root` respecting Blue-Team deny-list and file cap."""
    real_root = str(real_path(os.path.expanduser(str(root))))
    if not os.path.isdir(on_disk(real_root)):
        raise ValueError(f"Root directory does not exist: {root!r}")

    found: list[str] = []
    seen: set[str] = set()

    def _add_file(real_f: str) -> None:
        if len(found) >= max_files:
            return
        try:
            if os.path.commonpath([real_f, real_root]) != real_root:
                raise SecurityError(f"Access denied: path escapes root: {real_f!r}")
        except ValueError as exc:
            raise SecurityError(f"Access denied: path escapes root: {real_f!r}") from exc
        if _matches_deny_list(real_f):
            return
        if not os.path.isfile(on_disk(real_f)):
            return
        rel = os.path.relpath(real_f, real_root).replace("\\", "/")
        if rel not in seen:
            seen.add(rel)
            found.append(rel)

    for raw in raw_targets:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        cand = cleaned if os.path.isabs(cleaned) else os.path.join(real_root, cleaned)
        real_c = str(real_path(cand))
        try:
            if os.path.commonpath([real_c, real_root]) != real_root:
                raise SecurityError(f"Access denied: path escapes root: {cleaned!r}")
        except ValueError as exc:
            raise SecurityError(f"Access denied: path escapes root: {cleaned!r}") from exc
        if _matches_deny_list(real_c):
            raise SecurityError(f"Access denied: path matches security deny-list: {cleaned!r}")

        if os.path.isfile(on_disk(real_c)):
            _add_file(real_c)
        elif os.path.isdir(on_disk(real_c)):
            for dirpath, dirnames, filenames in walk_folders(real_c):
                if len(found) >= max_files:
                    break
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES and not d.startswith("."))
                for fn in sorted(filenames):
                    if len(found) >= max_files:
                        break
                    if not _is_eligible_target_name(fn):
                        continue
                    real_fn = str(real_path(os.path.join(dirpath, fn)))
                    try:
                        if os.path.commonpath([real_fn, real_root]) != real_root:
                            continue
                    except ValueError:
                        continue
                    _add_file(real_fn)
        else:
            raise FileNotFoundError(f"Target path not found within root: {cleaned!r}")

    if not found:
        raise ValueError("No eligible source files discovered in target paths.")
    return found


def _classify_file_axis(ring_entry: Mapping[str, Any], path: str) -> str:
    """Assign a file's primary spatial axis from its Ch. 9 B-Format (X, Y, Z) vector."""
    low = Path(path).name.lower()
    if low.startswith("test_") or low.endswith("_test.py") or "/tests/" in f"/{path.lower()}":
        return "contracts-tests"
    if low.startswith("_native") or low.endswith((".c", ".cc", ".cpp", ".h", ".hpp")):
        return "ffi-native"
    w = max(1e-6, float(ring_entry.get("W", 1.0)))
    z_norm = float(ring_entry.get("Z", 0.0)) / w
    if z_norm >= 0.35:
        return "contracts-tests"
    if z_norm <= -0.35:
        return "ffi-native"
    return "core-domain"


def render_worker_brief(
    worker_id: str,
    role: str,
    stage: int,
    depends_on: Sequence[str],
    owned_paths: Sequence[str],
    task: str,
    repo_ir_prompt: str,
    packet_text: str,
    *,
    max_rounds: int = 2,
    imd_note: str = "",
) -> str:
    """Build a shared-first (`__constant` KV-cache-warm) stateless kernel Tag-Team brief.

    Places the immutable shared task/MCP/repo-IR prefix FIRST (identical across sibling
    workers so prompt caching hits on byte 0 — OpenGL `GL_MAP_PERSISTENT_BIT` / OpenCL
    `__constant`), followed by the worker-specific kernel arguments (`CL_MEM_WRITE_ONLY`
    slice + `CL_MEM_HOST_NO_ACCESS` raw-log rule).
    """
    dep_line = f" | depends_on={','.join(depends_on)}" if depends_on else ""
    owned_s = ", ".join(p.replace("\r", "\\r").replace("\n", "\\n") for p in owned_paths)
    imd_line = f"\n# IMD GUARD: {imd_note}" if imd_note else ""
    return (
        f"# PRISM TAG-TEAM SHARED PREFIX (__constant | CL_MEM_READ_ONLY)\n"
        f"# TASK: {task}\n"
        f"# PRISM-MCP: use mcp__prism__prism_hydrate / prism_packet / prism_log before raw reads | max_rounds={max_rounds}\n"
        f"# MEMORY TIER (CL_MEM_HOST_NO_ACCESS): keep verbose test/compiler logs worker-local; return compact handoff only\n"
        f"{repo_ir_prompt}\n\n"
        f"# WORKER KERNEL ARGS | id={worker_id} | role={role} | stage={stage}{dep_line}\n"
        f"# OWNED FILES (exclusive write scope): {owned_s}{imd_line}\n\n"
        f"{packet_text.rstrip()}\n\n"
        f"# TAG-TEAM HANDOFF (report ONCE when landed/held/stuck):\n"
        f"# return: branch, head_sha, diff_stat, oracle_cmd+exit, unchecked, verdict(HOLDS|FAULT)\n"
    )


def _select_tag_team_files(
    real_root: str,
    targets: Sequence[str],
    task: str,
    *,
    max_files: int,
    focus: bool | None = None,
    focus_scan_limit: int = 600,
) -> tuple[list[str], dict[str, Any]]:
    """Discover target files and focus large directories via N-Lambdaphone when appropriate."""
    has_dir = False
    explicit_rels: list[str] = []
    for raw in targets:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        cand = cleaned if os.path.isabs(cleaned) else os.path.join(real_root, cleaned)
        real_c = str(real_path(cand))
        if os.path.isdir(on_disk(real_c)):
            has_dir = True
        elif os.path.isfile(on_disk(real_c)):
            try:
                if os.path.commonpath([real_c, real_root]) == real_root:
                    explicit_rels.append(os.path.relpath(real_c, real_root).replace("\\", "/"))
            except ValueError:
                pass

    if focus is False or (focus is None and not has_dir):
        return discover_target_paths(real_root, targets, max_files=max_files), {}

    scan_cap = max(max_files, focus_scan_limit)
    candidates = discover_target_paths(real_root, targets, max_files=scan_cap)
    if focus is None and len(candidates) <= max_files:
        return candidates, {}

    rel_sources: dict[str, str] = {}
    total_bytes = 0
    max_scan_bytes = 16_000_000
    for rel in candidates:
        if total_bytes >= max_scan_bytes:
            break
        fp = os.path.join(real_root, rel)
        try:
            with open(on_disk(fp), "rb") as fh:
                raw_b = fh.read(min(1_048_576, max_scan_bytes - total_bytes))
            text = text_of(raw_b)
            if text is None:
                continue
            total_bytes += len(raw_b)
            rel_sources[rel] = text
        except OSError:
            continue

    if not rel_sources:
        return candidates[:max_files], {}

    cochange = build_git_cochange(
        Path(real_root),
        max_commits=120,
        allowed_paths=frozenset(rel_sources.keys()),
    )
    focus_res = focus_lambdaphones(task.strip(), rel_sources, cochange=cochange, top_k=max_files)

    selected: list[str] = []
    seen: set[str] = set()
    if has_dir and focus is None:
        for rel in explicit_rels:
            if rel in rel_sources and rel not in seen:
                seen.add(rel)
                selected.append(rel)
    for hit in focus_res.hits:
        if len(selected) >= max_files:
            break
        if hit.path not in seen:
            seen.add(hit.path)
            selected.append(hit.path)

    fallback_reason: str | None = None
    if not selected:
        fallback_reason = "no_lexical_hits"
        selected = candidates[:max_files]

    meta: dict[str, Any] = {
        "active": True,
        "scanned_files": len(rel_sources),
        "selected_files": len(selected),
        "top_k": max_files,
        "channels": list(focus_res.active_channels),
        "cochange_commits": focus_res.cochange_commits_scanned,
        "hits": [
            {"path": h.path, "score": round(h.score, 4), "channels": {k: round(v, 3) for k, v in h.channel_scores.items()}}
            for h in focus_res.hits[:12]
        ],
    }
    if focus_res.cochange_error:
        meta["cochange_error"] = focus_res.cochange_error
    if fallback_reason:
        meta["fallback"] = fallback_reason
    return selected, meta


def plan_tag_team(
    root: str | Path,
    targets: Sequence[str],
    task: str,
    *,
    workers: int = 3,
    budget_per_worker: int = 1_600,
    max_rounds: int = 2,
    max_files: int = 20,
    focus: bool | None = None,
    focus_scan_limit: int = 600,
) -> TagTeamPlan:
    """Spatially partition target files into orthogonal, IMD-isolated Tag-Team shards."""
    if not task or not task.strip():
        raise ValueError("'task' must be a non-empty string.")
    if workers < 1 or workers > 8:
        raise ValueError("'workers' must be between 1 and 8.")
    if budget_per_worker < 256 or budget_per_worker > 16_000:
        raise ValueError("'budget_per_worker' must be between 256 and 16,000.")

    real_root = str(real_path(os.path.expanduser(str(root))))
    files, lambdaphone_focus = _select_tag_team_files(
        real_root,
        targets,
        task,
        max_files=max_files,
        focus=focus,
        focus_scan_limit=focus_scan_limit,
    )
    srv = PrismMCPServer(allowed_roots=[real_root])
    (
        canon_files,
        event_labels,
        sources_by_canonical,
        sources_by_ev,
        events_by_canonical,
        all_events,
        _,
    ) = srv._load_paths_detailed(files)

    ev_by_ev_lbl = {event_labels[lbl]: events_by_canonical[lbl] for lbl in canon_files}
    ev_to_canon = {event_labels[lbl]: lbl for lbl in canon_files}

    # Step 1: Global Ch. 9 Ambisonics B-Format + 3D VBAP + Ch. 11 Norris-Eyring Repo IR
    repo_ir = build_repo_ir(sources_by_ev, ev_by_ev_lbl)
    global_amb = ambisonic_bformat_encode(
        sources_by_ev,
        ev_by_ev_lbl,
        task=task.strip(),
        budget_tokens=min(2_400, budget_per_worker),
    )
    bf = global_amb["bformat"]
    ring_by_ev = {r["file"]: r for r in bf["speaker_ring"]}
    vbap_power = {r["file"]: float(r["power_pct"]) for r in bf.get("vbap_triplet", ())}

    # Step 2: Initial Spatial Axis Sharding (+Z contracts/tests, -Z ffi/native, +X core-domain)
    effective_n = min(workers, len(canon_files))
    axis_buckets: dict[str, list[str]] = {"core-domain": [], "contracts-tests": [], "ffi-native": []}
    for ev_lbl in sources_by_ev:
        ax = _classify_file_axis(ring_by_ev.get(ev_lbl, {}), ev_lbl)
        axis_buckets[ax].append(ev_lbl)

    shards: list[dict[str, Any]] = []
    role_meta = {r[0]: r for r in _ROLE_SPECS}
    for role_name in ("core-domain", "contracts-tests", "ffi-native"):
        bucket = axis_buckets[role_name]
        if bucket:
            _, axis_lbl, az, el = role_meta[role_name]
            shards.append(
                {
                    "role": role_name,
                    "axis": axis_lbl,
                    "az": az,
                    "el": el,
                    "files": list(bucket),
                    "stage": 1,
                    "depends_on": [],
                }
            )

    while len(shards) > effective_n:
        shards.sort(key=lambda s: len(s["files"]))
        smallest = shards.pop(0)
        shards[0]["files"].extend(smallest["files"])

    while len(shards) < effective_n:
        splittable = [s for s in shards if len(s["files"]) >= 2]
        if not splittable:
            break
        biggest = max(splittable, key=lambda s: sum(estimate_tokens(sources_by_ev[f]) for f in s["files"]))
        ordered = sorted(biggest["files"], key=lambda f: -estimate_tokens(sources_by_ev[f]))
        left, right = ordered[0::2], ordered[1::2]
        biggest["files"] = left
        shards.append(
            {
                "role": "parity-siblings" if biggest["role"] == "core-domain" else f"{biggest['role']}-b",
                "axis": "Y(lateral-diff)+0Z(domain)",
                "az": 60.0,
                "el": biggest["el"],
                "files": right,
                "stage": 1,
                "depends_on": [],
            }
        )

    # Step 3: Ch. 7 IMD Cross-Talk Isolation Gate (Eq. 7.12-7.15)
    imd_splits = 0
    final_shards: list[dict[str, Any]] = []
    for sh in shards:
        if len(sh["files"]) >= 2:
            sh_evs = [ev for f in sh["files"] for ev in ev_by_ev_lbl[f]]
            sh_srcs = {f: sources_by_ev[f] for f in sh["files"]}
            imd = measure_imd_crosstalk(sh_evs, sh_srcs)
            if imd["severity"] == "high" and imd["non_harmonic_pairs"] and (len(final_shards) + len(shards)) < 8:
                offender_counts: dict[str, float] = {}
                for pr in imd["non_harmonic_pairs"]:
                    fa = pr["a"].split("::", 1)[0]
                    fb = pr["b"].split("::", 1)[0]
                    offender_counts[fa] = offender_counts.get(fa, 0.0) + float(pr["imd_product"])
                    offender_counts[fb] = offender_counts.get(fb, 0.0) + float(pr["imd_product"])
                worst_f = max(offender_counts, key=lambda f: offender_counts[f])
                if worst_f in sh["files"] and len(sh["files"]) >= 2:
                    sh["files"] = [f for f in sh["files"] if f != worst_f]
                    parent_idx = len(final_shards) + 1
                    parent_wid = f"w{parent_idx}-{sh['role']}"
                    sh["_preset_id"] = parent_wid
                    final_shards.append(sh)
                    final_shards.append(
                        {
                            "role": f"imd-isolated-{Path(worst_f).stem[:14]}",
                            "axis": sh["axis"],
                            "az": sh["az"],
                            "el": sh["el"],
                            "files": [worst_f],
                            "stage": 2,
                            "depends_on": [parent_wid],
                        }
                    )
                    imd_splits += 1
                    continue
        final_shards.append(sh)

    # Step 4: Compile compressed per-worker Prism Packets & verify disjoint write ownership
    seen_owned: set[str] = set()
    worker_plans: list[TagTeamWorkerPlan] = []
    raw_total = sum(estimate_tokens(t) for t in sources_by_ev.values())

    for idx, sh in enumerate(final_shards, start=1):
        wid = sh.get("_preset_id") or f"w{idx}-{sh['role']}"
        sh_files = sh["files"]
        for f in sh_files:
            assert f not in seen_owned, f"Invariant violation: overlapping write ownership on {f}"
            seen_owned.add(f)

        sh_srcs = {f: sources_by_ev[f] for f in sh_files}
        sh_evs_by_p = {f: ev_by_ev_lbl[f] for f in sh_files}
        sh_all_evs = [ev for f in sh_files for ev in ev_by_ev_lbl[f]]
        sh_raw = sum(estimate_tokens(t) for t in sh_srcs.values())
        sh_imd = measure_imd_crosstalk(sh_all_evs, sh_srcs)

        pkt_budget = max(256, budget_per_worker - repo_ir["ir_tokens"] - 96)
        if len(sh_files) >= 2:
            pkt_res = ambisonic_bformat_encode(
                sh_srcs,
                sh_evs_by_p,
                task=task.strip(),
                budget_tokens=pkt_budget,
                steer_azimuth_deg=sh["az"],
                steer_elevation_deg=sh["el"],
            )
            pkt_txt = pkt_res["packet"]
        else:
            canon_one = ev_to_canon[sh_files[0]]
            pkt_res = srv.tool_prism_packet(
                {
                    "paths": [canon_one],
                    "task": task.strip(),
                    "budget_tokens": pkt_budget,
                    "mode": "skeleton",
                }
            )
            pkt_txt = pkt_res["packet"]

        brief = render_worker_brief(
            worker_id=wid,
            role=sh["role"],
            stage=int(sh["stage"]),
            depends_on=list(sh["depends_on"]),
            owned_paths=[ev_to_canon[f] for f in sh_files],
            task=task.strip(),
            repo_ir_prompt=repo_ir["ir_prompt"],
            packet_text=pkt_txt,
            max_rounds=max_rounds,
            imd_note=sh_imd.get("warning", ""),
        )
        brief_tok = estimate_tokens(brief)
        ratio = round(sh_raw / max(1, brief_tok), 2) if sh_raw else 1.0
        saved = round(100.0 * (1.0 - brief_tok / max(1, sh_raw)), 1) if sh_raw else 0.0
        sh_power = round(sum(vbap_power.get(f, 0.0) for f in sh_files), 1)

        worker_plans.append(
            TagTeamWorkerPlan(
                worker_id=wid,
                role=sh["role"],
                axis=sh["axis"],
                stage=int(sh["stage"]),
                depends_on=list(sh["depends_on"]),
                owned_paths=[ev_to_canon[f] for f in sh_files],
                steer_azimuth_deg=float(sh["az"]),
                steer_elevation_deg=float(sh["el"]),
                vbap_power_pct=sh_power,
                raw_tokens=sh_raw,
                brief_tokens=brief_tok,
                compression_ratio=ratio,
                savings_pct=saved,
                imd_risk=float(sh_imd["imd_risk"]),
                imd_severity=str(sh_imd["severity"]),
                max_rounds=max_rounds,
                brief_text=brief,
            )
        )

    from prism.bio_primitives import compute_git_evolutionary_ms, find_fiedler_hinge_scissors
    from prism.eidophone import build_code_graph_from_sources
    from prism.harmonics import analyze_graph_topology

    hinge_info = find_fiedler_hinge_scissors(sources_by_ev, ev_by_ev_lbl, top_k=6)
    hinge_contracts = hinge_info.get("hinge_scissors", [])
    cg_evo = build_code_graph_from_sources(sources_by_ev, events_by_path=ev_by_ev_lbl)
    file_edges: dict[str, list[str]] = {ev_to_canon.get(fn, fn): [] for fn in cg_evo.nodes}
    for src_i, dst_i, _ in cg_evo.directed_edges:
        src_canon = ev_to_canon.get(cg_evo.nodes[src_i], cg_evo.nodes[src_i])
        dst_canon = ev_to_canon.get(cg_evo.nodes[dst_i], cg_evo.nodes[dst_i])
        file_edges[src_canon].append(dst_canon)
    topo = analyze_graph_topology(file_edges)
    from prism.thermo import compute_cross_language_mi, evaluate_gibbs_refactor

    gibbs = evaluate_gibbs_refactor(file_edges, {wp.worker_id: wp.owned_paths for wp in worker_plans})
    _NON_WIRE_EXTS = frozenset({".toml", ".json", ".yaml", ".yml", ".md", ".rst", ".txt", ".cfg", ".ini", ".lock"})
    canon_sources = {
        ev_to_canon.get(k, k): v
        for k, v in sources_by_ev.items()
        if Path(ev_to_canon.get(k, k)).suffix.lower() not in _NON_WIRE_EXTS
    }
    # Compute full cross-language candidate pool so same-worker pairs never starve cross-worker wire guards
    cross_mi_all = compute_cross_language_mi(
        canon_sources,
        cross_language_only=True,
        min_shared_tokens=3,
        top_k=max(32, len(canon_sources) * 4),
    )
    thermo_summary = {
        "gibbs": gibbs.to_dict(),
        "cross_language_couplings": [c.to_dict() for c in cross_mi_all[:6]],
    }

    from prism.isomers import detect_structural_isomers

    all_ev_list = [ev for evs in ev_by_ev_lbl.values() for ev in evs]
    ev_id_to_canon_path: dict[str, str] = {
        ev.event_id: ev_to_canon.get(ev.path, ev.path) for ev in all_ev_list
    }
    ev_id_to_canon_id: dict[str, str] = {}
    for ev in all_ev_list:
        cpath = ev_to_canon.get(ev.path, ev.path)
        prefix = f"{ev.path}::"
        if ev.event_id.startswith(prefix):
            ev_id_to_canon_id[ev.event_id] = cpath + "::" + ev.event_id[len(prefix) :]
        else:
            ev_id_to_canon_id[ev.event_id] = ev.event_id

    try:
        iso_rep = detect_structural_isomers(all_ev_list, sources_by_ev, min_ops=6, top_k=None)
    except Exception:
        iso_rep = None

    if iso_rep is not None:
        clone_groups_raw = [
            (
                group,
                [(m, ev_id_to_canon_id.get(m, m), ev_id_to_canon_path.get(m, m.rsplit("::", 1)[0])) for m in group.members],
            )
            for group in iso_rep.gauge_clone_groups
        ]
        clone_groups = [
            {**group.to_dict(), "members": [cid for _, cid, _ in mem_info]}
            for group, mem_info in clone_groups_raw
        ]
        inversions = [
            {
                **inv.to_dict(),
                "event_id": ev_id_to_canon_id.get(inv.event_id, inv.event_id),
                "path": ev_to_canon.get(inv.path, inv.path),
            }
            for inv in iso_rep.chiral_inversions
        ]
        isomers_summary = {
            "clone_group_count": iso_rep.clone_group_count,
            "clone_member_count": iso_rep.clone_member_count,
            "isomer_group_count": iso_rep.isomer_group_count,
            "chiral_inversion_count": iso_rep.chiral_inversion_count,
            "gauge_clone_groups": clone_groups[:6],
            "chiral_inversions": inversions[:6],
        }
    else:
        clone_groups_raw = []
        inversions = []
        isomers_summary = {
            "clone_group_count": 0,
            "clone_member_count": 0,
            "isomer_group_count": 0,
            "chiral_inversion_count": 0,
            "gauge_clone_groups": [],
            "chiral_inversions": [],
        }

    from prism.kinetics import analyze_catalysis_and_bottlenecks, compute_impulse_response

    kinetics_summary: dict[str, Any] = {
        "catalysts": [],
        "bottlenecks": [],
        "top_catalyst_betweenness": 0.0,
        "max_saturation": 0.0,
        "impulse": None,
    }
    catalyst_guards: dict[str, str] = {}
    try:
        # Keep the full ranking for worker guards, even when the manifest is capped.
        kin_rep = analyze_catalysis_and_bottlenecks(file_edges, top_k=len(file_edges) or 1)
        catalyst_guards = {
            c.node: f"CATALYST_HUB(betw={c.betweenness:.2f}): {c.node}"
            for c in kin_rep.catalysts
            if c.role in ("CATALYST", "CATALYST_BOTTLENECK")
        }
        top_cat_seed = next(
            (c.node for c in kin_rep.catalysts if c.role in ("CATALYST", "CATALYST_BOTTLENECK")),
            None,
        )
        imp_dict: dict[str, Any] | None = None
        if top_cat_seed is not None:
            try:
                imp_rep = compute_impulse_response(
                    file_edges, [top_cat_seed], gain=0.85, steps=24, top_k=6
                )
                imp_dict = imp_rep.to_dict()
            except Exception:
                imp_dict = None
        kinetics_summary = {
            "catalysts": [c.to_dict() for c in kin_rep.catalysts[:6]],
            "bottlenecks": [b.to_dict() for b in kin_rep.bottlenecks[:6]],
            "top_catalyst_betweenness": kin_rep.top_catalyst_betweenness,
            "max_saturation": kin_rep.max_saturation,
            "impulse": imp_dict,
        }
    except Exception:
        pass

    stoich_summary: dict[str, Any] = {
        "status": "ok",
        "balance_ratio": 1.0,
        "rank": 0,
        "conserved_moieties": 0,
        "unbalanced_species": [],
        "leak_files": [],
    }
    try:
        from prism.stoich import audit_resource_stoichiometry

        audit = audit_resource_stoichiometry(sources_by_canonical)
        stoich_summary = {
            "status": "partial" if audit.parse_errors else "ok",
            "balance_ratio": audit.stoichiometry.balance_ratio,
            "rank": audit.stoichiometry.rank,
            "conserved_moieties": len(audit.stoichiometry.conservation_laws),
            "unbalanced_species": list(audit.unbalanced_species),
            "leak_files": sorted({
                function.rsplit("::", 1)[0]
                for function, _, _delta in audit.positive_leaks
            }),
        }
    except Exception as exc:
        stoich_summary = {
            "status": "error",
            "error": type(exc).__name__,
            "balance_ratio": None,
            "rank": 0,
            "conserved_moieties": 0,
            "unbalanced_species": [],
            "leak_files": [],
        }

    masked_paths: set[str] = set()
    psycho_summary: dict[str, Any] = {
        "status": "ok",
        "active_band_count": 0,
        "masked_bands": [],
        "dominant_masker": None,
        "min_smr_db": None,
        "crest_factor_db": None,
        "regime": None,
    }
    try:
        from math import isfinite as _isfinite
        from prism.psycho import analyze_loudness_dynamics, analyze_psychoacoustic_masking
        from prism.skeleton_types import infer_se_band

        band_by_path = {path: infer_se_band(path) for path in sources_by_canonical}
        band_tokens: dict[str, int] = {}
        for path, band in band_by_path.items():
            band_tokens[band] = band_tokens.get(band, 0) + estimate_tokens(sources_by_canonical[path])

        mask_err: str | None = None
        try:
            mask_rep = analyze_psychoacoustic_masking(band_tokens)
            if not _isfinite(mask_rep.min_smr_db):
                raise ValueError("non-finite min_smr_db")
            psycho_summary["active_band_count"] = mask_rep.active_band_count
            psycho_summary["masked_bands"] = list(mask_rep.masked_bands)
            psycho_summary["dominant_masker"] = mask_rep.dominant_masker
            psycho_summary["min_smr_db"] = mask_rep.min_smr_db
            masked_paths = {path for path, band in band_by_path.items() if band in mask_rep.masked_bands}
        except Exception as exc_m:
            mask_err = type(exc_m).__name__

        loud_err: str | None = None
        try:
            loud_rep = analyze_loudness_dynamics([ev.raw_tokens for ev in all_events])
            if not _isfinite(loud_rep.crest_factor_db):
                raise ValueError("non-finite crest_factor_db")
            psycho_summary["crest_factor_db"] = loud_rep.crest_factor_db
            psycho_summary["regime"] = loud_rep.regime
        except Exception as exc_l:
            loud_err = type(exc_l).__name__

        if mask_err and loud_err:
            psycho_summary["status"] = "error"
            psycho_summary["error"] = mask_err
        elif mask_err or loud_err:
            psycho_summary["status"] = "partial"
            psycho_summary["error"] = mask_err or loud_err
    except Exception as exc:
        psycho_summary = {
            "status": "error",
            "error": type(exc).__name__,
            "crest_factor_db": None,
        }

    topo_summary: dict[str, Any] = {
        "betti_0": topo.betti_0,
        "betti_1": topo.betti_1,
        "euler_characteristic": topo.euler_characteristic,
        "articulation_points": list(topo.articulation_points[:8]),
        "bridges": [list(b) for b in topo.bridges[:8]],
    }
    fan_in_map: dict[str, int] = {}
    for _, dst_i, _ in cg_evo.directed_edges:
        fn_dst = cg_evo.nodes[dst_i]
        fan_in_map[fn_dst] = fan_in_map.get(fn_dst, 0) + 1
    evo_ms = compute_git_evolutionary_ms(
        real_root,
        list(sources_by_ev.keys()),
        max_commits=80,
        call_fan_in=fan_in_map,
    )
    heme_set = {ev_to_canon.get(r["file"], r["file"]) for r in evo_ms.get("heme_core", ())}

    owner_by_path = {p: wp.worker_id for wp in worker_plans for p in wp.owned_paths}
    clones_by_worker: dict[str, list[str]] = {}
    for _, mem_info in clone_groups_raw:
        owners = [(cid, owner_by_path.get(cpath)) for _, cid, cpath in mem_info]
        distinct_owners = sorted({ow for _, ow in owners if ow is not None})
        if len(distinct_owners) < 2:
            continue
        for owner in distinct_owners:
            peers = clones_by_worker.setdefault(owner, [])
            for cid, other in owners:
                if len(peers) >= 2:
                    break
                if other and other != owner and cid not in peers:
                    peers.append(cid)

    chiral_by_worker: dict[str, list[str]] = {}
    for inv in inversions:
        owner = owner_by_path.get(inv["path"])
        if owner is None:
            continue
        guards = chiral_by_worker.setdefault(owner, [])
        guard = f"CHIRAL_ORDER({inv['rule_id']}): {inv['path']}:L{inv['sink_line']}"
        if len(guards) < 2 and guard not in guards:
            guards.append(guard)

    wires_by_worker: dict[str, dict[str, str]] = {}
    for c in cross_mi_all:
        owner_a = owner_by_path.get(c.file_a)
        owner_b = owner_by_path.get(c.file_b)
        if not owner_a or not owner_b or owner_a == owner_b:
            continue
        # Require BOTH meaningful shared information AND overlap (or very strong polyglot wire density)
        if not ((c.shared_info_bits >= 8.0 and c.nmi >= 0.15) or (c.shared_info_bits >= 40.0 and c.nmi >= 0.08)):
            continue
        tokens = ",".join(c.shared_tokens[:2])
        for owner, other in ((owner_a, c.file_b), (owner_b, c.file_a)):
            per_owner = wires_by_worker.setdefault(owner, {})
            if other not in per_owner:
                per_owner[other] = f"WIRE_CONTRACT(cross-lang): {other}({tokens})"

    # Annotate worker briefs with any owned Heme-Core / Fiedler hinge / Topology cut-set seams
    hinge_by_file: dict[str, list[str]] = {}
    for hc in hinge_contracts:
        hinge_by_file.setdefault(ev_to_canon.get(hc["file"], hc["file"]), []).append(hc["event_id"])
    art_set_topo = set(topo.articulation_points)
    bridge_by_file: dict[str, list[str]] = {}
    for a_f, b_f in topo.bridges:
        seam_lbl = f"{a_f}<->{b_f}"
        bridge_by_file.setdefault(a_f, []).append(seam_lbl)
        bridge_by_file.setdefault(b_f, []).append(seam_lbl)
    for wp in worker_plans:
        guards_extra: list[str] = []
        owned_heme = [p for p in wp.owned_paths if p in heme_set]
        if owned_heme:
            guards_extra.append(f"HEME_CORE(low-churn/high-fan-in): {', '.join(owned_heme[:3])}")
        owned_hinges = [eid for p in wp.owned_paths for eid in hinge_by_file.get(p, ())][:3]
        if owned_hinges:
            guards_extra.append(f"FIEDLER_HINGE(preserve ABI): {', '.join(owned_hinges)}")
        owned_chokes = [p for p in wp.owned_paths if p in art_set_topo]
        if owned_chokes:
            guards_extra.append(f"TOPO_CHOKEPOINT(cut-vertex): {', '.join(owned_chokes[:3])}")
        owned_bridges = list(dict.fromkeys(b for p in wp.owned_paths for b in bridge_by_file.get(p, ())))[:2]
        if owned_bridges:
            guards_extra.append(f"BRIDGE_SEAM(single-wire): {', '.join(owned_bridges)}")
        guards_extra.extend(list(wires_by_worker.get(wp.worker_id, {}).values())[:2])
        guards_extra.extend(f"ISOMER_CLONE(sync): {m}" for m in clones_by_worker.get(wp.worker_id, ()))
        guards_extra.extend(chiral_by_worker.get(wp.worker_id, ()))
        guards_extra.extend([g for path, g in catalyst_guards.items() if path in wp.owned_paths][:2])
        owned_leaks = [
            p.replace("\r", "\\r").replace("\n", "\\n")
            for p in wp.owned_paths
            if p in stoich_summary["leak_files"]
        ][:3]
        if owned_leaks:
            guards_extra.append(f"STOICH_LEAK(check resource release): {', '.join(owned_leaks)}")
        owned_masked = [json.dumps(p) for p in wp.owned_paths if p in masked_paths]
        if owned_masked:
            guards_extra.append(f"MASKED_BAND(review quiet files): {', '.join(owned_masked[:3])}")
        if guards_extra:
            guard_line = "# BIO-GUARD: " + " | ".join(guards_extra) + "\n"
            head, sep, tail = wp.brief_text.rpartition("# TAG-TEAM HANDOFF")
            if sep:
                wp.brief_text = head + guard_line + sep + tail
            else:
                wp.brief_text = wp.brief_text + "\n" + guard_line
            wp.brief_tokens = estimate_tokens(wp.brief_text)
            wp.compression_ratio = round(wp.raw_tokens / max(1, wp.brief_tokens), 2) if wp.raw_tokens else 1.0
            wp.savings_pct = round(100.0 * (1.0 - wp.brief_tokens / max(1, wp.raw_tokens)), 1) if wp.raw_tokens else 0.0

    brief_total = sum(w.brief_tokens for w in worker_plans)
    total_ratio = round(raw_total / max(1, brief_total), 2) if raw_total else 1.0
    total_saved = round(100.0 * (1.0 - brief_total / max(1, raw_total)), 1) if raw_total else 0.0

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    digest = hashlib.sha256(f"{real_root}|{task}|{','.join(files)}".encode("utf-8")).hexdigest()[:6]
    nonce = secrets.token_hex(2)
    run_id = f"tagteam-{ts}-{digest}-{nonce}"

    return TagTeamPlan(
        run_id=run_id,
        root=real_root,
        task=task.strip(),
        total_files=len(canon_files),
        workers_requested=workers,
        delay_lines_required=min(len(canon_files), len(worker_plans)),
        budget_per_worker=budget_per_worker,
        raw_tokens_total=raw_total,
        brief_tokens_total=brief_total,
        compression_ratio=total_ratio,
        savings_pct=total_saved,
        imd_splits_applied=imd_splits,
        repo_ir=repo_ir,
        bformat_summary={
            "W": bf["W"],
            "X": bf["X"],
            "Y": bf["Y"],
            "Z": bf["Z"],
            "diffuseness": bf["diffuseness"],
            "steer_mode": bf["steer_mode"],
            "vbap_triplet": bf.get("vbap_triplet", []),
        },
        workers=worker_plans,
        hinge_contracts=hinge_contracts,
        evolutionary_ms={
            "git_available": evo_ms.get("git_available", False),
            "commits_scanned": evo_ms.get("commits_scanned", 0),
            "heme_core": evo_ms.get("heme_core", [])[:8],
            "outer_shell": evo_ms.get("outer_shell", [])[:8],
        },
        topology=topo_summary,
        thermo=thermo_summary,
        isomers=isomers_summary,
        kinetics=kinetics_summary,
        stoich=stoich_summary,
        psycho=psycho_summary,
        lambdaphone_focus=lambdaphone_focus,
    )


plan_swarm = plan_tag_team


def _format_plan_table(plan: TagTeamPlan) -> str:
    bf = plan.bformat_summary
    vbap = ", ".join(f"{Path(r['file']).name}:{r['power_pct']:.0f}%" for r in bf.get("vbap_triplet", ()))
    lines = [
        f"PRISM TAG-TEAM PLAN | {plan.run_id} | files={plan.total_files} | workers={len(plan.workers)} | delay_lines=min(M,N)={plan.delay_lines_required}",
        f"  Task:    {plan.task}",
        f"  Tokens:  {plan.raw_tokens_total:,} raw -> {plan.brief_tokens_total:,} brief ({plan.compression_ratio:.2f}x, {plan.savings_pct:.1f}% saved)",
        f"  B-Field: W={bf['W']} X={bf['X']:+} Y={bf['Y']:+} Z={bf['Z']:+} diff={bf['diffuseness']} | VBAP=[{vbap}]",
        f"  IMD:     splits_applied={plan.imd_splits_applied}",
    ]
    if plan.lambdaphone_focus:
        lf = plan.lambdaphone_focus
        ch_s = "+".join(lf.get("channels") or ()) or "fallback"
        lines.append(
            f"  Focus:   N-Lambdaphone {lf.get('selected_files', plan.total_files)}/{lf.get('scanned_files', plan.total_files)} "
            f"files ({ch_s}, cochange_commits={lf.get('cochange_commits', 0)})"
        )
        err = str(lf.get("cochange_error") or "").strip()
        if err:
            lines.append(f"           git history not read: {err.splitlines()[0]}")
    lines.append("  Shards (disjoint write ownership + auto prism-mcp confinement):")
    for w in plan.workers:
        dep = f" after={','.join(w.depends_on)}" if w.depends_on else ""
        lines.append(
            f"    [S{w.stage}{dep}] {w.worker_id:<28} | {w.raw_tokens:>6,} -> {w.brief_tokens:>5,} tok ({w.compression_ratio:>5.2f}x) "
            f"| imd={w.imd_severity}({w.imd_risk:.2f}) | files={', '.join(w.owned_paths)}"
        )
    return "\n".join(lines)


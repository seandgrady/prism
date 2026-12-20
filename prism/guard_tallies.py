"""ADR-0017 Graded Exception & Suppression Pattern Tallies for Prism (pure stdlib leaf).

Ports GEX's ADR-0017 readiness invariant ("exact, OR the miss carries a confirmed
exception — and any exception pattern contradicted more often than it is confirmed
stops passing items") directly into Prism's scanner suppressions and passthrough rules.

Why this exists:
  An exception or suppression rule that hides a real defect is worse than the miss,
  because nobody inspects that item again. Every suppression rule in Prism therefore
  lives in one canonical vocabulary (`PRISM_GUARD_RULES`), keeps a live `(confirmed,
  contradicted)` tally against ground truth (`GuardLedger`), and is automatically
  **disqualified (`UNTRUSTED`)** the moment `contradicted > confirmed` — forcing
  scanners to fail visibly rather than silently suppressing findings.

Six explicit per-item verdicts (exact mirror of GEX `gex/billing/parity_readiness.py`):
  - `EXACT`         (pass): primary contract held directly (no exception needed)
  - `CONFIRMED`     (pass): exception/suppression fired, ground truth confirms it,
                            AND at least one firing rule is trusted (`confirmed >= contradicted`)
  - `UNTRUSTED`     (fail): ground truth bore out the exception, ONLY via rules that
                            are disqualified (`contradicted > confirmed`)
  - `CONTRADICTED`  (fail): exception fired, but ground truth contradicts it (hid a real defect)
  - `UNCONFIRMED`   (fail): exception fired, with no independent ground-truth confirmation yet
  - `UNEXPLAINED`   (fail): primary contract missed and no exception rule was raised

This module sits strictly at the bottom of Prism's dependency DAG (zero internal
top-level imports, zero external dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from prism._safe_io import on_disk

__all__ = [
    "BAR_PCT",
    "MIN_GRADED",
    "EXACT",
    "CONFIRMED",
    "UNTRUSTED",
    "CONTRADICTED",
    "UNCONFIRMED",
    "UNEXPLAINED",
    "ALL_VERDICTS",
    "PASS_VERDICTS",
    "GuardRule",
    "PRISM_GUARD_RULES",
    "GuardTally",
    "GuardLedger",
    "readiness_summary",
    "audit_prism_guard_rules",
]

#: Strict readiness threshold (mirrors GEX ADR-0017 `> 98%`).
BAR_PCT: float = 98.0
#: Minimum graded samples needed for a readiness window to count (3/156 = 1.9% at 95% CI).
MIN_GRADED: int = 12

EXACT = "EXACT"
CONFIRMED = "CONFIRMED"
UNTRUSTED = "UNTRUSTED"
CONTRADICTED = "CONTRADICTED"
UNCONFIRMED = "UNCONFIRMED"
UNEXPLAINED = "UNEXPLAINED"
ALL_VERDICTS: frozenset[str] = frozenset({
    EXACT,
    CONFIRMED,
    UNTRUSTED,
    CONTRADICTED,
    UNCONFIRMED,
    UNEXPLAINED,
})
PASS_VERDICTS: frozenset[str] = frozenset({EXACT, CONFIRMED})


@dataclass(frozen=True)
class GuardRule:
    """One canonical Prism suppression / exception rule in one shared vocabulary."""

    rule_id: str
    category: str  # "scanner_guard" | "eval_guard" | "passthrough" | "honesty_flag"
    module: str
    description: str


PRISM_GUARD_RULES: dict[str, GuardRule] = {
    "data_filter_guard": GuardRule(
        "data_filter_guard",
        "scanner_guard",
        "prism.defects",
        "Suppresses tarfile_extractall_no_filter when active code uses tarfile.data_filter",
    ),
    "hand_tar_guard": GuardRule(
        "hand_tar_guard",
        "scanner_guard",
        "prism.defects",
        "Suppresses tarfile_extractall_no_filter when preceding code validates member paths and link types",
    ),
    "ruamel_safe_yaml_guard": GuardRule(
        "ruamel_safe_yaml_guard",
        "scanner_guard",
        "prism.defects",
        "Suppresses unsafe_yaml_load when active code configures ruamel.yaml.YAML(typ='safe'|'rt')",
    ),
    "noqa_s506_guard": GuardRule(
        "noqa_s506_guard",
        "scanner_guard",
        "prism.defects",
        "Suppresses unsafe_yaml_load on explicit inline `# noqa: S506` (never on yaml.unsafe_load)",
    ),
    "eval_robust_grader_guard": GuardRule(
        "eval_robust_grader_guard",
        "eval_guard",
        "prism.llm_anatomy",
        "Suppresses brittle_regex_or_string_grader when active code uses AST/symbolic/execution grading",
    ),
    "eval_os_sandbox_guard": GuardRule(
        "eval_os_sandbox_guard",
        "eval_guard",
        "prism.llm_anatomy",
        "Suppresses unsandboxed_code_execution when active code delegates to an OS/container sandbox",
    ),
    "empty_filter_list_guard": GuardRule(
        "empty_filter_list_guard",
        "eval_guard",
        "prism.llm_anatomy",
        "Skips brittle_regex_or_string_grader for empty `filter_list: []` / `regexes_to_ignore: []`",
    ),
    "tiny_file_raw_passthrough": GuardRule(
        "tiny_file_raw_passthrough",
        "passthrough",
        "prism.mcp_server",
        "Bypasses skeleton compression when header chrome would exceed raw file tokens",
    ),
    "timelapse_no_fix_guard": GuardRule(
        "timelapse_no_fix_guard",
        "honesty_flag",
        "prism.timelapse",
        "Reports NO_FIX_SPECIFIED instead of fabricating fix dates when no fix_shas are supplied",
    ),
    "fiedler_nonconvergence_guard": GuardRule(
        "fiedler_nonconvergence_guard",
        "honesty_flag",
        "prism.eidophone",
        "Flags fiedler_converged=False when residual exceeds 1e-3 on poorly conditioned graphs",
    ),
}


@dataclass(frozen=True)
class GuardTally:
    """Cumulative confirmation vs. contradiction count for one guard/exception rule."""

    rule_id: str
    confirmed: int = 0
    contradicted: int = 0

    def __post_init__(self) -> None:
        if not self.rule_id or not isinstance(self.rule_id, str):
            raise ValueError("rule_id must be a non-empty string")
        if isinstance(self.confirmed, bool) or not isinstance(self.confirmed, int) or self.confirmed < 0:
            raise ValueError(f"confirmed must be a non-negative int, got {self.confirmed!r}")
        if isinstance(self.contradicted, bool) or not isinstance(self.contradicted, int) or self.contradicted < 0:
            raise ValueError(f"contradicted must be a non-negative int, got {self.contradicted!r}")

    @property
    def total(self) -> int:
        return self.confirmed + self.contradicted

    @property
    def trusted(self) -> bool:
        """A rule stays trusted while confirmed >= contradicted; contradicted > confirmed disqualifies it."""
        return self.contradicted <= self.confirmed

    @property
    def status(self) -> str:
        return "trusted" if self.trusted else "disqualified"

    @property
    def precision_pct(self) -> float | None:
        if self.total == 0:
            return None
        return round(100.0 * self.confirmed / self.total, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "confirmed": self.confirmed,
            "contradicted": self.contradicted,
            "total": self.total,
            "trusted": self.trusted,
            "status": self.status,
            "precision_pct": self.precision_pct,
        }


@dataclass
class GuardLedger:
    """Mutable tally ledger tracking confirmation vs. contradiction across all guard rules."""

    tallies: dict[str, GuardTally] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        rule_id: str,
        *,
        confirmed: bool,
        sample_id: str = "",
        detail: str = "",
    ) -> GuardTally:
        """Record one ground-truth outcome for `rule_id` and return the updated tally."""
        if not rule_id or not isinstance(rule_id, str):
            raise ValueError("rule_id must be a non-empty string")
        prev = self.tallies.get(rule_id, GuardTally(rule_id))
        nxt = GuardTally(
            rule_id=rule_id,
            confirmed=prev.confirmed + (1 if confirmed else 0),
            contradicted=prev.contradicted + (0 if confirmed else 1),
        )
        self.tallies[rule_id] = nxt
        self.history.append(
            {
                "rule_id": rule_id,
                "confirmed": bool(confirmed),
                "sample_id": sample_id,
                "detail": detail[:160],
            }
        )
        return nxt

    def is_trusted(self, rule_id: str) -> bool:
        """Return False if `rule_id` has been contradicted more often than confirmed."""
        tally = self.tallies.get(rule_id)
        return True if tally is None else tally.trusted

    def disqualified_rules(self) -> tuple[str, ...]:
        """Sorted rule IDs currently disqualified (`contradicted > confirmed`)."""
        return tuple(sorted(rid for rid, t in self.tallies.items() if not t.trusted))

    def judge(
        self,
        *,
        exact: bool,
        rules_fired: Sequence[str] = (),
        record_confirms: bool | None = None,
    ) -> str:
        """ADR-0017 6-state item verdict: EXACT / CONFIRMED / UNTRUSTED / CONTRADICTED / UNCONFIRMED / UNEXPLAINED."""
        if exact:
            return EXACT
        fired = [r for r in rules_fired if r]
        if not fired:
            return UNEXPLAINED
        if record_confirms is None:
            return UNCONFIRMED
        if not record_confirms:
            return CONTRADICTED
        # Ground truth confirmed the exception — pass ONLY if at least one firing rule is still trusted!
        if any(self.is_trusted(r) for r in fired):
            return CONFIRMED
        return UNTRUSTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "disqualified_rules": list(self.disqualified_rules()),
            "tallies": {rid: t.to_dict() for rid, t in sorted(self.tallies.items())},
            "events_recorded": len(self.history),
        }

    def save_json(self, path: str | Path) -> None:
        Path(on_disk(path)).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GuardLedger":
        ledger = cls()
        raw_t = data.get("tallies") or {}
        if isinstance(raw_t, Mapping):
            for rid, td in raw_t.items():
                if isinstance(td, Mapping):
                    raw_conf = td.get("confirmed", 0)
                    raw_contr = td.get("contradicted", 0)
                    if isinstance(raw_conf, bool) or isinstance(raw_contr, bool):
                        raise ValueError(f"GuardTally counts for {rid!r} must be ints, not bools")
                    ledger.tallies[str(rid)] = GuardTally(
                        rule_id=str(rid),
                        confirmed=int(raw_conf),
                        contradicted=int(raw_contr),
                    )
        return ledger

    @classmethod
    def load_json(cls, path: str | Path) -> "GuardLedger":
        return cls.from_dict(json.loads(Path(on_disk(path)).read_text(encoding="utf-8")))


def readiness_summary(
    verdicts: Sequence[str],
    *,
    ledger: GuardLedger | None = None,
    bar_pct: float = BAR_PCT,
    min_graded: int = MIN_GRADED,
) -> dict[str, Any]:
    """Compute strict ADR-0017 readiness over a sequence of 6-state verdicts."""
    total = len(verdicts)
    counts = {
        EXACT: 0,
        CONFIRMED: 0,
        UNTRUSTED: 0,
        CONTRADICTED: 0,
        UNCONFIRMED: 0,
        UNEXPLAINED: 0,
    }
    for v in verdicts:
        if v not in ALL_VERDICTS:
            raise ValueError(f"Unknown ADR-0017 verdict {v!r}; expected one of {sorted(ALL_VERDICTS)}")
        counts[v] += 1
    passed = counts[EXACT] + counts[CONFIRMED]
    raw_pct = (100.0 * passed / total) if total > 0 else 0.0
    pass_pct = round(raw_pct, 2)
    # Strict unrounded `>` bar (never compare rounded display % against bar_pct!)
    meets_bar = (total >= min_graded) and (raw_pct > bar_pct)
    return {
        "graded": total,
        "passed": passed,
        "pass_pct": pass_pct,
        "bar_pct": bar_pct,
        "min_graded": min_graded,
        "meets_bar": meets_bar,
        "thin_window": total < min_graded,
        "counts": counts,
        "disqualified_rules": list(ledger.disqualified_rules()) if ledger is not None else [],
    }


def audit_prism_guard_rules() -> dict[str, Any]:
    """Self-audit Prism's live scanner suppression rules against adversarial ground truth.

    Tests BOTH legitimate safe uses (where suppression MUST be confirmed) AND adversarial
    comment-spoof / unsafe bypasses (where a buggy suppression would hide a real scar and
    score `contradicted`, automatically disqualifying that rule in the returned ledger).
    """
    from prism.defects import scan_python_defects
    from prism.llm_anatomy import scan_eval_grader_scars

    ledger = GuardLedger()
    verdicts: list[str] = []

    # 1. `data_filter_guard` — legitimate vs comment-spoofed
    safe_tar = {
        "pkg/safe_tar.py": (
            "import tarfile\n"
            "def unpack(arc, dst):\n"
            "    with tarfile.open(arc) as t:\n"
            "        t.extraction_filter = tarfile.data_filter\n"
            "        t.extractall(dst)\n"
        )
    }
    spoof_tar = {
        "pkg/spoof_tar.py": (
            "import tarfile\n"
            "# TODO: add data_filter later\n"
            "def unpack(arc, dst):\n"
            "    with tarfile.open(arc) as t:\n"
            "        t.extractall(dst)\n"
        )
    }
    safe_suppressed = not any(f["scar_type"] == "tarfile_extractall_no_filter" for f in scan_python_defects(safe_tar))
    ledger.record("data_filter_guard", confirmed=safe_suppressed, sample_id="safe_tar")
    verdicts.append(ledger.judge(exact=False, rules_fired=["data_filter_guard"], record_confirms=safe_suppressed))

    spoof_caught = any(f["scar_type"] == "tarfile_extractall_no_filter" for f in scan_python_defects(spoof_tar))
    if not spoof_caught:
        ledger.record("data_filter_guard", confirmed=False, sample_id="spoof_tar", detail="comment spoof hid TarSlip")
    verdicts.append(EXACT if spoof_caught else ledger.judge(exact=False, rules_fired=["data_filter_guard"], record_confirms=False))

    # 2. `hand_tar_guard` — legitimate member loop vs unguarded extractall
    hand_tar = {
        "pkg/hand_tar.py": (
            "import tarfile\nfrom pathlib import Path\n"
            "def unpack(arc, dst):\n"
            "    with tarfile.open(arc) as t:\n"
            "        for m in t.getmembers():\n"
            "            if Path(m.name).is_absolute() or not (m.isfile() or m.isdir()):\n"
            "                raise ValueError(m.name)\n"
            "        t.extractall(dst)\n"
        )
    }
    hand_ok = not any(f["scar_type"] == "tarfile_extractall_no_filter" for f in scan_python_defects(hand_tar))
    ledger.record("hand_tar_guard", confirmed=hand_ok, sample_id="hand_tar")
    verdicts.append(ledger.judge(exact=False, rules_fired=["hand_tar_guard"], record_confirms=hand_ok))

    # 3. `ruamel_safe_yaml_guard` — real YAML(typ='safe') vs comment spoof vs yaml.unsafe_load
    safe_ruamel = {
        "pkg/safe_yaml.py": (
            "from ruamel.yaml import YAML\n"
            "def read_cfg(raw):\n"
            "    yaml = YAML(typ='safe')\n"
            "    return yaml.load(raw)\n"
        )
    }
    spoof_ruamel = {
        "pkg/spoof_yaml.py": (
            "import yaml\n"
            "# YAML(typ='safe')\n"
            "def read_cfg(raw):\n"
            "    return yaml.load(raw)\n"
        )
    }
    unsafe_yaml = {
        "pkg/unsafe_yaml.py": (
            "import yaml\n"
            "def read_cfg(raw):\n"
            "    return yaml.unsafe_load(raw)\n"
        )
    }
    r_safe = not any(f["scar_type"] == "unsafe_yaml_load" for f in scan_python_defects(safe_ruamel))
    ledger.record("ruamel_safe_yaml_guard", confirmed=r_safe, sample_id="safe_ruamel")
    verdicts.append(ledger.judge(exact=False, rules_fired=["ruamel_safe_yaml_guard"], record_confirms=r_safe))

    r_spoof = any(f["scar_type"] == "unsafe_yaml_load" for f in scan_python_defects(spoof_ruamel))
    if not r_spoof:
        ledger.record("ruamel_safe_yaml_guard", confirmed=False, sample_id="spoof_ruamel", detail="comment spoof hid yaml.load")
    verdicts.append(EXACT if r_spoof else ledger.judge(exact=False, rules_fired=["ruamel_safe_yaml_guard"], record_confirms=False))

    r_unsafe = any(f["scar_type"] == "unsafe_yaml_load" for f in scan_python_defects(unsafe_yaml))
    verdicts.append(EXACT if r_unsafe else UNEXPLAINED)

    # 4. `eval_robust_grader_guard` — real ast.parse vs `# ast.parse` comment spoof
    safe_grader = {
        "evals/safe_grader.py": (
            "import ast, re\n"
            "def score(code_str, gold):\n"
            "    ast.parse(code_str)\n"
            "    return re.search(r'####\\s*(\\d+)', code_str)\n"
        )
    }
    spoof_grader = {
        "evals/spoof_grader.py": (
            "# ast.parse fallback planned\n"
            "import re\n"
            "def score(code_str, gold):\n"
            "    return re.search(r'####\\s*(\\d+)', code_str)\n"
        )
    }
    g_safe = not any(s["scar_type"] == "brittle_regex_or_string_grader" for s in scan_eval_grader_scars(safe_grader))
    ledger.record("eval_robust_grader_guard", confirmed=g_safe, sample_id="safe_grader")
    verdicts.append(ledger.judge(exact=False, rules_fired=["eval_robust_grader_guard"], record_confirms=g_safe))

    g_spoof = any(s["scar_type"] == "brittle_regex_or_string_grader" for s in scan_eval_grader_scars(spoof_grader))
    if not g_spoof:
        ledger.record("eval_robust_grader_guard", confirmed=False, sample_id="spoof_grader", detail="comment spoof hid brittle grader")
    verdicts.append(EXACT if g_spoof else ledger.judge(exact=False, rules_fired=["eval_robust_grader_guard"], record_confirms=False))

    # 5. `eval_os_sandbox_guard` — real docker sandbox vs `# docker` comment spoof
    safe_exec = {
        "evals/safe_exec.py": (
            "def run_eval(code_str):\n"
            "    use_docker = 'docker run --network=none'\n"
            "    exec(code_str)\n"
        )
    }
    spoof_exec = {
        "evals/spoof_exec.py": (
            "# TODO: move to docker sandbox\n"
            "def run_eval(code_str):\n"
            "    exec(code_str)\n"
        )
    }
    e_safe = not any(s["scar_type"] == "unsandboxed_code_execution" for s in scan_eval_grader_scars(safe_exec))
    ledger.record("eval_os_sandbox_guard", confirmed=e_safe, sample_id="safe_exec")
    verdicts.append(ledger.judge(exact=False, rules_fired=["eval_os_sandbox_guard"], record_confirms=e_safe))

    e_spoof = any(s["scar_type"] == "unsandboxed_code_execution" for s in scan_eval_grader_scars(spoof_exec))
    if not e_spoof:
        ledger.record("eval_os_sandbox_guard", confirmed=False, sample_id="spoof_exec", detail="comment spoof hid exec()")
    verdicts.append(EXACT if e_spoof else ledger.judge(exact=False, rules_fired=["eval_os_sandbox_guard"], record_confirms=False))

    # 6. `empty_filter_list_guard` — empty list ignored vs non-empty list caught
    empty_cfg = {"evals/clean.yaml": "task: bench\nfilter_list: []\nregexes_to_ignore: []\n"}
    brittle_cfg = {"evals/brittle.yaml": "task: bench\nfilter_list:\n  - name: regex\n"}
    ef_ok = not any(s["scar_type"] == "brittle_regex_or_string_grader" for s in scan_eval_grader_scars(empty_cfg))
    ledger.record("empty_filter_list_guard", confirmed=ef_ok, sample_id="empty_filter_list")
    verdicts.append(ledger.judge(exact=False, rules_fired=["empty_filter_list_guard"], record_confirms=ef_ok))

    bf_caught = any(s["scar_type"] == "brittle_regex_or_string_grader" for s in scan_eval_grader_scars(brittle_cfg))
    verdicts.append(EXACT if bf_caught else UNEXPLAINED)

    summary = readiness_summary(verdicts, ledger=ledger, bar_pct=BAR_PCT, min_graded=MIN_GRADED)
    return {
        "summary": summary,
        "ledger": ledger.to_dict(),
    }

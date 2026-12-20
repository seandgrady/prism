"""Prism Hub — Local Node Broker & Hyper/tmux CLI for Claude + Antigravity Workers.

Architecture (zero-MCP, harness-agnostic, Python stdlib only):
  - Local HTTP/JSON Node Broker (`127.0.0.1:<port>`, stdlib `ThreadingHTTPServer`,
    zero external deps) holds the Linked Node Graph, pre-compresses each node's files
    via `prism.skeleton` (Multiband + Sidechain Ducking), tracks per-node token
    lifetimes (<= 350k), and maintains ONE clean `user_input` Asks queue.
  - Ephemeral Worker Panes inside Hyper + tmux (`claude` CLI and Antigravity via
    `agy` CLI or `google-antigravity` Python SDK) receive ONLY the minimal
    multiband-compressed Token Skeleton + 1-hop neighbor `found` notes, never a
    bloated chat history.
  - When a worker needs a human decision, it posts an Ask to the broker (or pauses),
    surfacing in Pane 0 (Control Deck); answering injects the user's reply straight
    back into the node (optionally triggering sidechain ducking on stale turns).
  - The HTTP API answers only a local client holding the token the hub writes on
    each start (`make_http_server`), and never runs a command sent to it.

Usage:
    python3 -m prism.hub serve --repo /path/to/repo --port 8765
    python3 -m prism.hub hyper --repo /path/to/repo --port 8765
    python3 -m prism.hub add N1 "Fix credit badge" --agent claude --files a.py b.py
    python3 -m prism.hub dispatch N1 [--dry-run]
    python3 -m prism.hub ask N1 "Should zero-net credits read neutral?"
    python3 -m prism.hub answer N1 "Yes, show neutral"
    python3 -m prism.hub status
"""
from __future__ import annotations

import argparse
import copy
import hmac
import http.client
import json
import os
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

from prism._safe_io import _require_path, _utf8_output, _utf8_stdio, ends_quietly, on_disk, read_text_file, real_path
from prism._workers import Workers, find_program, resolve_argv, split_command, stop_worker
from prism.skeleton import (
    MAX_SOURCE_BYTES,
    SkeletonEvent,
    _is_sensitive_file,
    compress_skeleton,
    estimate_tokens,
    extract_skeleton,
    hydrate_spans,
    render_skeleton,
)

__all__ = [
    "NodeSpec",
    "AskItem",
    "AgentAdapter",
    "NodeBroker",
    "HubServer",
    "TOKEN_HEADER",
    "DEFAULT_ADAPTERS",
    "start_broker_process",
    "detect_installed_adapters",
    "build_minimal_node_packet",
    "render_hyper_workspace_script",
    "main",
]

DEFAULT_PORT = 8765
DEFAULT_MAX_TOKENS = 350_000
TOKEN_HEADER = "X-Prism-Token"
TOKEN_ENV_VAR = "PRISM_HUB_TOKEN"
MAX_BODY_BYTES = 1_000_000
MAX_FILES_PER_NODE = 200
DEFAULT_DISPATCH_TIMEOUT = 300.0
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
_NODE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_TMUX_SESSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_TMUX_PANE_ID_RE = re.compile(r"%[0-9]+")


def start_broker_process(
    repo_root: Path,
    *,
    port: int = 0,
    host: str = "127.0.0.1",
    state_dir: Path | None = None,
    startup_timeout: float = 10.0,
) -> tuple[subprocess.Popen[str], int, str]:
    """Start the broker as a managed subprocess and wait until it is listening.

    Returns `(process, bound_port, token)`.
    """
    env = os.environ.copy()
    prism_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{prism_root}{os.pathsep}{existing_pp}" if existing_pp else prism_root
    safe_flag = ["-P"] if sys.version_info >= (3, 11) else []
    cmd = [
        sys.executable,
        *safe_flag,
        "-u",
        "-m",
        "prism.hub",
        "serve",
        "--repo",
        str(repo_root.resolve()),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if state_dir is not None:
        cmd.extend(["--state-dir", str(state_dir.resolve())])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(repo_root.resolve()),
    )

    ports: list[int] = []

    def _read_port() -> None:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            if line.startswith("LISTENING "):
                ports.append(int(line.strip().rsplit(":", 1)[1]))
                return

    reader = threading.Thread(target=_read_port, daemon=True)  # select() cannot wait on a pipe on Windows
    reader.start()
    reader.join(startup_timeout)
    if not ports:
        err = ""
        try:
            try:
                proc.wait(timeout=0 if reader.is_alive() else 3)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
                raise TimeoutError("Timed out waiting for the broker to bind its port") from None
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"broker exited early ({proc.returncode}): {err}")
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
    bound_port = ports[0]

    token_file = _token_path((state_dir or repo_root / ".prism_hub").resolve(), bound_port)
    return proc, bound_port, Path(on_disk(token_file)).read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class AgentAdapter:
    """How to invoke a fresh ephemeral worker context for one harness (Claude or Antigravity)."""

    name: str                    # "claude" | "ag" | "ag-sdk"
    binary: str                  # executable checked via shutil.which
    headless_argv: tuple[str, ...]  # command accepting prompt on stdin
    interactive_cmd: str         # shell template for a live Hyper/tmux pane ({prompt_file})
    install_hint: str = ""


DEFAULT_ADAPTERS: dict[str, AgentAdapter] = {
    "claude": AgentAdapter(
        name="claude",
        binary="claude",
        headless_argv=("claude", "-p", "--output-format", "text"),
        interactive_cmd="claude -p < {prompt_file}",
        install_hint="Install Claude Code CLI (~/.local/bin/claude)",
    ),
    "codex": AgentAdapter(
        name="codex",
        binary="codex",
        headless_argv=(
            "codex",
            "exec",
            "--color",
            "never",
            "--ignore-user-config",
            "--sandbox",
            "workspace-write",
            "-c",
            'approval_policy="never"',
            "-m",
            "gpt-6.3-astra",
            "-",
        ),
        interactive_cmd="codex exec --color never --ignore-user-config --sandbox workspace-write -c 'approval_policy=\"never\"' -m gpt-6.3-astra - < {prompt_file}",
        install_hint="Install OpenAI Codex CLI (`npm i -g @openai/codex`)",
    ),
    "ag": AgentAdapter(
        name="ag",
        binary="agy",
        headless_argv=("agy", "-p", "Execute the Prism node packet provided on stdin.", "--output-format", "text"),
        interactive_cmd="agy -p 'Execute the Prism node packet provided on stdin.' --output-format text < {prompt_file}",
        install_hint="Install Antigravity CLI (`curl -fsSL https://antigravity.google/cli/install.sh | bash`) or use `--agent ag-sdk`",
    ),
    "ag-sdk": AgentAdapter(
        name="ag-sdk",
        binary=sys.executable,
        headless_argv=(sys.executable, "-m", "prism.hub", "_run-ag-sdk"),
        interactive_cmd=f"{shlex.quote(sys.executable)} -m prism.hub _run-ag-sdk < {{prompt_file}}",
        install_hint="pip install google-antigravity",
    ),
}


def detect_installed_adapters() -> dict[str, dict[str, Any]]:
    """Probe which agent harnesses and terminal tools are available locally (read-only)."""
    out: dict[str, dict[str, Any]] = {}
    for key, ad in DEFAULT_ADAPTERS.items():
        if key == "ag-sdk":
            try:
                import importlib.util
                ok = importlib.util.find_spec("google.antigravity") is not None
                path = sys.executable if ok else None
            except Exception:
                ok, path = False, None
        else:
            path = find_program(ad.binary)
            ok = path is not None
        out[key] = {"available": ok, "path": path, "install_hint": ad.install_hint}
    out["tmux"] = {"available": shutil.which("tmux") is not None, "path": shutil.which("tmux")}
    out["hyper_app"] = {"available": Path("/Applications/Hyper.app").exists(), "path": "/Applications/Hyper.app"}
    return out


@dataclass
class AskItem:
    """A pending or answered user-input request raised by a node worker."""

    ask_id: str
    node_id: str
    question: str
    answer: str = ""
    status: str = "open"          # "open" | "answered"
    created_at: float = field(default_factory=time.time)
    answered_at: float | None = None


@dataclass
class NodeSpec:
    """One minimal-work node tracked by the local broker."""

    node_id: str
    title: str
    agent: str = "claude"         # "claude" | "ag" | "ag-sdk"
    files: list[str] = field(default_factory=list)
    links_to: list[str] = field(default_factory=list)
    focus_ids: list[str] = field(default_factory=list)
    sidechain_key_ids: list[str] = field(default_factory=list)
    done_when: str = ""
    max_tokens: int = DEFAULT_MAX_TOKENS
    status: str = "ready"         # "ready" | "running" | "waiting_input" | "done" | "error"
    raw_tokens: int = 0
    packet_tokens: int = 0
    compression_ratio: float = 1.0
    found: str = ""
    output_tail: str = ""
    packet_text: str = ""


def _repo_file(repo_root: Path, rel: str) -> tuple[str, Path]:
    """Resolve `rel` inside `repo_root` and return (repo-relative posix path, absolute path).

    Refuses any path that lands outside the repo, through `..`, an absolute path or a link.
    """
    root = real_path(repo_root)
    path = real_path(root / str(rel).replace("\\", "/"))
    if not path.is_relative_to(root):
        raise ValueError(f"{rel!r} is outside the repo")
    return path.relative_to(root).as_posix(), path


def _load_node_sources(repo_root: Path, files: Sequence[str]) -> tuple[dict[str, str], list[SkeletonEvent]]:
    """Read a node's supported code and Markdown files (inside the repo only) and extract their skeleton events."""
    if len(files) > MAX_FILES_PER_NODE:
        raise ValueError(f"Too many files ({len(files)} > {MAX_FILES_PER_NODE}).")
    sources: dict[str, str] = {}
    events: list[SkeletonEvent] = []
    for rel in files:
        if not isinstance(rel, str):
            raise ValueError("Every entry in `files` must be a path string.")
        norm, path = _repo_file(repo_root, rel)
        if _is_sensitive_file(path):
            raise ValueError(f"{rel!r} is a sensitive file and cannot be loaded into a node packet.")
        file = Path(on_disk(path))
        if not file.is_file() or norm in sources:
            continue
        if file.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError(f"{rel!r} exceeds the {MAX_SOURCE_BYTES:,}-byte per-file limit.")
        txt = read_text_file(path)
        sources[norm] = txt
        events.extend(extract_skeleton(txt, norm))
    return sources, events


def build_minimal_node_packet(
    node: NodeSpec,
    repo_root: Path,
    neighbor_found: Mapping[str, str] | None = None,
) -> tuple[str, int, int, float]:
    """Pre-compress `node.files` with Prism's Multiband + Sidechain Token Skeleton BEFORE LLM wakeup."""
    sources, events = _load_node_sources(repo_root, node.files)
    raw_tok = sum(estimate_tokens(t) for t in sources.values())
    if events:
        comp = compress_skeleton(
            events,
            sidechain_key_ids=node.sidechain_key_ids,
            focus_ids=node.focus_ids,
            task=f"{node.title} {node.done_when}",
        )
        skel_body = render_skeleton(comp, sources)
    else:
        skel_body = "(No Python/Markdown skeleton files attached yet; operate on the stated intent.)\n"

    header_lines = [
        f"# NODE {node.node_id} [{node.agent}] — {node.title}",
        f"Outcome: {node.done_when or node.title}",
        f"Lifetime: fresh context, <= {node.max_tokens:,} tokens. Exit cleanly once complete.",
    ]
    if neighbor_found:
        header_lines.append("")
        header_lines.append("## 1-Hop Linked Neighbors (`found`)")
        for nid, note in neighbor_found.items():
            header_lines.append(f"- {nid}: {note}")
    header_lines.append("")
    header_lines.append(skel_body)
    header_lines.append(
        "If you need full raw lines for a stubbed symbol, request hydration by event_id. "
        "If blocked on a human decision, output `ASK: <one crisp question>` and stop."
    )
    packet = "\n".join(header_lines).strip() + "\n"
    pkt_tok = estimate_tokens(packet)
    ratio = round(raw_tok / pkt_tok, 2) if raw_tok else 1.0
    return packet, raw_tok, pkt_tok, ratio


def _validate_tmux_session(session: str) -> str:
    if not isinstance(session, str) or not _TMUX_SESSION_RE.fullmatch(session):
        raise ValueError(
            f"tmux_session {session!r}: use 1-64 letters, digits, '-' or '_', starting with a letter or digit"
        )
    return session


def _resolve_tmux_pane(session: str, agent: str) -> str:
    """Resolve the live tmux pane id by title (`prism-claude` / `prism-ag`), falling back to 0.2 / 0.3."""
    session = _validate_tmux_session(session)
    wanted = "prism-claude" if agent == "claude" else "prism-ag"
    fallback = f"{session}:0.2" if agent == "claude" else f"{session}:0.3"
    if not shutil.which("tmux"):
        return fallback
    proc = subprocess.run(
        ["tmux", "list-panes", "-t", session, "-F", "#{pane_id}\t#{pane_title}"],
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=10,
    )
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2 and parts[1].strip() == wanted:
                pane_id = parts[0].strip()
                if _TMUX_PANE_ID_RE.fullmatch(pane_id):
                    return pane_id
    return fallback


class NodeBroker:
    """Thread-safe in-memory + disk-persisted node graph & user-input queue."""

    def __init__(
        self,
        repo_root: Path,
        state_dir: Path | None = None,
        *,
        allowed_tmux_session: str | None = None,
    ):
        self.repo_root = repo_root.resolve()
        self.state_dir = (state_dir or (self.repo_root / ".prism_hub")).resolve()
        self.allowed_tmux_session = (
            _validate_tmux_session(allowed_tmux_session) if allowed_tmux_session is not None else None
        )
        state = Path(on_disk(self.state_dir, below=True))
        for sub in (state, state / "packets", state / "logs"):
            sub.mkdir(mode=0o700, parents=True, exist_ok=True)  # Windows takes the mode here, not from chmod
            try:
                os.chmod(sub, 0o700)
            except OSError:
                pass
        ignore = state / ".gitignore"
        if not ignore.exists():  # packets hold source skeletons; logs and tokens are private
            ignore.write_text("# Written by prism.hub: nothing in here belongs in git.\n*\n", encoding="utf-8")
        self._lock = threading.RLock()
        self.workers = Workers()
        self.nodes: dict[str, NodeSpec] = {}
        self.asks: dict[str, AskItem] = {}
        self._ask_seq = 0

    def add_node(
        self,
        node_id: str,
        title: str,
        *,
        agent: str = "claude",
        files: Sequence[str] = (),
        links_to: Sequence[str] = (),
        focus_ids: Sequence[str] = (),
        sidechain_key_ids: Sequence[str] = (),
        done_when: str = "",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> NodeSpec:
        if not isinstance(node_id, str) or not _NODE_ID_RE.fullmatch(node_id):
            raise ValueError(f"node_id {node_id!r}: use 1-64 letters, digits, '-' or '_', starting with a letter or digit")
        if agent not in DEFAULT_ADAPTERS:
            raise ValueError(f"Unknown agent {agent!r}; expected one of {', '.join(DEFAULT_ADAPTERS)}")
        with self._lock:
            neighbors = {
                nid: self.nodes[nid].found
                for nid in links_to
                if nid in self.nodes and self.nodes[nid].found
            }
            node = NodeSpec(
                node_id=node_id,
                title=title,
                agent=agent,
                files=list(files),
                links_to=list(links_to),
                focus_ids=list(focus_ids),
                sidechain_key_ids=list(sidechain_key_ids),
                done_when=done_when,
                max_tokens=max_tokens,
            )
            packet, raw_tok, pkt_tok, ratio = build_minimal_node_packet(node, self.repo_root, neighbors)
            node.packet_text = packet
            node.raw_tokens = raw_tok
            node.packet_tokens = pkt_tok
            node.compression_ratio = ratio
            self.nodes[node_id] = node
            _write_private(self.state_dir / "packets" / f"{node_id}.md", packet)
            return copy.deepcopy(node)

    def sidechain_duck(self, node_id: str, key_ids: Sequence[str]) -> NodeSpec:
        """Fire sidechain ducking on a live node so key transients punch through cleanly."""
        with self._lock:
            node = self.nodes[node_id]
            node.sidechain_key_ids = list(key_ids)
            neighbors = {
                nid: self.nodes[nid].found
                for nid in node.links_to
                if nid in self.nodes and self.nodes[nid].found
            }
            packet, raw_tok, pkt_tok, ratio = build_minimal_node_packet(node, self.repo_root, neighbors)
            node.packet_text = packet
            node.raw_tokens = raw_tok
            node.packet_tokens = pkt_tok
            node.compression_ratio = ratio
            _write_private(self.state_dir / "packets" / f"{node_id}.md", packet)
            return copy.deepcopy(node)

    def post_ask(self, node_id: str, question: str) -> AskItem:
        with self._lock:
            self._ask_seq += 1
            ask_id = f"ASK-{self._ask_seq:03d}"
            item = AskItem(ask_id=ask_id, node_id=node_id, question=question)
            self.asks[ask_id] = item
            if node_id in self.nodes:
                self.nodes[node_id].status = "waiting_input"
            return copy.deepcopy(item)

    def answer_ask(self, ask_id_or_node: str, answer: str) -> AskItem:
        with self._lock:
            target: AskItem | None = self.asks.get(ask_id_or_node)
            if target is None:
                # Allow answering by node_id (picks latest open ask for that node)
                open_for_node = [
                    a for a in self.asks.values()
                    if a.node_id == ask_id_or_node and a.status == "open"
                ]
                if not open_for_node:
                    raise KeyError(f"No open ask matching {ask_id_or_node!r}")
                target = open_for_node[-1]
            target.answer = answer
            target.status = "answered"
            target.answered_at = time.time()
            node = self.nodes.get(target.node_id)
            if node is not None:
                node.status = "ready"
                # Append answered decision as high-priority user correction (sidechain transient!)
                node.packet_text = (
                    node.packet_text.rstrip()
                    + f"\n\n## User Answer ({target.ask_id} — Sidechain Priority)\n"
                    + f"- Q: {target.question}\n- A: {answer}\n"
                )
                node.packet_tokens = estimate_tokens(node.packet_text)
                _write_private(self.state_dir / "packets" / f"{node.node_id}.md", node.packet_text)
            return copy.deepcopy(target)

    def complete_node(self, node_id: str, found: str, *, status: str = "done") -> NodeSpec:
        with self._lock:
            node = self.nodes[node_id]
            node.found = found
            node.status = status
            return copy.deepcopy(node)

    def hydrate_node_spans(self, node_id: str, event_ids: Sequence[str]) -> list[dict[str, Any]]:
        with self._lock:
            node = self.nodes[node_id]
            sources, events = _load_node_sources(self.repo_root, node.files)
            spans = hydrate_spans(events, sources, event_ids)
            return [asdict(s) for s in spans]

    def dispatch_node(
        self,
        node_id: str,
        *,
        dry_run: bool = False,
        cmd_override: Sequence[str] | None = None,
        tmux_session: str | None = None,
        timeout: float = DEFAULT_DISPATCH_TIMEOUT,
    ) -> dict[str, Any]:
        """Dispatch a node as a fresh ephemeral worker process, live tmux pane, or dry-run preview.

        `cmd_override` is for Python callers (tests, scripts); the HTTP API refuses it.
        """
        if tmux_session is not None:
            tmux_session = _validate_tmux_session(tmux_session)
            if self.allowed_tmux_session is not None and tmux_session != self.allowed_tmux_session:
                raise PermissionError(
                    f"tmux_session {tmux_session!r} does not match this broker's pinned session {self.allowed_tmux_session!r}."
                )
        with self._lock:
            node = self.nodes[node_id]
            adapter = DEFAULT_ADAPTERS.get(node.agent, DEFAULT_ADAPTERS["claude"])
            argv = list(cmd_override) if cmd_override else list(adapter.headless_argv)
            packet = node.packet_text
            pkt_file = str(self.state_dir / "packets" / f"{node.node_id}.md")
            log_file = str(self.state_dir / "logs" / f"{node.node_id}.log")
            pane_target = (
                f"{tmux_session}:0.2" if node.agent == "claude" else f"{tmux_session}:0.3"
            )
            pane_cmd = (
                f"{adapter.interactive_cmd.format(prompt_file=shlex.quote(pkt_file))} "
                f"| tee {shlex.quote(log_file)}"
            )

        if dry_run:
            return {
                "node_id": node_id,
                "agent": node.agent,
                "dry_run": True,
                "argv": argv,
                "tmux_target": pane_target if tmux_session else None,
                "tmux_cmd": pane_cmd if tmux_session else None,
                "packet_file": pkt_file,
                "raw_tokens": node.raw_tokens,
                "packet_tokens": node.packet_tokens,
                "compression_ratio": node.compression_ratio,
            }

        if tmux_session:
            live_target = _resolve_tmux_pane(tmux_session, node.agent)
            with self._lock:
                node.status = "running"
            subprocess.run(
                ["tmux", "send-keys", "-t", live_target, pane_cmd, "C-m"],
                check=True,
                cwd=self.repo_root,
                timeout=15,
            )
            return {
                "node_id": node_id,
                "status": "running",
                "mode": "tmux_pane",
                "tmux_target": live_target,
                "packet_file": pkt_file,
                "log_file": log_file,
            }

        with self._lock:
            node.status = "running"

        worker_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8:replace"}
        try:
            proc_p = self.workers.start(
                resolve_argv(argv),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                env=worker_env,
                cwd=self.repo_root,
            )
        except FileNotFoundError:
            with self._lock:
                node.status = "error"
                node.found = f"adapter executable not found: {argv[0]!r}"
                node.output_tail = ""
            return {
                "node_id": node_id,
                "status": "error",
                "returncode": 127,
                "found": node.found,
                "output_tail": "",
            }
        except (OSError, ValueError) as exc:
            with self._lock:
                node.status = "error"
                node.found = f"worker could not run: {exc}"[:240]
                node.output_tail = ""
            return {
                "node_id": node_id,
                "status": "error",
                "returncode": 126,
                "found": node.found,
                "output_tail": "",
            }
        try:
            out_raw, err_raw = proc_p.communicate(input=packet, timeout=timeout)
        except subprocess.TimeoutExpired:
            stop_worker(proc_p)
            try:
                proc_p.communicate(timeout=5)
            except Exception:
                pass
            with self._lock:
                node.status = "error"
                node.found = f"worker timed out after {timeout:.0f}s"
                node.output_tail = ""
            return {
                "node_id": node_id,
                "status": "error",
                "returncode": -1,
                "found": node.found,
                "output_tail": "",
            }
        except (OSError, ValueError) as exc:
            stop_worker(proc_p)
            try:
                proc_p.communicate(timeout=5)
            except Exception:
                pass
            with self._lock:
                node.status = "error"
                node.found = f"worker could not run: {exc}"[:240]
                node.output_tail = ""
            return {
                "node_id": node_id,
                "status": "error",
                "returncode": 126,
                "found": node.found,
                "output_tail": "",
            }
        out_text = (out_raw or "").strip()
        err_text = (err_raw or "").strip()
        ask_lines = [ln[4:].strip() for ln in out_text.splitlines() if ln.strip().startswith("ASK:")]
        with self._lock:
            node.output_tail = out_text[-1200:]
            if proc_p.returncode != 0:
                node.status = "error"
                node.found = (err_text or out_text or f"exit {proc_p.returncode}")[:240]
            elif ask_lines:
                ask_item = self.post_ask(node_id, ask_lines[-1])
                return {
                    "node_id": node_id,
                    "status": "waiting_input",
                    "ask": asdict(ask_item),
                    "returncode": proc_p.returncode,
                }
            else:
                node.status = "done"
                node.found = out_text.splitlines()[-1][:240] if out_text else "completed"
        return {
            "node_id": node_id,
            "status": node.status,
            "returncode": proc_p.returncode,
            "found": node.found,
            "output_tail": node.output_tail,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "repo_root": str(self.repo_root),
                "adapters": detect_installed_adapters(),
                "nodes": [
                    {k: v for k, v in asdict(n).items() if k != "packet_text"}
                    for n in self.nodes.values()
                ],
                "open_asks": [asdict(a) for a in self.asks.values() if a.status == "open"],
            }


# --------------------------------------------------------- Local HTTP/JSON Server


class _Refused(Exception):
    """A request the hub turns away, with the HTTP status to send."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class HubServer(ThreadingHTTPServer):
    """The broker's HTTP server. Holds this launch's token and removes its token file on close."""

    allow_reuse_address = os.name != "nt"  # on Windows a second hub could take the port of one that runs
    token: str = ""
    token_file: Path | None = None

    def server_close(self) -> None:
        super().server_close()
        if self.token_file is None:
            return
        file = Path(on_disk(self.token_file))
        try:
            if file.read_text(encoding="utf-8").strip() == self.token:
                file.unlink()
        except FileNotFoundError:
            pass


def _token_path(state_dir: Path, port: int) -> Path:
    return state_dir / f"hub-{port}.token"


def _write_private(path: Path, text: str) -> None:
    """Write `text` to a fresh file only this user can read (0600), never through a planted link."""
    path = Path(on_disk(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        fh.write(text)


def make_http_server(
    broker: NodeBroker,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    *,
    token: str | None = None,
) -> HubServer:
    """Create the local JSON API server.

    It answers only a local client holding this launch's token. It binds loopback
    only, and each request must name a loopback Host on the hub's port, carry no
    `Origin` or `Sec-Fetch-Site` header (so no web page can drive it, DNS rebinding
    included), and send the token in `X-Prism-Token`. POST bodies must be JSON, and
    a command to run is never taken from a request. The token is fresh each launch
    and written to `<state_dir>/hub-<port>.token`, readable by this user only.
    """
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"The hub binds loopback only ({' or '.join(LOOPBACK_HOSTS)}), not {host!r}.")

    class Handler(BaseHTTPRequestHandler):
        server: HubServer

        def log_message(self, fmt: str, *args: Any) -> None:
            return  # keep terminal panes clean

        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            # Read the body before any refusal, so the client gets the answer, not a reset.
            if self.headers.get("Transfer-Encoding") is not None:
                raise _Refused(411, "Transfer-Encoding is not supported; send Content-Length.")
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                raise _Refused(400, "Bad Content-Length.") from None
            if length < 0:
                raise _Refused(400, "Negative Content-Length.")
            if length > MAX_BODY_BYTES:
                raise _Refused(413, f"Body over {MAX_BODY_BYTES:,} bytes.")
            return self.rfile.read(length) if length > 0 else b""

        def _skip_body(self) -> None:
            """Read what is left of a refused request. If it arrives after we hang up, Windows drops our answer."""
            stop = time.monotonic() + 2
            max_drain = max(MAX_BODY_BYTES + 65_536, 4 * 1024 * 1024)
            drained = 0
            try:
                self.connection.shutdown(socket.SHUT_WR)
                while drained < max_drain:
                    rem = stop - time.monotonic()
                    if rem <= 0:
                        break
                    self.connection.settimeout(rem)
                    chunk = self.rfile.read1(65_536)
                    if not chunk:
                        break
                    drained += len(chunk)
            except OSError:
                pass

        def _check_caller(self) -> None:
            """Raise `_Refused` unless the request comes from a local client holding the token."""
            bound_port = str(self.server.server_address[1])
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            name, sep, host_port = host_hdr.rpartition(":")
            if not sep:
                name, host_port = host_hdr, bound_port
            if name not in LOOPBACK_HOSTS or host_port != bound_port:
                raise _Refused(403, "Host must be 127.0.0.1 or localhost on the hub's port.")
            if self.headers.get("Origin") is not None or self.headers.get("Sec-Fetch-Site") is not None:
                raise _Refused(403, "The hub does not answer web pages.")
            sent = (self.headers.get(TOKEN_HEADER) or "").strip().encode("utf-8", "replace")
            if not hmac.compare_digest(sent, self.server.token.encode("utf-8")):
                raise _Refused(401, f"Missing or wrong {TOKEN_HEADER} header.")

        def _parse_json(self, body: bytes) -> dict[str, Any]:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                raise _Refused(415, "Content-Type must be application/json.")
            if not body:
                return {}
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("The body must be a JSON object.")
            return data

        def _require_str_list(self, val: Any, field_name: str) -> list[str]:
            if val is None:
                return []
            if isinstance(val, (str, bytes)) or not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(f"{field_name!r} must be a JSON array of strings.")
            return val

        def do_GET(self) -> None:
            try:
                self._check_caller()
            except _Refused as refused:
                self._send(refused.status, {"error": str(refused)})
                return
            if self.path == "/health":
                self._send(200, {"ok": True})
            elif self.path == "/status":
                self._send(200, broker.snapshot())
            elif self.path.startswith("/packet/"):
                nid = self.path.split("/packet/", 1)[1].split("?", 1)[0]
                if not _NODE_ID_RE.fullmatch(nid):
                    self._send(400, {"error": f"Invalid node_id {nid!r}"})
                    return
                node = broker.nodes.get(nid)
                if node is None:
                    self._send(404, {"error": f"Unknown node {nid!r}"})
                else:
                    self._send(200, {"node_id": nid, "packet": node.packet_text, "tokens": node.packet_tokens})
            else:
                self._send(404, {"error": f"Unknown route {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_body()
                self._check_caller()
                data = self._parse_json(body)
                if self.path == "/nodes":
                    node = broker.add_node(
                        data["node_id"],
                        data["title"],
                        agent=data.get("agent", "claude"),
                        files=self._require_str_list(data.get("files"), "files"),
                        links_to=self._require_str_list(data.get("links_to"), "links_to"),
                        focus_ids=self._require_str_list(data.get("focus_ids"), "focus_ids"),
                        sidechain_key_ids=self._require_str_list(data.get("sidechain_key_ids"), "sidechain_key_ids"),
                        done_when=str(data.get("done_when", "")),
                        max_tokens=int(data.get("max_tokens", DEFAULT_MAX_TOKENS)),
                    )
                    self._send(201, {k: v for k, v in asdict(node).items() if k != "packet_text"})
                elif self.path == "/dispatch":
                    if "cmd_override" in data:
                        raise ValueError("cmd_override is not accepted over HTTP; a node runs its agent's adapter.")
                    res = broker.dispatch_node(
                        data["node_id"],
                        dry_run=bool(data.get("dry_run", False)),
                        tmux_session=data.get("tmux_session"),
                    )
                    self._send(200, res)
                elif self.path == "/duck":
                    node = broker.sidechain_duck(data["node_id"], self._require_str_list(data.get("key_ids"), "key_ids"))
                    self._send(200, {k: v for k, v in asdict(node).items() if k != "packet_text"})
                elif self.path == "/asks":
                    item = broker.post_ask(data["node_id"], data["question"])
                    self._send(201, asdict(item))
                elif self.path == "/answer":
                    item = broker.answer_ask(data["target"], data["answer"])
                    self._send(200, asdict(item))
                elif self.path == "/hydrate":
                    spans = broker.hydrate_node_spans(data["node_id"], self._require_str_list(data.get("event_ids"), "event_ids"))
                    self._send(200, {"node_id": data["node_id"], "spans": spans})
                elif self.path == "/complete":
                    node = broker.complete_node(data["node_id"], data.get("found", ""), status=data.get("status", "done"))
                    self._send(200, {k: v for k, v in asdict(node).items() if k != "packet_text"})
                else:
                    self._send(404, {"error": f"Unknown route {self.path}"})
            except _Refused as refused:
                self._send(refused.status, {"error": str(refused)})
                self._skip_body()
            except PermissionError as exc:
                self._send(403, {"error": str(exc)})
            except (KeyError, ValueError, TypeError) as exc:
                self._send(400, {"error": str(exc)})

    srv = HubServer((host, port), Handler)
    srv.token = token or secrets.token_urlsafe(32)
    srv.token_file = _token_path(broker.state_dir, srv.server_address[1])
    _write_private(srv.token_file, srv.token)
    return srv


# --------------------------------------------------------- Hyper + tmux Workspace


def render_hyper_workspace_script(
    repo_root: str,
    *,
    port: int = DEFAULT_PORT,
    session: str = "prism-hub",
    python_bin: str = sys.executable,
    ag_cmd: str = "agy",
) -> str:
    """Emit a ready-to-run Hyper + tmux launcher with 4 live panes:
      Pane 0: Prism Broker + Control Deck
      Pane 1: Claude fresh-node worker slot
      Pane 2: Antigravity (`agy` / `ag-sdk`) fresh-node worker slot
      Pane 3: Live status & open-asks watch board
    """
    _validate_tmux_session(session)
    if not isinstance(ag_cmd, str) or not re.fullmatch(r"[A-Za-z0-9._/@ -]{1,80}", ag_cmd):
        raise ValueError(f"Unsafe ag_cmd {ag_cmd!r}")
    py = shlex.quote(python_bin)
    repo = shlex.quote(repo_root)
    sess = shlex.quote(session)
    ag_safe = shlex.quote(ag_cmd)
    prism_root = shlex.quote(str(Path(__file__).resolve().parents[1]))
    deck_cmd = shlex.quote(
        f"PYTHONPATH={prism_root}:${{PYTHONPATH:-}} {py} -m prism.hub serve --repo {repo} --port {int(port)} --tmux-session {sess} & "
        f"BROKER_PID=$!; trap 'kill $BROKER_PID 2>/dev/null || true' EXIT; sleep 0.4; "
        f"PYTHONPATH={prism_root}:${{PYTHONPATH:-}} {py} -m prism.hub deck --repo {repo} --port {int(port)} --tmux {sess} || true; "
        f"printf '\\nControl Deck paused (broker still live on 127.0.0.1:%s).\\nRe-enter with: %s -m prism.hub deck --port %s --tmux %s\\n' "
        f"{int(port)} {py} {int(port)} {sess}; exec ${{SHELL:-/bin/zsh}}"
    )
    status_cmd = shlex.quote(
        f"while true; do clear; PYTHONPATH={prism_root}:${{PYTHONPATH:-}} {py} -m prism.hub status --repo {repo} --port {int(port)} 2>/dev/null "
        f"|| echo 'Starting broker...'; sleep 2; done"
    )
    ag_banner = shlex.quote(
        f"printf '=== ANTIGRAVITY NODE SLOT (%s) ===\\nAssign via Control Deck (`dispatch <ID> --pane`) or run: %s < .prism_hub/packets/<ID>.md\\n' "
        f"{ag_safe} {ag_safe}; exec ${{SHELL:-/bin/zsh}}"
    )
    return "\n".join([
        "#!/usr/bin/env bash",
        "# Prism Hub — Live Hyper + tmux Control Deck for Claude & Antigravity Nodes",
        "set -euo pipefail",
        f"REPO={repo}",
        f"PORT={int(port)}",
        f"SESSION={sess}",
        f"PY={py}",
        f"PRISM_PATH={prism_root}",
        'export PYTHONPATH="${PRISM_PATH}${PYTHONPATH:+:$PYTHONPATH}"',
        "",
        'if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p \'#S\' 2>/dev/null || true)" = "$SESSION" ]; then',
        '  echo "Already inside tmux session \'$SESSION\'. Detach first (Ctrl+B then d) and re-run." >&2',
        "  exit 1",
        "fi",
        "",
        'tmux kill-session -t "$SESSION" 2>/dev/null || true',
        "",
        "# Pane 0 (top-left): Local Node Broker (background) + Interactive Control Deck",
        "# Dropping out of `prism>` (q / Ctrl+D) keeps the broker + pane alive and falls back to an interactive shell.",
        f"DECK={deck_cmd}",
        'DECK_PANE=$(tmux new-session -d -P -F \'#{pane_id}\' -s "$SESSION" -n prism-hub -c "$REPO" "$DECK")',
        'tmux set-option -t "$SESSION" mouse on',
        'tmux set-environment -t "$SESSION" PYTHONPATH "$PYTHONPATH"',
        'tmux select-pane -t "$DECK_PANE" -T "prism-deck"',
        "",
        "# Right column top: Claude interactive/worker lane",
        'CLAUDE_PANE=$(tmux split-window -h -P -F \'#{pane_id}\' -t "$DECK_PANE" -c "$REPO" '
        '"printf \'=== CLAUDE NODE SLOT ===\\nAssign via Control Deck (`dispatch <ID> --pane`) or run: claude -p < .prism_hub/packets/<ID>.md\\n\'; exec ${SHELL:-/bin/zsh}")',
        'tmux select-pane -t "$CLAUDE_PANE" -T "prism-claude"',
        "",
        "# Left column bottom: Live status + open-asks watch",
        f'STATUS_PANE=$(tmux split-window -v -P -F \'#{{pane_id}}\' -t "$DECK_PANE" -c "$REPO" {status_cmd})',
        'tmux select-pane -t "$STATUS_PANE" -T "prism-status"',
        "",
        "# Right column bottom: Antigravity interactive/worker lane",
        f'AG_PANE=$(tmux split-window -v -P -F \'#{{pane_id}}\' -t "$CLAUDE_PANE" -c "$REPO" {ag_banner})',
        'tmux select-pane -t "$AG_PANE" -T "prism-ag"',
        "",
        'tmux select-pane -t "$DECK_PANE"',
        'tmux attach -t "$SESSION"',
        "",
    ])


# --------------------------------------------------------- HTTP Client & CLI


def _api(
    port: int,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
    *,
    token: str,
) -> dict[str, Any]:
    """Ask the hub on this computer. ``urllib`` would send the request, and the token, through a company's proxy."""
    hub = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    give_up = time.monotonic() + DEFAULT_DISPATCH_TIMEOUT + 30  # a worker may use all its time before the hub answers
    try:
        hub.request(method, path, data, {"Content-Type": "application/json", TOKEN_HEADER: token})
        while not select.select([hub.sock], [], [], 0.5)[0]:  # in steps, because Windows hears Ctrl+C only between them
            if time.monotonic() > give_up:
                raise TimeoutError("it took too long")
        if hub.sock is not None:
            hub.sock.settimeout(max(0.5, give_up - time.monotonic()))
        resp = hub.getresponse()
        answer = resp.read().decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(f"No answer from the hub on port {port}: {exc}. Is it still running?") from None
    finally:
        hub.close()
    if resp.status >= 400:
        raise SystemExit(f"HTTP {resp.status}: {answer}")
    return json.loads(answer)


def _client_state_dir(args: argparse.Namespace) -> Path:
    return (args.state_dir or args.repo / ".prism_hub").resolve()


def _client_token(port: int, state_dir: Path) -> str:
    """This launch's token: `PRISM_HUB_TOKEN` if set, else the file the hub wrote on start."""
    env_token = os.environ.get(TOKEN_ENV_VAR, "").strip()
    if env_token:
        return env_token
    path = _token_path(state_dir, port)
    try:
        return Path(on_disk(path)).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise SystemExit(
            f"No hub token at {path}. Is the hub running on port {port}? "
            f"Pass the --repo (and --state-dir) you gave `serve`, or set {TOKEN_ENV_VAR}."
        ) from None


def _print_status(snap: Mapping[str, Any]) -> None:
    print(f"=== PRISM HUB ({snap['repo_root']}) ===")
    ads = snap.get("adapters", {})
    ready_str = ", ".join(f"{k}:{'OK' if v.get('available') else 'missing'}" for k, v in ads.items())
    print(f"Harnesses: {ready_str}")
    nodes = snap.get("nodes", [])
    print(f"\nNodes ({len(nodes)}):")
    if not nodes:
        print("  (none yet — run: add N1 \"Title\" --agent claude --files a.py)")
    for n in nodes:
        print(
            f"  {n['node_id']:<8s} [{n['agent']:<6s}] {n['status']:<13s} | "
            f"{n['raw_tokens']:>6,d} -> {n['packet_tokens']:>5,d} tok ({n['compression_ratio']:.2f}x) | {n['title']}"
        )
    asks = snap.get("open_asks", [])
    if asks:
        print(f"\nOPEN USER ASKS ({len(asks)}):")
        for a in asks:
            print(f"  {a['ask_id']} [{a['node_id']}]: {a['question']}")


def _interactive_deck(port: int, token: str, *, state_dir: Path, tmux_session: str | None = None) -> int:
    usage = (
        "Commands: status | add <ID> <title> --agent claude|ag|ag-sdk --files ... "
        "| dispatch <ID> [--pane] [--dry-run] | duck <ID> <key_id> | answer <ASK|ID> <text> | quit"
    )
    print(f"Prism Hub Control Deck — {usage}")
    _utf8_stdio(sys.stdin, "replace")
    while True:
        try:
            raw = input("prism> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not raw:
            continue
        if raw in ("quit", "exit", "q"):
            return 0
        try:
            parts = split_command(raw)
            cmd = parts[0]
            if cmd == "status":
                _print_status(_api(port, "GET", "/status", token=token))
            elif cmd == "answer" and len(parts) >= 3:
                res = _api(port, "POST", "/answer", {"target": parts[1], "answer": " ".join(parts[2:])}, token=token)
                print(f"Answered {res['ask_id']} -> node {res['node_id']} updated (sidechain priority).")
            elif cmd == "duck" and len(parts) >= 3:
                res = _api(port, "POST", "/duck", {"node_id": parts[1], "key_ids": parts[2:]}, token=token)
                print(f"Sidechain ducked {res['node_id']}: {res['raw_tokens']} -> {res['packet_tokens']} tok ({res['compression_ratio']}x)")
            elif cmd == "dispatch" and len(parts) >= 2:
                payload: dict[str, Any] = {"node_id": parts[1], "dry_run": "--dry-run" in parts}
                if "--pane" in parts and tmux_session:
                    payload["tmux_session"] = tmux_session
                res = _api(port, "POST", "/dispatch", payload, token=token)
                print(json.dumps(res, indent=2))
            elif cmd == "add" and len(parts) >= 3:
                main(["add", "--port", str(port), "--state-dir", str(state_dir), *parts[1:]])
            else:
                print(usage)
        except (Exception, SystemExit) as exc:  # an HTTP error or a bad `add` line must not end the deck
            print(f"err: {exc}")


def _run_ag_sdk_stdin() -> int:
    """Thin adapter bridging stdin minimal packet to `google-antigravity` Python SDK."""
    import asyncio
    try:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig  # type: ignore
    except ImportError:
        print("ASK: google-antigravity SDK is not installed yet (`pip install google-antigravity`), or switch node to `--agent claude` / install `agy` CLI.")
        return 0
    prompt = _utf8_stdio(sys.stdin, "replace").read()

    async def _go() -> None:
        cfg = LocalAgentConfig(
            system_instructions="Work strictly on this minimal Prism node packet. If blocked on a human choice, reply with `ASK: <question>`.",
            capabilities=CapabilitiesConfig(),
        )
        async with Agent(cfg) as agent:
            resp = await agent.chat(prompt)
            async for tok in resp:
                sys.stdout.write(tok)
                sys.stdout.flush()
            print()

    asyncio.run(_go())
    return 0


@ends_quietly
def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    parser = argparse.ArgumentParser(description="Prism Hub — Local Node Broker & Hyper CLI for Claude + Antigravity.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Run the local HTTP/JSON Node Broker.")
    p_srv.add_argument("--repo", type=Path, default=Path.cwd())
    p_srv.add_argument("--host", default="127.0.0.1", choices=LOOPBACK_HOSTS)
    p_srv.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_srv.add_argument("--state-dir", type=Path, default=None, help="Optional state directory override.")
    p_srv.add_argument("--tmux-session", default=None, help="Optional tmux session name this broker is pinned to.")

    p_hyp = sub.add_parser("hyper", help="Emit (or launch) the Hyper + tmux 4-pane Control Deck.")
    p_hyp.add_argument("--repo", type=Path, default=Path.cwd())
    p_hyp.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_hyp.add_argument("--out", type=Path, help="Write executable script to path instead of stdout.")

    # Client commands find the hub by port and read its token from the hub's state directory.
    client = argparse.ArgumentParser(add_help=False)
    client.add_argument("--port", type=int, default=DEFAULT_PORT)
    client.add_argument("--repo", type=Path, default=Path.cwd(), help="The repo the hub serves (default: here).")
    client.add_argument("--state-dir", type=Path, default=None, help="The hub's --state-dir, if it was given one.")

    p_deck = sub.add_parser("deck", parents=[client], help="Attach interactive Control Deck prompt to a running broker.")
    p_deck.add_argument("--tmux", default=None, help="Optional tmux session name for `--pane` live dispatch.")

    sub.add_parser("status", parents=[client], help="Show live broker nodes, harnesses, and open user asks.")

    p_add = sub.add_parser("add", parents=[client], help="Add a node with automatic Prism multiband skeleton compression.")
    p_add.add_argument("node_id")
    p_add.add_argument("title")
    p_add.add_argument("--agent", default="claude", choices=tuple(DEFAULT_ADAPTERS.keys()))
    p_add.add_argument("--files", nargs="*", default=[])
    p_add.add_argument("--links-to", nargs="*", default=[])
    p_add.add_argument("--focus", nargs="*", default=[])
    p_add.add_argument("--duck-key", nargs="*", default=[])
    p_add.add_argument("--done-when", default="")

    p_disp = sub.add_parser("dispatch", parents=[client], help="Run a node in a fresh ephemeral worker context.")
    p_disp.add_argument("node_id")
    p_disp.add_argument("--dry-run", action="store_true")
    p_disp.add_argument("--tmux", default=None, help="Send worker command live to tmux session pane.")

    p_ask = sub.add_parser("ask", parents=[client], help="Post a human user-input ask from a node.")
    p_ask.add_argument("node_id")
    p_ask.add_argument("question")

    p_ans = sub.add_parser("answer", parents=[client], help="Answer an open ask (by ASK-id or node_id) with sidechain priority.")
    p_ans.add_argument("target")
    p_ans.add_argument("answer")

    sub.add_parser("_run-ag-sdk", help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    if args.cmd == "_run-ag-sdk":
        return _run_ag_sdk_stdin()
    if args.cmd == "serve":
        _require_path(parser, args.repo, folder=True)  # or a folder with a misspelled name is made, and served
        broker = NodeBroker(args.repo, state_dir=args.state_dir, allowed_tmux_session=args.tmux_session)
        try:
            srv = make_http_server(broker, host=args.host, port=args.port)
        except OSError as exc:
            raise SystemExit(f"The hub cannot start on port {args.port}: {exc}. Is another one running there? --port takes another port.") from None
        bind_host, bind_port = srv.server_address[:2]
        # Exit through `finally` on SIGTERM too, so the token file goes with the hub.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        print(f"LISTENING {bind_host}:{bind_port}", flush=True)
        print(f"Token for this launch: {srv.token_file}", file=sys.stderr, flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            try:
                broker.workers.stop()  # nobody is left to hear their answers
            finally:
                srv.server_close()
        return 0
    if args.cmd == "hyper":
        script = render_hyper_workspace_script(str(args.repo.resolve()), port=args.port)
        if args.out:
            out = Path(on_disk(args.out))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(script, encoding="utf-8")
            out.chmod(0o755)
            print(f"Wrote Hyper + tmux launcher to {args.out}")
        else:
            print(script, end="")
        return 0

    state_dir = _client_state_dir(args)
    token = _client_token(args.port, state_dir)
    if args.cmd == "deck":
        return _interactive_deck(args.port, token, state_dir=state_dir, tmux_session=args.tmux)
    if args.cmd == "status":
        _print_status(_api(args.port, "GET", "/status", token=token))
        return 0
    if args.cmd == "add":
        res = _api(args.port, "POST", "/nodes", {
            "node_id": args.node_id,
            "title": args.title,
            "agent": args.agent,
            "files": args.files,
            "links_to": args.links_to,
            "focus_ids": args.focus,
            "sidechain_key_ids": args.duck_key,
            "done_when": args.done_when,
        }, token=token)
        print(
            f"Added {res['node_id']} [{res['agent']}]: "
            f"{res['raw_tokens']:,} -> {res['packet_tokens']:,} tok ({res['compression_ratio']:.2f}x)"
        )
        return 0
    if args.cmd == "dispatch":
        res = _api(args.port, "POST", "/dispatch", {
            "node_id": args.node_id,
            "dry_run": args.dry_run,
            "tmux_session": args.tmux,
        }, token=token)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "ask":
        res = _api(args.port, "POST", "/asks", {"node_id": args.node_id, "question": args.question}, token=token)
        print(f"Opened {res['ask_id']} for {res['node_id']}: {res['question']}")
        return 0
    if args.cmd == "answer":
        res = _api(args.port, "POST", "/answer", {"target": args.target, "answer": args.answer}, token=token)
        print(f"Answered {res['ask_id']} -> {res['node_id']} ready.")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

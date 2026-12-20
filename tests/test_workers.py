"""Workers start and stop the same way on Windows and POSIX. Harmless stand-ins: no AI tool is called."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from prism import _workers, hub
from prism._tag_team_runners import build_claude_argv
from prism._workers import Workers, _batch_command, _npm_target, _split_windows, find_program, resolve_argv, split_command, stop_worker
from prism.driver_lang import normalize_tool_verb
from prism.hub import NodeBroker, _interactive_deck
from prism.replay import _CLAUDE_ALLOWED_TOOLS, ReplayArm, _run_check, run_replay_suite
from prism.tag_team import plan_tag_team, run_tag_team
from prism.watchdog import TrajectoryWatchdog

NPM = '@ECHO off\r\nSETLOCAL\r\nCALL :find_dp0\r\nendLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%" {flags} "%dp0%\\{target}" %*\r\n'
NPM_EXE = '@ECHO off\r\nSETLOCAL\r\nCALL :find_dp0\r\n"%dp0%\\{target}"   %*\r\n'
PNPM = '@IF EXIST "%~dp0\\node.exe" (\r\n  "%~dp0\\node.exe"  "%~dp0\\{target}" %*\r\n) ELSE (\r\n  node  "%~dp0\\{target}" %*\r\n)\r\n'

# Connects once it is up, starts a child that does the same, then neither ends by itself.
TREE = """
import socket, subprocess, sys, time
if len(sys.argv) == 2:
    subprocess.Popen([sys.executable, __file__, sys.argv[1], "child"])
    print("halfway", flush=True)
link = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
time.sleep(300)
"""

# Starts a helper. Both connect and answer one question; a "quick" worker ends at once instead and leaves its helper behind.
WITH_HELPER = """
import socket, subprocess, sys
port, part = sys.argv[1:]
if part != "helper":
    quiet = subprocess.DEVNULL  # or the tag team would wait for the helper, which holds the worker's output open
    subprocess.Popen([sys.executable, __file__, port, "helper"], stdin=quiet, stdout=quiet, stderr=quiet)
if part != "quick":
    link = socket.create_connection(("127.0.0.1", int(port)))
    link.sendall(link.recv(1))
"""
RUN = """
import sys
from prism._workers import Workers
workers = Workers()
workers.start([sys.executable, *sys.argv[1:]]).wait()
workers.stop()
"""


@pytest.fixture
def server():
    with socket.create_server(("127.0.0.1", 0)) as listening:
        listening.settimeout(30)
        yield listening


def _ended(link: socket.socket) -> bool:
    """The system closes a process's connection when the process ends, however it ends."""
    link.settimeout(30)
    try:
        return link.recv(1) == b""
    except ConnectionResetError:
        return True


def _touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def test_stop_worker_ends_the_worker_and_what_it_started(tmp_path: Path, server: socket.socket) -> None:
    script = _touch(tmp_path / "tree.py", TREE)
    proc = subprocess.Popen([sys.executable, str(script), str(server.getsockname()[1])], stdout=subprocess.PIPE, start_new_session=True)
    links: list[socket.socket] = []
    try:
        links = [server.accept()[0] for _ in range(2)]
        stop_worker(proc)
        assert [_ended(link) for link in links] == [True, True]
        assert proc.communicate(timeout=30)[0].split() == [b"halfway"]
        stop_worker(proc)  # already gone: nothing to do, nothing to raise
    finally:
        stop_worker(proc)
        if proc.poll() is None:
            proc.wait(timeout=10)
        for link in links:
            link.close()


@pytest.mark.parametrize("through", ["hub", "tag team"])
def test_a_worker_past_its_limit_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: socket.socket, through: str) -> None:
    script = _touch(tmp_path / "tree.py", TREE)
    argv = [sys.executable, str(script), str(server.getsockname()[1])]
    links: list[socket.socket] = []
    procs: list[subprocess.Popen] = []
    communicate = subprocess.Popen.communicate

    def limit_reached_once_both_are_up(self, input=None, timeout=None):
        if str(script) in self.args and not links:
            procs.append(self)
            links.extend(server.accept()[0] for _ in range(2))
            timeout = 0.2
        return communicate(self, input=input, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", limit_reached_once_both_are_up)
    try:
        if through == "hub":
            broker = NodeBroker(tmp_path, state_dir=tmp_path / "state")
            broker.add_node("N1", "slow")
            res = broker.dispatch_node("N1", cmd_override=argv, timeout=90)
            assert (res["status"], res["found"]) == ("error", "worker timed out after 90s")
            assert broker.nodes["N1"].status == "error"
        else:
            _touch(tmp_path / "repo" / "a.py", "def f():\n    return 1\n")
            plan = plan_tag_team(root=tmp_path / "repo", targets=["a.py"], task="audit", workers=1, budget_per_worker=1000)
            cmd = " ".join(f'"{arg}"' for arg in argv)
            res = run_tag_team(plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "state", timeout_seconds=90)
            (worker,) = res["results"]
            assert (worker["ok"], worker["exit_code"], worker["error"]) == (False, 124, "Timed out after 90s")
            (log,) = (tmp_path / "state").rglob("*.raw.log")
            assert "halfway" in log.read_text(encoding="utf-8")  # what it said before it was stopped is kept
        assert [_ended(link) for link in links] == [True, True]
    finally:
        for p in procs:
            stop_worker(p)
        for link in links:
            link.close()


@pytest.mark.parametrize("through", ["hub", "tag team", "replay"])
def test_ctrl_c_stops_the_worker_and_starts_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: socket.socket, through: str,
) -> None:
    """A worker costs money for as long as it runs, so none may go on after the run was ended."""
    argv = [sys.executable, str(_touch(tmp_path / "tree.py", TREE)), str(server.getsockname()[1])]
    repo = tmp_path / "repo"
    for name in ("a.py", "b.py", "test_a.py"):
        _touch(repo / name, "def f():\n    return 1\n")
    links: list[socket.socket] = []

    def ctrl_c_once_both_are_up(*args, **options):
        links.extend(server.accept()[0] for _ in range(2))
        raise KeyboardInterrupt

    try:
        if through == "hub":
            make = hub.make_http_server
            runs: list[threading.Thread] = []

            def make_with_one_worker(broker, **options):
                srv = make(broker, **options)
                broker.add_node("N1", "slow")
                run = threading.Thread(target=broker.dispatch_node, args=("N1",), kwargs={"cmd_override": argv}, daemon=True)
                runs.append(run)
                srv.serve_forever = lambda: run.start() or ctrl_c_once_both_are_up()
                return srv

            monkeypatch.setattr(hub, "make_http_server", make_with_one_worker)
            monkeypatch.setattr(hub.signal, "signal", lambda *args: None)
            try:
                assert hub.main(["serve", "--repo", str(repo), "--state-dir", str(tmp_path / "state"), "--port", "0"]) == 0
            finally:
                for run in runs:
                    run.join(timeout=5)
        elif through == "tag team":
            plan = plan_tag_team(root=repo, targets=["."], task="audit", workers=3, budget_per_worker=1000)
            assert len([w for w in plan.workers if w.stage == 1]) > 1
            monkeypatch.setattr("prism.tag_team.wait", ctrl_c_once_both_are_up)
            cmd = " ".join(f'"{arg}"' for arg in argv)
            with pytest.raises(KeyboardInterrupt):
                run_tag_team(plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "state", concurrency=1, timeout_seconds=20)
            (board,) = (tmp_path / "state").rglob("board.jsonl")
            assert board.read_text(encoding="utf-8").count('"worker_start"') == 1
        else:
            git = ["git", "-c", "user.name=t", "-c", "user.email=t@t.local"]
            for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "base"]):
                subprocess.run([*git, *args], cwd=repo, check=True)
            observe = TrajectoryWatchdog.observe
            monkeypatch.setattr(TrajectoryWatchdog, "observe", lambda self, role, text: ctrl_c_once_both_are_up() if text == "halfway" else observe(self, role, text))
            with pytest.raises(KeyboardInterrupt):
                run_replay_suite(repo, "HEAD", [ReplayArm(name="slow", prompt="do work")], custom_agent_cmd=argv, verbose=False)
        assert [_ended(link) for link in links] == [True, True]
    finally:
        for link in links:
            link.close()


@pytest.mark.skipif(os.name != "nt", reason="only Windows ends them for a program that was killed")
@pytest.mark.skipif("windowsapps" in sys.base_prefix.lower() and sys.prefix != sys.base_prefix, reason="a Python from the Microsoft Store: what it starts is in no job")
def test_workers_end_with_prism_even_if_it_is_killed_on_windows(tmp_path: Path, server: socket.socket) -> None:
    """Task Manager and Stop-Process end Prism alone, and no code of Prism runs then."""
    script = _touch(tmp_path / "worker.py", WITH_HELPER)
    prism = subprocess.Popen([sys.executable, "-c", RUN, str(script), str(server.getsockname()[1]), "slow"], cwd=Path(_workers.__file__).parents[1])
    links: list[socket.socket] = []
    try:
        for _ in range(2):
            links.append(server.accept()[0])
        prism.kill()
        assert [_ended(link) for link in links] == [True, True]
    finally:
        prism.kill()
        prism.wait(timeout=10)
        for link in links:
            link.close()


@pytest.mark.parametrize("through", ["workers", "tag team"])
def test_what_a_worker_left_running_goes_on_after_a_run_that_ended_as_planned(tmp_path: Path, server: socket.socket, through: str) -> None:
    worker = [str(_touch(tmp_path / "worker.py", WITH_HELPER)), str(server.getsockname()[1]), "quick"]
    _touch(tmp_path / "repo" / "a.py", "def f():\n    return 1\n")
    tag_team = [
        "-m", "prism.tag_team", "run", "--root", str(tmp_path / "repo"), "--paths", "a.py", "--task", "audit", "--workers", "1", "--exec",
        "--runner", "cmd", "--cmd-template", " ".join(f'"{arg}"' for arg in [sys.executable, *worker]), "--state-dir", str(tmp_path / "state"),
    ]
    run = [sys.executable, *(tag_team if through == "tag team" else ["-c", RUN, *worker])]
    assert subprocess.run(run, cwd=Path(_workers.__file__).parents[1], timeout=60).returncode == 0
    with server.accept()[0] as link:
        link.settimeout(30)
        link.sendall(b"?")
        assert link.recv(1) == b"?"


def test_tag_team_always_releases_workers_and_stop_releases_job_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import prism.tag_team as tt
    from prism._tag_team_plan import plan_tag_team

    stopped: list[bool] = []
    orig_stop = tt.Workers.stop
    monkeypatch.setattr(tt.Workers, "stop", lambda self: (stopped.append(True), orig_stop(self))[1])

    repo = tmp_path / "repo"
    _touch(repo / "a.py", "def f():\n    return 1\n")
    plan = plan_tag_team(str(repo), ["a.py"], "audit", workers=1)
    cmd = f'"{sys.executable}" -c "print(1)"'
    res = tt.run_tag_team(plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "s1")
    assert res["ok"] and len(stopped) == 1

    # Stage-loop exception (e.g. executor init failure) must still call workers.stop()
    def _boom_pool(*args, **kwargs):
        raise RuntimeError("executor init failed")

    monkeypatch.setattr(tt, "ThreadPoolExecutor", _boom_pool)
    with pytest.raises(RuntimeError, match="executor init failed"):
        tt.run_tag_team(plan, runner="cmd", cmd_template=cmd, execute=True, state_dir=tmp_path / "s2")
    assert len(stopped) == 2

    # Workers.stop() must still let_go() of its job if join() is interrupted
    w = _workers.Workers()
    released: list[bool] = []

    class _FakeJob:
        def let_go(self) -> None:
            released.append(True)

    class _FakeProc:
        returncode = None

    class _InterruptThread:
        def __init__(self, target=None, args=()):
            pass

        def start(self) -> None:
            pass

        def join(self) -> None:
            raise KeyboardInterrupt

    w._job = _FakeJob()
    w._started = [_FakeProc()]
    monkeypatch.setattr(_workers.threading, "Thread", _InterruptThread)
    with pytest.raises(KeyboardInterrupt):
        w.stop()
    assert released == [True] and w._job is None


@pytest.mark.skipif(os.name != "nt", reason="a Windows job")
def test_a_worker_may_start_a_program_outside_the_job_on_windows() -> None:
    """Windows refuses to start a program that asks to leave the job, unless the job allows it."""
    ask = [sys.executable, "-c", "import subprocess as s, sys; sys.exit(s.call([sys.executable, '-c', ''], creationflags=s.CREATE_BREAKAWAY_FROM_JOB))"]
    if subprocess.run(ask, capture_output=True, timeout=60).returncode:
        pytest.skip("refused without Prism, too: the tests run in a job that does not allow it")
    workers = Workers()
    try:
        assert workers.start(ask).wait(timeout=60) == 0
    finally:
        workers.stop()


def test_a_stopped_run_starts_no_worker() -> None:
    workers = Workers()
    workers.stop()
    with pytest.raises(OSError, match="stopped before this worker started"):
        workers.start([sys.executable, "-c", ""])


def test_workers_start_accepts_start_new_session_and_stop_dedups(monkeypatch: pytest.MonkeyPatch) -> None:
    workers = Workers()
    proc = workers.start([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    stopped: list[int] = []
    real_stop = _workers.stop_worker

    def spy_stop(p: subprocess.Popen) -> None:
        stopped.append(p.pid)
        real_stop(p)

    monkeypatch.setattr(_workers, "stop_worker", spy_stop)
    try:
        workers.stop()
        workers.stop()
    finally:
        real_stop(proc)
        proc.wait(timeout=5)
    assert stopped == [proc.pid]


def test_job_handles_null_failure_none_proc_handle_and_concurrent_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import types

    def make_api(create_ret: int | None = 42, limit_rets: list[int] | None = None):
        calls: list[tuple[str, tuple]] = []
        rets = list(limit_rets) if limit_rets is not None else [1, 1]

        def rec(name: str, ret: int | None = 1):
            def fn(*args):
                calls.append((name, args))
                if name == "SetInformationJobObject":
                    return rets.pop(0) if rets else 1
                return ret

            return fn

        api = types.SimpleNamespace(
            CreateJobObjectW=rec("CreateJobObjectW", create_ret),
            SetInformationJobObject=rec("SetInformationJobObject"),
            AssignProcessToJobObject=rec("AssignProcessToJobObject"),
            CloseHandle=rec("CloseHandle"),
        )
        return api, calls

    # 1. CreateJobObjectW returning NULL does not call SetInformationJobObject
    api_null, calls_null = make_api(create_ret=None)
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name: api_null, raising=False)
    job_null = _workers._Job()
    assert job_null._handle is None
    assert [name for name, _ in calls_null] == ["CreateJobObjectW"]

    # 2. Failed SetInformationJobObject in __init__ closes the handle cleanly
    api_fail, calls_fail = make_api(create_ret=77, limit_rets=[0])
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name: api_fail, raising=False)
    job_fail = _workers._Job()
    assert job_fail._handle is None
    assert [name for name, _ in calls_fail] == ["CreateJobObjectW", "SetInformationJobObject", "CloseHandle"]

    # 3. proc._handle=None stays tracked and concurrent stop() closes the job handle once
    api_ok, calls_ok = make_api(create_ret=99, limit_rets=[1, 1])
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name: api_ok, raising=False)
    monkeypatch.setattr(_workers, "_WINDOWS", True)
    workers = _workers.Workers()
    fake_proc = types.SimpleNamespace(_handle=None, returncode=None, pid=12345)
    monkeypatch.setattr(_workers.subprocess, "Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr(_workers, "stop_worker", lambda p: None)
    assert workers.start(["echo", "hi"]) is fake_proc
    assert workers._started == [fake_proc]

    barrier = threading.Barrier(2)

    def stop_at_once() -> None:
        barrier.wait()
        workers.stop()

    threads = [threading.Thread(target=stop_at_once) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert [name for name, _ in calls_ok].count("CloseHandle") == 1
    assert [name for name, _ in calls_ok].count("AssignProcessToJobObject") == 0

    # 4. Failed limit-clear in let_go() skips CloseHandle so survivors are not killed
    api_keep, calls_keep = make_api(create_ret=88, limit_rets=[1, 0])
    monkeypatch.setattr(ctypes, "WinDLL", lambda _name: api_keep, raising=False)
    job_keep = _workers._Job()
    job_keep.let_go()
    assert job_keep._handle is None
    assert [name for name, _ in calls_keep] == [
        "CreateJobObjectW",
        "SetInformationJobObject",
        "SetInformationJobObject",
    ]


def test_hub_closes_server_even_on_second_ctrl_c(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []
    make = hub.make_http_server

    def make_srv(broker, **options):
        srv = make(broker, **options)
        real_close = srv.server_close
        srv.server_close = lambda: closed.append(True) or real_close()
        srv.serve_forever = lambda: (_ for _ in ()).throw(KeyboardInterrupt)
        broker.workers.stop = lambda: (_ for _ in ()).throw(KeyboardInterrupt)
        return srv

    monkeypatch.setattr(hub, "make_http_server", make_srv)
    monkeypatch.setattr(hub.signal, "signal", lambda *args: None)
    with pytest.raises(KeyboardInterrupt):
        hub.main(["serve", "--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"), "--port", "0"])
    assert closed == [True]


def test_hub_reports_a_worker_that_cannot_start(tmp_path: Path) -> None:
    broker = NodeBroker(tmp_path, state_dir=tmp_path / "state")
    broker.add_node("N1", "broken")
    res = broker.dispatch_node("N1", cmd_override=[str(_touch(tmp_path / "not_a_program.txt", "hello"))], timeout=30)
    assert res["status"] == broker.nodes["N1"].status == "error"


@pytest.mark.parametrize(
    "launcher, target, starts",
    [
        (NPM, "node_modules\\@openai\\codex\\bin\\codex.js", ["node.exe", "codex.js"]),
        (NPM.replace("{flags}", "--no-warnings=DEP0040 --max-old-space-size=4096"), "node_modules\\gemini\\index.mjs",
         ["node.exe", "--no-warnings=DEP0040", "--max-old-space-size=4096", "index.mjs"]),
        (NPM_EXE, "node_modules\\claude\\bin\\claude.exe", ["claude.exe"]),
        (PNPM, "global\\5\\node_modules\\codex\\codex.js", ["node.exe", "codex.js"]),
    ],
)
def test_an_npm_launcher_is_replaced_by_what_it_starts(tmp_path: Path, launcher: str, target: str, starts: list[str]) -> None:
    _touch(tmp_path / "node.exe")
    _touch(tmp_path / target.replace("\\", "/"))
    shim = _touch(tmp_path / "tool.cmd", launcher.replace("{flags}", "").replace("{target}", target))
    found = _npm_target(str(shim))
    assert found is not None
    assert [os.path.basename(part) if os.path.isfile(part) else part for part in found] == starts


def test_a_launcher_of_a_launcher_is_followed_but_other_batch_files_are_not(tmp_path: Path) -> None:
    _touch(tmp_path / "node.exe")
    _touch(tmp_path / "lib" / "node.exe")
    _touch(tmp_path / "lib" / "cli.js")
    _touch(tmp_path / "lib" / "tool.cmd", NPM.format(flags="", target="cli.js"))
    yarn = _touch(tmp_path / "tool.cmd", '@"%~dp0\\lib\\tool.cmd"   %*\r\n')
    assert _npm_target(str(yarn)) == [str(tmp_path / "lib" / "node.exe"), str(tmp_path / "lib" / "cli.js")]
    loop = _touch(tmp_path / "loop.cmd", '@"%~dp0\\loop.cmd"   %*\r\n')
    missing = _touch(tmp_path / "missing.cmd", NPM.format(flags="", target="gone.js"))
    own = _touch(tmp_path / "own.cmd", "@python worker.py %*\r\n")
    assert [_npm_target(str(p)) for p in (loop, missing, own, tmp_path / "absent.cmd")] == [None] * 4


def test_windows_finds_a_tool_on_path_and_never_in_the_current_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, tools = tmp_path / "repo", tmp_path / "tools"
    _touch(repo / "claude.exe")
    _touch(tools / "codex")  # npm writes a shell script of the same name next to the batch file
    codex = _touch(tools / "codex.cmd", NPM.format(flags="", target="codex.js"))
    script, node = _touch(tools / "codex.js"), _touch(tools / "node.exe")
    monkeypatch.setattr(_workers, "_WINDOWS", True)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(tools)]))
    monkeypatch.chdir(repo)
    assert find_program("codex") == str(codex)
    assert resolve_argv(["codex", "exec", "a|b", 'c="d"']) == [str(node), str(script), "exec", "a|b", 'c="d"']
    assert find_program("claude") is None
    with pytest.raises(FileNotFoundError):
        resolve_argv(["claude", "-p"])


@pytest.mark.skipif(os.name != "nt", reason="only Windows looks for a program in the current folder")
def test_a_git_that_lies_in_the_project_is_never_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Someone who looks at a project they just cloned must not run a program from it. Their own check may be one."""
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)  # some editors set it for what they start
    project = tmp_path / "project"
    _touch(project / "pay.py", "def pay(hours):\n    return hours\n")
    _touch(project / "check.bat", "@echo 1 passed\n")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t.local", "commit", "-q", "-m", "base"]):
        subprocess.run(["git", *args], cwd=project, check=True)
    shutil.copy(Path(os.environ["SystemRoot"], "System32", "hostname.exe"), project / "git.exe")
    spec = {"repo": ".", "base_commit": "HEAD", "gold_commit": "HEAD", "verify_cmd": "check.bat", "arms": [{"name": "plain", "prompt": "x"}]}
    _touch(project / "spec.json", json.dumps(spec))

    def prism(*argv: str) -> tuple[int, str]:
        env = {**os.environ, "PYTHONPATH": str(Path(_workers.__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, *argv], cwd=project, env=env, capture_output=True, encoding="utf-8", timeout=120)
        return proc.returncode, proc.stdout + proc.stderr

    code, out = prism("-m", "prism", "timelapse", ".", "--file", "pay.py", "--symbol", "pay")
    assert (code, "1 file commits" in out) == (0, True), out
    code, out = prism("-m", "prism.replay", "--spec", "spec.json", "--dry-run")
    assert (code, "PASS" in out) == (0, True), out


@pytest.mark.skipif(os.name != "nt", reason="only Windows hands a program its arguments in one line")
@pytest.mark.parametrize(
    ("line", "shown", "not_shown"),
    [
        (r'"my project\"', "## my project/pay.py", "error"),
        (r'focus "my project\" --task "find the pay"', "pay.py  (bm25", "error"),
        (r'focus --task "find the pay" "my project\"', "pay.py  (bm25", "error"),
        (r'focus --task "find the pay" "my project\\"', "pay.py  (bm25", "error"),
        (r'mcp-config --root "my project\"', "my project", r'my project\"'),
        (r'focus "my project" --task "pay in \"my project\" again"', "pay.py  (bm25", "error"),
        (r'focus "my project" --task "the \" in pay"', "pay.py  (bm25", "error"),
        (r'"no project\"', "no such file or folder", "pay.py"),
    ],
    ids=["folder", "task after it", "task before it", "PowerShell 7", "setup", "folder in a task", "quote in a task", "no such folder"],
)
def test_a_folder_may_end_the_way_powershells_tab_key_ends_it(tmp_path: Path, line: str, shown: str, not_shown: str) -> None:
    """``prism 'my project\\'``: Windows takes that last backslash to quote the quote, and the rest of the line with it."""
    _touch(tmp_path / "my project" / "pay.py", "def pay(hours):\n    return hours\n")
    env = {**os.environ, "PYTHONPATH": str(Path(_workers.__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(f'"{sys.executable}" -m prism {line}', cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=60)
    out = proc.stdout + proc.stderr
    assert shown in out and not_shown not in out, out


def test_mend_folder_arguments_guards_parity_unc_null_and_local_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify even-backslash parity, zero UNC isdir probes, NULL/short-count guards, and LocalFree on all platforms."""
    import types
    from prism import _safe_io

    real_dir = tmp_path / "my project"
    real_dir.mkdir()
    orig_argv = ["python", "-m", "prism", 'my project" --task "x"']
    argv = ["-m", 'my project" --task "x"']
    monkeypatch.setattr(sys, "orig_argv", list(orig_argv), raising=False)
    monkeypatch.setattr(sys, "argv", list(argv))
    monkeypatch.setattr(os, "name", "nt")

    isdir_seen: list[str] = []
    real_isdir = os.path.isdir

    def spy_isdir(p: str) -> bool:
        isdir_seen.append(p)
        return real_isdir(p.rstrip("\\"))

    monkeypatch.setattr(os.path, "isdir", spy_isdir)

    freed: list[object] = []
    split_inputs: list[str] = []
    cmd_line = f'python -m prism "{real_dir}\\" "{real_dir}\\\\" "\\\\evil.invalid\\share\\" "//evil.invalid/share\\"'
    returned_tokens: list[str] | None = ["python", "-m", "prism", f"{real_dir}\\", f"{real_dir}\\", "unc1", "unc2"]

    def _get_cmd() -> str:
        return cmd_line

    def _local_free(ptr: object) -> int:
        freed.append(ptr)
        return 0

    def _split_argv(s: str, cnt_ref: object) -> object:
        split_inputs.append(s)
        if returned_tokens is None:
            return None
        cnt_ref.value = len(returned_tokens)
        return returned_tokens

    fake_k32 = types.SimpleNamespace(GetCommandLineW=_get_cmd, LocalFree=_local_free)
    fake_s32 = types.SimpleNamespace(CommandLineToArgvW=_split_argv)
    fake_ctypes = types.ModuleType("ctypes")
    fake_ctypes.c_wchar_p = object
    fake_ctypes.c_void_p = object
    fake_ctypes.c_int = lambda: types.SimpleNamespace(value=0)
    fake_ctypes.POINTER = lambda x: x
    fake_ctypes.byref = lambda x: x
    fake_ctypes.WinDLL = lambda name: fake_k32 if name == "kernel32" else fake_s32
    monkeypatch.setitem(sys.modules, "ctypes", fake_ctypes)

    _safe_io._mend_folder_arguments()
    # Only the odd-backslash real_dir was doubled; even-backslash and UNC args stayed untouched, and LocalFree ran
    assert f'"{real_dir}\\\\"' in split_inputs[0]
    assert f'"{real_dir}\\\\\\\\"' not in split_inputs[0]
    assert not any(p.startswith(("\\\\", "//")) for p in isdir_seen), isdir_seen
    assert len(freed) == 1
    assert sys.argv[1:] == returned_tokens[3:]

    # NULL return and short count must leave sys.argv intact
    for bad_ret in (None, ["python"]):
        monkeypatch.setattr(sys, "argv", list(argv))
        returned_tokens = bad_ret
        _safe_io._mend_folder_arguments()
        assert sys.argv == argv


@pytest.mark.skipif(os.name != "nt", reason="elsewhere the shell does this before a command starts")
@pytest.mark.parametrize(
    ("line", "shown", "not_shown"),
    [
        (r"src\*.py", ["## src/mail.py", "## src/pay.py"], "notes"),
        ("src/pa?.py", ["## src/pay.py"], "mail"),
        (r'"my project\*.py"', ["## my project/stock.py"], "error"),
        (r"**\*.py", ["## app/[id]/page.py", "## my project/stock.py", "## src/pay.py"], "notes"),
        (r"app\[id]\*.py", ["## app/[id]/page.py"], "app/i/"),
        (r"~\work", ["home/work/hours.py"], "error"),
        ("~", ["home/work/hours.py"], "error"),
        ("~/work/*.py", ["home/work/hours.py"], "error"),
        (r"src\*.cob", [r"no such file or folder: src\*.cob"], "pay.py"),
        (r'focus src --task "who calls pay in src\*.py?"', ["pay.py  (bm25"], "error"),
    ],
    ids=["stars", "question mark", "folder with a space", "all folders", "brackets in a name", "folder at home", "home", "stars at home", "no match", "stars in a task"],
)
def test_patterns_and_the_home_folder_work_in_powershell_and_cmd(tmp_path: Path, line: str, shown: list[str], not_shown: str) -> None:
    for name in ("src/pay.py", "src/mail.py", "my project/stock.py", "app/[id]/page.py", "app/i/page.py", "home/work/hours.py"):
        _touch(tmp_path / name, f"def {Path(name).stem}(hours):\n    return hours\n")
    _touch(tmp_path / "src" / "notes.md", "# Notes\n")
    env = {**os.environ, "PYTHONPATH": str(Path(_workers.__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8", "USERPROFILE": str(tmp_path / "home")}
    proc = subprocess.run(f'"{sys.executable}" -m prism {line}', cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=60)
    out = proc.stdout + proc.stderr
    assert all(part in out for part in shown) and not_shown not in out, out


@pytest.mark.skipif(os.name != "nt", reason="elsewhere the shell does this before a command starts")
def test_an_option_never_makes_a_folder_called_tilde(tmp_path: Path) -> None:
    _touch(tmp_path / "pay.py", "def pay(hours):\n    return hours\n")
    (tmp_path / "home").mkdir()
    env = {**os.environ, "PYTHONPATH": str(Path(_workers.__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8", "USERPROFILE": str(tmp_path / "home")}
    line = r"brief --paths pay.py --task pay --out-dir ~\briefs"
    proc = subprocess.run(f'"{sys.executable}" -m prism.tag_team {line}', cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=60)
    assert (proc.returncode, len(list((tmp_path / "home" / "briefs").glob("*.md"))), (tmp_path / "~").exists()) == (0, 1, False), proc.stderr


def test_a_network_folder_in_a_task_is_not_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    from prism import _safe_io

    looked: list[str] = []
    typed = [
        "prism",
        "--task", "*",
        "--cmd-template", "a?",
        "-?",
        r"  \\evil.invalid\share\*.py",
        r"\\evil.invalid\share\*.py",
        "//evil.invalid/share/?",
        r"--out-dir=~\briefs",
        "~",
    ]
    monkeypatch.setattr(sys, "argv", list(typed))
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(_safe_io.os.path, "expanduser", lambda p: p.replace("~", "/fakehome", 1))
    monkeypatch.setattr(_safe_io.glob, "glob", lambda pattern, **_: looked.append(pattern) or ["matched.py"])
    _safe_io._expand_arguments()
    assert looked == []
    assert sys.argv[:-2] == typed[:-2]
    assert sys.argv[-2:] == [r"--out-dir=/fakehome\briefs", "/fakehome"]

    # Leading-dash glob matches are disambiguated, and glob errors fall back cleanly to the typed argument
    monkeypatch.setattr(sys, "argv", ["prism", "*.py", "bad\x00*"])
    def _fake_glob(pattern: str, **_: object) -> list[str]:
        if "\x00" in pattern:
            raise ValueError("embedded null byte")
        return ["-flag.py", "ok.py"]
    monkeypatch.setattr(_safe_io.glob, "glob", _fake_glob)
    _safe_io._expand_arguments()
    assert sys.argv == ["prism", os.path.join(".", "-flag.py"), "ok.py", "bad\x00*"]


def test_arguments_cmd_would_change_are_refused_not_passed() -> None:
    assert _batch_command("C:\\my tools\\x.cmd", ["a|b", "C:\\dir\\"]) == '"C:\\my tools\\x.cmd" "a|b" "C:\\dir\\\\"'
    for bad in ('say "hi"', "%PATH%", "one\ntwo"):
        with pytest.raises(ValueError, match="cmd.exe would change"):
            _batch_command("x.cmd", [bad])


def test_windows_commands_keep_their_backslashes() -> None:
    assert _split_windows('C:\\Python\\python.exe -c "print(\'hi\')" \'C:\\my repo\\a.py\' --say="a \\"b\\""') == [
        "C:\\Python\\python.exe", "-c", "print('hi')", "C:\\my repo\\a.py", '--say=a "b"',
    ]
    assert _split_windows('  "" "C:\\dir\\"  ') == ["", "C:\\dir\\"]
    with pytest.raises(ValueError, match="No closing quotation"):
        _split_windows('python "worker.py')
    assert split_command(f'"{sys.executable}" -V') == [sys.executable, "-V"]


@pytest.mark.skipif(os.name != "nt", reason="runs a real batch file")
def test_a_batch_file_gets_its_arguments_unchanged_on_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    echo = _touch(tmp_path / "echo.py", "import json, sys\nprint(json.dumps([sys.argv[1:], sys.stdin.read()]))\n")
    launcher = _touch(tmp_path / "my tools" / "claude.cmd")
    launcher.write_text(f'@"{sys.executable}" "{echo}" %*\n', encoding="oem")  # as cmd reads it
    monkeypatch.setenv("PATH", str(tmp_path / "my tools") + os.pathsep + os.environ["PATH"])
    args = ["a b", "c&d|e", "(f) <g>", "^h", "C:\\dir\\", "it's; !i!", ""]
    proc = subprocess.run(resolve_argv(["claude", *args]), input="brief", capture_output=True, text=True, timeout=60)
    assert json.loads(proc.stdout) == [args, "brief"], proc.stderr
    broker = NodeBroker(tmp_path, state_dir=tmp_path / "state")
    broker.add_node("N1", "t", agent="claude")
    assert broker.dispatch_node("N1", timeout=60)["status"] == "done"
    assert '[["-p", "--output-format", "text"]' in broker.nodes["N1"].output_tail


def test_a_worker_gets_a_network_folder_by_its_drive_letter(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Prism resolves ``Z:\shop`` to ``\\server\share\shop``. Started there, ``cmd.exe`` goes to the Windows folder instead."""
    started: list[dict[str, object]] = []
    workers = Workers()
    workers._job = None

    def no_such_library(name: str) -> None:
        raise OSError(f"{name} not found")

    monkeypatch.setattr(ctypes, "WinDLL", no_such_library, raising=False)
    assert _workers._network_drives() == []
    monkeypatch.setattr(_workers, "_WINDOWS", True)
    monkeypatch.setattr(_workers, "_network_drives", lambda: [("X:", r"\\server\crew\north"), ("Y:", r"\\server\sha"), ("Z:", r"\\Server\Share")])
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **options: started.append(options) or SimpleNamespace(returncode=0))
    for argv in (["tool.exe"], '"tool.cmd"'):  # resolve_argv returns text for a batch file
        for folder, letter in ((r"\\server\share\shop\src", r"Z:\shop\src"), (r"\\SERVER\crew\north", "X:\\"), (r"C:\shop", r"C:\shop")):
            workers.start(argv, cwd=folder)
            assert started.pop()["cwd"] == letter
        workers.start(argv)
        assert "cwd" not in started.pop()
    workers.start(["tool.exe"], cwd=r"\\server\shared\shop")  # no letter, and this one can work there without
    assert started.pop()["cwd"] == r"\\server\shared\shop"
    with pytest.raises(OSError, match=re.escape(r'net use * "\\server\shared"')):
        workers.start('"tool.cmd"', cwd=r"\\server\shared\shop")
    assert started == []


def test_network_folder_edge_cases_and_plain_form_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from prism import _safe_io

    # _plain_form requires an ASCII drive letter and _leave_the_long_form tolerates OSError from getcwd()
    assert _safe_io._plain_form(r"\\?\1:\shop") == r"\\?\1:\shop"
    assert _safe_io._plain_form("\\\\?\\é:\\shop") == "\\\\?\\é:\\shop"
    assert _safe_io._plain_form(r"\\?\unc\server\share\shop") == r"\\server\share\shop"
    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "nt")
        mp.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(OSError("cwd gone")))
        _safe_io._leave_the_long_form()

    # Local extended-length \\?\C:\shop. must NOT be misclassified as an unmapped UNC network share
    monkeypatch.setattr(
        _workers,
        "_network_drives",
        lambda: [("Y:", r"\\server\share\\"), ("Z:", r"\\server\share\sub")],
    )
    dotted = r"\\?\C:\shop." if os.name == "nt" else r"C:\shop."  # only Windows knows that it drops the dot in the second form
    assert _workers._folder_to_work_in(r"\\?\C:\shop.", batch_file=True) == dotted
    # Longest-prefix match + trailing backslash normalization + forward-slash UNC + long-form UNC fallback
    assert _workers._folder_to_work_in(r"\\server\share\sub\app", batch_file=True) == r"Z:\app"
    assert _workers._folder_to_work_in(r"\\server\share\other", batch_file=True) == r"Y:\other"
    assert _workers._folder_to_work_in("//server/share/sub/app", batch_file=True) == r"Z:\app"
    assert _workers._folder_to_work_in(r"\\?\UNC\server\share\sub\app", batch_file=True) == r"Z:\app"
    with pytest.raises(OSError, match=re.escape(r'net use * "\\other\share"')):
        _workers._folder_to_work_in(r"\\?\UNC\other\share\app", batch_file=True)


@pytest.mark.skipif(os.name != "nt", reason="runs a real batch file")
def test_a_batch_file_works_in_the_project_not_in_the_windows_folder(tmp_path: Path) -> None:
    tool = _touch(tmp_path / "where.cmd", "@cd\r\n")
    proc = Workers().start(resolve_argv([str(tool)]), cwd="\\\\?\\" + str(tmp_path), stdout=subprocess.PIPE, encoding="oem")
    assert os.path.samefile(proc.communicate(timeout=60)[0].strip(), tmp_path)
    for letter, folder in _workers._network_drives():  # those of this PC, if it has any
        assert re.fullmatch("[A-Z]:", letter) and folder.startswith("\\\\")


def test_split_windows_handles_list2cmdline_roundtrips_and_unclosed_backslashes() -> None:
    cases = [
        ["tool", "C:\\my dir\\", "two words", 'a "quoted" arg', "C:\\end\\\\"],
        ["tool", r'foo\"bar', r'a\\b\\"c', "", "after-empty"],
        ["tool", r"\\", r"\\\"", 'a"b"c', 'x" "y', 'a "', r"\\server\share\dir\\"],
    ]
    for parts in cases:
        assert _split_windows(subprocess.list2cmdline(parts)) == parts
    # Linear-time even on long unclosed backslash runs (no regex backtracking)
    with pytest.raises(ValueError, match="No closing quotation"):
        _split_windows('"' + "\\" * 20000)


def test_npm_target_strips_doubled_separators_and_checks_node_shims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools, shims = tmp_path / "tools", tmp_path / "shims"
    app = _touch(tools / "lib" / "app.js")
    shim = _touch(tools / "tool.cmd", '@"%~dp0\\\\lib\\app.js" %*\r\n')
    real_node = _touch(shims / "bin" / "node.exe")
    chained_node_cmd = _touch(shims / "node.cmd", '@"%~dp0\\bin\\node.exe" %*\r\n')
    opaque_node_cmd = _touch(shims / "opaque.cmd", "@echo nope %*\r\n")

    # Doubled backslash stays anchored inside tools/, and chained node.cmd resolves to node.exe
    monkeypatch.setattr(_workers, "find_program", lambda name: str(chained_node_cmd) if name == "node" else None)
    assert _npm_target(str(shim)) == [str(real_node), str(app)]

    # Opaque node.cmd must NOT be returned as a direct list (falls back cleanly to batch checks)
    monkeypatch.setattr(_workers, "find_program", lambda name: str(opaque_node_cmd) if name == "node" else None)
    assert _npm_target(str(shim)) is None

    # Recursion depth boundary (> 2) terminates cleanly
    c3 = _touch(shims / "c3.cmd", '@"%~dp0\\bin\\node.exe" %*\r\n')
    c2 = _touch(shims / "c2.cmd", '@"%~dp0\\c3.cmd" %*\r\n')
    c1 = _touch(shims / "c1.cmd", '@"%~dp0\\c2.cmd" %*\r\n')
    c0 = _touch(shims / "c0.cmd", '@"%~dp0\\c1.cmd" %*\r\n')
    assert _npm_target(str(c1)) == [str(real_node)]  # depth 0 -> 1 -> 2
    assert _npm_target(str(c0)) is None  # depth 3 exceeds cap


def test_resolve_argv_rejects_empty_command() -> None:
    for bad in ([], [""]):
        with pytest.raises(ValueError, match="empty"):
            resolve_argv(bad)


@pytest.mark.parametrize("exc_cls", [ValueError, OSError, FileNotFoundError])
def test_hub_stops_worker_on_communicate_errors_and_clears_stale_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: socket.socket, exc_cls: type[Exception],
) -> None:
    script = _touch(tmp_path / "tree.py", TREE)
    argv = [sys.executable, str(script), str(server.getsockname()[1])]
    links: list[socket.socket] = []
    procs: list[subprocess.Popen] = []
    real_communicate = subprocess.Popen.communicate

    def fail_once_both_are_up(self, input=None, timeout=None):
        if str(script) in self.args and not links:
            procs.append(self)
            links.extend(server.accept()[0] for _ in range(2))
            raise exc_cls("simulated communicate failure")
        return real_communicate(self, input=input, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", fail_once_both_are_up)
    broker = NodeBroker(tmp_path, state_dir=tmp_path / "state")
    broker.add_node("N1", "prev")
    broker.nodes["N1"].output_tail = "stale previous output"
    try:
        res = broker.dispatch_node("N1", cmd_override=argv, timeout=30)
        assert res["status"] == "error"
        assert res["returncode"] == 126
        assert broker.nodes["N1"].output_tail == ""
        assert len(links) == 2
        assert [_ended(link) for link in links] == [True, True]
    finally:
        for p in procs:
            stop_worker(p)
            if p.poll() is None:
                p.wait(timeout=10)
        for link in links:
            link.close()


def test_tag_team_handles_resolve_errors_and_preserves_timeout_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _touch(tmp_path / "repo" / "a.py", "def f():\n    return 1\n")
    plan = plan_tag_team(root=tmp_path / "repo", targets=["a.py"], task="audit", workers=1, budget_per_worker=1000)

    # 1. resolve_argv ValueError (e.g. batch refusal) returns clean worker error exit_code=1
    monkeypatch.setattr("prism.tag_team.resolve_argv", lambda argv: (_ for _ in ()).throw(ValueError("cmd.exe would change")))
    res_err = run_tag_team(plan, runner="cmd", cmd_template="fake", execute=True, state_dir=tmp_path / "s1", timeout_seconds=10)
    (w_err,) = res_err["results"]
    assert (w_err["ok"], w_err["exit_code"]) == (False, 1)
    assert "ValueError" in w_err["error"]

    # 2. If post-kill communicate() raises a second TimeoutExpired with bytes, prefer newer partial bytes
    monkeypatch.setattr("prism.tag_team.resolve_argv", lambda argv: argv)
    calls = {"n": 0}

    class _FakeProcRetryTimeout:
        pid = 999999
        returncode = -9  # as poll() says: stopped, so the end of the run has nothing left to stop

        def communicate(self, input=None, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout, output=b"saved\n", stderr=b"err1\n")
            raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout, output=b"saved\nmore\xff\n", stderr=b"err1\nerr2\n")

        def poll(self):
            return -9

        def kill(self):
            pass

    monkeypatch.setattr("prism.tag_team.subprocess.Popen", lambda *a, **k: _FakeProcRetryTimeout())
    monkeypatch.setattr("prism.tag_team.stop_worker", lambda proc: None)
    res_to = run_tag_team(plan, runner="cmd", cmd_template="fake", execute=True, state_dir=tmp_path / "s2", timeout_seconds=5)
    (w_to,) = res_to["results"]
    assert (w_to["ok"], w_to["exit_code"]) == (False, 124)
    (log,) = (tmp_path / "s2").rglob("*.raw.log")
    txt = log.read_text(encoding="utf-8")
    assert "saved\nmore\ufffd" in txt and "err1\nerr2" in txt

    # 3. If post-kill communicate() fails with OSError, first TimeoutExpired bytes still survive
    calls["n"] = 0

    class _FakeProcRetryOSError(_FakeProcRetryTimeout):
        def communicate(self, input=None, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout, output=b"first only\n", stderr=b"e0\n")
            raise OSError("pipe broken")

    monkeypatch.setattr("prism.tag_team.subprocess.Popen", lambda *a, **k: _FakeProcRetryOSError())
    res_to2 = run_tag_team(plan, runner="cmd", cmd_template="fake", execute=True, state_dir=tmp_path / "s3", timeout_seconds=5)
    (w_to2,) = res_to2["results"]
    assert (w_to2["ok"], w_to2["exit_code"]) == (False, 124)
    (log2,) = (tmp_path / "s3").rglob("*.raw.log")
    txt2 = log2.read_text(encoding="utf-8")
    assert "first only" in txt2 and "e0" in txt2


@pytest.mark.skipif(os.name != "nt", reason="on POSIX an agent is asked to end, and ends what it started itself")
def test_replay_stops_an_agent_and_what_it_started_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: socket.socket,
) -> None:
    """A tool installed with npm is a program behind another, so stopping the first one is not enough."""
    repo = tmp_path / "repo"
    _touch(repo / "calc.py", "def f():\n    return 1\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t.local"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "base"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    script = _touch(tmp_path / "tree.py", TREE)
    links: list[socket.socket] = []
    stop = stop_worker

    def note_then_stop(proc):
        try:
            links.extend(server.accept()[0] for _ in range(2))
        finally:
            stop(proc)

    monkeypatch.setattr("prism.replay.stop_worker", note_then_stop)
    try:
        res = run_replay_suite(
            repo, "HEAD", [ReplayArm(name="slow", prompt="do work")], timeout_seconds=1, verbose=False,
            custom_agent_cmd=[sys.executable, str(script), str(server.getsockname()[1])],
        )[0]
        assert res.watchdog_reasons == ("timeout:1s",)
        assert [_ended(link) for link in links] == [True, True]
    finally:
        for link in links:
            link.close()


def test_replay_enforces_timeout_even_if_worker_closes_stdout_early(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _touch(repo / "calc.py", "def f():\n    return 1\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t.local"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "base"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    quiet_sleeper = _touch(
        tmp_path / "close_and_sleep.py",
        "import os, time\nos.close(1)\nos.close(2)\ntime.sleep(10)\n",
    )
    res = run_replay_suite(
        repo, "HEAD", [ReplayArm(name="quiet", prompt="do work")], timeout_seconds=1, verbose=False,
        custom_agent_cmd=[sys.executable, str(quiet_sleeper)],
    )[0]
    assert res.watchdog_aborted is True
    assert res.watchdog_reasons == ("timeout:1s",)


def test_a_replay_check_past_its_limit_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: socket.socket) -> None:
    """A check runs through a shell. On Windows the limit stopped the shell alone, then waited for what it had started."""
    script = _touch(tmp_path / "tree.py", TREE)
    links: list[socket.socket] = []
    procs: list[subprocess.Popen] = []

    def note_then_stop(proc):
        procs.append(proc)
        try:
            links.extend(server.accept()[0] for _ in range(2))
        finally:
            stop_worker(proc)

    monkeypatch.setattr("prism.replay.stop_worker", note_then_stop)
    monkeypatch.setattr("prism.replay._CHECK_SECONDS", 1)
    try:
        code, out = _run_check(f'"{sys.executable}" "{script}" {server.getsockname()[1]}', tmp_path, os.environ)
        assert (code, out.splitlines()) == (124, ["halfway", "", "stopped after 1 seconds"])
        assert [_ended(link) for link in links] == [True, True]
    finally:
        for p in procs:
            stop_worker(p)
        for link in links:
            link.close()


def test_run_check_preserves_partial_output_on_post_kill_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for second_exc, expected in (
        (subprocess.TimeoutExpired(cmd="c", timeout=5, output=b"part1\npart2\n"), "part1\npart2"),
        (OSError("pipe closed"), "part1"),
    ):
        calls = {"n": 0}

        class _FakeCheckProc:
            returncode = -9

            def communicate(self, timeout=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise subprocess.TimeoutExpired(cmd="c", timeout=timeout, output=b"part1\n")
                raise second_exc

        monkeypatch.setattr("prism.replay.subprocess.Popen", lambda *a, **k: _FakeCheckProc())
        monkeypatch.setattr("prism.replay.stop_worker", lambda proc: None)
        code, out = _run_check("echo hi", tmp_path, os.environ)
        assert code == 124
        assert expected in out and "stopped after" in out


@pytest.mark.skipif(os.name != "nt", reason="elsewhere a backslash quotes the next letter")
def test_the_hub_console_keeps_the_backslashes_of_a_typed_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    typed = iter(["add N1 'two words' --files pkg\\app.py", "quit"])
    ran: list[list[str]] = []
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr("prism.hub.main", ran.append)
    assert _interactive_deck(1, "token", state_dir=tmp_path) == 0
    assert ran[0][-4:] == ["N1", "two words", "--files", "pkg\\app.py"]


def test_a_claude_worker_may_use_each_shell_it_has() -> None:
    def tools(**how: object) -> set[str]:
        argv = build_claude_argv(**how)  # type: ignore[arg-type]
        return set(argv[argv.index("--allowedTools") + 1].split(","))

    shells = {"Bash", "PowerShell"} if os.name == "nt" else {"Bash"}
    assert tools(permission_mode="acceptEdits") & {"Bash", "PowerShell"} == shells
    assert not tools(permission_mode="dontAsk", readonly=True) & {"Bash", "PowerShell"}
    assert not tools(permission_mode="plan") & {"Bash", "PowerShell"}
    assert normalize_tool_verb("PowerShell") == normalize_tool_verb("Bash") == "SH"


def test_a_replay_may_run_the_tests_in_each_shell_and_gets_none_without_limits() -> None:
    rules = {rule for rule in _CLAUDE_ALLOWED_TOOLS.split(",") if rule.startswith(("Bash", "PowerShell"))}
    runs = ("pytest", "python -m pytest", "py -m pytest" if os.name == "nt" else "python3 -m pytest")
    assert {f"Bash({run}:*)" for run in runs} <= rules
    assert {rule for rule in rules if rule.startswith("PowerShell")} == ({f"PowerShell({run}:*)" for run in runs} if os.name == "nt" else set())
    assert all(rule.endswith(":*)") for rule in rules)

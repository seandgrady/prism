"""Windows opens no path over 260 characters, unless its own setting is on or the path is spelled in the form for long ones.

CI turns that setting off before it runs this, since an ordinary PC has it off too.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from typing import Any, Callable

import pytest

from prism import autocomplete, cli, eidophone, hub, skeleton
from prism._safe_io import _plain_form, on_disk, open_text, read_text_file, real_path, safe_collect_source_files, walk_folders
from prism._tag_team_baton import _append_board, inspect_tag_team_status
from prism._tag_team_plan import discover_target_paths
from prism.audit_ledger import PrismAuditLedger, verify_audit_chain
from prism.demand_cache import SummaryBlockCache
from prism.lambdaphone import focus_repo
from prism.mcp_server import PrismMCPServer
from prism.replay import _remove_tree, build_prism_context_block
from prism.security_gate import SecurityError
from prism.tag_team import _remove_owned_path

pytestmark = pytest.mark.skipif(os.name != "nt", reason="only Windows has this limit")

PRISM_ROOT = Path(__file__).resolve().parents[1]


def _long(path: Path) -> str:
    text = str(path)
    if text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


@pytest.fixture
def project(tmp_path: Path):
    """Two files. The path of deep.py is over 260 characters long, which git can check out."""
    (tmp_path / "app.py").write_text("def near(x):\n    return x\n", encoding="utf-8")
    folder = _long(tmp_path.joinpath(*["a_folder_with_a_rather_long_name"] * 8))
    os.makedirs(folder)
    with open(folder + "\\deep.py", "w", encoding="utf-8") as out:
        out.write("def far(x):\n    return x\n")
    try:
        yield tmp_path
    finally:
        shutil.rmtree(_long(tmp_path / "a_folder_with_a_rather_long_name"), ignore_errors=True)


LONG_FOLDER = "/".join(["a_folder_with_a_rather_long_name"] * 8)


@pytest.fixture
def linked(project: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The project with two links in its long folder: ``back`` to its own top, and ``out`` to a folder elsewhere."""
    import _winapi

    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.py").write_text("def secret(x):\n    return x\n", encoding="utf-8")
    for link, target in (("back", project), ("out", outside)):
        _winapi.CreateJunction(str(target), _long(project / LONG_FOLDER / link))
    return project


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda root: skeleton._walk(root), id="map"),
        pytest.param(lambda root: cli._collect_xray_sources(root), id="xray"),
        pytest.param(lambda root: safe_collect_source_files([root], skip_dirs=frozenset(), allowed_suffixes={".py"})[0], id="analyzers"),
        pytest.param(lambda root: discover_target_paths(root, ["."]), id="tag-team"),
        pytest.param(lambda root: autocomplete._collect_blind_sources(root), id="autocomplete"),
        pytest.param(lambda root: eidophone._iter_repo_files(root, None, 99), id="eidophone"),
        pytest.param(lambda root: [hit.path for hit in focus_repo(root, "near far").hits], id="focus"),
        pytest.param(lambda root: PrismMCPServer(allowed_roots=[str(root)])._expand_directory_entries(str(root), 99), id="server"),
    ],
)
def test_each_reader_finds_a_long_path_and_follows_no_link_there(linked: Path, read: Callable[[Path], Any]) -> None:
    """They are called here as another program would call them, so no command has set this process up for long paths."""
    found = [Path(str(file)) for file in read(linked)]
    assert sorted(file.name for file in found) == ["app.py", "deep.py"]
    assert not any(str(file).startswith("\\\\?\\") for file in found)  # people and models are shown the ordinary form


def test_nothing_outside_the_project_opens_through_a_link_in_a_long_folder(linked: Path) -> None:
    for through in (f"{LONG_FOLDER}/out/secret.py", f"{LONG_FOLDER}/out"):
        with pytest.raises(SecurityError, match="escapes allowed roots"):
            PrismMCPServer(allowed_roots=[str(linked)])._resolve_allowed_file(through)
        with pytest.raises(SecurityError, match="escapes root"):
            discover_target_paths(linked, [through])
        with pytest.raises(ValueError, match="outside the repo"):
            hub._repo_file(linked, through)
        assert build_prism_context_block(linked, [through], task="x") == ("", 0, 0)
    assert "::far" in build_prism_context_block(linked, [f"{LONG_FOLDER}/deep.py"], task="x")[0]


def test_each_length_around_the_limits_can_be_read(tmp_path: Path) -> None:
    """Windows' ordinary form ends at 247 characters for a folder, and at 259 for a file."""
    for length in range(244, 264):
        folder = tmp_path / ("n" * (length - len(str(tmp_path)) - 1))
        file = folder.with_name(folder.name[:-3] + ".py")
        os.mkdir(_long(folder))
        for path in (folder / "a.py", file):
            with open(_long(path), "w", encoding="utf-8") as out:
                out.write("x = 1\n")
            assert read_text_file(path) == "x = 1\n"
            assert real_path(path) == Path(os.path.realpath(tmp_path)) / path.relative_to(tmp_path)
        assert len(str(folder)) == len(str(file)) == length
        assert list(walk_folders(folder)) == [(str(folder), [], ["a.py"])]


@pytest.mark.parametrize("read", [read_text_file, open_text])
def test_an_error_names_the_file_as_the_caller_did(project: Path, read: Callable[[Path], Any]) -> None:
    for name in ("missing.py", ""):
        with pytest.raises(OSError) as caught:
            read(project / LONG_FOLDER / name)
        assert caught.value.filename == str(project / LONG_FOLDER / name)


def test_only_a_name_that_is_too_long_gets_the_other_form(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "\\shop\\" + "n" * 240
    for short in ("app.py", "..\\app.py", "C:\\shop\\app.py", "C:/shop/app.py", "\\\\server\\share\\app.py", f"\\\\?\\C:{name}", "\\\\.\\pipe\\x"):
        assert on_disk(short) == short
    assert on_disk(f"C:{name}") == on_disk(f"C:{name}".replace("\\", "/")) == on_disk(f"C:\\shop\\..{name}") == f"\\\\?\\C:{name}"
    assert on_disk(name[6:]) == f"\\\\?\\{os.getcwd()}\\{name[6:]}"
    assert on_disk(f"\\\\server\\share{name}") == f"\\\\?\\UNC\\server\\share{name}"
    assert on_disk("C:\\shop", below=True) == "\\\\?\\C:\\shop"
    monkeypatch.setattr(os, "name", "posix")
    assert on_disk(name) == name and on_disk("/shop", below=True) == "/shop"


@pytest.mark.parametrize("delete", [_remove_tree, _remove_owned_path])
def test_a_working_copy_with_a_long_path_is_deleted_whole(project: Path, delete: Callable[[Path], None]) -> None:
    os.chmod(_long(project / LONG_FOLDER / "deep.py"), stat.S_IREAD)  # as git leaves what it stores
    top = project / "a_folder_with_a_rather_long_name"
    delete(top)
    assert not top.exists()


def test_a_project_deep_in_other_folders_keeps_its_records(project: Path) -> None:
    """Its own path can fit where the paths of what is written into it do not."""
    root = project / "a_folder_with_a_rather_long_name"
    records = root.parent.joinpath(*[root.name] * 5, "records".ljust(200 - len(str(project)) % 50, "_"))
    assert len(str(records)) > 260
    _append_board(records / "board.jsonl", {"event": "plan", "run_id": "r1"})
    assert inspect_tag_team_status(records)["run_id"] == "r1"
    PrismAuditLedger(records / "audit.jsonl").record_tool_call("prism_log", {}, {"output": "x"}, elapsed_ms=1)
    assert verify_audit_chain(records / "audit.jsonl").ok
    SummaryBlockCache(records / "cache" / "blocks.sqlite3")
    assert os.path.getsize(_long(records / "cache" / "blocks.sqlite3")) > 0
    hub.NodeBroker(project, state_dir=records / "hub")
    hub._write_private(records / "hub" / "hub-1.token", "secret")
    assert hub._client_token(1, records / "hub") == "secret"


def _run(project: Path, *argv: str, stdin: str = "") -> str:
    env = {**os.environ, "PYTHONPATH": str(PRISM_ROOT)}
    cmd = [sys.executable, "-m", *argv]
    return subprocess.run(cmd, cwd=project, env=env, input=stdin, capture_output=True, encoding="utf-8", timeout=120, check=True).stdout


def test_commands_read_a_file_with_a_long_path(project: Path) -> None:
    assert "::far" in _run(project, "prism", ".")
    assert "(2 files" in _run(project, "prism", "xray", ".")
    assert "far" in _run(project, "prism", "primes", ".")  # one unreadable file used to stop this one


def test_a_project_opened_in_the_long_form_is_read_like_any_other(project: Path) -> None:
    r"""Rust's ``canonicalize`` returns ``\\?\C:\shop``. A program started in a folder of that form finds neither ``.`` nor ``..``."""
    opened = Path(_long(project))
    for argv in (["prism", "."], ["prism", f"..\\{project.name}\\app.py"], ["prism", f"..\\{project.name}\\*.py"], ["prism", "mcp-config"]):
        assert _run(opened, *argv) == _run(project, *argv)


def test_a_folder_only_the_long_form_can_spell_is_not_mistaken_for_its_neighbour(tmp_path: Path) -> None:
    shop = _long(tmp_path / "shop")
    os.mkdir(shop)
    os.mkdir(shop + ".")  # Windows drops a dot at the end, so C:\shop. is C:\shop
    try:
        assert _plain_form(shop) == str(tmp_path / "shop")
        assert _plain_form(shop + ".") == shop + "."
        assert _plain_form(str(tmp_path)) == str(tmp_path)
    finally:
        os.rmdir(shop + ".")


def test_a_network_folder_in_the_long_form_is_the_one_on_the_server() -> None:
    """The name alone says so, and no server is asked."""
    assert _plain_form(r"\\?\UNC\server\share\shop") == r"\\server\share\shop"
    assert _plain_form(r"\\?\UNC\server\share\shop.") == r"\\?\UNC\server\share\shop."


def test_the_server_reads_a_file_with_a_long_path(project: Path) -> None:
    hello = {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}
    calls = [
        {"id": 1, "method": "initialize", "params": hello},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {"name": "prism_skeleton", "arguments": {"paths": ["."]}}},
    ]
    talk = "".join(json.dumps({"jsonrpc": "2.0", **call}) + "\n" for call in calls)
    out = _run(project, "prism.mcp_server", "--root", ".", stdin=talk)
    replies = {msg["id"]: msg for line in out.splitlines() if line.strip() and "id" in (msg := json.loads(line))}
    assert "error" not in replies[2]
    assert "far" in json.dumps(replies[2]["result"])


def test_replay_keeps_a_file_whose_path_is_too_long_for_git(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Git for Windows has a setting of its own for long paths. Replay's copy of a repository lies deeper than the repository."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(project / "none"))
    git = ["git", "-c", "core.longpaths=true", "-c", "user.name=t", "-c", "user.email=t@t.local"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run([*git, *args], cwd=project, check=True)
    rel_deep = "a_folder_with_a_rather_long_name/" * 8 + "deep.py"
    check_py = (
        "import os, sys; "
        "p = os.path.abspath(sys.argv[1]); "
        "p = chr(92)*2 + '?' + chr(92) + p if os.name == 'nt' else p; "
        "assert 'def far' in open(p, encoding='utf-8').read()"
    )
    tracked = f'git ls-files --error-unmatch "{rel_deep}" && "{sys.executable}" -c "{check_py}" "{rel_deep}"'
    spec = {"repo": ".", "base_commit": "HEAD", "arms": [{"name": "a", "prompt": "p"}], "verify_cmd": tracked}
    (project / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

    _run(project, "prism.replay", "--spec", "spec.json", "--dry-run", "--out-json", "out.json")

    assert json.loads((project / "out.json").read_text(encoding="utf-8"))[0]["verify_exit_code"] == 0

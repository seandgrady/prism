"""No walk follows a link to another folder. On Windows that includes junctions, which anyone can make and which can loop."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any, Callable

import pytest

from prism import autocomplete, cli, eidophone, func_chem, llm_anatomy, py_to_cpp_tagger, skeleton
from prism._safe_io import safe_collect_source_files, walk_folders
from prism._tag_team_plan import discover_target_paths
from prism.mcp_server import PrismMCPServer


def _link(link: Path, target: Path) -> None:
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """app.py, sub/b.py and sub/task.yaml, with a link from sub back to the top and one out of the project."""
    root, outside = tmp_path / "project", tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    for file in (root / "app.py", root / "sub" / "b.py", outside / "other.py"):
        file.write_text(f"def {file.stem}(x):\n    return x + 1\n", encoding="utf-8")
    for folder in (root / "sub", outside):
        (folder / "task.yaml").write_text("task: gsm8k\n", encoding="utf-8")
    _link(root / "sub" / "loop", root)
    _link(root / "ext", outside)
    return root


PY_ONLY = {"skip_dirs": frozenset(), "allowed_suffixes": {".py"}}


def _rel_posix(project: Path, entry: Any) -> str:
    p = Path(entry)
    if p.is_absolute():
        return Path(os.path.relpath(os.path.abspath(p), os.path.abspath(project))).as_posix()
    return p.as_posix()


every_walk = pytest.mark.parametrize(
    "walk",
    [
        pytest.param(lambda root: skeleton._walk(root), id="map"),
        pytest.param(lambda root: cli._collect_xray_sources(root), id="xray"),
        pytest.param(lambda root: safe_collect_source_files([root], **PY_ONLY)[0], id="analyzers"),
        pytest.param(lambda root: discover_target_paths(root, ["."]), id="tag-team"),
        pytest.param(lambda root: autocomplete._collect_blind_sources(root), id="autocomplete"),
        pytest.param(lambda root: eidophone._iter_repo_files(root, None, 99), id="eidophone"),
        pytest.param(lambda root: PrismMCPServer(allowed_roots=[str(root)])._expand_directory_entries(str(root), 99), id="server"),
    ],
)


@every_walk
def test_a_walk_lists_each_file_of_the_project_once(project: Path, walk: Callable[[Path], Any]) -> None:
    assert sorted(_rel_posix(project, file) for file in walk(project) if str(file).endswith(".py")) == ["app.py", "sub/b.py"]


@every_walk
def test_a_walk_stays_out_of_what_dotnet_makes(tmp_path: Path, walk: Callable[[Path], Any]) -> None:
    """``bin`` and ``obj`` are build output next to a project file only. Elsewhere ``bin`` holds scripts, and the Go compiler has an ``obj``."""
    written = ["Shop/app.py", "bin/start.py", "Shop/tools/bin/run.py", "internal/obj/link.py"]
    made = [
        "Shop/bin/Release/gen.py",
        "Shop/obj/Debug/gen.py",
        "Old/Bin/gen.py",
        "packages/jQuery.3.7.0/tools/install.py",
        "packages/Newtonsoft.Json.13.0.3/lib/net8.0/gen.py",
    ]
    for file in [
        *written,
        *made,
        "Shop/Shop.csproj",
        "Old/Old.VBPROJ",
        "packages/jQuery.3.7.0/jQuery.3.7.0.nupkg",
        "packages/Newtonsoft.Json.13.0.3/newtonsoft.json.13.0.3.nupkg",
    ]:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text("x = 1\n", encoding="utf-8")
    assert sorted(_rel_posix(tmp_path, file) for file in walk(tmp_path) if str(file).endswith(".py")) == sorted(written)
    for asked_for in ("Shop/obj", "packages/jQuery.3.7.0"):
        assert len([file for file in walk(tmp_path / asked_for) if str(file).endswith(".py")]) == 1


@every_walk
def test_a_walk_stays_out_of_python_packages(tmp_path: Path, walk: Callable[[Path], Any]) -> None:
    """A virtual environment can have any name, and the project's own folder can be one. A Python that was unpacked into it has packages too."""
    written = ["app.py", "pages/site.py"]
    installed = [
        "shopenv/Lib/site-packages/pip/main.py",
        "shopenv/Scripts/activate_this.py",
        "py312/Lib/json/decoder.py",
        "python_embedded/Lib/site-packages/numpy/core.py",
        "deb_python/lib/python3/dist-packages/pkg/mod.py",
        "win_env/Lib/Site-Packages/pkg/mod.py",
        "upper_venv/lib/mod.py",
        "upper_conda/lib/mod.py",
    ]
    for file in [
        *written,
        *installed,
        "shopenv/pyvenv.cfg",
        "py312/conda-meta/history",
        "upper_venv/PYVENV.CFG",
        "upper_conda/CONDA-META/history",
    ]:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text("x = 1\n", encoding="utf-8")
    assert sorted(_rel_posix(tmp_path, file) for file in walk(tmp_path) if str(file).endswith(".py")) == written
    for asked_for, files in (("shopenv", 1), ("shopenv/Lib/site-packages", 1), ("py312", 1), ("python_embedded/Lib/site-packages", 1)):
        assert len([file for file in walk(tmp_path / asked_for) if str(file).endswith(".py")]) == files
    (tmp_path / "pyvenv.cfg").write_text("home = C:/Python314\n", encoding="utf-8")
    assert sorted(_rel_posix(tmp_path, file) for file in walk(tmp_path) if str(file).endswith(".py")) == written


def test_chem_looks_at_the_projects_own_code(tmp_path: Path) -> None:
    for file in (
        "pay.py",
        ".venv/pip.py",
        ".git/hook.py",
        "node_modules/gyp/input.py",
        "build/lib/pay.py",
        "DIST/lib/pay.py",
        "__pycache__/pay.py",
        "shopenv/Lib/site-packages/pip/main.py",
    ):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text("def pay(x):\n    return x + 1\n", encoding="utf-8")
    (tmp_path / "shopenv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    assert func_chem.analyze_paths_chemistry([tmp_path])["molecule_count"] == 1
    assert func_chem.analyze_paths_chemistry([tmp_path / "build"])["molecule_count"] == 1


def test_counts_leave_linked_folders_out(project: Path) -> None:
    assert func_chem.analyze_paths_chemistry([project])["molecule_count"] == 2
    assert py_to_cpp_tagger.tag_repo_for_py_to_cpp("p", project)["py_files_scanned"] == 2
    assert llm_anatomy.audit_yaml_task_saturation(project)["total_yaml_tasks"] == 1


def test_one_unreadable_path_behind_a_loop_stops_no_analyzer(project: Path) -> None:
    assert safe_collect_source_files([project], **PY_ONLY)[1] == []


def test_junction_pruning_logic_runs_on_every_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the Windows junction check directly even on POSIX CI."""
    import stat as _stat
    import types
    from prism._safe_io import walk_folders

    root = tmp_path / "proj"
    (root / "real").mkdir(parents=True)
    (root / "junc").mkdir()
    (root / "real" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (root / "junc" / "skip.py").write_text("x = 2\n", encoding="utf-8")

    orig_lstat = os.lstat
    tag = getattr(_stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(_stat, "IO_REPARSE_TAG_MOUNT_POINT", tag, raising=False)
    monkeypatch.setattr(
        os,
        "lstat",
        lambda p: types.SimpleNamespace(
            st_reparse_tag=tag if os.path.basename(str(p)) == "junc" else 0,
            st_mode=orig_lstat(p).st_mode,
        ),
    )
    found = [
        os.path.relpath(os.path.join(here, fn), str(root)).replace("\\", "/")
        for here, _, files in walk_folders(str(root))
        for fn in files
    ]
    assert found == ["real/ok.py"]


@pytest.mark.parametrize(
    ("walk", "skipped"),
    [
        pytest.param(lambda root: list(skeleton._walk(root)), "node_modules", id="map"),
        pytest.param(lambda root: autocomplete._collect_blind_sources(root), "node_modules", id="autocomplete"),
        pytest.param(lambda root: list(eidophone._iter_repo_files(root, None, 99)), "node_modules", id="eidophone"),
        pytest.param(lambda root: py_to_cpp_tagger.tag_repo_for_py_to_cpp("p", root), "__pycache__", id="py-to-cpp"),
    ],
)
def test_a_walk_never_opens_a_folder_it_leaves_out(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    walk: Callable[[Path], Any],
    skipped: str,
) -> None:
    """A node_modules can hold 20,000 files, and asking Windows about each of them takes seconds."""
    (project / skipped / "lib").mkdir(parents=True)
    opened: list[str] = []
    scandir = os.scandir
    monkeypatch.setattr(os, "scandir", lambda folder: opened.append(str(folder)) or scandir(folder))
    walk(project)
    root = project.resolve()
    opened_skipped = [
        folder
        for folder in opened
        if Path(folder).resolve().is_relative_to(root)
        and skipped in Path(folder).resolve().relative_to(root).parts
    ]
    assert opened and not opened_skipped


@pytest.mark.parametrize(
    "walk",
    [
        pytest.param(lambda root: list(skeleton._walk(root)), id="map"),
        pytest.param(lambda root: cli._collect_xray_sources(root), id="xray"),
        pytest.param(lambda root: autocomplete._collect_blind_sources(root), id="autocomplete"),
        pytest.param(lambda root: list(eidophone._iter_repo_files(root, None, 99)), id="eidophone"),
        pytest.param(lambda root: py_to_cpp_tagger.tag_repo_for_py_to_cpp("p", root), id="py-to-cpp"),
        pytest.param(lambda root: func_chem.analyze_paths_chemistry([root]), id="chem"),
    ],
)
def test_a_walk_asks_the_disk_only_about_files_it_can_read(project: Path, monkeypatch: pytest.MonkeyPatch, walk: Callable[[Path], Any]) -> None:
    """A data folder can hold 200,000 files, and Windows needs a moment to answer for each of them."""
    (project / "photo.bin").write_bytes(b"\0")
    asked: list[str] = []
    for question in ("is_file", "is_symlink", "stat", "resolve"):
        real = getattr(Path, question)
        monkeypatch.setattr(Path, question, lambda self, *args, _real=real, **kw: asked.append(self.name) or _real(self, *args, **kw))
    walk(project)
    assert "app.py" in asked and "photo.bin" not in asked


def test_folders_come_in_the_order_of_os_walk(tmp_path: Path) -> None:
    for folder in ("b/one", "b/two/deep", "a", "c/x"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "f.py").write_text("", encoding="utf-8")
    assert list(walk_folders(tmp_path)) == list(os.walk(tmp_path))


def test_files_below_honors_falsey_skip_callable(tmp_path: Path) -> None:
    """A callable skip object with __bool__ returning False must still prune matching folders."""
    from prism._safe_io import files_below

    (tmp_path / "keep").mkdir()
    (tmp_path / "skip_me").mkdir()
    (tmp_path / "keep" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "skip_me" / "b.py").write_text("x = 2\n", encoding="utf-8")

    class _FalseySkip:
        def __bool__(self) -> bool:
            return False

        def __call__(self, name: str) -> bool:
            return name == "skip_me"

    found = sorted(p.relative_to(tmp_path).as_posix() for p in files_below(tmp_path, skip=_FalseySkip()))
    assert found == ["keep/a.py"]

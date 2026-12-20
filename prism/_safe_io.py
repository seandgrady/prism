"""Shared atomic, FIFO-safe, bounded-size source file collector for Prism analyzers.

Pure Python standard library (zero imports from ``prism`` -> guaranteed 0 dependency cycles).
Security invariants:
  - Rejects scalar ``str``/``bytes`` ``paths`` (prevents accidental ``os.walk("/")``!) and
    empty or NUL-containing path strings.
  - Top-level paths explicitly passed by the caller follow symlinks (e.g. ``~/proj`` or
    ``link.py`` -> ``real.py``) via ``stat()`` while strictly rejecting FIFOs/sockets/devices.
  - Entries discovered during ``walk_folders`` (no symlinks, no junctions) are opened with
    ``O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC``; ``os.fstat(fd)`` verifies
    ``stat.S_ISREG`` and ``st_size <= max_bytes`` on the open descriptor, and reads are
    strictly bounded to ``max_bytes + 1`` bytes (eliminating TOCTOU FIFO-swap hangs and
    growing-file OOM bypasses).
  - Deduplicates by ``(st_dev, st_ino)`` on the open descriptor.

Also home to what every command starts and ends with: the UTF-8 switch for the standard streams,
and an ending without a traceback.
"""
from __future__ import annotations

import argparse
import codecs
import errno
import functools
import glob
import io
import locale
import ntpath
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any, Callable, Iterable, Iterator, Sequence, TextIO

__all__ = ["DEFAULT_MAX_SOURCE_BYTES", "open_text", "read_text_file", "safe_read_regular_file", "safe_collect_source_files"]

DEFAULT_MAX_SOURCE_BYTES: int = 16 * 1024 * 1024  # 16 MiB
_READ_CHUNK_BYTES: int = 65536

# Start a git command with this to read file names from it. Otherwise git writes été.py as "\303\251t\303\251.py".
GIT_PLAIN_NAMES: tuple[str, ...] = ("git", "-c", "core.quotepath=false")
# A diff that looks the same whatever the person's own git settings are. Names start at the folder it runs in.
GIT_PLAIN_DIFF: tuple[str, ...] = ("diff", "--no-ext-diff", "--no-color", "--relative", "--src-prefix=a/", "--dst-prefix=b/")


def _utf8_stdio(stream: TextIO, errors: str) -> TextIO:
    """Make a standard stream speak UTF-8, whatever the platform opened it as.

    Windows opens pipes in its ANSI code page, which has no arrow or warning sign, so writing one
    raised ``UnicodeEncodeError``. ``errors`` is explicit because ``reconfigure`` resets it to ``strict``.
    Switch stdin before its first read: Python refuses afterwards, and the stream stays as it was.
    """
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None and not getattr(stream, "closed", False):
        try:
            reconfigure(encoding="utf-8", errors=errors)
        except (io.UnsupportedOperation, ValueError, OSError):
            pass
    return stream


def on_disk(path: str | os.PathLike[str], *, below: bool = False) -> str:
    r"""``path`` as Windows opens it whatever its length: ``\\?\C:\shop\...`` if it is too long for the ordinary form.

    Microsoft documents that form for up to 32,767 characters. It works on every Windows, whatever its setting for long paths.
    A shorter name stays as it is, and on other systems every name does. ``below`` is for copying or deleting a whole folder:
    what lies in it can be too long where the folder itself is not. This is for the file system, people are shown ``path``.
    """
    text = os.fspath(path)
    limit = 0 if below else 248  # a folder may have 247 characters, and a file 259
    if os.name != "nt" or text.startswith(("\\\\?\\", "\\\\.\\")) or (len(text) < limit and os.path.isabs(text)):
        return text
    full = os.path.abspath(text)
    if len(full) < limit or full.startswith(("\\\\?\\", "\\\\.\\")):
        return text
    return f"\\\\?\\UNC{full[1:]}" if full.startswith("\\\\") else f"\\\\?\\{full}"


def real_path(path: str | os.PathLike[str]) -> Path:
    """``path`` without its links, like ``Path.resolve``. That one finds no link in what is too long for Windows' ordinary form."""
    return Path(_plain_form(os.path.realpath(on_disk(path))))


def _plain_form(folder: str) -> str:
    r"""``\\?\C:\shop`` as ``C:\shop``, and ``\\?\UNC\server\share`` as ``\\server\share``, if that is the same folder."""
    if folder[:8].upper() == "\\\\?\\UNC\\":
        plain = "\\\\" + folder[8:]
    elif folder.startswith("\\\\?\\") and folder[4:5].isascii() and folder[4:5].isalpha() and folder[5:7] == ":\\":
        plain = folder[4:]
    else:
        return folder
    return plain if ntpath.abspath(plain) == plain else folder  # only the first form can spell ``C:\shop.``, which ends with a dot


def _leave_the_long_form() -> None:
    r"""Go on in ``C:\shop`` if this was started in ``\\?\C:\shop``, which is how Rust's ``canonicalize`` spells a folder.

    There Windows takes ``.`` and ``..`` for names, and finds nothing.
    """
    if os.name != "nt":
        return
    try:
        here = os.getcwd()
    except OSError:
        return
    plain = _plain_form(here)
    if plain != here:
        try:
            os.chdir(plain)
        except OSError:
            pass


def _start_programs_from_path_only() -> None:
    """Keep Windows from starting a ``git.exe`` that lies in the project: it looks in the current folder before PATH.

    ``os.environ`` is left as it is. Workers and checks get a copy of that, and a check may be a batch file there.
    """
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.WinDLL("kernel32").SetEnvironmentVariableW("NoDefaultCurrentDirectoryInExePath", "1")
    except (ImportError, AttributeError, OSError):
        pass


def _mend_folder_arguments() -> None:
    r"""Read ``"my project\" --task x`` the way it was meant. PowerShell's Tab key ends a folder with a backslash.

    To Windows that backslash quotes the closing quote, so the folder and what follows it arrive as one argument.
    """
    own = len(sys.orig_argv) - len(sys.argv) + 1  # the first arguments are for Python, or name the script
    if os.name != "nt" or '"' not in "".join(sys.argv[1:]) or sys.orig_argv[own:] != sys.argv[1:]:
        return
    try:
        import ctypes

        kernel32, shell32 = ctypes.WinDLL("kernel32"), ctypes.WinDLL("shell32")
        read, free, split = kernel32.GetCommandLineW, kernel32.LocalFree, shell32.CommandLineToArgvW
        read.restype, split.restype = ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_wchar_p)
        free.argtypes = (ctypes.c_void_p,)
        split.argtypes, count = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)), ctypes.c_int()
        line = read()
        if not line:
            return
        mended = re.sub(
            r'(?<=[\s=])"([^"]*?)(\\+)"(?=\s|$)',
            lambda m: (
                f'"{m[1]}{m[2] * 2}"'
                if len(m[2]) % 2 == 1 and not m[1].startswith(("\\\\", "//")) and os.path.isdir(m[1] + m[2])
                else m[0]
            ),
            line,
        )
        if mended != line:
            argv_ptr = split(mended, ctypes.byref(count))
            if argv_ptr:
                try:
                    if count.value >= own:
                        sys.argv[1:] = argv_ptr[own:count.value]
                finally:
                    free(argv_ptr)
    except (ImportError, AttributeError, OSError, TypeError, ValueError):
        pass


_NON_PATH_VALUE_OPTS: frozenset[str] = frozenset({
    "--task", "--cmd-template", "--model", "--claude-model", "--codex-model",
    "--effort", "--runner", "--key", "--focus", "--symbol", "--road",
    "--drift-mode", "--host", "--tmux", "--tmux-session", "--agent",
    "--done-when", "--permission-mode", "--budget", "--max-tokens",
    "--max-files", "--top-k", "--timeout", "--workers", "--concurrency",
    "--max-commits", "--max-symbols", "--min-degree", "--max-turns",
    "--max-stuck", "--min-novelty", "--max-card-tokens", "--port",
})


def _expand_arguments() -> None:
    r"""Turn ``src\*.py`` and ``~\proj`` into real paths. A Linux shell does that itself, PowerShell and cmd do not.

    A name on Windows never has ``*`` or ``?`` in it, but may have brackets, as in ``[id].tsx``. An argument without a
    match stays as it is, and so does one with ``\\server``: a task that only mentions a network folder must not open it.
    """
    if os.name != "nt":
        return
    expanded: list[str] = []
    skip_next = False
    after_double_dash = False
    for arg in sys.argv[1:]:
        if skip_next:
            skip_next = False
            expanded.append(arg)
            continue
        if not after_double_dash:
            if arg == "--":
                after_double_dash = True
                expanded.append(arg)
                continue
            if arg in _NON_PATH_VALUE_OPTS:
                skip_next = True
                expanded.append(arg)
                continue
            if arg.startswith("--") and "=" in arg:
                opt, val = arg.split("=", 1)
                if opt not in _NON_PATH_VALUE_OPTS and re.match(r"~(?:[\\/]|$)", val):
                    val = os.path.expanduser(val)
                expanded.append(f"{opt}={val}")
                continue
            if arg.startswith("-"):
                expanded.append(arg)
                continue
        if re.match(r"~(?:[\\/]|$)", arg):
            arg = os.path.expanduser(arg)
        is_pattern = ("*" in arg or "?" in arg) and not re.match(r"\s*[\\/]{2}", arg)
        matches: list[str] = []
        if is_pattern:
            try:
                matches = [
                    os.path.join(".", m) if m.startswith("-") else m
                    for m in sorted(glob.glob(arg.replace("[", "[[]"), recursive=True))
                ]
            except (OSError, ValueError, RecursionError):
                matches = []
        expanded += matches or [arg]
    sys.argv[1:] = expanded


def _utf8_output() -> None:
    """Start of every command: print UTF-8, so piped output neither crashes nor depends on the machine.

    What else a command needs from Windows is set here too, since every command passes through.
    """
    _start_programs_from_path_only()
    _leave_the_long_form()
    _mend_folder_arguments()
    _expand_arguments()
    for stream in (sys.stdout, sys.stderr):
        _utf8_stdio(stream, "backslashreplace")


_PIPE_ERRNOS = (errno.EPIPE, errno.EINVAL) if os.name == "nt" else (errno.EPIPE,)


def _reader_has_left(exc: OSError) -> bool:
    """Whether ``exc`` is from the program reading our stdout having gone, as ``head`` does once it has its lines."""
    if exc.errno not in _PIPE_ERRNOS:
        return False
    try:
        sys.stdout.flush()
        print(flush=True)
    except OSError as probe:
        return probe.errno in _PIPE_ERRNOS  # Windows says EINVAL if it left between two writes
    return False


def _silence_stdout() -> None:
    """Point stdout's file descriptor at the null device so Python's exit flush stays quiet."""
    try:
        stdout_fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, stdout_fd)
    finally:
        os.close(devnull)


def ends_quietly(command: Callable[..., int]) -> Callable[..., int]:
    """For a command's ``main``: no traceback when someone presses Ctrl+C, or when ``head`` has seen enough."""

    @functools.wraps(command)
    def run(*args: Any, **options: Any) -> int:
        code = 1  # no success if the reader leaves before the command has its result
        try:
            code = command(*args, **options)
            print(end="", flush=True)  # flush now, while we still hold `code`
            return code
        except KeyboardInterrupt:
            if not getattr(sys.excepthook, "_prism_quiet_ctrl_c", False):
                show = sys.excepthook

                def _quiet_ctrl_c(kind: Any, exc: Any, tb: Any) -> None:
                    if kind is not KeyboardInterrupt:
                        show(kind, exc, tb)

                _quiet_ctrl_c._prism_quiet_ctrl_c = True  # type: ignore[attr-defined]
                sys.excepthook = _quiet_ctrl_c
            raise  # Python then ends the way a shell expects after Ctrl+C
        except SystemExit:
            try:
                print(end="", flush=True)
            except OSError as exc:
                if _reader_has_left(exc):
                    _silence_stdout()
                else:
                    raise
            raise
        except OSError as exc:
            if not _reader_has_left(exc):
                raise
            _silence_stdout()
            return code or 1  # part of the output reached nobody; a check's own finding stays

    return run


# Python's rule (PEP 263), which editors, Ruby and XML share: a coding header in the first two lines
_STATED_CHARSET_RX = re.compile(
    rb"^[ \t\f]*(?:[#;]|//|/\*|--|<!--|<\?xml\b).*?(?<![A-Za-z0-9_])(?:(?:file)?en)?coding[:=][ \t]*[\"']?([-\w]+(?:\.[-\w]+)*)",
    re.ASCII | re.IGNORECASE,
)

# Text codecs that are Unicode, escape transforms, or domain encodings rather than older byte-to-char sets
_NOT_OLDER_CHARSETS = frozenset(
    {
        "utf-8",
        "utf-8-sig",
        "ascii",
        "utf-7",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "utf-32",
        "utf-32-le",
        "utf-32-be",
        "unicode-escape",
        "raw-unicode-escape",
        "idna",
        "punycode",
        "charmap",
        "undefined",
    }
)


def _encoding_of(raw: bytes | bytearray) -> str:
    """Detect BOM-marked Unicode encodings (UTF-32, UTF-16, UTF-8-SIG), defaulting to UTF-8."""
    if raw[:4] in (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE):
        return "utf-32"
    if raw[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return "utf-16"
    if raw[:3] == codecs.BOM_UTF8:
        return "utf-8-sig"
    return "utf-8"


def _own_charset() -> str:
    """The character set this computer's older programs write: on Windows cp1252 for English, cp932 for Japanese."""
    return locale.getencoding() if sys.version_info >= (3, 11) else locale.getpreferredencoding(False)


def _older_charset_name(charset: str) -> str:
    """Canonical name of an ASCII-compatible older text character set, or '' if unusable."""
    if not charset:
        return ""
    try:
        info = codecs.lookup(charset)
        if not getattr(info, "_is_text_encoding", True) or info.name in _NOT_OLDER_CHARSETS:
            return ""
        if b"# coding: a\n".decode(info.name) != "# coding: a\n":
            return ""
        return info.name
    except (LookupError, UnicodeError, TypeError):
        return ""


def _stated_charset(raw: bytes | bytearray) -> str:
    """An older character set named in a coding header on the first two lines, or ''."""
    for line in re.split(rb"\r\n|\r|\n", raw[:4096], maxsplit=2)[:2]:
        match = _STATED_CHARSET_RX.search(line)
        if match:
            return _older_charset_name(match[1].decode("ascii"))
    return ""


def decoded(raw: bytes | bytearray) -> tuple[str, str]:
    """The text in ``raw`` with its own line endings, and its character set if that is an older one than Unicode.

    Visual C++, PowerShell 5.1 and many SQL and VB tools write such files, mostly without saying which set it
    is. A file counts as one if more of its special characters are no UTF-8 than are. Otherwise it is UTF-8
    with a damaged place.
    """
    encoding = _encoding_of(raw)
    stated = _stated_charset(raw) if encoding == "utf-8" and not raw.isascii() else ""
    if stated:
        try:
            return raw.decode(stated), stated
        except UnicodeError:
            pass
    try:
        return raw.decode(encoding), ""
    except UnicodeDecodeError:
        text = raw.decode(encoding, errors="replace")
    special = len(text) - len(text.encode("ascii", errors="ignore"))
    damaged = text.count("\ufffd") - (raw.count(b"\xef\xbf\xbd") if encoding == "utf-8" else 0)
    if encoding != "utf-8" or 2 * damaged <= special:
        return text, ""
    own = "" if stated else _older_charset_name(_own_charset())
    if own:
        try:
            return raw.decode(own), own
        except UnicodeError:
            pass
    fallback = stated or "cp1252"
    return raw.decode(fallback, errors="replace"), fallback


def text_of(raw: bytes) -> str | None:
    """The text in ``raw`` with ``\\n`` line endings, or None where it is binary (contains NUL)."""
    if _encoding_of(raw).startswith("utf-8") and b"\x00" in raw:
        return None
    text, _ = decoded(raw)
    if "\x00" in text:
        return None
    return text.replace("\r\n", "\n").replace("\r", "\n")


# A file with its folder: src/pay.py, src\pay.py, C:\proj\src\pay.py or /proj/src/pay.py. JSON doubles each backslash.
# Of other letters, only those of languages with blanks between words belong to it: in "修正src/pay.py中" just the middle is a path
_IN_FILE_NAME = r"-A-Za-z0-9_.\u00c0-\u052f"
_NAMED_FILE_RX = re.compile(
    rf"(?<![{_IN_FILE_NAME}/\\])(?:[A-Za-z]:[\\/]+|/)?"
    rf"[{_IN_FILE_NAME}]+(?:[\\/]+[{_IN_FILE_NAME}]+)+\.[A-Za-z0-9]{{1,8}}(?![A-Za-z0-9_\u00c0-\u052f])"
)


def files_named_in(text: str) -> list[str]:
    """The files that a text names together with their folder, with ``/`` on every system."""
    out: list[str] = []
    for name in _NAMED_FILE_RX.findall(text):
        norm = re.sub(r"[\\/]+", "/", name)
        while norm.startswith("./"):
            norm = norm[2:]
        out.append(norm)
    return out


def read_text_file(path: str | Path) -> str:
    """The text of a file in any character set, with every line ending as ``\\n``."""
    try:
        text, _ = decoded(Path(on_disk(path)).read_bytes())
    except OSError as exc:
        exc.filename = os.fspath(path)  # the name people know
        raise
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _trim_incomplete_utf8(sample: bytes) -> bytes:
    """Drop a trailing UTF-8 codepoint cut in half at a fixed-size read boundary."""
    n = len(sample)
    i = n - 1
    while i >= max(0, n - 4) and (sample[i] & 0xC0) == 0x80:
        i -= 1
    if i >= 0 and sample[i] >= 0xC0:
        lead = sample[i]
        need = 2 if lead < 0xE0 else (3 if lead < 0xF0 else 4)
        if n - i < need:
            return sample[:i]
    return sample


def open_text(path: str | Path) -> TextIO:
    """A large text file to read line by line, in UTF-8, legacy ANSI, or the UTF-16 that PowerShell 5.1 writes with ``>``."""
    name, path = os.fspath(path), on_disk(path)
    try:
        with open(path, "rb") as fh:
            sample = fh.read(_READ_CHUNK_BYTES)
    except OSError as exc:
        exc.filename = name  # the one people know
        raise
    encoding = _encoding_of(sample[:4])
    if encoding == "utf-8" and sample:
        if len(sample) == _READ_CHUNK_BYTES:
            sample = _trim_incomplete_utf8(sample)
        _, legacy = decoded(sample)
        if legacy:
            encoding = legacy
    return open(path, encoding=encoding, errors="replace")


def git_problem(repo: str | Path, commit: str = "HEAD") -> str:
    """Why git cannot read ``commit`` in ``repo``, in its own words, or "" if it can."""
    repo_str = str(repo)
    if not repo_str.strip():
        return "repository path is empty"
    if not isinstance(commit, str) or not commit or commit.startswith("-"):
        return f"invalid commit: {commit!r}"
    try:
        proc = subprocess.run(
            ["git", "-C", repo_str, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True, encoding="utf-8", errors="replace"
        )
    except FileNotFoundError:
        return "git is not installed, or not on the PATH"
    except (OSError, ValueError) as exc:
        return f"git cannot read {commit!r} in {repo}: {exc}"
    return "" if proc.returncode == 0 else proc.stderr.strip() or f"git cannot read {commit} in {repo}"


def git_prefix(folder: str | Path) -> str:
    """Where ``folder`` lies in its repository, in git's words: ``services/pay/``, or "" at the top."""
    try:
        proc = subprocess.run(["git", "-C", str(folder), "rev-parse", "--show-prefix"], capture_output=True)
    except (OSError, ValueError):
        return ""
    if proc.returncode != 0:
        return ""
    raw = proc.stdout[:-1] if proc.stdout.endswith(b"\n") else proc.stdout
    if raw.endswith(b"\r"):
        raw = raw[:-1]
    return raw.decode("utf-8", errors="replace")


def safe_read_regular_file(
    fp: Path,
    *,
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    follow_symlink: bool = False,
) -> tuple[str | None, tuple[int, int] | None, str | None]:
    """Atomically open ``fp`` via ``os.open`` + ``os.fstat(fd)`` and read at most ``max_bytes``.

    Returns ``(text, (dev, ino), error_reason)``. On skip (non-regular entry when walking),
    returns ``(None, None, None)``. On error or cap violation, returns ``(None, None, reason)``.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_BINARY", 0)  # without it Windows stops reading at the first Ctrl-Z
    if not follow_symlink:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(on_disk(fp), flags)
    except (OSError, ValueError) as exc:
        return None, None, f"{fp} ({type(exc).__name__})"

    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            return None, None, f"{fp} (not a regular file)"
        if st_fd.st_size > max_bytes:
            return None, None, f"{fp} (exceeds {max_bytes} B cap)"

        buf = bytearray()
        limit = max_bytes + 1
        while len(buf) < limit:
            want = min(_READ_CHUNK_BYTES, limit - len(buf))
            chunk = os.read(fd, want)
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) > max_bytes:
            return None, None, f"{fp} (exceeds {max_bytes} B cap)"
        text, _ = decoded(buf)
        return text.replace("\r\n", "\n").replace("\r", "\n"), (st_fd.st_dev, st_fd.st_ino), None
    except (OSError, ValueError) as exc:
        return None, None, f"{fp} ({type(exc).__name__})"
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _is_junction(folder: str) -> bool:
    """Whether this is a junction: Windows' link to another folder, which anyone can make. Python calls it no symlink."""
    try:
        return os.name == "nt" and os.lstat(on_disk(folder)).st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
    except OSError:
        return False


#: Next to one of these, ``bin`` and ``obj`` are what .NET made of the project.
_DOTNET_PROJECTS = (".csproj", ".vbproj", ".fsproj", ".sqlproj", ".wixproj")


_PACKAGE_DIRS = frozenset({"site-packages", "dist-packages"})


def walk_folders(top: str | Path, onerror: Callable[[OSError], object] | None = None) -> Iterator[tuple[str, list[str], list[str]]]:
    """``os.walk`` that follows no link. That one leaves symlinks alone but follows junctions, also around a loop.

    It reads a folder whose name is too long for Windows' ordinary form, and gives it without the form for that.
    It stays out of what .NET puts into a project: what it built, and the packages NuGet unpacked there.
    The same goes for Python's packages: a virtual environment, whatever its name, and any ``site-packages`` or ``dist-packages``.
    """
    top = os.fspath(top)
    waiting = [top]
    while waiting:
        here = waiting.pop()
        folders: list[str] = []
        files: list[str] = []
        try:
            with os.scandir(on_disk(here)) as entries:
                for entry in entries:
                    try:
                        is_folder = entry.is_dir()
                    except OSError:
                        is_folder = False
                    (folders if is_folder else files).append(entry.name)
        except OSError as exc:
            if onerror is not None:
                exc.filename = here
                onerror(exc)
            continue
        if here != top:
            marker = f"{os.path.basename(here)}.nupkg".casefold()
            if (
                any(name.casefold() in ("pyvenv.cfg", marker) for name in files)
                or any(name.casefold() == "conda-meta" for name in folders)
            ):
                continue
        built = {name for name in folders if name.lower() in ("bin", "obj")}
        if built and not any(name.lower().endswith(_DOTNET_PROJECTS) for name in files):
            built.clear()
        folders[:] = [
            name
            for name in folders
            if name not in built
            and name.casefold() not in _PACKAGE_DIRS
            and not _is_junction(os.path.join(here, name))
        ]
        yield here, folders, files
        below = [os.path.join(here, name) for name in folders]
        waiting.extend(folder for folder in reversed(below) if not os.path.islink(on_disk(folder)))


def files_below(
    top: str | Path, skip: Callable[[str], bool] | None = None, onerror: Callable[[OSError], object] | None = None
) -> Iterator[Path]:
    """The files in ``top`` and in its folders, without those behind a link to another folder.

    ``skip`` gets a folder's name and says whether to leave it out. Looking through a node_modules
    and dropping its files afterwards takes seconds on Windows. ``onerror`` gets the error of each
    folder that can't be listed, as in ``os.walk``.
    """
    for here, folders, files in walk_folders(top, onerror):
        if skip is not None:
            folders[:] = [name for name in folders if not skip(name)]
        yield from (Path(here, name) for name in files)


def _notes_folders(note: Callable[[str], object], base: Path) -> Callable[[OSError], object]:
    """An ``onerror`` for a walk in ``base``: ``note`` gets the name of each folder that can't be listed, like ``src/shut/``."""
    def _record(exc: OSError) -> None:
        if not exc.filename:
            return
        p = Path(os.fsdecode(exc.filename))
        try:
            rel = p.relative_to(base)
        except ValueError:
            try:
                rel = real_path(p).relative_to(real_path(base))
            except (OSError, ValueError):
                rel = p
        s = rel.as_posix()
        note(s if s.endswith("/") else f"{s}/")
    return _record


_MISSING_ERRNOS: frozenset[int] = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EINVAL})
_MISSING_WINERRORS: frozenset[int] = frozenset({2, 3, 123, 161, 267})


def _is_missing_path_error(exc: OSError) -> bool:
    """True for missing or syntactically invalid paths (including Windows WinError 123 on ``*`` or ``"``), not access errors."""
    return (
        isinstance(exc, (FileNotFoundError, NotADirectoryError))
        or exc.errno in _MISSING_ERRNOS
        or getattr(exc, "winerror", None) in _MISSING_WINERRORS
    )


def _require_path(parser: argparse.ArgumentParser, path: str | Path, *, folder: bool = False) -> None:
    """End the command with one clear line if ``path`` is not there, or is a file where a folder is needed."""
    try:
        mode = os.stat(on_disk(path)).st_mode
    except ValueError:
        parser.error(f"no such {'folder' if folder else 'file or folder'}: {path}")
    except OSError as exc:
        if _is_missing_path_error(exc):
            parser.error(f"no such {'folder' if folder else 'file or folder'}: {path}")
        parser.error(f"cannot access {path}: {exc}")
    if folder and not stat.S_ISDIR(mode):
        parser.error(f"not a folder: {path}")


def _first_names(names: Sequence[str]) -> str:
    return ", ".join(names[:3]) + (f" and {len(names) - 3:,} more" if len(names) > 3 else "")


def safe_collect_source_files(
    paths: Sequence[str | Path],
    *,
    skip_dirs: frozenset[str],
    allowed_suffixes: frozenset[str] | set[str],
    allowed_filenames: frozenset[str] | set[str] = frozenset(),
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
) -> tuple[dict[str, str], list[str]]:
    """Safely collect regular UTF-8 source files from ``paths`` into ``(sources, unreadable_paths)``.

    ``sources`` is keyed by path with ``/`` on every platform: imports are looked up that way.
    """
    if isinstance(paths, (str, bytes, bytearray, Path)):
        raise ValueError("paths must be a sequence of path strings/Path objects, not a bare str/bytes/Path")

    sources: dict[str, str] = {}
    unreadable_paths: list[str] = []
    seen_inodes: set[tuple[int, int]] = set()

    def _walk_err(err: OSError) -> None:
        bad_p = getattr(err, "filename", None)
        unreadable_paths.append(f"{Path(os.fsdecode(bad_p))} ({type(err).__name__})" if bad_p else str(err))

    for raw_p in paths:
        if isinstance(raw_p, (bytes, bytearray)):
            unreadable_paths.append(repr(raw_p))
            continue
        raw_s = os.fspath(raw_p) if isinstance(raw_p, Path) else raw_p
        if not isinstance(raw_s, str) or not raw_s.strip() or "\x00" in raw_s:
            unreadable_paths.append(repr(raw_p))
            continue
        p = Path(raw_s)

        # Top-level explicit paths follow symlinks via stat() so `~/proj` or `link.py` works cleanly,
        # while still strictly rejecting FIFOs, sockets, and devices!
        try:
            st_root = Path(on_disk(p)).stat()
        except (OSError, ValueError):
            unreadable_paths.append(str(raw_p))
            continue

        if stat.S_ISREG(st_root.st_mode):
            text, inode_key, err = safe_read_regular_file(p, max_bytes=max_bytes, follow_symlink=True)
            if err is not None:
                unreadable_paths.append(err)
            elif text is not None and inode_key is not None and inode_key not in seen_inodes:
                seen_inodes.add(inode_key)
                sources[p.as_posix()] = text
        elif stat.S_ISDIR(st_root.st_mode):
            for root_dir, dirnames, filenames in walk_folders(p, onerror=_walk_err):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in skip_dirs and not d.startswith(".")
                )
                for fn in sorted(filenames):
                    fp = Path(root_dir) / fn
                    if not (
                        fp.suffix.lower() in allowed_suffixes
                        or fn in allowed_filenames
                    ):
                        continue
                    try:
                        st_l = Path(on_disk(fp)).lstat()
                    except (OSError, ValueError):
                        unreadable_paths.append(str(fp))
                        continue
                    # Walked entries: silently skip symlinks, FIFOs, sockets, and devices
                    if not stat.S_ISREG(st_l.st_mode):
                        continue
                    text, inode_key, err = safe_read_regular_file(fp, max_bytes=max_bytes, follow_symlink=False)
                    if err is not None:
                        unreadable_paths.append(err)
                    elif text is not None and inode_key is not None and inode_key not in seen_inodes:
                        seen_inodes.add(inode_key)
                        sources[fp.as_posix()] = text
        else:
            unreadable_paths.append(f"{raw_p} (not a regular file or directory)")

    return sources, list(dict.fromkeys(unreadable_paths))

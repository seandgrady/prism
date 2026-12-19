"""Prism Unified 3-Space Spectroscopy Driver for Native C/C++ + WASM Libraries.

Measures any C/C++ library directory across all three representation spaces using
`lab.spectrum` (Wiener-Khinchin octave spectra & 12-pole structural rework risk),
`prism.skeleton` (C/C++ token skeleton compression), and self-contained machine-code /
ARM64 `.text` / WebAssembly binary section analyzers:

  Space 1 — Problem Domain (C/C++ headers & sources, optional Python reference)
  Space 2 — Machine Code   (Compiled Assembly `.s` and optional WebAssembly Text `.wat`)
  Space 3 — Binary         (Object `.o` `.text` words/bytes, `.dylib`/`.so`, `.wasm` sections,
                            optional CPython bytecode `.pyc`)

Designed as the single canonical driver (`python -m lab.gex_3space --lib-dir <path>`)
so downstream repos never duplicate report scripts or hardcode local checkout paths.
Self-contained (no dependency on untracked lab scripts).
"""
from __future__ import annotations

import argparse
import dis
import json
import math
import os
import re
import shutil
import subprocess
import types
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from lab.spectrum import (
    assess_rework_risk,
    octave_spectrum,
    tokenize,
)
from prism.skeleton import (
    compress_skeleton,
    estimate_tokens,
    extract_skeleton,
    render_skeleton,
)

__all__ = [
    "WASM_SECTION_NAMES",
    "shannon_entropy",
    "clean_assembly",
    "asm_structural_counts",
    "parse_objdump_text_words",
    "extract_text_words_from_objdump",
    "binary_byte_octave_spectrum",
    "arm64_period4_peak",
    "read_uleb128",
    "extract_wasm_sections",
    "extract_python_bytecode_bytes",
    "analyze_text_space",
    "analyze_binary_bytes",
    "discover_library_artifacts",
    "analyze_library",
    "format_report",
    "main",
]

WASM_SECTION_NAMES: Mapping[int, str] = {
    0: "custom",
    1: "type",
    2: "import",
    3: "function",
    4: "table",
    5: "memory",
    6: "global",
    7: "export",
    8: "start",
    9: "element",
    10: "code",
    11: "data",
    12: "datacount",
}

_HEADER_SUFFIXES = frozenset({".h", ".hpp", ".hh", ".hxx"})
_SOURCE_SUFFIXES = frozenset({".c", ".cpp", ".cc", ".cxx"})
_SHARED_LIB_SUFFIXES = frozenset({".dylib", ".so", ".a"})
_SKIP_DIRS = frozenset({".git", "build", "tests", "test", "bench", "benchmarks", "__pycache__", ".venv", "venv"})

_ASM_BRANCH_RX = re.compile(
    r"^\s*(?:b(?:\.[a-z]+)?|cbz|cbnz|tbz|tbnz|j[a-z]+|cmp|cmn|tst|subs|adds|ccmp|csel|brk)\b"
)
_ASM_INDIRECT_RTTI_RX = re.compile(r"\b(?:blr|br|__dynamic_cast|__cxa_|_ZTI|_ZTV|vtable)\b")
_ASM_CALL_RX = re.compile(r"^\s*(?:bl|blr|call)\b")
_ASM_DIRECTIVE_RX = re.compile(r"^\s*(?:\.|;|//|@|#)")
_ASM_LABEL_RX = re.compile(r"^\s*[A-Za-z0-9_$.]+:\s*$")

# Apple/LLVM ARM64 objdump: "   0: d10103ff     sub sp, sp, #0x40"
_OBJDUMP_ARM64_RX = re.compile(r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{8})\s+\S")
# x86_64 objdump:           "   0: 55 48 89 e5  push rbp"
_OBJDUMP_X86_RX = re.compile(r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s+)+)\s*\S")
# GNU objdump prints at most 7 bytes per line; a longer x86 instruction continues on
# lines that carry an address and bytes but no mnemonic: "   b: 33 22 11 "
_OBJDUMP_X86_CONT_RX = re.compile(r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}[ \t]+)*[0-9a-fA-F]{2})\s*$")


# ---------------------------------------------------------------------------
# Self-Contained Spectral, Entropy, Assembly, Object & WASM Helpers
# ---------------------------------------------------------------------------


def shannon_entropy(items: Sequence[str | int]) -> float:
    """Exact Shannon entropy in bits per symbol (0.0 for empty input)."""
    n = len(items)
    if n == 0:
        return 0.0
    counts = Counter(items)
    return round(-sum((c / n) * math.log2(c / n) for c in counts.values()), 3)


def clean_assembly(asm_text: str) -> list[str]:
    """Keep executable machine instructions, stripping assembler directives, labels, and comments."""
    out: list[str] = []
    for ln in asm_text.splitlines():
        s = ln.split(";", 1)[0].split("//", 1)[0].strip()
        if not s or _ASM_DIRECTIVE_RX.match(s) or _ASM_LABEL_RX.match(s):
            continue
        out.append(s)
    return out


def asm_structural_counts(asm_lines: Sequence[str]) -> dict[str, int]:
    """Count instructions, branches/compares, calls, and indirect/RTTI ops in cleaned assembly."""
    return {
        "insns": len(asm_lines),
        "branches": sum(1 for ln in asm_lines if _ASM_BRANCH_RX.match(ln)),
        "calls": sum(1 for ln in asm_lines if _ASM_CALL_RX.match(ln)),
        "indirect_rtti": sum(1 for ln in asm_lines if _ASM_INDIRECT_RTTI_RX.search(ln)),
    }


def parse_objdump_text_words(objdump_output: str) -> tuple[list[int], bytes]:
    """Parse 32-bit machine words (ARM64) and raw `.text` bytes from `objdump -d` output.

    A listing with no ARM64 word line is read as x86: its byte-only continuation
    lines (GNU objdump wraps instructions longer than 7 bytes) count in full.
    An ARM64 listing is parsed exactly as before.
    """
    words: list[int] = []
    raw = bytearray()
    lines = objdump_output.splitlines()
    x86_listing = not any(_OBJDUMP_ARM64_RX.match(ln) for ln in lines)
    for ln in lines:
        m_arm = _OBJDUMP_ARM64_RX.match(ln)
        if m_arm:
            word = int(m_arm.group(1), 16)
            words.append(word)
            raw.extend(word.to_bytes(4, "little"))
            continue
        if x86_listing:
            m_cont = _OBJDUMP_X86_CONT_RX.match(ln)
            if m_cont:
                raw.extend(int(h, 16) for h in m_cont.group(1).split())
                continue
        m_x86 = _OBJDUMP_X86_RX.match(ln)
        if m_x86:
            raw.extend(int(h, 16) for h in m_x86.group(1).strip().split())
    return words, bytes(raw)


def extract_text_words_from_objdump(obj_path: Path) -> tuple[list[int], bytes]:
    """Disassemble `.text` machine words and raw bytes from an object file via `objdump -d`."""
    tool = shutil.which("objdump") or shutil.which("llvm-objdump")
    if not tool:
        raise FileNotFoundError("Neither 'objdump' nor 'llvm-objdump' found on PATH")
    out = subprocess.check_output([tool, "-d", str(obj_path)], text=True, errors="replace")
    return parse_objdump_text_words(out)


def _byte_stream_wiener_khinchin(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(freqs, obs_power, exp_null_power)` over a raw byte stream (IDF^2 weighted)."""
    n = len(raw_bytes)
    freqs = np.fft.rfftfreq(n, d=1.0)
    obs = np.zeros(len(freqs), dtype=np.float64)
    exp = np.zeros(len(freqs), dtype=np.float64)
    if n < 2:
        return freqs, obs, exp

    counts = Counter(raw_bytes)
    idf = {b: -math.log2(c / n) for b, c in counts.items()}
    pos_map: dict[int, list[int]] = {}
    for idx, b in enumerate(raw_bytes):
        pos_map.setdefault(b, []).append(idx)

    for b, idxs in pos_map.items():
        k = len(idxs)
        if k < 2 or k >= n:
            continue
        x = np.zeros(n, dtype=np.float64)
        x[idxs] = 1.0
        x -= k / n
        X = np.fft.rfft(x)
        pwr = X.real ** 2 + X.imag ** 2
        e_null = (k * (n - k)) / (n - 1)
        w_sq = idf[b] ** 2
        obs += pwr * w_sq
        exp += e_null * w_sq
    return freqs, obs, exp


def binary_byte_octave_spectrum(raw_bytes: bytes) -> dict[str, float | None]:
    """Exact permutation-normalized Wiener-Khinchin octave spectrum over a raw binary byte stream.

    Shuffled white-noise control equals 1.00 across every populated octave.
    """
    if len(raw_bytes) < 16:
        return {}
    freqs, obs, exp = _byte_stream_wiener_khinchin(raw_bytes)
    octaves = (
        ("2-4", 2.0, 4.0),
        ("4-8", 4.0, 8.0),
        ("8-16", 8.0, 16.0),
        ("16-32", 16.0, 32.0),
        ("32-64", 32.0, 64.0),
        ("64-128", 64.0, 128.0),
        ("128-512", 128.0, 512.0),
    )
    res: dict[str, float | None] = {}
    for lbl, p_lo, p_hi in octaves:
        mask = (freqs >= 1.0 / p_hi) & (freqs < 1.0 / p_lo) & (freqs > 0)
        if not np.any(mask) or float(np.sum(exp[mask])) < 1e-12:
            res[lbl] = None
        else:
            res[lbl] = round(float(np.sum(obs[mask]) / np.sum(exp[mask])), 2)
    return res


def arm64_period4_peak(raw_bytes: bytes) -> float:
    """Normalized spectral power at spatial period 4 bytes (frequency = 0.25 cycles/byte).

    Fixed-width 32-bit ARM64 instructions align opcode/register fields mod 4 bytes,
    producing a sharp Phase-II crystal spike at period = 4 bytes; variable-length
    bytecodes (WASM, CPython, x86_64) stay near the shuffled null (~1.0).
    """
    if len(raw_bytes) < 16:
        return 0.0
    freqs, obs, exp = _byte_stream_wiener_khinchin(raw_bytes)
    idx4 = int(np.argmin(np.abs(freqs - 0.25)))
    if exp[idx4] < 1e-12:
        return 0.0
    return round(float(obs[idx4] / exp[idx4]), 2)


def read_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode an unsigned LEB128 integer from `buf` starting at `pos`."""
    val = 0
    shift = 0
    n = len(buf)
    while True:
        if pos >= n:
            raise ValueError(f"Truncated ULEB128 at byte offset {pos}")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError(f"Overlong ULEB128 ending at byte offset {pos}")


def extract_wasm_sections(wasm_bytes: bytes) -> dict[str, bytes]:
    """Parse standard WebAssembly binary sections (id 10 == `code`, id 11 == `data`, etc.)."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("Invalid WebAssembly binary: missing '\\x00asm' magic header")
    pos = 8
    n = len(wasm_bytes)
    out: dict[str, bytes] = {}
    while pos < n:
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_len, pos = read_uleb128(wasm_bytes, pos)
        if pos + sec_len > n:
            raise ValueError(
                f"Truncated WebAssembly section id={sec_id}: needs {sec_len} bytes at {pos}, only {n - pos} left"
            )
        payload = wasm_bytes[pos : pos + sec_len]
        pos += sec_len
        name = WASM_SECTION_NAMES.get(sec_id, f"sec_{sec_id}")
        out[name] = out.get(name, b"") + payload
    return out


def extract_python_bytecode_bytes(py_src: str, filename: str = "<python>") -> tuple[bytes, int]:
    """Collect CPython bytecode bytes (`co_code`) and instruction count across nested code objects."""
    code_obj = compile(py_src, filename, "exec")
    raw = bytearray()
    insn_count = 0

    def walk(co: types.CodeType) -> None:
        nonlocal insn_count
        raw.extend(co.co_code)
        insn_count += sum(1 for _ in dis.get_instructions(co))
        for const in co.co_consts:
            if isinstance(const, types.CodeType):
                walk(const)

    walk(code_obj)
    return bytes(raw), insn_count


def _low_oct_mean(oct4: Mapping[str, Mapping[str, float | str | None]], band: str) -> float | None:
    row = oct4.get(band, {})
    vals = [
        float(v)
        for k in ("64-128", "128-512", "512+")
        if isinstance((v := row.get(k)), (int, float))
    ]
    return round(sum(vals) / len(vals), 2) if vals else None


def analyze_text_space(text: str, path_label: str) -> dict[str, Any]:
    """Run Prism Space-1/Space-2 text spectroscopy (`lab.spectrum` + Shannon entropy)."""
    toks = tokenize(text)
    rr = assess_rework_risk(text, path=path_label)
    oct4 = octave_spectrum(toks, resolution=4)
    return {
        "bytes": len(text.encode("utf-8")),
        "tokens": len(toks),
        "token_entropy": shannon_entropy(toks),
        "bnd_pct": round(rr.bnd_share * 100.0, 1),
        "tru_mag_pct": round(rr.mag_tru_share * 100.0, 1),
        "err_pct": round(rr.pole_shares.get("ERR", 0.0) * 100.0, 1),
        "rework_ratio": rr.rework_ratio,
        "risk_tier": rr.risk_tier,
        "red_low_oct": _low_oct_mean(oct4, "red"),
        "violet_low_oct": _low_oct_mean(oct4, "violet"),
        "oct4": oct4,
    }


def analyze_binary_bytes(raw: bytes) -> dict[str, Any]:
    """Run Prism Space-3 binary spectroscopy (byte entropy, ARM64 period-4 peak, octave spectrum)."""
    return {
        "bytes": len(raw),
        "byte_entropy": shannon_entropy(list(raw)),
        "period4_peak": arm64_period4_peak(raw),
        "octaves": binary_byte_octave_spectrum(raw),
    }


# ---------------------------------------------------------------------------
# Library Discovery & Unified 3-Space Analysis
# ---------------------------------------------------------------------------


_HOMEBREW_WASM_DIS: tuple[Path, ...] = (
    Path("/opt/homebrew/opt/emscripten/libexec/binaryen/bin/wasm-dis"),
    Path("/opt/homebrew/opt/emscripten/libexec/llvm/bin/wasm-dis"),
    Path("/usr/local/opt/emscripten/libexec/binaryen/bin/wasm-dis"),
)


def _emsdk_wasm_dis_candidates() -> list[Path]:
    """emsdk keeps binaryen in `<emsdk>/upstream/bin`, which emsdk_env does not put on PATH."""
    roots: list[Path] = []
    emsdk = os.environ.get("EMSDK")
    if emsdk:
        roots.append(Path(emsdk) / "upstream" / "bin")
    emcc = shutil.which("emcc")
    if emcc:
        # <emsdk>/upstream/emscripten/emcc -> <emsdk>/upstream/bin
        roots.append(Path(emcc).resolve().parent.parent / "bin")
    return [root / name for root in roots for name in ("wasm-dis", "wasm-dis.exe")]


def _find_wasm_dis() -> str | None:
    found = shutil.which("wasm-dis")
    if found:
        return found
    for cand in (*_HOMEBREW_WASM_DIS, *_emsdk_wasm_dis_candidates()):
        if cand.is_file():
            return str(cand)
    return None


def _walk_matching(root: Path, suffixes: frozenset[str], *, skip_dirs: frozenset[str] = _SKIP_DIRS) -> list[Path]:
    if not root.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        rel_parts = p.relative_to(root).parts
        if any(part in skip_dirs or part.startswith(".") for part in rel_parts[:-1]):
            continue
        if p.is_file() and p.suffix.lower() in suffixes:
            out.append(p)
    return out


def discover_library_artifacts(
    lib_dir: Path,
    *,
    build_dir: Path | None = None,
) -> dict[str, list[Path]]:
    """Discover Space-1 C/C++ files and Space-2/3 build artifacts inside `lib_dir`."""
    inc_dir = lib_dir / "include"
    src_dir = lib_dir / "src"

    headers = _walk_matching(inc_dir, _HEADER_SUFFIXES) if inc_dir.is_dir() else []
    sources = _walk_matching(src_dir, _SOURCE_SUFFIXES) if src_dir.is_dir() else []

    # Flat library fallback when neither `include/` nor `src/` exists
    if not headers and not sources:
        for p in sorted(lib_dir.iterdir()):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf in _HEADER_SUFFIXES:
                headers.append(p)
            elif suf in _SOURCE_SUFFIXES:
                sources.append(p)

    bdir = build_dir if build_dir is not None else (lib_dir / "build" if (lib_dir / "build").is_dir() else lib_dir)
    asm_files: list[Path] = []
    obj_files: list[Path] = []
    shared_libs: list[Path] = []
    wasm_files: list[Path] = []
    wat_files: list[Path] = []
    if bdir.is_dir():
        for p in sorted(bdir.iterdir()):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf == ".s":
                asm_files.append(p)
            elif suf == ".o":
                obj_files.append(p)
            elif suf in _SHARED_LIB_SUFFIXES:
                shared_libs.append(p)
            elif suf == ".wasm":
                wasm_files.append(p)
            elif suf == ".wat":
                wat_files.append(p)

    return {
        "headers": headers,
        "sources": sources,
        "asm_files": asm_files,
        "obj_files": obj_files,
        "shared_libs": shared_libs,
        "wasm_files": wasm_files,
        "wat_files": wat_files,
    }


def analyze_library(
    lib_dir: Path,
    *,
    name: str | None = None,
    build_dir: Path | None = None,
    py_ref: Path | None = None,
) -> dict[str, Any]:
    """Run unified 3-space spectroscopy on a native C/C++ library directory."""
    root = Path(lib_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Library directory not found: {lib_dir}")

    lib_name = name or root.name
    arts = discover_library_artifacts(root, build_dir=Path(build_dir).resolve() if build_dir else None)

    def rel_str(p: Path) -> str:
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            return p.name

    # --- Space 1: Problem-Domain C/C++ Source + Skeleton Compression ---
    all_src_paths = [*arts["headers"], *arts["sources"]]
    per_file: dict[str, dict[str, Any]] = {}
    sources_by_rel: dict[str, str] = {}
    header_texts: list[str] = []
    all_texts: list[str] = []
    for p in all_src_paths:
        rel = rel_str(p)
        txt = p.read_text(encoding="utf-8", errors="replace")
        sources_by_rel[rel] = txt
        per_file[rel] = analyze_text_space(txt, rel)
        all_texts.append(txt)
        if p in arts["headers"]:
            header_texts.append(txt)

    full_tu_text = "\n".join(all_texts)
    full_tu = analyze_text_space(full_tu_text, f"{lib_name}_tu.cpp") if all_texts else None
    headers_combined = analyze_text_space("\n".join(header_texts), f"{lib_name}_headers.hpp") if header_texts else None

    skeleton_info: dict[str, Any] | None = None
    if sources_by_rel:
        skel_events = [ev for rel, txt in sources_by_rel.items() for ev in extract_skeleton(txt, rel)]
        if skel_events:
            comp = compress_skeleton(skel_events)
            rendered = render_skeleton(comp, sources_by_rel)
            raw_tok = sum(estimate_tokens(txt) for txt in sources_by_rel.values())
            shown_tok = estimate_tokens(rendered)
            skeleton_info = {
                "event_count": len(skel_events),
                "raw_tokens": raw_tok,
                "compressed_tokens": shown_tok,
                "compression_ratio": round(raw_tok / max(1, shown_tok), 2),
            }

    space1: dict[str, Any] = {
        "files": [rel_str(p) for p in all_src_paths],
        "per_file": per_file,
        "headers": headers_combined,
        "full_tu": full_tu,
        "skeleton": skeleton_info,
    }

    # --- Space 2: Machine Code (Assembly `.s` + Optional WebAssembly Text `.wat`) ---
    asm_section: dict[str, Any] | None = None
    if arts["asm_files"]:
        asm_lines: list[str] = []
        for p in arts["asm_files"]:
            asm_lines.extend(clean_assembly(p.read_text(encoding="utf-8", errors="replace")))
        asm_clean_text = "\n".join(asm_lines)
        asm_section = {
            "files": [rel_str(p) for p in arts["asm_files"]],
            **analyze_text_space(asm_clean_text, f"{lib_name}.s"),
            **asm_structural_counts(asm_lines),
        }

    wat_section: dict[str, Any] | None = None
    if arts["wat_files"]:
        wat_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in arts["wat_files"])
        wat_section = {
            "files": [rel_str(p) for p in arts["wat_files"]],
            "source": "wat_file",
            "lines": len(wat_text.splitlines()),
            **analyze_text_space(wat_text, f"{lib_name}.wat"),
        }
    elif arts["wasm_files"]:
        wasm_dis = _find_wasm_dis()
        if wasm_dis:
            wat_chunks: list[str] = []
            for wp in arts["wasm_files"]:
                try:
                    wat_chunks.append(subprocess.check_output([wasm_dis, str(wp)], text=True, errors="replace"))
                except (OSError, subprocess.SubprocessError):
                    continue
            if wat_chunks:
                wat_text = "\n".join(wat_chunks)
                wat_section = {
                    "files": [rel_str(p) for p in arts["wasm_files"]],
                    "source": "wasm-dis",
                    "lines": len(wat_text.splitlines()),
                    **analyze_text_space(wat_text, f"{lib_name}.wat"),
                }

    space2: dict[str, Any] = {
        "asm": asm_section,
        "wat": wat_section,
    }

    # --- Space 3: Binary Executable (Native `.o`/`.dylib` + WebAssembly `.wasm`) ---
    full_src_bytes = full_tu["bytes"] if full_tu else 0
    native_text_section: dict[str, Any] | None = None
    if arts["obj_files"] or arts["shared_libs"]:
        total_obj_bytes = sum(p.stat().st_size for p in arts["obj_files"])
        shared_sizes = {p.name: p.stat().st_size for p in arts["shared_libs"]}
        all_words: list[int] = []
        all_raw = bytearray()
        objdump_err: str | None = None
        for op in arts["obj_files"]:
            try:
                words, raw = extract_text_words_from_objdump(op)
                all_words.extend(words)
                all_raw.extend(raw)
            except (OSError, subprocess.SubprocessError) as exc:
                objdump_err = str(exc)
        raw_bytes = bytes(all_raw)
        native_text_section = {
            "files": [rel_str(p) for p in arts["obj_files"]],
            "obj_bytes": total_obj_bytes,
            "shared_lib_bytes": shared_sizes,
            **analyze_binary_bytes(raw_bytes),
            "words": len(all_words),
            "word_entropy": shannon_entropy(all_words),
            "src_to_text_ratio": round(full_src_bytes / max(len(raw_bytes), 1), 2) if raw_bytes and full_src_bytes else None,
        }
        if objdump_err:
            native_text_section["objdump_error"] = objdump_err

    wasm_section: dict[str, Any] | None = None
    if arts["wasm_files"]:
        wasm_total_raw = bytearray()
        wasm_code_raw = bytearray()
        sec_sizes: dict[str, int] = {}
        for wp in arts["wasm_files"]:
            wb = wp.read_bytes()
            wasm_total_raw.extend(wb)
            secs = extract_wasm_sections(wb)
            for k, v in secs.items():
                sec_sizes[k] = sec_sizes.get(k, 0) + len(v)
            wasm_code_raw.extend(secs.get("code", b""))
        wasm_total_bytes = bytes(wasm_total_raw)
        wasm_code_bytes = bytes(wasm_code_raw)
        wasm_section = {
            "files": [rel_str(p) for p in arts["wasm_files"]],
            "sections": sec_sizes,
            "total": analyze_binary_bytes(wasm_total_bytes),
            "code": analyze_binary_bytes(wasm_code_bytes),
            "src_to_wasm_ratio": round(full_src_bytes / max(len(wasm_total_bytes), 1), 2)
            if wasm_total_bytes and full_src_bytes
            else None,
        }

    space3: dict[str, Any] = {
        "native_text": native_text_section,
        "wasm": wasm_section,
    }

    # --- Optional Python Reference Comparison ---
    py_section: dict[str, Any] | None = None
    if py_ref is not None:
        py_path = Path(py_ref)
        py_src = py_path.read_text(encoding="utf-8", errors="replace")
        py_bc, py_insns = extract_python_bytecode_bytes(py_src, filename=py_path.name)
        py_section = {
            "path": py_path.name,
            "space1_src": analyze_text_space(py_src, py_path.name),
            "space3_pyc": {**analyze_binary_bytes(py_bc), "insns": py_insns},
        }

    summary = {
        "src_bytes": full_src_bytes,
        "src_bnd_pct": full_tu["bnd_pct"] if full_tu else None,
        "src_rework_ratio": full_tu["rework_ratio"] if full_tu else None,
        "skeleton_compression_ratio": skeleton_info["compression_ratio"] if skeleton_info else None,
        "asm_insns": asm_section["insns"] if asm_section else None,
        "asm_bnd_pct": asm_section["bnd_pct"] if asm_section else None,
        "text_bytes": native_text_section["bytes"] if native_text_section else None,
        "text_byte_entropy": native_text_section["byte_entropy"] if native_text_section else None,
        "period4_peak": native_text_section["period4_peak"] if native_text_section else None,
        "wasm_bytes": wasm_section["total"]["bytes"] if wasm_section else None,
        "wasm_code_bytes": wasm_section["code"]["bytes"] if wasm_section else None,
        "wasm_byte_entropy": wasm_section["total"]["byte_entropy"] if wasm_section else None,
        "src_to_text_ratio": native_text_section["src_to_text_ratio"] if native_text_section else None,
        "src_to_wasm_ratio": wasm_section["src_to_wasm_ratio"] if wasm_section else None,
    }

    return {
        "name": lib_name,
        "lib_dir": str(root),
        "space1_source": space1,
        "space2_machine": space2,
        "space3_binary": space3,
        "python_reference": py_section,
        "summary": summary,
    }


def _native_is_x86(native_text: Mapping[str, Any] | None) -> bool:
    """True when `.text` bytes came from an x86 byte listing (bytes, but no ARM64 words)."""
    return bool(native_text) and not native_text.get("words") and bool(native_text.get("bytes"))


def format_report(report: Mapping[str, Any]) -> str:
    """Format a 3-space report dict as a concise human-readable terminal table."""
    lines = [f"=== PRISM 3-SPACE SPECTROSCOPY: {report['name']} ==="]
    x86 = _native_is_x86((report.get("space3_binary") or {}).get("native_text"))
    s1 = report.get("space1_source") or {}
    full_tu = s1.get("full_tu")
    if full_tu:
        skel = s1.get("skeleton")
        skel_str = (
            f" | skel {skel['raw_tokens']:,}->{skel['compressed_tokens']:,} tok ({skel['compression_ratio']}x)"
            if skel
            else ""
        )
        lines.append(
            f"Space 1 (C/C++ TU) : {full_tu['bytes']:,} B | {full_tu['tokens']:,} tok | "
            f"H={full_tu['token_entropy']:.3f} b | BND={full_tu['bnd_pct']:.1f}% | "
            f"R={full_tu['rework_ratio']:.3f} ({full_tu['risk_tier']}){skel_str}"
        )

    s2 = report.get("space2_machine") or {}
    asm = s2.get("asm")
    if asm:
        lines.append(
            f"Space 2 ({'x86' if x86 else 'ARM'}/ASM)  : {asm['insns']:,} insns | br={asm['branches']} calls={asm['calls']} "
            f"rtti={asm['indirect_rtti']} | H={asm['token_entropy']:.3f} b | BND={asm['bnd_pct']:.1f}%"
        )
    wat = s2.get("wat")
    if wat:
        lines.append(
            f"Space 2 (WASM WAT) : {wat['lines']:,} lines | {wat['tokens']:,} tok | "
            f"H={wat['token_entropy']:.3f} b | BND={wat['bnd_pct']:.1f}%"
        )

    s3 = report.get("space3_binary") or {}
    nt = s3.get("native_text")
    if nt:
        ratio_s = f" | src/txt={nt['src_to_text_ratio']:.2f}x" if nt.get("src_to_text_ratio") else ""
        head = "Space 3 (x86)      : .text=" if x86 else "Space 3 (Native)   : .text="
        words_s = "" if x86 else f" ({nt['words']:,} words)"
        lines.append(
            f"{head}{nt['bytes']:,} B{words_s} | .o={nt['obj_bytes']:,} B | "
            f"H_by={nt['byte_entropy']:.3f} b | P4={nt['period4_peak']:.2f}{ratio_s}"
        )
    wm = s3.get("wasm")
    if wm:
        ratio_s = f" | src/wasm={wm['src_to_wasm_ratio']:.2f}x" if wm.get("src_to_wasm_ratio") else ""
        lines.append(
            f"Space 3 (WASM)     : total={wm['total']['bytes']:,} B (code={wm['code']['bytes']:,} B) | "
            f"H_by={wm['total']['byte_entropy']:.3f} b | P4={wm['total']['period4_peak']:.2f}{ratio_s}"
        )

    py = report.get("python_reference")
    if py:
        ps1 = py["space1_src"]
        ps3 = py["space3_pyc"]
        lines.append(
            f"Python Ref ({py['path']}): src={ps1['bytes']:,} B (BND={ps1['bnd_pct']:.1f}%, R={ps1['rework_ratio']:.3f}) | "
            f".pyc={ps3['bytes']:,} B ({ps3['insns']:,} insns, H_by={ps3['byte_entropy']:.3f} b)"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lab.gex_3space",
        description="Unified Prism 3-Space Spectroscopy Driver (C/C++ Source -> ASM/WAT -> Native/WASM Binary).",
    )
    parser.add_argument("--lib-dir", required=True, type=Path, help="Path to native library directory.")
    parser.add_argument("--name", default=None, help="Logical library name (defaults to directory name).")
    parser.add_argument("--build-dir", default=None, type=Path, help="Optional build directory (defaults to <lib-dir>/build).")
    parser.add_argument("--py-ref", default=None, type=Path, help="Optional Python reference file for comparison.")
    parser.add_argument("--out", default=None, type=Path, help="Write full JSON report to this path.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout.")
    args = parser.parse_args(argv)

    report = analyze_library(
        args.lib_dir,
        name=args.name,
        build_dir=args.build_dir,
        py_ref=args.py_ref,
    )
    payload = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    if args.json:
        print(payload)
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

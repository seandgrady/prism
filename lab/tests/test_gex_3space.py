"""Unit tests for the unified Prism 3-space spectroscopy driver (`lab/gex_3space.py`)."""
from __future__ import annotations

import json
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lab.gex_3space import (
    analyze_binary_bytes,
    analyze_library,
    analyze_text_space,
    arm64_period4_peak,
    asm_structural_counts,
    binary_byte_octave_spectrum,
    clean_assembly,
    extract_python_bytecode_bytes,
    extract_text_words_from_objdump,
    extract_wasm_sections,
    format_report,
    main,
    parse_objdump_text_words,
    read_uleb128,
    shannon_entropy,
)

REPO = Path(__file__).resolve().parents[2]


def _encode_uleb128(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _build_wasm(sections: list[tuple[int, bytes]]) -> bytes:
    buf = bytearray(b"\x00asm\x01\x00\x00\x00")
    for sec_id, payload in sections:
        buf.append(sec_id)
        buf.extend(_encode_uleb128(len(payload)))
        buf.extend(payload)
    return bytes(buf)


def test_shannon_entropy_exact_values():
    assert shannon_entropy([]) == 0.0
    assert shannon_entropy(["a", "a", "a"]) == 0.0
    assert shannon_entropy(["a", "b"]) == 1.0
    assert shannon_entropy([0, 1, 2, 3] * 10) == 2.0


def test_clean_assembly_and_structural_counts():
    asm = """
        .section __TEXT,__text,regular,pure_instructions
        .globl _compute
    _compute:                               ; @compute
        // prologue
        sub sp, sp, #32
        cmp x0, #0
        b.eq LBB0_2
        bl _helper
        blr x8
    LBB0_2:
        add sp, sp, #32 ; epilogue
        ret
    """
    cleaned = clean_assembly(asm)
    assert cleaned == [
        "sub sp, sp, #32",
        "cmp x0, #0",
        "b.eq LBB0_2",
        "bl _helper",
        "blr x8",
        "add sp, sp, #32",
        "ret",
    ]
    counts = asm_structural_counts(cleaned)
    assert counts == {"insns": 7, "branches": 2, "calls": 2, "indirect_rtti": 1}


def test_parse_objdump_text_words_supports_arm64_and_x86():
    arm_dump = """
    libdemo.o: file format mach-o arm64
    Disassembly of section __TEXT,__text:
    0000000000000000 <_compute>:
           0: d10083ff  sub sp, sp, #0x20
           4: f9000fe0  str x0, [sp, #0x18]
           8: d65f03c0  ret
    """
    words, raw = parse_objdump_text_words(arm_dump)
    assert words == [0xD10083FF, 0xF9000FE0, 0xD65F03C0]
    assert len(raw) == 12
    assert raw[:4] == (0xD10083FF).to_bytes(4, "little")

    x86_dump = """
       0: 55                    push   rbp
       1: 48 89 e5              mov    rbp,rsp
       4: c3                    ret
    """
    x_words, x_raw = parse_objdump_text_words(x86_dump)
    assert x_words == []
    assert x_raw == bytes([0x55, 0x48, 0x89, 0xE5, 0xC3])


def test_arm64_period4_crystal_peak_vs_shuffled_null():
    # Simulated 32-bit fixed-width instruction lattice: distinct byte distributions at offsets 0,1,2,3 mod 4
    rng = random.Random(17)
    lattice = bytearray()
    for _ in range(256):
        lattice.extend([
            rng.choice((0x00, 0x20, 0x40, 0xE0)),
            rng.choice((0x03, 0x07, 0x1F)),
            rng.choice((0x80, 0x91, 0xA9)),
            rng.choice((0xD1, 0xF9, 0xB4, 0x54)),
        ])
    raw_lattice = bytes(lattice)
    peak_ordered = arm64_period4_peak(raw_lattice)
    assert peak_ordered > 15.0

    shuffled = list(raw_lattice)
    random.Random(99).shuffle(shuffled)
    raw_shuf = bytes(shuffled)
    peak_shuf = arm64_period4_peak(raw_shuf)
    assert peak_shuf < 4.0

    spec_shuf = binary_byte_octave_spectrum(raw_shuf)
    vals = [v for v in spec_shuf.values() if v is not None]
    assert vals and 0.70 <= (sum(vals) / len(vals)) <= 1.30

    # Short inputs degrade gracefully
    assert arm64_period4_peak(b"\x01\x02\x03") == 0.0
    assert binary_byte_octave_spectrum(b"\x01\x02") == {}


def test_uleb128_and_wasm_section_parser():
    for val in (0, 1, 127, 128, 16384, 624485):
        enc = _encode_uleb128(val)
        decoded, end = read_uleb128(enc + b"\xFF", 0)
        assert decoded == val and end == len(enc)

    with pytest.raises(ValueError, match="Truncated ULEB128"):
        read_uleb128(b"\x80", 0)

    code_payload = bytes([0x01, 0x06, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6A, 0x0B]) * 8
    wasm_bytes = _build_wasm([
        (1, b"\x01\x60\x01\x7f\x01\x7f"),
        (3, b"\x01\x00"),
        (7, b"\x01\x03add\x00\x00"),
        (10, code_payload),
        (11, b"\x00\x00"),
    ])
    sections = extract_wasm_sections(wasm_bytes)
    assert set(sections) == {"type", "function", "export", "code", "data"}
    assert sections["code"] == code_payload

    with pytest.raises(ValueError, match="Invalid WebAssembly"):
        extract_wasm_sections(b"NOTWASM!")

    with pytest.raises(ValueError, match="Truncated WebAssembly"):
        extract_wasm_sections(b"\x00asm\x01\x00\x00\x00\x0a\x20\x01\x02")


def test_python_bytecode_and_text_binary_helpers():
    py_src = (
        "def scale(x: int) -> int:\n"
        "    return x * 2 + 1\n\n"
        "class Box:\n"
        "    def get(self) -> int:\n"
        "        return scale(3)\n"
    )
    raw, insns = extract_python_bytecode_bytes(py_src, "demo.py")
    assert len(raw) > 0 and insns > 0

    t_rep = analyze_text_space(py_src, "demo.py")
    assert t_rep["bytes"] == len(py_src.encode("utf-8"))
    assert t_rep["tokens"] > 0 and t_rep["token_entropy"] > 0.0

    b_rep = analyze_binary_bytes(raw * 4)
    assert b_rep["bytes"] == len(raw) * 4 and b_rep["byte_entropy"] > 0.0


def test_analyze_library_and_cli_end_to_end(tmp_path, capsys):
    lib = tmp_path / "libdemo_calc"
    (lib / "include" / "demo").mkdir(parents=True)
    (lib / "src").mkdir()
    (lib / "build").mkdir()

    (lib / "include" / "demo" / "calc.hpp").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "namespace demo {\n"
        "struct Spec { double scale; std::uint32_t limit; };\n"
        "constexpr double apply_scale(double qty, Spec s) noexcept {\n"
        "    return qty > 0.0 ? qty * s.scale : 0.0;\n"
        "}\n"
        "} // namespace demo\n",
        encoding="utf-8",
    )
    (lib / "src" / "calc_cabi.cpp").write_text(
        '#include "demo/calc.hpp"\n'
        'extern "C" {\n'
        "double demo_apply(double qty, double scale) {\n"
        "    return demo::apply_scale(qty, demo::Spec{scale, 100u});\n"
        "}\n"
        "}\n",
        encoding="utf-8",
    )
    (lib / "build" / "libdemo_arm64.s").write_text(
        "\t.section __TEXT,__text\n"
        "_demo_apply:\n"
        "\tfcmp d0, #0.0\n"
        "\tb.le LBB0_2\n"
        "\tfmul d0, d0, d1\n"
        "\tret\n"
        "LBB0_2:\n"
        "\tmovi d0, #0\n"
        "\tret\n",
        encoding="utf-8",
    )
    (lib / "build" / "libdemo.wat").write_text(
        "(module\n"
        "  (func (export \"demo_apply\") (param f64 f64) (result f64)\n"
        "    local.get 0\n"
        "    local.get 1\n"
        "    f64.mul)\n"
        ")\n",
        encoding="utf-8",
    )
    wasm_payload = _build_wasm([
        (1, b"\x01\x60\x02\x7c\x7c\x01\x7c"),
        (3, b"\x01\x00"),
        (10, bytes([0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0xA2, 0x0B]) * 6),
    ])
    (lib / "build" / "libdemo.wasm").write_bytes(wasm_payload)
    (lib / "build" / "libdemo.dylib").write_bytes(b"\xCF\xFA\xED\xFE" + b"\x00" * 60)

    py_ref = tmp_path / "calc_ref.py"
    py_ref.write_text("def apply_scale(qty: float, scale: float) -> float:\n    return qty * scale if qty > 0 else 0.0\n", encoding="utf-8")

    out_json = tmp_path / "reports" / "demo_3space.json"
    rc = main([
        "--lib-dir", str(lib),
        "--name", "demo_calc",
        "--py-ref", str(py_ref),
        "--out", str(out_json),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "PRISM 3-SPACE SPECTROSCOPY: demo_calc" in stdout
    assert "Space 1 (C/C++ TU)" in stdout
    assert "Space 2 (ARM/ASM)" in stdout
    assert "Space 3 (WASM)" in stdout
    assert "Python Ref (calc_ref.py)" in stdout

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["name"] == "demo_calc"
    assert len(data["space1_source"]["files"]) == 2
    assert data["space1_source"]["skeleton"]["event_count"] >= 4
    assert data["space2_machine"]["asm"]["insns"] == 6
    assert data["space2_machine"]["wat"]["source"] == "wat_file"
    assert data["space3_binary"]["wasm"]["sections"]["code"] == 54
    assert data["space3_binary"]["native_text"]["shared_lib_bytes"] == {"libdemo.dylib": 64}
    assert data["python_reference"]["space3_pyc"]["insns"] > 0
    assert data["summary"]["wasm_bytes"] == len(wasm_payload)

    # `--json` prints valid JSON to stdout directly
    assert main(["--lib-dir", str(lib), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["name"] == "libdemo_calc"
    assert "PRISM 3-SPACE" in format_report(parsed)

    # Flat single-folder library fallback works too
    flat = tmp_path / "flat_lib"
    flat.mkdir()
    (flat / "tiny.hpp").write_text("inline int inc(int x) noexcept { return x + 1; }\n", encoding="utf-8")
    flat_rep = analyze_library(flat)
    assert flat_rep["space1_source"]["files"] == ["tiny.hpp"]

    with pytest.raises(FileNotFoundError):
        analyze_library(tmp_path / "does_not_exist")


def test_gex_3space_has_zero_dependency_on_cpp_study():
    code = """
import sys
class _BlockCppStudy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'lab.cpp_study' or fullname.endswith('.cpp_study'):
            raise ImportError('lab.cpp_study must not be imported by lab.gex_3space')
        return None
sys.meta_path.insert(0, _BlockCppStudy())
import lab.gex_3space as m
assert m.shannon_entropy([1, 2]) == 1.0
print('SELF_CONTAINED_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SELF_CONTAINED_OK" in proc.stdout


# ---------------------------------------------------------------------------
# x86_64 hosts: GNU objdump continuation lines, emsdk wasm-dis, ISA labels
# ---------------------------------------------------------------------------

# GNU objdump prints at most 7 bytes per line; a longer instruction continues on
# a line with an address and bytes but no mnemonic.
_GNU_X86_DUMP = (
    "\n"
    "acme.o:     file format elf64-x86-64\n"
    "\n"
    "\n"
    "Disassembly of section .text:\n"
    "\n"
    "0000000000000000 <foo>:\n"
    "   0:\tf3 0f 1e fa          \tendbr64\n"
    "   4:\t48 b8 88 77 66 55 44 \tmovabs $0x1122334455667788,%rax\n"
    "   b:\t33 22 11 \n"
    "   e:\t48 89 87 20 03 00 00 \tmov    %rax,0x320(%rdi)\n"
    "  15:\tc3                   \tret\n"
)


def test_parse_objdump_keeps_x86_continuation_bytes():
    words, raw = parse_objdump_text_words(_GNU_X86_DUMP)
    assert words == []
    assert raw == bytes.fromhex("f30f1efa" "48b8887766554433" "2211" "48898720030000" "c3")
    assert len(raw) == 0x16


def test_parse_objdump_arm64_listing_parse_is_unchanged():
    # An ARM64 listing keeps its earlier parse exactly, odd byte-only lines included
    # (the x86 continuation rule applies only to listings with no ARM64 word line).
    arm_dump = (
        "acme.o: file format mach-o arm64\n"
        "0000000000000000 <_foo>:\n"
        "       0: d10083ff  sub sp, sp, #0x20\n"
        "       4: 00 00\n"
        "       8: d65f03c0  ret\n"
    )
    words, raw = parse_objdump_text_words(arm_dump)
    assert words == [0xD10083FF, 0xD65F03C0]
    assert raw == (0xD10083FF).to_bytes(4, "little") + b"\x00" + (0xD65F03C0).to_bytes(4, "little")


@pytest.mark.skipif(
    not (shutil.which("cc") and shutil.which("objdump") and platform.machine().lower() in {"x86_64", "amd64"}),
    reason="needs a C compiler and objdump on an x86_64 host",
)
def test_x86_text_bytes_match_section_size(tmp_path):
    src = tmp_path / "acme.c"
    src.write_text("long foo(long *p) { p[100] = 0x1122334455667788L; return p[3] + 0x123456789aL; }\n")
    obj = tmp_path / "acme.o"
    subprocess.run(["cc", "-O1", "-c", str(src), "-o", str(obj)], check=True)
    headers = subprocess.check_output(["objdump", "-h", str(obj)], text=True)
    sizes = [int(ln.split()[2], 16) for ln in headers.splitlines() if ln.split()[1:2] == [".text"]]
    _, raw = extract_text_words_from_objdump(obj)
    assert sizes and len(raw) == sizes[0]


def _make_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_find_wasm_dis_in_emsdk_tree(tmp_path, monkeypatch):
    import lab.gex_3space as m

    monkeypatch.setattr(m, "_HOMEBREW_WASM_DIS", (), raising=False)
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("EMSDK", raising=False)
    assert m._find_wasm_dis() is None

    emsdk = tmp_path / "emsdk"
    tool = _make_exe(emsdk / "upstream" / "bin" / "wasm-dis")
    monkeypatch.setenv("EMSDK", str(emsdk))
    assert m._find_wasm_dis() == str(tool)

    # emsdk_env not sourced, but emcc on PATH: binaryen sits beside it in <emsdk>/upstream/bin
    monkeypatch.delenv("EMSDK", raising=False)
    _make_exe(emsdk / "upstream" / "emscripten" / "emcc")
    monkeypatch.setenv("PATH", str(emsdk / "upstream" / "emscripten"))
    assert Path(m._find_wasm_dis()).resolve() == tool.resolve()

    # A wasm-dis on PATH still wins
    on_path = _make_exe(tmp_path / "bin" / "wasm-dis")
    monkeypatch.setenv("PATH", str(on_path.parent))
    assert m._find_wasm_dis() == str(on_path)


_ARM_REPORT = {
    "name": "acme",
    "space2_machine": {"asm": {"insns": 1234, "branches": 12, "calls": 3, "indirect_rtti": 1,
                               "token_entropy": 4.5, "bnd_pct": 20.0}},
    "space3_binary": {"native_text": {"bytes": 4096, "words": 1024, "obj_bytes": 9000,
                                      "byte_entropy": 5.25, "period4_peak": 17.5, "src_to_text_ratio": 2.0}},
}


def test_format_report_arm64_is_unchanged():
    assert format_report(_ARM_REPORT) == (
        "=== PRISM 3-SPACE SPECTROSCOPY: acme ===\n"
        "Space 2 (ARM/ASM)  : 1,234 insns | br=12 calls=3 rtti=1 | H=4.500 b | BND=20.0%\n"
        "Space 3 (Native)   : .text=4,096 B (1,024 words) | .o=9,000 B | H_by=5.250 b | P4=17.50 | src/txt=2.00x"
    )


def test_format_report_labels_x86_and_drops_word_count():
    rep = json.loads(json.dumps(_ARM_REPORT))
    rep["space3_binary"]["native_text"]["words"] = 0
    rep["space3_binary"]["native_text"]["period4_peak"] = 1.02
    text = format_report(rep)
    assert "ARM" not in text
    assert "words" not in text
    assert "Space 2 (x86/ASM)  : 1,234 insns" in text
    assert "Space 3 (x86)      : .text=4,096 B | .o=9,000 B | H_by=5.250 b | P4=1.02 | src/txt=2.00x" in text

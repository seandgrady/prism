"""Zero-dependency Binary Prism X-Ray (WASM, ARM64 Mach-O, ELF/x86-64).

Applies Prism's signal-separation model to compiled binaries:
- **Standalone WASM (`.wasm`)**: pure-Python section parser (Section 10 = Code);
  stack-machine bytecode has zero register-allocation smear, exposing repeated
  composites directly in raw k-byte windows.
- **ARM64 / x86-64 native binaries (`.dylib`, `.so`, `.o`)**: computes 4-byte
  harmonic lane entropy (separating high-entropy register coloring in Byte 0 from
  the low-entropy opcode family in Bytes 2-3 on ARM64) and masks register names,
  immediates, and PC-relative offsets to reveal 5x-40x more unfactored duplicate
  composites (such as unrolled destructors or inlined comparator fanout).
"""
from __future__ import annotations

import collections
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prism._numeric import shannon_entropy_counts
from prism._safe_io import on_disk

__all__ = [
    "PLATONIC_SOLID_SPECTRA",
    "TRANSPORT_12_CHANNELS",
    "analyze_binary",
    "analyze_binary_functions",
    "analyze_wasm_bytes",
    "disassemble_native_functions",
    "lift_native_dag",
    "lift_transport_graph",
    "lift_wasm_dag",
    "mask_disasm_instruction",
    "match_platonic_solid",
]

_WASM_MAGIC = b"\x00asm"
_MACHO_MAGICS = {
    b"\xcf\xfa\xed\xfe",  # MH_MAGIC_64 (little-endian)
    b"\xfe\xed\xfa\xcf",  # MH_CIGAM_64
    b"\xca\xfe\xba\xbe",  # FAT_MAGIC
    b"\xbe\xba\xfe\xca",  # FAT_CIGAM
}
_ELF_MAGIC = b"\x7fELF"

# Register & immediate normalizers for ARM64 and x86-64 disassembly
_ARM64_REG_RX = re.compile(r"\b[xw]\d+\b|\b(?:sp|lr|xzr|wzr|fp)\b")
_ARM64_VEC_RX = re.compile(r"\b[dvqsb]\d+(?:\.[0-9a-z]+)?\b")
_X86_REG_RX = re.compile(
    r"(?:%|(?<![A-Za-z0-9_]))(?:r(?:1[0-5]|[89]|[abcd]x|[sb]p|[sd]i)|"
    r"e(?:[abcd]x|[sb]p|[sd]i)|"
    r"[abcd][hlx]|[xyz]mm\d+|rip)\b",
    re.IGNORECASE,
)
_HEX_RX = re.compile(r"0x[0-9a-fA-F]+")
_IMM_RX = re.compile(r"(?:#|\$)-?\d+")
_COMMENT_RX = re.compile(r"\s*(?:;|##).*$")


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    return shannon_entropy_counts(collections.Counter(data))


def _zlib_ratio(data: bytes) -> float:
    if not data:
        return 1.0
    return round(len(data) / max(1, len(zlib.compress(data, 9))), 2)


def _read_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
        if shift > 63:
            break
    return res, pos


def _read_sleb128(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    n = len(buf)
    b = 0
    while pos < n:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        shift += 7
        if not (b & 0x80):
            break
        if shift > 63:
            break
    if shift < 64 and (b & 0x40):
        res |= -(1 << shift)
    return res, pos


# ---------------------------------------------------------------------------
# Basic-Block SSA Lifter & Canonical Merkle Dataflow DAG (Map vs Territory)
# ---------------------------------------------------------------------------

_COMMUTATIVE_OPS: frozenset[str] = frozenset({"add", "mul", "and", "or", "xor", "eq", "ne"})
_SP_REF_RX = re.compile(r"\b(?:sp|fp|x29|rsp|rbp|esp|ebp)\b", re.IGNORECASE)
_ANY_REG_ARM64_RX = re.compile(r"\b(?:[xw]\d+|[dvqsb]\d+|sp|lr|xzr|wzr|fp)\b")
_ANY_REG_X86_RX = re.compile(
    r"(?:%|(?<![A-Za-z0-9_]))(?:r(?:1[0-5]|[89]|[abcd]x|[sb]p|[sd]i)|"
    r"e(?:[abcd]x|[sb]p|[sd]i)|[abcd][hlx]|[xyz]mm\d+|rip)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _DAGNode:
    op: str
    height: int
    merkle: str
    expr: str
    children: tuple[int, ...] = ()
    is_leaf: bool = False


class _BlockDAG:
    """Single basic-block SSA def-use builder with alpha-canonical Merkle hashing."""

    def __init__(self) -> None:
        self.nodes: list[_DAGNode] = []
        self.env: dict[str, int] = {}
        self.sp_slots: dict[str, int] = {}
        self.mem_id: int = self._leaf("mem0")
        self._in_counter: int = 0
        self.def_step: dict[int, int] = {}
        self.last_use_step: dict[int, int] = {}

    def _leaf(self, label: str) -> int:
        h = hashlib.blake2b(f"L:{label}".encode("ascii"), digest_size=8).hexdigest()
        nid = len(self.nodes)
        self.nodes.append(_DAGNode(op=label, height=0, merkle=h, expr=label, children=(), is_leaf=True))
        return nid

    def get_reg(self, reg: str, step: int) -> int:
        key = reg.lower().lstrip("%")
        if key in ("xzr", "wzr"):
            return self._leaf("#0")
        nid = self.env.get(key)
        if nid is None:
            nid = self._leaf(f"in{self._in_counter}")
            self._in_counter += 1
            self.env[key] = nid
            self.def_step[nid] = -1
        self.last_use_step[nid] = step
        return nid

    def _alpha_expr(self, nid: int, depth: int = 0, env_map: dict[int, str] | None = None) -> str:
        """Render a locally alpha-renamed canonical S-expr (preserves DAG sharing & diamonds!)."""
        if env_map is None:
            env_map = {}
        node = self.nodes[nid]
        if node.is_leaf:
            if node.op.startswith("in"):
                if nid not in env_map:
                    env_map[nid] = f"v{len(env_map)}"
                return env_map[nid]
            return node.op
        if depth >= 4:
            return f"{node.op}(..)"
        child_ids = list(node.children)
        if node.op in _COMMUTATIVE_OPS and len(child_ids) >= 2:
            # Sort by shape-only key first so commutative siblings normalize independently of input order
            child_ids.sort(key=lambda c: (self.nodes[c].height, self.nodes[c].op, self.nodes[c].merkle))
        rendered = [self._alpha_expr(c, depth + 1, env_map) for c in child_ids]
        if node.op in _COMMUTATIVE_OPS and len(rendered) >= 2:
            rendered.sort()
        return f"{node.op}({', '.join(rendered)})"

    def emit(self, op: str, children: list[int], step: int) -> int:
        for cid in children:
            self.last_use_step[cid] = step
        child_nodes = [self.nodes[cid] for cid in children]
        height = 1 + max((c.height for c in child_nodes), default=0)
        nid = len(self.nodes)
        # Placeholder before computing alpha-canonical S-expr & hash
        self.nodes.append(_DAGNode(op=op, height=height, merkle="", expr="", children=tuple(children), is_leaf=False))
        expr = self._alpha_expr(nid)
        merkle = hashlib.blake2b(expr.encode("ascii"), digest_size=8).hexdigest()
        self.nodes[nid] = _DAGNode(op=op, height=height, merkle=merkle, expr=expr, children=tuple(children), is_leaf=False)
        self.def_step[nid] = step
        return nid

    def territory_metrics(self, total_steps: int) -> tuple[int, list[int]]:
        """Return ``(max_live_width, schedule_stretches)`` for this basic block."""
        stretches: list[int] = []
        deltas: collections.Counter[int] = collections.Counter()
        for nid, dstep in self.def_step.items():
            if self.nodes[nid].is_leaf:
                continue
            ustep = self.last_use_step.get(nid)
            if ustep is not None and ustep >= dstep:
                stretches.append(ustep - dstep)
                deltas[dstep] += 1
                deltas[ustep + 1] -= 1
        cur = 0
        peak = 0
        for s in range(total_steps + 2):
            cur += deltas.get(s, 0)
            if cur > peak:
                peak = cur
        return peak, stretches


def _split_operands(args: str) -> list[str]:
    cleaned = _COMMENT_RX.sub("", args).strip()
    if not cleaned:
        return []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in cleaned:
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                parts.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _is_block_terminator(op: str) -> bool:
    low = op.lower()
    if low in ("b", "bl", "blr", "br", "ret", "retq", "cbz", "cbnz", "tbz", "tbnz", "call", "callq", "jmp", "jmpq"):
        return True
    if low.startswith(("b.", "j")):
        return True
    return False


def _canon_native_op(op: str) -> str:
    low = op.lower()
    if low in ("mov", "fmov", "movq", "movl", "movd", "movsd", "movss", "movapd", "movaps", "movz", "movn", "movk"):
        return "mov"
    if low in ("add", "adds", "addl", "addq", "fadd", "addsd", "addss"):
        return "add"
    if low in ("sub", "subs", "subl", "subq", "fsub", "subsd", "subss"):
        return "sub"
    if low in ("mul", "smull", "umull", "imul", "imull", "imulq", "fmul", "mulsd", "mulss"):
        return "mul"
    if low in ("madd", "fmadd"):
        return "madd"
    if low in ("msub", "fmsub"):
        return "msub"
    if low in ("sdiv", "udiv", "fdiv", "divsd", "divss", "idiv", "div"):
        return "div"
    if low in ("and", "ands", "andl", "andq", "bic"):
        return "and"
    if low in ("orr", "or", "orl", "orq"):
        return "or"
    if low in ("eor", "xor", "xorl", "xorq", "xorpd", "xorps"):
        return "xor"
    if low in ("lsl", "shl", "shll", "shlq"):
        return "shl"
    if low in ("lsr", "asr", "shr", "sar", "shrl", "shrq", "sarl", "sarq"):
        return "shr"
    if low in ("cmp", "cmn", "fcmp", "tst", "test", "testl", "testq", "ucomisd", "ucomiss"):
        return "cmp"
    if low.startswith(("csel", "cset", "csinc", "csneg", "ccmp", "cmov")):
        return "select"
    if low.startswith(("scvtf", "ucvtf", "fcvt", "sxtw", "uxtw", "sxt", "uxt", "cvts", "cvtt")):
        return "cvt"
    if low in ("fabs",):
        return "abs"
    if low in ("neg", "negs", "fneg"):
        return "neg"
    if low in ("fsqrt", "sqrtsd", "sqrtss"):
        return "sqrt"
    if low in ("ldr", "ldrb", "ldrh", "ldrsw", "ldur", "ldp", "ld1"):
        return "load"
    if low in ("str", "strb", "strh", "stur", "stp", "st1"):
        return "store"
    if low in ("adrp", "adr", "lea", "leaq", "leal"):
        return "addr"
    return low


def _extract_reg(tok: str, arch: str) -> str | None:
    rx = _ANY_REG_X86_RX if arch == "x86_64" else _ANY_REG_ARM64_RX
    m = rx.search(tok)
    return m.group(0).lower().lstrip("%") if m else None


def _summarize_dag_nodes(
    all_internal_nodes: list[_DAGNode],
    *,
    blocks: int,
    raw_ops: int,
    top_n: int = 5,
) -> dict[str, Any]:
    """Summarize Territory-free canonical Merkle DAG nodes and repeated algebraic composites."""
    deep_nodes = [n for n in all_internal_nodes if n.height >= 2]
    all_hashes = collections.Counter(n.merkle for n in all_internal_nodes)
    deep_hashes = collections.Counter(n.merkle for n in deep_nodes)
    expr_by_hash: dict[str, tuple[int, str]] = {}
    for n in deep_nodes:
        if n.merkle not in expr_by_hash:
            expr_by_hash[n.merkle] = (n.height, n.expr)

    dup_deep = sum(cnt for cnt in deep_hashes.values() if cnt >= 2)
    top_composites = [
        {"count": cnt, "height": expr_by_hash[h][0], "expr": expr_by_hash[h][1]}
        for h, cnt in deep_hashes.most_common(top_n)
        if cnt >= 2
    ]
    return {
        "blocks": blocks,
        "dag_nodes": len(all_internal_nodes),
        "unique_nodes": len(all_hashes),
        "deep_subtrees": len(deep_nodes),
        "unique_subtrees": len(deep_hashes),
        "dag_dup_pct": round(100.0 * dup_deep / max(1, len(deep_nodes)), 1) if deep_nodes else 0.0,
        "compression_vs_raw_ops": round(raw_ops / max(1, len(all_hashes)), 2) if raw_ops else 1.0,
        "top_dag_composites": top_composites,
    }


def lift_native_dag(
    insns: list[tuple[str, str]],
    *,
    arch: str = "arm64",
    top_n: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Lift native ARM64/x86-64 disassembly into Territory-free SSA Merkle DAG + Territory residual."""
    blocks: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    for op, args in insns:
        if _is_block_terminator(op):
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append((op, args))
    if cur:
        blocks.append(cur)

    all_nodes: list[_DAGNode] = []
    spill_ops = 0
    reg_move_ops = 0
    max_live_width = 0
    all_stretches: list[int] = []

    def _operand_node(dag: _BlockDAG, tok: str, step: int) -> int:
        if "[" in tok or "(" in tok:
            base = _extract_reg(tok, arch)
            base_id = dag.get_reg(base, step) if base else dag._leaf("#MEM")
            if _HEX_RX.search(tok) or _IMM_RX.search(tok):
                return dag.emit("addr", [base_id, dag._leaf("#IMM")], step)
            return base_id
        r = _extract_reg(tok, arch)
        if r is not None:
            return dag.get_reg(r, step)
        return dag._leaf("#IMM")

    for blk in blocks:
        dag = _BlockDAG()
        for step, (raw_op, raw_args) in enumerate(blk):
            cop = _canon_native_op(raw_op)
            ops = _split_operands(raw_args)
            if not ops:
                continue

            is_att = arch == "x86_64" and any("%" in o for o in ops)

            # Pure register-to-register move -> SSA alias (Territory plumbing, 0 DAG nodes)
            if cop == "mov" and len(ops) == 2:
                src_tok, dst_tok = (ops[0], ops[1]) if is_att else (ops[1], ops[0])
                dst_r = _extract_reg(dst_tok, arch)
                src_r = _extract_reg(src_tok, arch)
                is_mem_src = "[" in src_tok or "(" in src_tok
                is_mem_dst = "[" in dst_tok or "(" in dst_tok
                if dst_r and src_r and not is_mem_src and not is_mem_dst:
                    dag.env[dst_r] = dag.get_reg(src_r, step)
                    reg_move_ops += 1
                    continue
                if is_mem_dst:
                    cop = "store"
                elif is_mem_src:
                    cop = "load"
                elif dst_r:
                    dag.env[dst_r] = dag._leaf("#IMM")
                    continue

            if cop == "store":
                mem_tok = ops[0] if ("[" in ops[0] or "(" in ops[0]) else ops[-1]
                val_tok = ops[-1] if mem_tok == ops[0] else ops[0]
                if _SP_REF_RX.search(mem_tok):
                    spill_ops += 1
                    src_r = _extract_reg(val_tok, arch)
                    if src_r:
                        dag.sp_slots[mem_tok] = dag.get_reg(src_r, step)
                    continue
                val_id = _operand_node(dag, val_tok, step)
                addr_id = _operand_node(dag, mem_tok, step)
                dag.mem_id = dag.emit("store", [addr_id, val_id, dag.mem_id], step)
                continue

            if cop == "load":
                mem_tok = ops[0] if ("[" in ops[0] or "(" in ops[0]) else ops[-1]
                dst_toks = ops[1:] if mem_tok == ops[0] else ops[:-1]
                if _SP_REF_RX.search(mem_tok):
                    spill_ops += 1
                    for dt in dst_toks:
                        dr = _extract_reg(dt, arch)
                        if dr:
                            if mem_tok in dag.sp_slots:
                                dag.env[dr] = dag.sp_slots[mem_tok]
                            else:
                                dag.env[dr] = dag.get_reg(dr, step)
                    continue
                addr_id = _operand_node(dag, mem_tok, step)
                for dt in dst_toks:
                    dr = _extract_reg(dt, arch)
                    if dr:
                        dag.env[dr] = dag.emit("load", [addr_id, dag.mem_id], step)
                continue

            if cop == "cmp":
                inputs = [_operand_node(dag, o, step) for o in ops[:2]]
                dag.env["$flags"] = dag.emit("cmp", inputs, step)
                continue

            if cop == "madd" and len(ops) >= 4:
                dr = _extract_reg(ops[0], arch)
                a, b, c = (_operand_node(dag, o, step) for o in ops[1:4])
                prod = dag.emit("mul", [a, b], step)
                nid = dag.emit("add", [prod, c], step)
                if dr:
                    dag.env[dr] = nid
                continue

            if cop == "msub" and len(ops) >= 4:
                dr = _extract_reg(ops[0], arch)
                a, b, c = (_operand_node(dag, o, step) for o in ops[1:4])
                prod = dag.emit("mul", [a, b], step)
                nid = dag.emit("sub", [c, prod], step)
                if dr:
                    dag.env[dr] = nid
                continue

            if cop == "select" and len(ops) >= 3:
                dr = _extract_reg(ops[0], arch)
                inputs = [_operand_node(dag, o, step) for o in ops[1:3]]
                if "$flags" in dag.env:
                    inputs.append(dag.env["$flags"])
                nid = dag.emit("select", inputs, step)
                if dr:
                    dag.env[dr] = nid
                continue

            if is_att and len(ops) == 2:
                dr = _extract_reg(ops[1], arch)
                inputs = [_operand_node(dag, ops[1], step), _operand_node(dag, ops[0], step)]
            elif arch == "x86_64" and len(ops) == 2 and cop in ("add", "sub", "mul", "and", "or", "xor", "shl", "shr"):
                dr = _extract_reg(ops[0], arch)
                inputs = [_operand_node(dag, ops[0], step), _operand_node(dag, ops[1], step)]
            else:
                dr = _extract_reg(ops[0], arch)
                inputs = [_operand_node(dag, o, step) for o in ops[1:]] or [_operand_node(dag, ops[0], step)]

            nid = dag.emit(cop, inputs, step)
            if dr:
                dag.env[dr] = nid

        all_nodes.extend(n for n in dag.nodes if not n.is_leaf)
        peak, stretches = dag.territory_metrics(len(blk))
        if peak > max_live_width:
            max_live_width = peak
        all_stretches.extend(stretches)

    raw_n = max(1, len(insns))
    map_dag = _summarize_dag_nodes(all_nodes, blocks=len(blocks), raw_ops=len(insns), top_n=top_n)
    territory = {
        "raw_insns": len(insns),
        "spill_ops": spill_ops,
        "spill_pct": round(100.0 * spill_ops / raw_n, 1),
        "reg_move_ops": reg_move_ops,
        "reg_move_pct": round(100.0 * reg_move_ops / raw_n, 1),
        "plumbing_total_pct": round(100.0 * (spill_ops + reg_move_ops) / raw_n, 1),
        "max_live_width": max_live_width,
        "avg_schedule_stretch": round(sum(all_stretches) / max(1, len(all_stretches)), 2),
    }
    return map_dag, territory


# ---------------------------------------------------------------------------
# Move-Only (Transport-Triggered) Graph Lifter & 3D Platonic Spectral Matcher
# ---------------------------------------------------------------------------

_SQRT5 = math.sqrt(5.0)

# Exact analytical normalized Graph Laplacian (L_norm = I - D^{-1/2} A D^{-1/2})
# fingerprints of the 5 Platonic solids (eigenvalues in [0, 2]).
PLATONIC_SOLID_SPECTRA: dict[str, dict[str, Any]] = {
    "tetrahedron": {
        "vertices": 4,
        "edges": 6,
        "degree": 3,
        "diameter": 1,
        "lambda_2": 4.0 / 3.0,
        "lambda_max": 4.0 / 3.0,
        "lambda_med": 4.0 / 3.0,
        "gap_ratio": 1.0,
        "bipartite": False,
        "meaning": "All-to-all tight local clique (register-resident arithmetic / 4-lane SIMD)",
    },
    "octahedron": {
        "vertices": 6,
        "edges": 12,
        "degree": 4,
        "diameter": 2,
        "lambda_2": 1.0,
        "lambda_max": 1.5,
        "lambda_med": 1.0,
        "gap_ratio": 1.0 / 1.5,
        "bipartite": False,
        "meaning": "Antipodal pole->equator->pole hourglass (gather -> scan -> scatter)",
    },
    "cube": {
        "vertices": 8,
        "edges": 12,
        "degree": 3,
        "diameter": 3,
        "lambda_2": 2.0 / 3.0,
        "lambda_max": 2.0,
        "lambda_med": 4.0 / 3.0,
        "gap_ratio": 1.0 / 3.0,
        "bipartite": True,
        "meaning": "Bipartite 3D lattice (ping-pong src<->dst buffers / bitonic & FFT butterflies)",
    },
    "icosahedron": {
        "vertices": 12,
        "edges": 30,
        "degree": 5,
        "diameter": 3,
        "lambda_2": 1.0 - _SQRT5 / 5.0,
        "lambda_max": 1.0 + _SQRT5 / 5.0,
        "lambda_med": 1.2,
        "gap_ratio": (1.0 - _SQRT5 / 5.0) / (1.0 + _SQRT5 / 5.0),
        "bipartite": False,
        "meaning": "High-expansion 3D sphere (balanced multi-port / multi-core cache mesh)",
    },
    "dodecahedron": {
        "vertices": 20,
        "edges": 30,
        "degree": 3,
        "diameter": 5,
        "lambda_2": 1.0 - _SQRT5 / 3.0,
        "lambda_max": 1.0 + _SQRT5 / 3.0,
        "lambda_med": 1.0,
        "gap_ratio": (1.0 - _SQRT5 / 3.0) / (1.0 + _SQRT5 / 3.0),
        "bipartite": False,
        "meaning": "Long-diameter sparse cage (serial dependency / pointer-chasing bottleneck)",
    },
}

# 6 antipodal silicon transport pairs (12 channels) projected onto prism.platonic_hz's Regular Icosahedron.
TRANSPORT_12_CHANNELS: tuple[str, ...] = (
    "mem_load", "mem_store",         # Pair 0: inbound vs outbound memory flux (conservation!)
    "alu_flow", "simd_flow",         # Pair 1: scalar ALU vs vector SIMD compute
    "rename_move", "stack_traffic",  # Pair 2: 0-cyc register rename vs L1 stack spills
    "addr_wire", "atomic_fence",     # Pair 3: address-wire arithmetic vs cross-core fence
    "pc_branch", "call_edge",        # Pair 4: local PC jump vs cross-boundary call
    "flags_cmp", "branchless_sel",   # Pair 5: branchy compare vs branchless select/minmax
)

# Physical silicon transport cost weights (approximate Apple Silicon / modern OoO cycles per edge)
_CHANNEL_CYCLE_COST: dict[str, float] = {
    "rename_move": 0.0,
    "alu_flow": 1.0,
    "flags_cmp": 1.0,
    "branchless_sel": 1.0,
    "addr_wire": 1.0,
    "simd_flow": 2.0,
    "pc_branch": 3.0,
    "stack_traffic": 4.0,
    "call_edge": 8.0,
    "mem_load": 14.0,
    "mem_store": 14.0,
    "atomic_fence": 32.0,
}

_NODE_LAYER_Z: dict[str, int] = {
    "reg": 0,
    "port": 0,
    "stack": 1,
    "mem": 2,
    "ctrl": 3,
}

_ATOMIC_OP_PREFIXES = ("ldadd", "ldaxr", "stlxr", "cas", "swp", "dmb", "dsb", "isb", "lock", "xchg", "cmpxchg", "mfence", "sfence", "lfence")


def _canon_reg_node(reg: str, arch: str) -> str:
    low = reg.lower().lstrip("%")
    if arch == "arm64":
        if low in ("sp", "fp", "x29"):
            return "stack:sp"
        if low in ("xzr", "wzr"):
            return "reg:zr"
        if low.startswith("w") and low[1:].isdigit():
            return f"reg:x{low[1:]}"
        if low[0] in "dvqsb" and low[1:].isdigit():
            idx = int(low[1:])
            return f"reg:v{idx}" if idx < 16 else "reg:v_hi"
        return f"reg:{low}"
    if low in ("rsp", "esp", "rbp", "ebp"):
        return "stack:sp"
    if low.startswith(("xmm", "ymm", "zmm")):
        return f"reg:{low}"
    # Normalize 32-bit/16-bit x86 regs onto 64-bit architectural state
    x86_map = {"eax": "rax", "ebx": "rbx", "ecx": "rcx", "edx": "rdx", "esi": "rsi", "edi": "rdi"}
    return f"reg:{x86_map.get(low, low)}"


def _node_z(node: str) -> int:
    prefix = node.split(":", 1)[0]
    return _NODE_LAYER_Z.get(prefix, 0)


def _platonic_mixture(distances: dict[str, float]) -> dict[str, Any]:
    # Equal scores give a uniform mixture when the spectrum is empty.
    scores = {name: math.exp(-distances.get(name, 0.0) / 0.35) for name in PLATONIC_SOLID_SPECTRA}
    total = sum(scores.values())
    weights = {name: round(score / total, 4) for name, score in scores.items()}
    ranked = sorted(weights, key=weights.__getitem__, reverse=True)
    contributors = [name for name in ranked if weights[name] >= 0.15] or [ranked[0]]
    label = " + ".join(f"{weights[name]:.0%} {name}" for name in contributors)
    return {
        "platonic_weights": weights,
        "platonic_purity": max(weights.values()),
        "hybrid_label": label,
    }


def match_platonic_solid(eigenvalues: list[float]) -> dict[str, Any]:
    """Match a normalized Graph Laplacian spectrum (0 <= lambda <= 2) to the 5 Platonic solids."""
    nz = sorted(ev for ev in eigenvalues if ev > 1e-6)
    if not nz:
        return {
            "nearest_platonic": "tetrahedron",
            "lambda_2": 0.0,
            "lambda_max": 0.0,
            "lambda_med": 0.0,
            "gap_ratio": 0.0,
            "bipartite_index": 0.0,
            "effective_dimension": 0.0,
            "platonic_distances": {},
            **_platonic_mixture({}),
            "meaning": "Trivial/disconnected single-node flow",
        }

    lam2 = nz[0]
    lam_max = nz[-1]
    lam_med = nz[len(nz) // 2]
    gap_ratio = lam2 / max(lam_max, 1e-9)
    bipartite_index = lam_max / 2.0

    # Spectral / effective dimension via Weyl scaling N(lambda) ~ lambda^(d/2) across lower half of spectrum
    eff_dim = 1.0
    if len(nz) >= 4:
        lo_idx = max(1, len(nz) // 6)
        hi_idx = max(lo_idx + 1, (2 * len(nz)) // 3)
        l_lo, l_hi = nz[lo_idx], nz[hi_idx]
        if l_hi > l_lo * 1.05 and l_lo > 1e-6:
            slope = (math.log(hi_idx + 1) - math.log(lo_idx + 1)) / (math.log(l_hi) - math.log(l_lo))
            eff_dim = max(0.5, min(8.0, 2.0 * slope))

    # Standardized Euclidean distance in (lambda_2, lambda_max, lambda_med, gap_ratio) space
    dists: dict[str, float] = {}
    for name, ref in PLATONIC_SOLID_SPECTRA.items():
        d2 = (
            ((lam2 - ref["lambda_2"]) / 0.45) ** 2
            + ((lam_max - ref["lambda_max"]) / 0.35) ** 2
            + ((lam_med - ref["lambda_med"]) / 0.25) ** 2
            + ((gap_ratio - ref["gap_ratio"]) / 0.35) ** 2
        )
        dists[name] = round(math.sqrt(d2), 4)

    nearest = min(dists, key=lambda k: dists[k])
    return {
        "nearest_platonic": nearest,
        "lambda_2": round(lam2, 4),
        "lambda_max": round(lam_max, 4),
        "lambda_med": round(lam_med, 4),
        "gap_ratio": round(gap_ratio, 4),
        "bipartite_index": round(bipartite_index, 4),
        "effective_dimension": round(eff_dim, 2),
        "platonic_distances": dict(sorted(dists.items(), key=lambda kv: kv[1])),
        **_platonic_mixture(dists),
        "meaning": PLATONIC_SOLID_SPECTRA[nearest]["meaning"],
    }


_CALL_OP_RX = re.compile(r"^(?:bl|blr|blraa|blrab|blraaz|blrabz|call[lq]?)$")
_BRANCH_OP_RX = re.compile(
    r"^(?:b(?:\.[a-z0-9]+)?|br|braa|brab|braaz|brabz|cbn?z|tbn?z|ret[a-z]*|"
    r"j(?:mp|e|ne|z|nz|g|ge|l|le|a|ae|b|be|c|nc|o|no|s|ns|p|np|pe|po|cxz|ecxz|rcxz)[lq]?)$"
)
MAX_NATIVE_BINARY_BYTES: int = 64 * 1024 * 1024


def _fmt_weight(w: float) -> int | float:
    return int(w) if float(w).is_integer() else round(w, 2)


def lift_transport_graph(
    insns: list[tuple[str, str]],
    *,
    arch: str = "arm64",
    top_n: int = 8,
) -> dict[str, Any]:
    """Lift native ARM64/x86-64 disassembly into Move-Only (Transport-Triggered) semantics
    and compute its 3D spectral embedding + Platonic solid geometry.

    Every instruction becomes directed state-transport edges ``src -> dst`` across physical
    z-layers: ``z=0`` (REG/ALU/SIMD), ``z=1`` (STACK/L1), ``z=2`` (MEM/L2-DRAM), ``z=3`` (PC/CALL).
    """
    from prism.eidophone import _jacobi_eigh
    from prism.platonic_hz import platonic_harmonic_transform

    directed_w: dict[tuple[str, str], float] = collections.defaultdict(float)
    channel_counts: dict[str, int] = {ch: 0 for ch in TRANSPORT_12_CHANNELS}
    z_layer_moves: dict[str, int] = {"z0_reg_alu": 0, "z1_stack_l1": 0, "z2_mem_dram": 0, "z3_ctrl_pc": 0}
    in_flow: dict[str, float] = collections.defaultdict(float)
    out_flow: dict[str, float] = collections.defaultdict(float)
    total_edges = 0

    def _emit(src: str, dst: str, channel: str, weight: float = 1.0) -> None:
        nonlocal total_edges
        if src == dst:
            return
        directed_w[(src, dst)] += weight
        in_flow[dst] += weight
        out_flow[src] += weight
        total_edges += 1
        z_hi = max(_node_z(src), _node_z(dst))
        if z_hi == 0:
            z_layer_moves["z0_reg_alu"] += 1
        elif z_hi == 1:
            z_layer_moves["z1_stack_l1"] += 1
        elif z_hi == 2:
            z_layer_moves["z2_mem_dram"] += 1
        else:
            z_layer_moves["z3_ctrl_pc"] += 1

    for raw_op, raw_args in insns:
        low_op = raw_op.lower()
        cop = _canon_native_op(raw_op)
        ops = _split_operands(raw_args)
        is_att = arch == "x86_64" and any("%" in o for o in ops)

        # Control-flow moves into PC or across CALL seam (exact mnemonics, never matching bic/bfi/tbl/bswap/blsr)
        if _CALL_OP_RX.match(low_op):
            channel_counts["call_edge"] += 1
            _emit("reg:x0" if arch == "arm64" else "reg:rax", "ctrl:call", "call_edge")
            _emit("ctrl:call", "ctrl:pc", "call_edge")
            continue
        if _BRANCH_OP_RX.match(low_op):
            channel_counts["pc_branch"] += 1
            src = "port:flags"
            if ops:
                r = _extract_reg(ops[0], arch)
                if r:
                    src = _canon_reg_node(r, arch)
            _emit(src, "ctrl:pc", "pc_branch")
            continue

        # Atomic / memory ordering barriers [Mf]
        if low_op.startswith(_ATOMIC_OP_PREFIXES):
            channel_counts["atomic_fence"] += 1
            _emit("mem:load", "mem:atomic", "atomic_fence")
            _emit("mem:atomic", "mem:store", "atomic_fence")
            continue

        if not ops:
            continue

        # Pure register-to-register move -> 0-cycle rename edge
        if cop == "mov" and len(ops) == 2:
            src_tok, dst_tok = (ops[0], ops[1]) if is_att else (ops[1], ops[0])
            is_mem_src = "[" in src_tok or "(" in src_tok
            is_mem_dst = "[" in dst_tok or "(" in dst_tok
            dst_r = _extract_reg(dst_tok, arch)
            src_r = _extract_reg(src_tok, arch)
            if dst_r and src_r and not is_mem_src and not is_mem_dst:
                channel_counts["rename_move"] += 1
                _emit(_canon_reg_node(src_r, arch), _canon_reg_node(dst_r, arch), "rename_move")
                continue
            if is_mem_dst:
                cop = "store"
            elif is_mem_src:
                cop = "load"
            elif dst_r:
                channel_counts["rename_move"] += 1
                _emit("port:alu", _canon_reg_node(dst_r, arch), "rename_move")
                continue

        # Memory stores (REG -> STACK or MEM, plus base/index ptr -> MEM address wire)
        if cop == "store":
            mem_tok = next((o for o in ops if "[" in o or "(" in o), ops[-1])
            val_toks = [o for o in ops if o != mem_tok]
            is_stack = bool(_SP_REF_RX.search(mem_tok))
            dst_mem = "stack:sp" if is_stack else "mem:store"
            ch = "stack_traffic" if is_stack else "mem_store"
            channel_counts[ch] += 1
            if not is_stack:
                for mr in (_ANY_REG_ARM64_RX if arch == "arm64" else _ANY_REG_X86_RX).findall(mem_tok):
                    channel_counts["addr_wire"] += 1
                    _emit(_canon_reg_node(mr, arch), dst_mem, "addr_wire")
            for vt in val_toks:
                vr = _extract_reg(vt, arch)
                if vr:
                    _emit(_canon_reg_node(vr, arch), dst_mem, ch)
            continue

        # Memory loads (STACK or MEM -> REG, plus base/index ptr -> MEM address wire)
        if cop == "load":
            mem_tok = next((o for o in ops if "[" in o or "(" in o), ops[-1])
            dst_toks = [o for o in ops if o != mem_tok]
            is_stack = bool(_SP_REF_RX.search(mem_tok))
            src_mem = "stack:sp" if is_stack else "mem:load"
            ch = "stack_traffic" if is_stack else "mem_load"
            channel_counts[ch] += 1
            if not is_stack:
                for mr in (_ANY_REG_ARM64_RX if arch == "arm64" else _ANY_REG_X86_RX).findall(mem_tok):
                    channel_counts["addr_wire"] += 1
                    _emit(_canon_reg_node(mr, arch), src_mem, "addr_wire")
            for dt in dst_toks:
                dr = _extract_reg(dt, arch)
                if dr:
                    _emit(src_mem, _canon_reg_node(dr, arch), ch)
            continue

        # Comparisons -> direct register interaction + control flags
        if cop == "cmp":
            channel_counts["flags_cmp"] += 1
            regs = [_canon_reg_node(r, arch) for o in ops[:2] if (r := _extract_reg(o, arch))]
            for rn in regs:
                _emit(rn, "port:flags", "flags_cmp")
            if len(regs) == 2:
                _emit(regs[0], regs[1], "flags_cmp")
            continue

        # Branchless select / conditional move -> direct src -> dst transport
        if cop == "select":
            channel_counts["branchless_sel"] += 1
            if is_att and len(ops) >= 2:
                sel_dst_tok, sel_src_toks = ops[-1], ops[:-1]
            else:
                sel_dst_tok, sel_src_toks = ops[0], ops[1:3]
            dr = _extract_reg(sel_dst_tok, arch)
            if dr:
                dst_n = _canon_reg_node(dr, arch)
                _emit("port:flags", dst_n, "branchless_sel")
                for o in sel_src_toks:
                    r = _extract_reg(o, arch)
                    if r:
                        _emit(_canon_reg_node(r, arch), dst_n, "branchless_sel")
            continue

        # SIMD vs scalar ALU direct state-to-state transport: src_reg -> dst_reg (no star-hub!)
        is_simd = _classify_op(raw_op) == "fp_simd" or bool(_ARM64_VEC_RX.search(raw_args))
        ch = "simd_flow" if is_simd else "alu_flow"
        if low_op.startswith(("adr", "lea")):
            ch = "addr_wire"
        channel_counts[ch] += 1

        if is_att and len(ops) == 2:
            dst_tok, src_toks = ops[1], [ops[0], ops[1]]
        elif is_att and len(ops) >= 3:
            dst_tok, src_toks = ops[-1], ops[:-1]
        else:
            dst_tok, src_toks = ops[0], ops[1:] or [ops[0]]
        dr = _extract_reg(dst_tok, arch)
        if dr:
            dst_n = _canon_reg_node(dr, arch)
            src_nodes = []
            for st in src_toks:
                sr = _extract_reg(st, arch)
                if sr:
                    sn = _canon_reg_node(sr, arch)
                    src_nodes.append(sn)
                    _emit(sn, dst_n, ch)
            # In-place immediate op (e.g. `add x0, x0, #1`) links self via ALU cycle edge on channel counts
            if len(src_nodes) == 2 and src_nodes[0] != src_nodes[1]:
                _emit(src_nodes[0], src_nodes[1], ch, weight=0.5)

    # Collapse directed edges into undirected weighted transport graph (keep top 48 active nodes)
    node_traffic: dict[str, float] = collections.defaultdict(float)
    for (u, v), w in directed_w.items():
        node_traffic[u] += w
        node_traffic[v] += w

    # Measure charge before limiting the spectral embedding to the busiest nodes.
    charges = {n: out_flow[n] - in_flow[n] for n in node_traffic}

    def _top_charges(sign: int) -> list[dict[str, Any]]:
        nodes = (n for n, charge in charges.items() if sign * charge > 0)
        ranked = sorted(nodes, key=lambda n: (-sign * charges[n], n))
        return [
            {"node": n, "charge": round(charges[n], 2), "z_tier": _node_z(n)}
            for n in ranked[:4]
        ]

    top_nodes = [n for n, _ in sorted(node_traffic.items(), key=lambda kv: (-kv[1], kv[0]))[:48]]
    idx_of = {n: i for i, n in enumerate(top_nodes)}
    n_nodes = len(top_nodes)

    undir: dict[tuple[int, int], float] = collections.defaultdict(float)
    for (u, v), w in directed_w.items():
        iu, iv = idx_of.get(u), idx_of.get(v)
        if iu is not None and iv is not None and iu != iv:
            a, b = (iu, iv) if iu < iv else (iv, iu)
            undir[(a, b)] += w

    # Extract largest connected component for exact normalized Laplacian spectrum
    adj_list: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for (a, b), w in undir.items():
        adj_list[a].append((b, w))
        adj_list[b].append((a, w))

    visited = [False] * n_nodes
    best_comp: list[int] = []
    for i in range(n_nodes):
        if visited[i] or not adj_list[i]:
            continue
        comp: list[int] = []
        q = collections.deque([i])
        visited[i] = True
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb, _ in adj_list[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp

    eigenvalues: list[float] = []
    coords_3d: list[dict[str, Any]] = []
    if len(best_comp) >= 2:
        m = len(best_comp)
        loc = {g: i for i, g in enumerate(best_comp)}
        deg = [0.0] * m
        for g in best_comp:
            i = loc[g]
            deg[i] = sum(w for nb, w in adj_list[g] if nb in loc)
        mat = [[0.0] * m for _ in range(m)]
        for i in range(m):
            mat[i][i] = 1.0
        for g in best_comp:
            i = loc[g]
            di = deg[i]
            if di <= 0.0:
                continue
            for nb, w in adj_list[g]:
                j = loc.get(nb)
                if j is not None and j != i and deg[j] > 0.0:
                    mat[i][j] = -w / math.sqrt(di * deg[j])
        vals, vecs = _jacobi_eigh(mat)
        eigenvalues = [max(0.0, min(2.0, v)) for v in vals]
        # Hall's 3D spectral embedding: (u_2, u_3, u_4) scaled by D^{-1/2}
        u2 = [vecs[r][1] / math.sqrt(max(deg[r], 1e-12)) if m > 1 else 0.0 for r in range(m)]
        u3 = [vecs[r][2] / math.sqrt(max(deg[r], 1e-12)) if m > 2 else 0.0 for r in range(m)]
        u4 = [vecs[r][3] / math.sqrt(max(deg[r], 1e-12)) if m > 3 else 0.0 for r in range(m)]
        for r, g in enumerate(best_comp):
            nm = top_nodes[g]
            coords_3d.append({
                "node": nm,
                "z_tier": _node_z(nm),
                "traffic": _fmt_weight(node_traffic[nm]),
                "wire_charge": round(charges[nm], 2),
                "xyz": [round(u2[r], 4), round(u3[r], 4), round(u4[r], 4)],
            })
        coords_3d.sort(key=lambda c: -c["traffic"])

    platonic_match = match_platonic_solid(eigenvalues)

    # Also measure the SIMD/vector register-file core subgraph independently when >= 4 vector regs are active
    # (reveals whether vector lanes form a Tetrahedron/Octahedron/Cube/Icosahedron/Dodecahedron crystal
    # without being drowned out by the scalar pointer+DRAM cage!).
    simd_core: dict[str, Any] | None = None
    vec_indices = [i for i, nm in enumerate(top_nodes) if nm.startswith("reg:v") or nm.startswith(("reg:xmm", "reg:ymm", "reg:zmm"))]
    if len(vec_indices) >= 4:
        vec_set = set(vec_indices)
        v_vis: set[int] = set()
        best_vc: list[int] = []
        for vi in vec_indices:
            if vi in v_vis:
                continue
            vc: list[int] = []
            q = collections.deque([vi])
            v_vis.add(vi)
            while q:
                cur = q.popleft()
                vc.append(cur)
                for nb, _ in adj_list[cur]:
                    if nb in vec_set and nb not in v_vis:
                        v_vis.add(nb)
                        q.append(nb)
            if len(vc) > len(best_vc):
                best_vc = vc
        if len(best_vc) >= 3:
            vm = len(best_vc)
            vloc = {g: i for i, g in enumerate(best_vc)}
            vdeg = [sum(w for nb, w in adj_list[g] if nb in vloc) for g in best_vc]
            vmat = [[1.0 if i == j else 0.0 for j in range(vm)] for i in range(vm)]
            for g in best_vc:
                i = vloc[g]
                if vdeg[i] <= 0.0:
                    continue
                for nb, w in adj_list[g]:
                    j = vloc.get(nb)
                    if j is not None and j != i and vdeg[j] > 0.0:
                        vmat[i][j] = -w / math.sqrt(vdeg[i] * vdeg[j])
            vvals, _ = _jacobi_eigh(vmat)
            simd_core = match_platonic_solid([max(0.0, min(2.0, v)) for v in vvals])
            simd_core["vector_nodes"] = vm

    # 12-channel antipodal silicon transport projection onto prism.platonic_hz's Regular Icosahedron
    ico_spec = platonic_harmonic_transform(channel_counts, keys=TRANSPORT_12_CHANNELS, log_scale=True)

    # Energy / wire-wall breakdown
    total_cost = sum(channel_counts[ch] * _CHANNEL_CYCLE_COST[ch] for ch in TRANSPORT_12_CHANNELS)
    mem_cost = (
        channel_counts["mem_load"] * _CHANNEL_CYCLE_COST["mem_load"]
        + channel_counts["mem_store"] * _CHANNEL_CYCLE_COST["mem_store"]
        + channel_counts["stack_traffic"] * _CHANNEL_CYCLE_COST["stack_traffic"]
        + channel_counts["atomic_fence"] * _CHANNEL_CYCLE_COST["atomic_fence"]
    )
    transport_energy_ratio = round(mem_cost / max(1.0, total_cost), 4)
    mem_loads = channel_counts["mem_load"]
    mem_stores = channel_counts["mem_store"]
    flux_balance = round(min(mem_loads, mem_stores) / max(1, max(mem_loads, mem_stores)), 3)

    top_edges = [
        {"src": u, "dst": v, "count": _fmt_weight(w), "z_span": abs(_node_z(v) - _node_z(u))}
        for (u, v), w in sorted(directed_w.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    ]

    return {
        "nodes": n_nodes,
        "directed_edges": len(directed_w),
        "total_moves": total_edges,
        "z_layers": z_layer_moves,
        "channels": {k: v for k, v in channel_counts.items() if v > 0},
        "transport_energy_ratio": transport_energy_ratio,
        "mem_flux_balance": flux_balance,
        "platonic_geometry": platonic_match,
        "simd_core_geometry": simd_core,
        "icosahedral_harmonics": {
            "shell_shares": {k: round(v, 4) for k, v in ico_spec.shell_shares.items()},
            "dominant_pair": ico_spec.dominant_pair,
            "spectral_centroid_lambda": round(ico_spec.spectral_centroid_lambda, 4),
            "dipole_vector": [round(c, 4) for c in ico_spec.dipole_vector],
        },
        "top_transport_edges": top_edges,
        "embedding_3d_top": coords_3d[: min(12, len(coords_3d))],
        "wire_charge_summary": {
            "net_charge": round(sum(charges.values(), 0.0), 6),
            "max_abs_charge": round(max(map(abs, charges.values()), default=0.0), 2),
            "top_sources": _top_charges(1),
            "top_sinks": _top_charges(-1),
        },
    }


_WASM_UNARY: dict[int, str] = {
    0x45: "cmp", 0x50: "cmp",
    0x67: "clz", 0x68: "ctz", 0x69: "popcnt",
    0x79: "clz", 0x7A: "ctz", 0x7B: "popcnt",
    0x8B: "abs", 0x8C: "neg", 0x8D: "ceil", 0x8E: "floor", 0x8F: "trunc", 0x90: "nearest", 0x91: "sqrt",
    0x99: "abs", 0x9A: "neg", 0x9B: "ceil", 0x9C: "floor", 0x9D: "trunc", 0x9E: "nearest", 0x9F: "sqrt",
}
for _op in range(0xA7, 0xC5):
    _WASM_UNARY[_op] = "cvt"

_WASM_BINARY: dict[int, str] = {
    0x46: "eq", 0x47: "ne", 0x48: "cmp", 0x49: "cmp", 0x4A: "cmp", 0x4B: "cmp", 0x4C: "cmp", 0x4D: "cmp", 0x4E: "cmp", 0x4F: "cmp",
    0x51: "eq", 0x52: "ne", 0x53: "cmp", 0x54: "cmp", 0x55: "cmp", 0x56: "cmp", 0x57: "cmp", 0x58: "cmp", 0x59: "cmp", 0x5A: "cmp",
    0x5B: "eq", 0x5C: "ne", 0x5D: "cmp", 0x5E: "cmp", 0x5F: "cmp", 0x60: "cmp",
    0x61: "eq", 0x62: "ne", 0x63: "cmp", 0x64: "cmp", 0x65: "cmp", 0x66: "cmp",
    0x6A: "add", 0x6B: "sub", 0x6C: "mul", 0x6D: "div", 0x6E: "div", 0x6F: "rem", 0x70: "rem",
    0x71: "and", 0x72: "or", 0x73: "xor", 0x74: "shl", 0x75: "shr", 0x76: "shr", 0x77: "rotl", 0x78: "rotr",
    0x7C: "add", 0x7D: "sub", 0x7E: "mul", 0x7F: "div", 0x80: "div", 0x81: "rem", 0x82: "rem",
    0x83: "and", 0x84: "or", 0x85: "xor", 0x86: "shl", 0x87: "shr", 0x88: "shr", 0x89: "rotl", 0x8A: "rotr",
    0x92: "add", 0x93: "sub", 0x94: "mul", 0x95: "div", 0x96: "min", 0x97: "max", 0x98: "copysign",
    0xA0: "add", 0xA1: "sub", 0xA2: "mul", 0xA3: "div", 0xA4: "min", 0xA5: "max", 0xA6: "copysign",
}


def lift_wasm_dag(code_sec: bytes, *, top_n: int = 5) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode WASM Section 10 bytecode into a stack-free canonical Merkle Dataflow DAG."""
    if not code_sec:
        empty_map = _summarize_dag_nodes([], blocks=0, raw_ops=0, top_n=top_n)
        return empty_map, {"raw_ops": 0, "plumbing_ops": 0, "wasm_plumbing_pct": 0.0, "max_stack_depth": 0, "decode_coverage_pct": 0.0}

    func_count, pos = _read_uleb128(code_sec, 0)
    all_nodes: list[_DAGNode] = []
    total_blocks = 0
    raw_ops = 0
    plumbing_ops = 0
    max_stack_depth = 0
    decoded_funcs = 0

    for _ in range(func_count):
        if pos >= len(code_sec):
            break
        body_size, pos = _read_uleb128(code_sec, pos)
        body_end = min(len(code_sec), pos + body_size)
        body = code_sec[pos:body_end]
        pos = body_end

        bpos = 0
        local_decls, bpos = _read_uleb128(body, bpos)
        clean = True
        # Guard against attacker-controlled LEB128 counts (each local decl requires >= 2 bytes)
        if local_decls > (len(body) - bpos) // 2:
            clean = False
            bpos = len(body)
        else:
            for _ in range(local_decls):
                if bpos >= len(body):
                    clean = False
                    break
                _, bpos = _read_uleb128(body, bpos)
                if bpos >= len(body):
                    clean = False
                    break
                bpos += 1

        dag = _BlockDAG()
        stack: list[int] = []
        step = 0

        def _flush_block() -> None:
            nonlocal dag, stack, step, total_blocks
            internal = [n for n in dag.nodes if not n.is_leaf]
            if internal:
                all_nodes.extend(internal)
                total_blocks += 1
            dag = _BlockDAG()
            stack = []
            step = 0

        def _pop() -> int:
            if stack:
                return stack.pop()
            return dag.get_reg(f"stk{len(dag.nodes)}", step)

        while bpos < len(body):
            op = body[bpos]
            bpos += 1
            raw_ops += 1
            step += 1

            if op in (0x00, 0x01, 0x05, 0x0B, 0x0F):
                if op == 0x01:
                    plumbing_ops += 1
                else:
                    _flush_block()
            elif op in (0x02, 0x03, 0x04):
                _, bpos = _read_sleb128(body, bpos)
                _flush_block()
            elif op in (0x0C, 0x0D):
                _, bpos = _read_uleb128(body, bpos)
                _flush_block()
            elif op == 0x0E:
                cnt, bpos = _read_uleb128(body, bpos)
                if cnt + 1 > (len(body) - bpos):
                    clean = False
                    _flush_block()
                    break
                for _ in range(cnt + 1):
                    if bpos >= len(body):
                        clean = False
                        break
                    _, bpos = _read_uleb128(body, bpos)
                _flush_block()
            elif op == 0x10:
                _, bpos = _read_uleb128(body, bpos)
                _flush_block()
            elif op == 0x11:
                _, bpos = _read_uleb128(body, bpos)
                _, bpos = _read_uleb128(body, bpos)
                _flush_block()
            elif op == 0x1A:
                plumbing_ops += 1
                if stack:
                    stack.pop()
            elif op == 0x1B or op == 0x1C:
                if op == 0x1C:
                    cnt, bpos = _read_uleb128(body, bpos)
                    bpos += cnt
                cond = _pop()
                v2 = _pop()
                v1 = _pop()
                stack.append(dag.emit("select", [v1, v2, cond], step))
            elif op == 0x20:
                idx, bpos = _read_uleb128(body, bpos)
                plumbing_ops += 1
                stack.append(dag.get_reg(f"l{idx}", step))
            elif op == 0x21:
                idx, bpos = _read_uleb128(body, bpos)
                plumbing_ops += 1
                dag.env[f"l{idx}"] = _pop()
            elif op == 0x22:
                idx, bpos = _read_uleb128(body, bpos)
                plumbing_ops += 1
                v = _pop()
                dag.env[f"l{idx}"] = v
                stack.append(v)
            elif op == 0x23:
                idx, bpos = _read_uleb128(body, bpos)
                plumbing_ops += 1
                stack.append(dag.get_reg(f"g{idx}", step))
            elif op == 0x24:
                idx, bpos = _read_uleb128(body, bpos)
                plumbing_ops += 1
                dag.env[f"g{idx}"] = _pop()
            elif 0x28 <= op <= 0x35:
                _, bpos = _read_uleb128(body, bpos)
                off, bpos = _read_uleb128(body, bpos)
                addr = _pop()
                if off:
                    addr = dag.emit("addr", [addr, dag._leaf("#IMM")], step)
                stack.append(dag.emit("load", [addr, dag.mem_id], step))
            elif 0x36 <= op <= 0x3E:
                _, bpos = _read_uleb128(body, bpos)
                off, bpos = _read_uleb128(body, bpos)
                val = _pop()
                addr = _pop()
                if off:
                    addr = dag.emit("addr", [addr, dag._leaf("#IMM")], step)
                dag.mem_id = dag.emit("store", [addr, val, dag.mem_id], step)
            elif op in (0x3F, 0x40):
                bpos += 1
                if op == 0x40:
                    _pop()
                stack.append(dag.emit("mem_meta", [dag.mem_id], step))
            elif op in (0x41, 0x42):
                _, bpos = _read_sleb128(body, bpos)
                stack.append(dag._leaf("#IMM"))
            elif op == 0x43:
                bpos += 4
                stack.append(dag._leaf("#IMM"))
            elif op == 0x44:
                bpos += 8
                stack.append(dag._leaf("#IMM"))
            elif op in _WASM_UNARY:
                a = _pop()
                stack.append(dag.emit(_WASM_UNARY[op], [a], step))
            elif op in _WASM_BINARY:
                b = _pop()
                a = _pop()
                stack.append(dag.emit(_WASM_BINARY[op], [a, b], step))
            elif op == 0xFC:
                sub, bpos = _read_uleb128(body, bpos)
                if sub <= 7:
                    a = _pop()
                    stack.append(dag.emit("cvt", [a], step))
                elif sub == 8:
                    _, bpos = _read_uleb128(body, bpos)
                    bpos += 1
                    _flush_block()
                elif sub == 9:
                    _, bpos = _read_uleb128(body, bpos)
                elif sub == 10:
                    bpos += 2
                    _flush_block()
                elif sub == 11:
                    bpos += 1
                    _flush_block()
                else:
                    clean = False
                    break
            else:
                clean = False
                break

            if len(stack) > max_stack_depth:
                max_stack_depth = len(stack)

        _flush_block()
        if clean:
            decoded_funcs += 1

    map_dag = _summarize_dag_nodes(all_nodes, blocks=total_blocks, raw_ops=raw_ops, top_n=top_n)
    territory = {
        "raw_ops": raw_ops,
        "plumbing_ops": plumbing_ops,
        "wasm_plumbing_pct": round(100.0 * plumbing_ops / max(1, raw_ops), 1),
        "max_stack_depth": max_stack_depth,
        "decode_coverage_pct": round(100.0 * decoded_funcs / max(1, func_count), 1),
    }
    return map_dag, territory


def mask_disasm_instruction(op: str, args: str, *, arch: str = "arm64") -> str:
    """Strip physical register coloring, immediates, comments, and PC offsets from an instruction."""
    norm = _COMMENT_RX.sub("", args).strip()
    if arch == "x86_64":
        norm = _X86_REG_RX.sub("R", norm)
    else:
        norm = _ARM64_REG_RX.sub("R", norm)
        norm = _ARM64_VEC_RX.sub("V", norm)
    norm = _HEX_RX.sub("ADDR", norm)
    norm = _IMM_RX.sub("#IMM", norm)
    return f"{op} {norm}".strip()


def _kgram_stats(seq: list[str] | bytes, k: int, *, top_n: int = 5) -> dict[str, Any]:
    n = len(seq)
    if n < k:
        return {"dup_coverage_pct": 0.0, "dup_instances": 0, "unique_ratio": 1.0, "top_motifs": []}
    is_bytes = isinstance(seq, (bytes, bytearray))
    total_grams = n - k + 1
    if is_bytes:
        mv = memoryview(seq)
        counts = collections.Counter(mv[i : i + k] for i in range(total_grams))
    else:
        counts = collections.Counter(tuple(seq[i : i + k]) for i in range(total_grams))

    # O(1)-RAM interval merge over sorted duplicate window starts [i, i + k)
    covered_count = 0
    covered_end = -1
    if is_bytes:
        mv = memoryview(seq)
        for i in range(total_grams):
            if counts[mv[i : i + k]] >= 2:
                start = i if i > covered_end else covered_end
                end = i + k
                if end > start:
                    covered_count += end - start
                    covered_end = end
    else:
        for i in range(total_grams):
            if counts[tuple(seq[i : i + k])] >= 2:
                start = i if i > covered_end else covered_end
                end = i + k
                if end > start:
                    covered_count += end - start
                    covered_end = end

    top_motifs: list[dict[str, Any]] = []
    for g, cnt in counts.most_common(top_n):
        if cnt < 2:
            break
        label = bytes(g).hex() if is_bytes else " ; ".join(g)
        top_motifs.append({"count": cnt, "motif": label})
    return {
        "dup_coverage_pct": round(100.0 * covered_count / max(1, n), 1),
        "dup_instances": sum(cnt - 1 for cnt in counts.values() if cnt >= 2),
        "unique_ratio": round(len(counts) / max(1, total_grams), 3),
        "top_motifs": top_motifs,
    }


def analyze_wasm_bytes(data: bytes, *, k: int = 6, top_n: int = 5) -> dict[str, Any]:
    """Pure-Python WASM binary section parser + stack-opcode composite scanner."""
    if len(data) < 8 or data[:4] != _WASM_MAGIC:
        raise ValueError("Not a valid WebAssembly binary (missing \\0asm header).")

    pos = 8
    sections: dict[int, bytes] = {}
    while pos < len(data):
        sec_id = data[pos]
        pos += 1
        sec_len, pos = _read_uleb128(data, pos)
        end = min(len(data), pos + sec_len)
        if sec_id != 0:
            sections[sec_id] = data[pos:end]
        pos = end

    import_count = 0
    if 2 in sections and sections[2]:
        import_count, _ = _read_uleb128(sections[2], 0)
    export_count = 0
    if 7 in sections and sections[7]:
        export_count, _ = _read_uleb128(sections[7], 0)

    code_sec = sections.get(10, b"")
    func_count = 0
    if code_sec:
        func_count, _ = _read_uleb128(code_sec, 0)

    kg = _kgram_stats(code_sec, k, top_n=top_n)
    map_dag, territory_res = lift_wasm_dag(code_sec, top_n=top_n)
    return {
        "ok": True,
        "format": "wasm",
        "arch": "wasm32",
        "total_bytes": len(data),
        "code_bytes": len(code_sec),
        "functions": func_count,
        "imports": import_count,
        "exports": export_count,
        "entropy_bpb": round(_shannon_entropy(code_sec), 3),
        "zlib_ratio": _zlib_ratio(code_sec),
        "k": k,
        "raw_kgram_dup_pct": kg["dup_coverage_pct"],
        "masked_kgram_dup_pct": kg["dup_coverage_pct"],  # stack machine: no register smear
        "register_smear_ratio": 1.0,
        "top_composites": kg["top_motifs"],
        "map_dag": map_dag,
        "territory_residual": territory_res,
    }


def _extract_macho_text_bytes(path: Path) -> bytes:
    if not shutil.which("otool"):
        return b""
    resolved = str(path.resolve())
    try:
        proc = subprocess.run(
            ["otool", "-s", "__TEXT", "__text", resolved],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return b""
    if proc.returncode != 0:
        return b""
    raw = bytearray()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or not re.fullmatch(r"[0-9a-fA-F]{8,16}", parts[0]):
            continue
        for tok in parts[1:]:
            if re.fullmatch(r"[0-9a-fA-F]{8}", tok):
                raw.extend(struct.pack("<I", int(tok, 16)))
            elif re.fullmatch(r"[0-9a-fA-F]{2}", tok):
                raw.append(int(tok, 16))
    return bytes(raw)


def disassemble_native_functions(path: Path) -> tuple[str, dict[str, list[tuple[str, str]]]]:
    """Disassemble native Mach-O/ELF binary partitioned by function symbol name."""
    try:
        st = os.stat(on_disk(path))
        if st.st_size > MAX_NATIVE_BINARY_BYTES:
            return "unknown", {}
        with open(on_disk(path), "rb") as fh:
            head = fh.read(4)
    except OSError:
        return "unknown", {}
    fmt = "macho" if head in _MACHO_MAGICS else ("elf" if head == _ELF_MAGIC else "raw")
    if fmt not in ("macho", "elf"):
        return "unknown", {}
    resolved = str(path.resolve())
    cmd: list[str] | None = None
    if fmt == "macho" and shutil.which("otool"):
        cmd = ["otool", "-tv", resolved]
    elif shutil.which("llvm-objdump"):
        cmd = ["llvm-objdump", "-d", "--no-show-raw-insn", "--", resolved]
    elif shutil.which("objdump"):
        cmd = ["objdump", "-d", "--no-show-raw-insn", "--", resolved]
    if not cmd:
        return "unknown", {}

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown", {}
    if proc.returncode != 0:
        return "unknown", {}

    funcs: dict[str, list[tuple[str, str]]] = {}
    cur_sym = "<text>"
    arm_hits = 0
    x86_hits = 0
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # ELF/objdump function header: `0000000000001234 <symbol>:`
        m_elf = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:$", stripped)
        if m_elf:
            cur_sym = m_elf.group(1)
            funcs.setdefault(cur_sym, [])
            continue
        # Mach-O otool function header: `__ZN5prism4sort...:` (does not start with hex addr + tab/space)
        if stripped.endswith(":") and not re.match(r"^[0-9a-fA-F]+:", stripped) and " " not in stripped:
            if not stripped.startswith("(") and stripped not in ("(__TEXT,__text)",):
                cur_sym = stripped[:-1]
                funcs.setdefault(cur_sym, [])
                continue
        m = re.match(r"^[0-9a-fA-F]+:?\s+([a-zA-Z][a-zA-Z0-9_.]*)\s*(.*)$", stripped)
        if not m:
            continue
        op, args = m.group(1), m.group(2).strip()
        if op in ("file", "Disassembly", "Contents"):
            continue
        funcs.setdefault(cur_sym, []).append((op, args))
        if _ARM64_REG_RX.search(args):
            arm_hits += 1
        if _X86_REG_RX.search(args):
            x86_hits += 1

    # Batch demangle C++ symbols when c++filt is available (graceful fallback otherwise)
    names = [k for k, v in funcs.items() if v]
    demangled: dict[str, str] = {n: n for n in names}
    mangled = [n for n in names if n.startswith(("__Z", "_Z"))]
    if mangled and shutil.which("c++filt"):
        try:
            dp = subprocess.run(["c++filt"], input="\n".join(mangled) + "\n", capture_output=True, text=True, timeout=15)
            if dp.returncode == 0:
                lines_d = dp.stdout.splitlines()
                if len(lines_d) == len(mangled):
                    demangled.update(zip(mangled, lines_d))
        except (OSError, subprocess.SubprocessError):
            pass

    out: dict[str, list[tuple[str, str]]] = {}
    for raw_name in names:
        clean = demangled.get(raw_name, raw_name)
        # Disambiguate colliding demangled names cleanly
        key = clean if clean not in out else f"{clean}@{raw_name}"
        out[key] = funcs[raw_name]
    arch = "x86_64" if x86_hits > arm_hits else "arm64"
    return arch, out


def analyze_binary_functions(path: Path, *, min_insns: int = 8, top_n: int = 5) -> dict[str, Any]:
    """Per-function Binary Prism X-Ray: map_dag + territory_residual + 3D Platonic transport graph."""
    arch, funcs = disassemble_native_functions(path)
    results: dict[str, dict[str, Any]] = {}
    for name, insns in funcs.items():
        if len(insns) < min_insns:
            continue
        map_dag, territory = lift_native_dag(insns, arch=arch, top_n=top_n)
        transport = lift_transport_graph(insns, arch=arch, top_n=top_n)
        results[name] = {
            "instructions": len(insns),
            "map_dag": map_dag,
            "territory_residual": territory,
            "transport_graph": transport,
        }
    return {"ok": True, "path": path.name, "arch": arch, "function_count": len(results), "functions": results}


def _disassemble_native(path: Path, fmt: str) -> tuple[str, list[tuple[str, str]]]:
    """Disassemble native binary using otool (macOS) or llvm-objdump/objdump (Linux)."""
    resolved = str(path.resolve())
    cmd: list[str] | None = None
    if fmt == "macho" and shutil.which("otool"):
        cmd = ["otool", "-tv", resolved]
    elif shutil.which("llvm-objdump"):
        cmd = ["llvm-objdump", "-d", "--no-show-raw-insn", "--", resolved]
    elif shutil.which("objdump"):
        cmd = ["objdump", "-d", "--no-show-raw-insn", "--", resolved]
    if not cmd:
        return "unknown", []

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown", []
    if proc.returncode != 0:
        return "unknown", []

    insns: list[tuple[str, str]] = []
    arm_hits = 0
    x86_hits = 0
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        # Match `0000000000001234  mnemonic  operands` or `1234:  mnemonic  operands`
        m = re.match(r"^[0-9a-fA-F]+:?\s+([a-zA-Z][a-zA-Z0-9_.]*)\s*(.*)$", stripped)
        if not m:
            continue
        op, args = m.group(1), m.group(2).strip()
        if op in ("file", "Disassembly", "Contents"):
            continue
        insns.append((op, args))
        if _ARM64_REG_RX.search(args):
            arm_hits += 1
        if _X86_REG_RX.search(args):
            x86_hits += 1
    arch = "x86_64" if x86_hits > arm_hits else "arm64"
    return arch, insns


def _classify_op(op: str) -> str:
    low = op.lower()
    if low.startswith(("f", "v", "scvtf", "fcvtz", "umov", "ld1", "st1", "movsd", "addsd", "mulsd")):
        return "fp_simd"
    if _CALL_OP_RX.match(low) or _BRANCH_OP_RX.match(low):
        return "branch_call"
    if low.startswith(("ld", "st", "adr", "mov", "lea", "push", "pop")):
        return "mem_load_store"
    if low.startswith(("csel", "cset", "csinc", "csneg", "ccmp", "cmov", "set")):
        return "branchless_cond"
    return "int_alu"


def analyze_binary(path: Path, *, k: int = 6, top_n: int = 5) -> dict[str, Any]:
    """Run Binary Prism X-Ray on a compiled `.wasm`, `.dylib`, `.so`, or `.o` file."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 2 or k > 24:
        raise ValueError("'k' must be an integer between 2 and 24.")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1 or top_n > 20:
        raise ValueError("'top_n' must be an integer between 1 and 20.")

    data = Path(on_disk(path)).read_bytes()
    head = data[:4]
    if head == _WASM_MAGIC or path.suffix.lower() == ".wasm":
        res = analyze_wasm_bytes(data, k=k, top_n=top_n)
        res["path"] = path.name
        return res

    fmt = "macho" if head in _MACHO_MAGICS else ("elf" if head == _ELF_MAGIC else "raw")
    text_bytes = _extract_macho_text_bytes(path) if fmt == "macho" else data
    if not text_bytes:
        text_bytes = data

    lane_entropy = (
        [round(_shannon_entropy(text_bytes[b::4]), 3) for b in range(4)]
        if len(text_bytes) >= 16
        else []
    )
    arch, insns = _disassemble_native(path, fmt) if fmt in ("macho", "elf") else ("raw", [])

    if insns:
        raw_seq = [f"{op} {args}".strip() for op, args in insns]
        masked_seq = [mask_disasm_instruction(op, args, arch=arch) for op, args in insns]
        raw_kg = _kgram_stats(raw_seq, k, top_n=top_n)
        masked_kg = _kgram_stats(masked_seq, k, top_n=top_n)
        classes = dict(collections.Counter(_classify_op(op) for op, _ in insns))
        smear = round(masked_kg["dup_coverage_pct"] / max(0.1, raw_kg["dup_coverage_pct"]), 2)
        map_dag, territory_res = lift_native_dag(insns, arch=arch, top_n=top_n)
        transport_graph = lift_transport_graph(insns, arch=arch, top_n=top_n)
        return {
            "ok": True,
            "path": path.name,
            "format": fmt,
            "arch": arch,
            "total_bytes": len(data),
            "code_bytes": len(text_bytes),
            "instructions": len(insns),
            "entropy_bpb": round(_shannon_entropy(text_bytes), 3),
            "lane_entropy_0123": lane_entropy,
            "zlib_ratio": _zlib_ratio(text_bytes),
            "insn_classes": classes,
            "k": k,
            "raw_kgram_dup_pct": raw_kg["dup_coverage_pct"],
            "masked_kgram_dup_pct": masked_kg["dup_coverage_pct"],
            "register_smear_ratio": smear,
            "top_composites": masked_kg["top_motifs"],
            "map_dag": map_dag,
            "territory_residual": territory_res,
            "transport_graph": transport_graph,
        }

    # Pure-Python fallback when no disassembler is available
    raw_kg = _kgram_stats(text_bytes, k, top_n=top_n)
    return {
        "ok": True,
        "path": path.name,
        "format": fmt,
        "arch": arch,
        "total_bytes": len(data),
        "code_bytes": len(text_bytes),
        "entropy_bpb": round(_shannon_entropy(text_bytes), 3),
        "lane_entropy_0123": lane_entropy,
        "zlib_ratio": _zlib_ratio(text_bytes),
        "k": k,
        "raw_kgram_dup_pct": raw_kg["dup_coverage_pct"],
        "masked_kgram_dup_pct": raw_kg["dup_coverage_pct"],
        "top_composites": raw_kg["top_motifs"],
        "note": "No disassembler (otool/objdump) found; analyzed raw code bytes + 4-byte lane entropy.",
    }

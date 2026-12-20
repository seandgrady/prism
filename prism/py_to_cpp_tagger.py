"""Python <-> C++ Prime Promotion Tagger (zero external dependencies).

Analyzes Python and hybrid Python+C++ repositories using Python's stdlib `ast` module +
Prism's 12-pole spectrum to classify every function/module into four actionable tiers:
  1. `ALREADY_NATIVE_BOUNDARY` — existing C++/Cython/pybind11/nanobind/ctypes/cffi bridge seam
     (shows HOW elite OSS projects cross the Python<->C++ boundary: GIL release, buffer views, batching).
  2. `PRIME_FOR_CPP_PROMOTION` — elaborate pure-Python algorithmic/numeric/graph/parsing prime
     (nested loops, tight scalar/array arithmetic, zero dynamic eval/IO/HTTP/monkeypatch, clean
     value-in/value-out contract) worth accelerating 10x-100x in C++ for upstream OSS contribution!
  3. `SPLIT_HYBRID_CANDIDATE` — overgrown mixed I/O + compute function where extracting the pure
     inner compute kernel to C++ while keeping Python orchestration thin raises Hermitian purity.
  4. `STAY_PYTHON_GLUE` — dynamic reflection, CLI/HTTP/ORM wiring, config/meta-programming where
     C++ conversion would be pure anti-pattern theater.

100% pure Python stdlib. Zero external dependencies.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
from typing import Any, Mapping, Sequence

from prism._safe_io import files_below, on_disk, read_text_file
from prism.recursive import POLES_12, compute_file_12x12_matrix, hermitian_purity
from prism.skeleton import estimate_tokens

__all__ = [
    "TAG_ALREADY_NATIVE",
    "TAG_PRIME_FOR_CPP",
    "TAG_SPLIT_HYBRID",
    "TAG_STAY_PYTHON",
    "analyze_python_function_for_cpp",
    "tag_python_file_for_cpp",
    "tag_repo_for_py_to_cpp",
]

TAG_ALREADY_NATIVE = "ALREADY_NATIVE_BOUNDARY"
TAG_PRIME_FOR_CPP = "PRIME_FOR_CPP_PROMOTION"
TAG_SPLIT_HYBRID = "SPLIT_HYBRID_CANDIDATE"
TAG_STAY_PYTHON = "STAY_PYTHON_GLUE"

_NATIVE_BRIDGE_RX = re.compile(
    r"\b(?:ctypes|cffi|pybind11|nanobind|cython|cdef|cpdef|PyObject|PYBIND11_MODULE|NB_MODULE|"
    r"CDLL|load_library|_C\.|torch\.ops|nb\.|memoryview|Py_buffer|nogil|frombuffer|ctypeslib)\b"
)
_NATIVE_JIT_DECORATOR_RX = re.compile(
    r"^(?:(?:numba|nb|cuda|triton|jax|torch\.jit|cython|wp|warp|ti|taichi)\.)?"
    r"(?:njit|jit|vectorize|guvectorize|stencil|cfunc|ccall|script|compile|kernel|aot_compile)$"
    r"|^(?:wp|warp|ti|taichi|triton|cuda|numba|nb)\.(?:func|device|jit|njit|kernel)$"
    r"|(?:^|\.)(?:njit|guvectorize|cfunc|aot_compile)$"
)


def _decorator_dotted_name(dec: ast.AST) -> str:
    node = dec.func if isinstance(dec, ast.Call) else dec
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _find_native_jit_decorators(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    hits: list[str] = []
    for dec in getattr(node, "decorator_list", ()):
        name = _decorator_dotted_name(dec)
        if name and _NATIVE_JIT_DECORATOR_RX.match(name):
            hits.append(name)
    return hits
_IO_OR_GLUE_CALLS: frozenset[str] = frozenset(
    {
        "open", "print", "input", "eval", "exec", "getattr", "setattr", "hasattr", "delattr",
        "__import__", "import_module", "subprocess", "Popen", "run", "system", "request",
        "get", "post", "put", "delete", "fetch", "connect", "execute", "commit", "rollback",
        "sleep", "log", "info", "debug", "warning", "error", "render", "jsonify", "send",
    }
)
_COMPUTE_HINTS: frozenset[str] = frozenset(
    {
        "range", "enumerate", "zip", "sum", "min", "max", "abs", "len", "sorted", "bisect",
        "heappush", "heappop", "sqrt", "exp", "log", "sin", "cos", "dot", "matmul", "einsum",
        "zeros", "empty", "array", "ndarray", "reshape", "transpose", "argmin", "argmax",
        "ord", "chr", "int", "float", "bytearray", "memoryview",
    }
)
_CPP_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl", ".cu", ".cuh", ".pyx", ".pxd"}
)


class _FuncMetricsVisitor:
    """Collect structural compute vs I/O vs dynamic-Python AST metrics for one function iteratively."""

    def __init__(self) -> None:
        self.loop_depth = 0
        self.max_loop_depth = 0
        self.total_loops = 0
        self.arith_ops = 0
        self.subscripts = 0
        self.branches = 0
        self.comprehensions = 0
        self.io_or_dynamic_calls = 0
        self.compute_calls = 0
        self.has_yield = False
        self.has_async = False
        self.has_eval_exec = False
        self.has_nested_def = False
        self.calls: list[str] = []

    def visit(self, root: ast.AST) -> None:
        stk: list[ast.AST | None] = [root]
        while stk:
            node = stk.pop()
            if node is None:
                self.loop_depth -= 1
                continue
            if isinstance(node, ast.FunctionDef):
                self.has_nested_def = True
                continue
            if isinstance(node, ast.AsyncFunctionDef):
                self.has_nested_def = True
                self.has_async = True
                continue
            if isinstance(
                node,
                (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp),
            ):
                if isinstance(node, ast.AsyncFor):
                    self.has_async = True
                elif isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                    self.comprehensions += 1
                self.total_loops += 1
                self.loop_depth += 1
                if self.loop_depth > self.max_loop_depth:
                    self.max_loop_depth = self.loop_depth
                stk.append(None)
            elif isinstance(node, (ast.BinOp, ast.AugAssign)):
                self.arith_ops += 1
            elif isinstance(node, ast.Subscript):
                self.subscripts += 1
            elif isinstance(node, ast.If):
                self.branches += 1
            elif isinstance(node, (ast.Yield, ast.YieldFrom)):
                self.has_yield = True
            elif isinstance(node, ast.Await):
                self.has_async = True
            elif isinstance(node, ast.Call):
                cname = ""
                if isinstance(node.func, ast.Name):
                    cname = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    cname = node.func.attr
                if cname:
                    self.calls.append(cname)
                    if cname in ("eval", "exec", "__import__", "setattr", "getattr"):
                        self.has_eval_exec = True
                        self.io_or_dynamic_calls += 2
                    elif cname in _IO_OR_GLUE_CALLS:
                        self.io_or_dynamic_calls += 1
                    elif cname in _COMPUTE_HINTS:
                        self.compute_calls += 1
            children = list(ast.iter_child_nodes(node))
            for child in reversed(children):
                stk.append(child)


def analyze_python_function_for_cpp(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: Sequence[str],
    rel_path: str,
    *,
    class_name: str | None = None,
) -> dict[str, Any]:
    """Score and classify a single Python function/method for C++ prime promotion."""
    start = int(node.lineno)
    end = int(getattr(node, "end_lineno", start) or start)
    body_txt = "\n".join(source_lines[start - 1 : end])
    raw_tok = estimate_tokens(body_txt)
    line_span = max(1, end - start + 1)

    v = _FuncMetricsVisitor()
    if isinstance(node, ast.AsyncFunctionDef):
        v.has_async = True
    for stmt in node.body:
        v.visit(stmt)

    # 12-pole spectral signature of this function
    mat = compute_file_12x12_matrix(body_txt)
    pole_raw = [sum(mat[i]) for i in range(12)]
    p_sum = sum(pole_raw) or 1.0
    pole_shares = {POLES_12[i]: round(pole_raw[i] / p_sum, 3) for i in range(12)}
    purity = hermitian_purity(mat)["top3_pct"]
    compute_poles = pole_shares["TRN"] + pole_shares["MAG"] + pole_shares["ORD"]

    native_hits = len(_NATIVE_BRIDGE_RX.findall(body_txt))
    jit_decorators = _find_native_jit_decorators(node)

    # Compute intensity score (0..100): rewards nested loops, arithmetic, indexing, algorithmic heft
    loop_pts = min(40.0, v.max_loop_depth * 14.0 + v.total_loops * 3.0)
    arith_pts = min(25.0, (v.arith_ops + v.subscripts * 0.8) * 1.1)
    size_pts = min(15.0, max(0.0, (line_span - 8) * 0.35))
    spec_pts = min(20.0, compute_poles * 35.0 + min(10, v.compute_calls) * 1.0)
    compute_score = round(min(100.0, loop_pts + arith_pts + size_pts + spec_pts), 1)

    # Glue/dynamic penalty (0..100): I/O, async, eval/getattr, tiny wrappers
    glue_penalty = round(
        min(
            100.0,
            v.io_or_dynamic_calls * 12.0
            + (28.0 if v.has_async else 0.0)
            + (35.0 if v.has_eval_exec else 0.0)
            + (12.0 if v.has_yield else 0.0),
        ),
        1,
    )
    net_cpp_score = round(max(0.0, compute_score - 0.85 * glue_penalty), 1)

    # Classification rules (zero theater: tiny <12L helpers stay Python!)
    if jit_decorators:
        tag = TAG_ALREADY_NATIVE
        why = f"already native/JIT-compiled via @{', @'.join(jit_decorators)}"
    elif native_hits >= 1:
        tag = TAG_ALREADY_NATIVE
        why = f"crosses Python<->native boundary ({native_hits} bridge markers)"
    elif line_span >= 12 and v.max_loop_depth >= 2 and net_cpp_score >= 48.0 and not v.has_async and not v.has_eval_exec:
        tag = TAG_PRIME_FOR_CPP
        why = f"pure nested-loop kernel (depth={v.max_loop_depth}, loops={v.total_loops}, arith={v.arith_ops}, idx={v.subscripts}, glue={glue_penalty})"
    elif line_span >= 20 and v.total_loops >= 2 and v.arith_ops + v.subscripts >= 12 and net_cpp_score >= 45.0 and v.io_or_dynamic_calls == 0 and not v.has_async:
        tag = TAG_PRIME_FOR_CPP
        why = f"pure iterative compute prime (loops={v.total_loops}, arith={v.arith_ops}, idx={v.subscripts})"
    elif line_span >= 18 and compute_score >= 50.0 and glue_penalty >= 12.0:
        tag = TAG_SPLIT_HYBRID
        why = f"mixed compute+IO ({line_span}L, compute={compute_score}, glue={glue_penalty}) — extract pure inner kernel"
    else:
        tag = TAG_STAY_PYTHON
        why = "orchestration / tiny helper / dynamic glue"

    qual = f"{class_name}.{node.name}" if class_name else node.name
    return {
        "event_id": f"{rel_path}::{qual}",
        "path": rel_path,
        "name": qual,
        "lines": f"L{start}-L{end}",
        "line_span": line_span,
        "raw_tokens": raw_tok,
        "tag": tag,
        "net_cpp_score": net_cpp_score,
        "compute_score": compute_score,
        "glue_penalty": glue_penalty,
        "max_loop_depth": v.max_loop_depth,
        "total_loops": v.total_loops,
        "arith_ops": v.arith_ops,
        "subscripts": v.subscripts,
        "io_or_dynamic_calls": v.io_or_dynamic_calls,
        "native_hits": native_hits,
        "hermitian_purity_pct": purity,
        "reason": why,
    }


def tag_python_file_for_cpp(source: str, rel_path: str) -> list[dict[str, Any]]:
    """Parse one Python file and tag all top-level functions and class methods."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    lines = source.splitlines()
    out: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(analyze_python_function_for_cpp(node, lines, rel_path))
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(analyze_python_function_for_cpp(child, lines, rel_path, class_name=node.name))
    return out


def tag_repo_for_py_to_cpp(
    slug: str,
    repo_root: str | pathlib.Path,
    *,
    files: Sequence[str] | None = None,
    max_py_files: int = 80,
) -> dict[str, Any]:
    """Tag an entire Python or hybrid Python+C++ repo for C++ prime promotion opportunities."""
    root = pathlib.Path(repo_root).resolve()
    if files is not None:
        all_rel = [f for f in files if pathlib.Path(on_disk(root / f)).is_file()]
    else:
        all_rel = sorted(
            str(p.relative_to(root).as_posix())
            for p in files_below(root, lambda name: name in (".git", "__pycache__"))
            if (p.name.lower().endswith((".py", ".pyw")) or p.suffix.lower() in _CPP_FILE_SUFFIXES)
            and pathlib.Path(on_disk(p)).is_file()
            and ".git" not in p.parts
            and "__pycache__" not in p.parts
        )

    py_files = [f for f in all_rel if f.lower().endswith((".py", ".pyw")) and not pathlib.Path(f).name.startswith("test_")][:max_py_files]
    cpp_files = [f for f in all_rel if pathlib.Path(f).suffix.lower() in _CPP_FILE_SUFFIXES]
    is_hybrid = bool(py_files and cpp_files)

    all_funcs: list[dict[str, Any]] = []
    for rel in py_files:
        try:
            txt = read_text_file(root / rel)
        except OSError:
            continue
        all_funcs.extend(tag_python_file_for_cpp(txt, rel))

    counts = {
        TAG_ALREADY_NATIVE: 0,
        TAG_PRIME_FOR_CPP: 0,
        TAG_SPLIT_HYBRID: 0,
        TAG_STAY_PYTHON: 0,
    }
    for f in all_funcs:
        counts[f["tag"]] = counts.get(f["tag"], 0) + 1

    primes = sorted(
        (f for f in all_funcs if f["tag"] == TAG_PRIME_FOR_CPP),
        key=lambda f: (-f["net_cpp_score"], -f["max_loop_depth"], -f["line_span"]),
    )
    splits = sorted(
        (f for f in all_funcs if f["tag"] == TAG_SPLIT_HYBRID),
        key=lambda f: (-f["compute_score"], -f["line_span"]),
    )
    native_seams = sorted(
        (f for f in all_funcs if f["tag"] == TAG_ALREADY_NATIVE),
        key=lambda f: (-f["native_hits"], -f["line_span"]),
    )

    return {
        "slug": slug,
        "repo_kind": "hybrid_py_cpp" if is_hybrid else ("pure_python" if py_files else "cpp_only"),
        "py_files_scanned": len(py_files),
        "cpp_files_present": len(cpp_files),
        "functions_tagged": len(all_funcs),
        "tag_counts": counts,
        "top_cpp_primes": primes[:10],
        "top_split_hybrids": splits[:6],
        "top_native_seams": native_seams[:6],
    }

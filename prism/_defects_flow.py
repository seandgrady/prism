"""Scoped Python AST flow pre-scanner for ``prism.defects``.

Collects module/function YAML SafeLoader aliases, stdlib exception-callback overrides
(``logging.Handler.handleError``, ``socketserver.BaseServer.handle_error``),
``sys.exc_info()`` bare-raise guards, PEP 706 ``tarfile`` handle scopes, always-raising
helpers, and per-call lexical scopes into a single ``_PythonFlowState`` object.
"""
from __future__ import annotations

import ast
import unicodedata
from typing import Any

from prism._defects_regex import _comment_noqa_s506_lines, _ruamel_yaml_ctor_safety
from prism._defects_sys_exc import collect_sys_guarded_bare_raise_lines
from prism._defects_tarfile import analyze_tarfile_scopes
from prism.skeleton_types import split_source_lines, strip_py_comments as _strip_py_comments

__all__ = [
    "_TRY_TYPES",
    "_PythonFlowState",
    "_iter_func_body_nodes",
]

_TRY_TYPES: tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _source_may_use_tarfile(src: str) -> bool:
    """Cheap text gate for ``analyze_tarfile_scopes``: False only when it must return empty sets.

    Every exact handle, filter import and safe ``extraction_filter`` value is bound through the
    name ``tarfile``, and every recorded call is ``.extract``/``.extractall``; a source lacking
    either word (after NFKC, which Python applies to identifiers) cannot produce a result.
    """
    if "tarfile" in src and "extract" in src:
        return True
    if src.isascii():
        return False
    norm = unicodedata.normalize("NFKC", src)
    return "tarfile" in norm and "extract" in norm
_BASE_SAFE_YAML_LOADERS: frozenset[str] = frozenset({"SafeLoader", "CSafeLoader", "BaseLoader", "CBaseLoader"})
_STDLIB_LOGGING_HANDLERS: frozenset[str] = frozenset(
    {
        "Handler",
        "StreamHandler",
        "FileHandler",
        "NullHandler",
        "WatchedFileHandler",
        "BaseRotatingHandler",
        "RotatingFileHandler",
        "TimedRotatingFileHandler",
        "SocketHandler",
        "DatagramHandler",
        "SysLogHandler",
        "NTEventLogHandler",
        "SMTPHandler",
        "MemoryHandler",
        "HTTPHandler",
        "BufferingHandler",
        "QueueHandler",
    }
)
_STDLIB_SOCKETSERVER_CLASSES: frozenset[str] = frozenset(
    {
        "BaseServer",
        "TCPServer",
        "UDPServer",
        "UnixStreamServer",
        "UnixDatagramServer",
        "ThreadingTCPServer",
        "ThreadingUDPServer",
        "ThreadingUnixStreamServer",
        "ThreadingUnixDatagramServer",
        "ForkingTCPServer",
        "ForkingUDPServer",
        "ForkingUnixStreamServer",
        "ForkingUnixDatagramServer",
    }
)
_STDLIB_HTTP_SERVER_CLASSES: frozenset[str] = frozenset({"HTTPServer", "ThreadingHTTPServer"})
_STDLIB_WSGI_SERVER_CLASSES: frozenset[str] = frozenset({"WSGIServer"})


def _attr_root_name(expr: ast.AST) -> str | None:
    cur = expr
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _iter_func_body_nodes(stmts: list[ast.AST], *, yield_nested_defs: bool = False):
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if yield_nested_defs and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield cur
            continue
        yield cur
        stack.extend(ast.iter_child_nodes(cur))


def _always_returns_or_raises(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise)):
            return True
        if isinstance(st, ast.If):
            if st.body and st.orelse and _always_returns_or_raises(st.body) and _always_returns_or_raises(st.orelse):
                return True
        if isinstance(st, (ast.With, ast.AsyncWith)):
            if _always_returns_or_raises(st.body):
                return True
        if isinstance(st, ast.Try):
            if st.finalbody and _always_returns_or_raises(st.finalbody):
                return True
            if (
                st.body
                and _always_returns_or_raises(st.body)
                and st.handlers
                and all(_always_returns_or_raises(h.body) for h in st.handlers)
                and (not st.orelse or _always_returns_or_raises(st.orelse))
            ):
                return True
    return False


def _has_control_escape(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(sub, (ast.Return, ast.Break, ast.Continue)) for sub in _iter_func_body_nodes(stmts))


def _has_return_escape(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(sub, ast.Return) for sub in _iter_func_body_nodes(stmts))


def _contains_yield_in_frame(fdef: ast.FunctionDef) -> bool:
    """Detect ``yield``/``yield from`` evaluated in ``fdef``'s own frame (including nested def/class/lambda headers)."""
    stack: list[ast.AST] = list(fdef.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend(cur.decorator_list)
            stack.extend(cur.args.defaults)
            stack.extend(d for d in cur.args.kw_defaults if d is not None)
            if cur.returns is not None:
                stack.append(cur.returns)
            for a in cur.args.posonlyargs + cur.args.args + cur.args.kwonlyargs:
                if a.annotation is not None:
                    stack.append(a.annotation)
            if cur.args.vararg and cur.args.vararg.annotation is not None:
                stack.append(cur.args.vararg.annotation)
            if cur.args.kwarg and cur.args.kwarg.annotation is not None:
                stack.append(cur.args.kwarg.annotation)
            continue
        if isinstance(cur, ast.ClassDef):
            stack.extend(cur.decorator_list)
            stack.extend(cur.bases)
            stack.extend(kw.value for kw in cur.keywords)
            continue
        if isinstance(cur, ast.Lambda):
            stack.extend(cur.args.defaults)
            stack.extend(d for d in cur.args.kw_defaults if d is not None)
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _always_raises(stmts: list[ast.stmt]) -> bool:
    if _has_return_escape(stmts):
        return False
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(st, ast.Raise) and st.exc is not None:
            return True
        if isinstance(st, ast.If):
            if st.body and st.orelse and _always_raises(st.body) and _always_raises(st.orelse):
                return True
        if isinstance(st, ast.Try):
            if st.finalbody and _always_raises(st.finalbody):
                return True
            if (
                st.body
                and _always_raises(st.body)
                and all(_always_raises(h.body) for h in st.handlers)
                and (not st.orelse or _always_raises(st.orelse))
                and not _has_control_escape(st.finalbody)
            ):
                return True
    return False


def _is_non_pyyaml_import_from(node: ast.ImportFrom) -> bool:
    if node.level > 0:
        return True
    mod = node.module or ""
    return bool(mod) and mod not in ("yaml", "ruamel") and not mod.startswith(("yaml.", "ruamel."))


def _is_tarfile_open_call(expr: ast.AST | None) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    f = expr.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return f.value.id == "tarfile" and f.attr in ("open", "TarFile")
    if isinstance(f, ast.Name):
        return f.id == "TarFile"
    return False


def _collect_module_scope_stmts(stmts: list[ast.stmt]):
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield st
        if isinstance(st, ast.If):
            yield from _collect_module_scope_stmts(st.body)
            yield from _collect_module_scope_stmts(st.orelse)
        elif isinstance(st, _TRY_TYPES):
            yield from _collect_module_scope_stmts(st.body)
            for h in st.handlers:
                yield from _collect_module_scope_stmts(h.body)
            yield from _collect_module_scope_stmts(st.orelse)
            yield from _collect_module_scope_stmts(st.finalbody)
        elif isinstance(st, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
            yield from _collect_module_scope_stmts(st.body)
            orelse = getattr(st, "orelse", None)
            if orelse:
                yield from _collect_module_scope_stmts(orelse)
        elif hasattr(st, "cases"):
            for mc in getattr(st, "cases", []):
                yield from _collect_module_scope_stmts(mc.body)


def _collect_cls_body_stmts(stmts: list[ast.stmt], *, direct: bool = True):
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield st, direct
            continue
        yield st, direct
        if isinstance(st, ast.If):
            yield from _collect_cls_body_stmts(st.body, direct=False)
            yield from _collect_cls_body_stmts(st.orelse, direct=False)
        elif isinstance(st, _TRY_TYPES):
            yield from _collect_cls_body_stmts(st.body, direct=False)
            for h in st.handlers:
                yield from _collect_cls_body_stmts(h.body, direct=False)
            yield from _collect_cls_body_stmts(st.orelse, direct=False)
            yield from _collect_cls_body_stmts(st.finalbody, direct=False)
        elif isinstance(st, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
            yield from _collect_cls_body_stmts(st.body, direct=False)
            orelse = getattr(st, "orelse", None)
            if orelse:
                yield from _collect_cls_body_stmts(orelse, direct=False)
        elif hasattr(st, "cases"):
            for mc in getattr(st, "cases", []):
                yield from _collect_cls_body_stmts(mc.body, direct=False)


def _collect_local_bound_and_reassigned(fdef: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], set[str]]:
    params = {a.arg for a in fdef.args.posonlyargs + fdef.args.args + fdef.args.kwonlyargs}
    if fdef.args.vararg is not None:
        params.add(fdef.args.vararg.arg)
    if fdef.args.kwarg is not None:
        params.add(fdef.args.kwarg.arg)
    reassigned: set[str] = set()
    for sub in _iter_func_body_nodes(fdef.body, yield_nested_defs=True):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            reassigned.add(sub.name)
        elif isinstance(sub, ast.Assign):
            for t in sub.targets:
                for inner in ast.walk(t):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        reassigned.add(inner.id)
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            for inner in ast.walk(sub.target):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                    reassigned.add(inner.id)
        elif isinstance(sub, (ast.For, ast.AsyncFor)):
            for inner in ast.walk(sub.target):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                    reassigned.add(inner.id)
        elif isinstance(sub, (ast.With, ast.AsyncWith)):
            for item in sub.items:
                if item.optional_vars is not None:
                    for inner in ast.walk(item.optional_vars):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                            reassigned.add(inner.id)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            reassigned.add(sub.name)
        elif hasattr(ast, "MatchAs") and isinstance(sub, ast.MatchAs) and sub.name:
            reassigned.add(sub.name)
        elif hasattr(ast, "MatchStar") and isinstance(sub, ast.MatchStar) and sub.name:
            reassigned.add(sub.name)
        elif hasattr(ast, "MatchMapping") and isinstance(sub, ast.MatchMapping) and sub.rest:
            reassigned.add(sub.rest)
        elif isinstance(sub, ast.ImportFrom):
            for alias in sub.names:
                reassigned.add(alias.asname or alias.name)
        elif isinstance(sub, ast.Import):
            for alias in sub.names:
                reassigned.add(alias.asname or alias.name.split(".", 1)[0])
    return params | reassigned, reassigned


class _PythonFlowState:
    """Holds per-file AST pre-scan facts and runs the sequential flow-analysis phases."""

    def __init__(self, path: str, src: str, tree: ast.Module, *, guard_ledger: Any = None) -> None:
        self.path = path
        self.src = src
        self.tree = tree
        self.guard_ledger = guard_ledger
        self.lines = split_source_lines(src)
        code_no_comments = _strip_py_comments(src)
        self.code_lines = split_source_lines(code_no_comments)
        self.findings: list[dict[str, Any]] = []
        self.noqa_s506_lines = _comment_noqa_s506_lines(src)

        self.except_lines: set[int] = set()
        self.except_helper_lines: set[int] = set()
        self.safe_yaml_loaders: set[str] = set(_BASE_SAFE_YAML_LOADERS)
        self.safe_yaml_loader_funcs: set[str] = set()
        self.monkeypatched_yaml_attrs: set[tuple[str | None, str]] = set()
        self.yaml_module_aliases: set[str] = {"yaml"}
        self.yaml_direct_load_funcs: dict[str, str] = {}
        self.safe_ruamel_vars: set[str] = set()
        self.unsafe_ruamel_vars: set[str] = set()
        self.has_ruamel_import = False
        self.local_class_names: set[str] = set()
        self.tarfile_vars: set[str] = set()
        self.class_bases: list[tuple[str, list[tuple[str, str | None, str]]]] = []
        self.func_defs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.module_assign_nodes: list[ast.Assign | ast.AnnAssign] = []
        self.module_unsafe_names: set[str] = set()
        self.module_func_def_names: set[str] = set()
        self.module_rebound_yaml_names: set[str] = set()
        self.has_any_module_wildcard_import = False

        # Stdlib callback / sys.exc_info tracking
        self.logging_mod_aliases: set[str] = set()
        self.logging_handlers_aliases: set[str] = set()
        self.logging_handler_classes: dict[str, str] = {}
        self.socketserver_mod_aliases: set[str] = set()
        self.http_pkg_aliases: set[str] = set()
        self.http_server_aliases: set[str] = set()
        self.wsgiref_pkg_aliases: set[str] = set()
        self.wsgiref_simple_aliases: set[str] = set()
        self.sys_mod_aliases: set[str] = set()
        self.sys_exc_info_aliases: set[str] = set()
        self.sys_exception_aliases: set[str] = set()
        self.stdlib_server_classes: dict[str, tuple[str, str]] = {}
        self.stdlib_cb_rebound_names: set[str] = set()
        self.stdlib_cb_bound_roles: dict[str, tuple[str, ...]] = {}
        self.stdlib_cb_mutated_attrs: set[str] = set()
        self.has_module_wildcard_import = False
        self.nullable_type_names: set[str] = {"None", "NoneType", "Optional", "Any", "object"}

        # Phase outputs consumed by emit_ast_defects
        self.sys_guarded_bare_raise_lines: set[int] = set()
        self.exact_tarfile_extract_call_ids: set[int] = set()
        self.exact_tarfile_extractall_call_ids: set[int] = set()
        self.pep706_filtered_extract_call_ids: set[int] = set()
        self.rebound_top_level_names: set[str] = set()
        self.unreachable_bare_raise_lines: set[int] = set()
        self.call_scope_safe: dict[int, set[str]] = {}
        self.call_scope_unsafe: dict[int, set[str]] = {}
        self.call_scope_yaml_aliases: dict[int, set[str]] = {}
        self.call_scope_yaml_direct: dict[int, dict[str, str]] = {}
        self.call_scope_comp_bound: dict[int, set[str]] = {}

    def guard_trusted(self, rule_id: str) -> bool:
        return True if self.guard_ledger is None else bool(self.guard_ledger.is_trusted(rule_id))

    def line_text(self, lineno: int) -> str:
        return self.lines[lineno - 1].strip() if 1 <= lineno <= len(self.lines) else ""

    def add(self, scar_type: str, severity: str, lineno: int, detail: str, recipe_id: str) -> None:
        self.findings.append(
            {
                "scar_type": scar_type,
                "severity": severity,
                "file": self.path,
                "line": lineno,
                "detail": detail,
                "recipe_id": recipe_id,
                "snippet": self.line_text(lineno)[:140],
            }
        )

    def _is_attr_monkeypatched(self, recv: str | None, attr: str) -> bool:
        return (recv, attr) in self.monkeypatched_yaml_attrs or (None, attr) in self.monkeypatched_yaml_attrs

    def _is_yaml_receiver(self, expr: ast.AST, yaml_aliases: set[str] | None = None) -> bool:
        aliases = self.yaml_module_aliases if yaml_aliases is None else yaml_aliases
        root = _attr_root_name(expr)
        if root is None or root in self.local_class_names:
            return False
        if root in aliases:
            return True
        if isinstance(expr, ast.Attribute) and expr.attr in ("yaml", "cyaml"):
            return True
        return False

    def is_safe_loader_value(
        self,
        v: ast.AST,
        safe_names: set[str],
        *,
        allow_ext_suffix: bool = False,
        yaml_aliases: set[str] | None = None,
    ) -> bool:
        if isinstance(v, ast.Attribute):
            recv = v.value.id if isinstance(v.value, ast.Name) else None
            root = _attr_root_name(v.value)
            if self._is_attr_monkeypatched(recv, v.attr) or (root is not None and self._is_attr_monkeypatched(root, v.attr)):
                return False
            if root is not None and root in self.local_class_names:
                return False
            if v.attr in _BASE_SAFE_YAML_LOADERS:
                return self._is_yaml_receiver(v.value, yaml_aliases)
            return allow_ext_suffix and v.attr.endswith(("SafeLoader", "BaseLoader"))
        if isinstance(v, ast.Name):
            if v.id in safe_names:
                return True
            return (
                allow_ext_suffix
                and v.id not in self.module_unsafe_names
                and v.id.endswith(("SafeLoader", "BaseLoader"))
            )
        if isinstance(v, ast.IfExp):
            return self.is_safe_loader_value(
                v.body, safe_names, allow_ext_suffix=allow_ext_suffix, yaml_aliases=yaml_aliases
            ) and self.is_safe_loader_value(
                v.orelse, safe_names, allow_ext_suffix=allow_ext_suffix, yaml_aliases=yaml_aliases
            )
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id == "getattr"
            and not v.keywords
            and len(v.args) in (2, 3)
            and isinstance(v.args[1], ast.Constant)
            and isinstance(v.args[1].value, str)
            and self._is_yaml_receiver(v.args[0], yaml_aliases)
            and not self._is_attr_monkeypatched(_attr_root_name(v.args[0]), v.args[1].value)
            and v.args[1].value in _BASE_SAFE_YAML_LOADERS
        ):
            if len(v.args) == 2:
                return True
            default = v.args[2]
            return (isinstance(default, ast.Constant) and default.value is None) or self.is_safe_loader_value(
                default, safe_names, allow_ext_suffix=allow_ext_suffix, yaml_aliases=yaml_aliases
            )
        return False

    def _analyze_func_local_loaders(
        self,
        fdef: ast.FunctionDef | ast.AsyncFunctionDef,
        enclosing_safe: set[str],
        enclosing_unsafe: set[str],
        yaml_aliases: set[str] | None = None,
    ) -> tuple[set[str], set[str], list[ast.Return]]:
        unsafe_locals: set[str] = set(enclosing_unsafe) | {
            a.arg for a in fdef.args.posonlyargs + fdef.args.args + fdef.args.kwonlyargs
        }
        if fdef.args.vararg is not None:
            unsafe_locals.add(fdef.args.vararg.arg)
        if fdef.args.kwarg is not None:
            unsafe_locals.add(fdef.args.kwarg.arg)
        local_imported_safe: set[str] = set()
        simple_assigns: list[tuple[list[str], ast.AST]] = []
        returns: list[ast.Return] = []
        for sub in _iter_func_body_nodes(fdef.body, yield_nested_defs=True):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                unsafe_locals.add(sub.name)
            elif isinstance(sub, ast.ClassDef):
                if (
                    sub.bases
                    and not sub.decorator_list
                    and all(self.is_safe_loader_value(b, enclosing_safe - unsafe_locals, yaml_aliases=yaml_aliases) for b in sub.bases)
                ):
                    local_imported_safe.add(sub.name)
                else:
                    unsafe_locals.add(sub.name)
            elif isinstance(sub, ast.Return):
                returns.append(sub)
            elif isinstance(sub, ast.Assign):
                if all(isinstance(t, ast.Name) for t in sub.targets):
                    simple_assigns.append(([t.id for t in sub.targets if isinstance(t, ast.Name)], sub.value))
                else:
                    for t in sub.targets:
                        for inner in ast.walk(t):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                unsafe_locals.add(inner.id)
            elif isinstance(sub, ast.AnnAssign):
                if isinstance(sub.target, ast.Name) and sub.value is not None:
                    simple_assigns.append(([sub.target.id], sub.value))
                else:
                    for inner in ast.walk(sub.target):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                            unsafe_locals.add(inner.id)
            elif isinstance(sub, (ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor)):
                for inner in ast.walk(sub.target):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        unsafe_locals.add(inner.id)
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None:
                        for inner in ast.walk(item.optional_vars):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                unsafe_locals.add(inner.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                unsafe_locals.add(sub.name)
            elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                unsafe_locals.update(sub.names)
            elif isinstance(sub, ast.ImportFrom):
                for alias in sub.names:
                    bound = alias.asname or alias.name
                    if (
                        (sub.module == "yaml" and alias.name in _BASE_SAFE_YAML_LOADERS)
                        or (sub.module != "yaml" and alias.name.endswith(("SafeLoader", "BaseLoader")))
                    ):
                        local_imported_safe.add(bound)
                    else:
                        unsafe_locals.add(bound)
            elif isinstance(sub, ast.Import):
                for alias in sub.names:
                    unsafe_locals.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(sub, ast.comprehension):
                for inner in ast.walk(sub.target):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        unsafe_locals.add(inner.id)
            elif hasattr(ast, "MatchAs") and isinstance(sub, ast.MatchAs) and sub.name:
                unsafe_locals.add(sub.name)
            elif hasattr(ast, "MatchStar") and isinstance(sub, ast.MatchStar) and sub.name:
                unsafe_locals.add(sub.name)
            elif hasattr(ast, "MatchMapping") and isinstance(sub, ast.MatchMapping) and sub.rest:
                unsafe_locals.add(sub.rest)
        local_safe: set[str] = local_imported_safe - unsafe_locals
        tainted: set[str] = set(unsafe_locals)
        for _ in range(max(8, len(simple_assigns) + 2)):
            known = (enclosing_safe - tainted) | local_safe
            next_safe: set[str] = set(local_imported_safe)
            next_tainted: set[str] = set(unsafe_locals)
            for names, val in simple_assigns:
                if self.is_safe_loader_value(val, known, yaml_aliases=yaml_aliases):
                    next_safe.update(names)
                else:
                    next_tainted.update(names)
            next_safe -= next_tainted
            if next_safe == local_safe and next_tainted == tainted:
                break
            local_safe = next_safe
            tainted = next_tainted
        return local_safe, tainted, returns

    def _func_returns_only_safe_yaml_loader(self, fdef: ast.FunctionDef) -> bool:
        if fdef.decorator_list or not _always_returns_or_raises(fdef.body):
            return False
        local_safe, tainted, returns = self._analyze_func_local_loaders(fdef, self.safe_yaml_loaders, set())
        if not returns:
            return False
        effective_safe = (self.safe_yaml_loaders - tainted) | local_safe
        return all(r.value is not None and self.is_safe_loader_value(r.value, effective_safe) for r in returns)

    def _collect_ast_facts(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ruamel.yaml" or alias.name.startswith("ruamel.yaml."):
                        self.has_ruamel_import = True
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "ruamel.yaml" or node.module.startswith("ruamel.yaml.")):
                    self.has_ruamel_import = True

        for node in ast.walk(self.tree):
            if isinstance(node, ast.ExceptHandler):
                for sub in ast.walk(node):
                    ln = getattr(sub, "lineno", None)
                    if ln is not None:
                        self.except_lines.add(ln)
                if node.name:
                    self.module_unsafe_names.add(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.func_defs.append(node)
            elif isinstance(node, ast.ClassDef):
                self.local_class_names.add(node.name)
                base_specs: list[tuple[str, str | None, str]] = []
                for b in node.bases:
                    if isinstance(b, ast.Name):
                        base_specs.append(("name", None, b.id))
                    elif isinstance(b, ast.Attribute):
                        base_specs.append(("attr", _attr_root_name(b.value), b.attr))
                if base_specs:
                    self.class_bases.append((node.name, base_specs))
                else:
                    self.module_unsafe_names.add(node.name)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if isinstance(item.optional_vars, ast.Name) and _is_tarfile_open_call(item.context_expr):
                        self.tarfile_vars.add(item.optional_vars.id)
                    elif item.optional_vars is not None:
                        for inner in ast.walk(item.optional_vars):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                self.module_unsafe_names.add(inner.id)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.AugAssign, ast.NamedExpr)):
                for inner in ast.walk(node.target):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        self.module_unsafe_names.add(inner.id)
            elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
                self.module_unsafe_names.add(node.name)
            elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
                self.module_unsafe_names.add(node.name)
            elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
                self.module_unsafe_names.add(node.rest)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute):
                        recv = tgt.value.id if isinstance(tgt.value, ast.Name) else None
                        self.monkeypatched_yaml_attrs.add((recv, tgt.attr))
                ruamel_state = _ruamel_yaml_ctor_safety(node.value, has_ruamel_import=self.has_ruamel_import)
                if ruamel_state is not None:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            if ruamel_state == "safe":
                                self.safe_ruamel_vars.add(tgt.id)
                            else:
                                self.unsafe_ruamel_vars.add(tgt.id)
                if _is_tarfile_open_call(node.value):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            self.tarfile_vars.add(tgt.id)
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Attribute):
                    recv = node.target.value.id if isinstance(node.target.value, ast.Name) else None
                    self.monkeypatched_yaml_attrs.add((recv, node.target.attr))
                ruamel_state = _ruamel_yaml_ctor_safety(node.value, has_ruamel_import=self.has_ruamel_import)
                if ruamel_state is not None and isinstance(node.target, ast.Name):
                    if ruamel_state == "safe":
                        self.safe_ruamel_vars.add(node.target.id)
                    else:
                        self.unsafe_ruamel_vars.add(node.target.id)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                recv = node.args[0].id if isinstance(node.args[0], ast.Name) else None
                self.monkeypatched_yaml_attrs.add((recv, node.args[1].value))
        self.safe_ruamel_vars -= self.unsafe_ruamel_vars

    def _collect_module_yaml_imports(self) -> None:
        explicit_pyyaml_aliases: set[str] = set()
        for mst in _collect_module_scope_stmts(self.tree.body):
            if isinstance(mst, (ast.Assign, ast.AnnAssign)):
                self.module_assign_nodes.append(mst)
            elif isinstance(mst, ast.ImportFrom):
                if mst.level == 0 and mst.module == "yaml":
                    for alias in mst.names:
                        if alias.name == "*":
                            self.yaml_direct_load_funcs["load"] = "load"
                            self.yaml_direct_load_funcs["unsafe_load"] = "unsafe_load"
                            continue
                        bound = alias.asname or alias.name
                        if alias.name in _BASE_SAFE_YAML_LOADERS:
                            self.safe_yaml_loaders.add(bound)
                        else:
                            self.module_unsafe_names.add(bound)
                        if alias.name in ("load", "unsafe_load"):
                            self.yaml_direct_load_funcs[bound] = alias.name
                elif mst.level == 0 and mst.module == "ruamel.yaml":
                    for alias in mst.names:
                        if alias.name == "*":
                            self.yaml_direct_load_funcs["load"] = "load"
                            self.yaml_direct_load_funcs["unsafe_load"] = "unsafe_load"
                            continue
                        bound = alias.asname or alias.name
                        self.module_unsafe_names.add(bound)
                        if alias.name in ("load", "unsafe_load"):
                            self.yaml_direct_load_funcs[bound] = alias.name
                elif mst.level == 0 and mst.module == "ruamel":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        self.module_unsafe_names.add(bound)
                        if alias.name == "yaml":
                            explicit_pyyaml_aliases.add(bound)
                else:
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name.endswith(("SafeLoader", "BaseLoader")):
                            self.safe_yaml_loaders.add(bound)
                        else:
                            self.module_unsafe_names.add(bound)
            elif isinstance(mst, ast.Import):
                for alias in mst.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    self.module_unsafe_names.add(bound)
                    if alias.name == "yaml" or (alias.name == "ruamel.yaml" and alias.asname):
                        explicit_pyyaml_aliases.add(bound)

        for fd in self.func_defs:
            fd_globals: set[str] = set()
            fd_pyyaml: set[str] = set()
            fd_direct: dict[str, str] = {}
            for sub in _iter_func_body_nodes(fd.body):
                if isinstance(sub, ast.Global):
                    fd_globals.update(sub.names)
                elif isinstance(sub, ast.Import):
                    for alias in sub.names:
                        if alias.name == "yaml" or (alias.name == "ruamel.yaml" and alias.asname):
                            fd_pyyaml.add(alias.asname or alias.name.split(".", 1)[0])
                elif isinstance(sub, ast.ImportFrom):
                    if sub.level == 0 and sub.module == "ruamel":
                        for alias in sub.names:
                            if alias.name == "yaml":
                                fd_pyyaml.add(alias.asname or alias.name)
                    elif sub.level == 0 and sub.module in ("yaml", "ruamel.yaml"):
                        for alias in sub.names:
                            if alias.name in ("load", "unsafe_load"):
                                fd_direct[alias.asname or alias.name] = alias.name
            explicit_pyyaml_aliases.update(fd_globals & fd_pyyaml)
            for bound, kind in fd_direct.items():
                if bound in fd_globals:
                    self.yaml_direct_load_funcs[bound] = kind

        for mst in _collect_module_scope_stmts(self.tree.body):
            if isinstance(mst, ast.Assign):
                for t in mst.targets:
                    for inner in ast.walk(t):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                            self.module_rebound_yaml_names.add(inner.id)
            elif isinstance(mst, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
                for inner in ast.walk(mst.target):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        self.module_rebound_yaml_names.add(inner.id)
            elif isinstance(mst, (ast.With, ast.AsyncWith)):
                for item in mst.items:
                    if item.optional_vars is not None:
                        for inner in ast.walk(item.optional_vars):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                self.module_rebound_yaml_names.add(inner.id)
            elif isinstance(mst, _TRY_TYPES):
                for h in mst.handlers:
                    if h.name:
                        self.module_rebound_yaml_names.add(h.name)
        for st in self.tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.module_rebound_yaml_names.add(st.name)
        for fd in self.func_defs:
            for sub in _iter_func_body_nodes(fd.body):
                if isinstance(sub, ast.Global):
                    self.module_rebound_yaml_names.update(sub.names)
        for mst in _collect_module_scope_stmts(self.tree.body):
            for inner in ast.walk(mst):
                if isinstance(inner, ast.NamedExpr) and isinstance(inner.target, ast.Name):
                    self.module_rebound_yaml_names.add(inner.target.id)
                elif hasattr(ast, "MatchAs") and isinstance(inner, ast.MatchAs) and inner.name:
                    self.module_rebound_yaml_names.add(inner.name)
                elif hasattr(ast, "MatchStar") and isinstance(inner, ast.MatchStar) and inner.name:
                    self.module_rebound_yaml_names.add(inner.name)
                elif hasattr(ast, "MatchMapping") and isinstance(inner, ast.MatchMapping) and inner.rest:
                    self.module_rebound_yaml_names.add(inner.rest)

        has_any_pyyaml_or_ruamel_import = self.has_ruamel_import or bool(explicit_pyyaml_aliases)
        for node_imp in ast.walk(self.tree):
            if isinstance(node_imp, ast.Import):
                for alias in node_imp.names:
                    if alias.name == "yaml" or alias.name.startswith(("yaml.", "ruamel.")):
                        has_any_pyyaml_or_ruamel_import = True
            elif isinstance(node_imp, ast.ImportFrom):
                if any(alias.name == "*" for alias in node_imp.names):
                    self.has_any_module_wildcard_import = True
                if node_imp.level == 0 and (
                    node_imp.module in ("yaml", "ruamel", "ruamel.yaml")
                    or (node_imp.module or "").startswith(("yaml.", "ruamel."))
                ):
                    has_any_pyyaml_or_ruamel_import = True

        module_uncond_non_pyyaml: set[str] = set()
        if not self.has_any_module_wildcard_import:
            for st in self.tree.body:
                if isinstance(st, ast.ImportFrom) and _is_non_pyyaml_import_from(st):
                    for alias in st.names:
                        bound = alias.asname or alias.name
                        if bound not in self.module_rebound_yaml_names:
                            module_uncond_non_pyyaml.add(bound)
                elif isinstance(st, ast.Import):
                    for alias in st.names:
                        if alias.name != "yaml" and not alias.name.startswith(("yaml.", "ruamel.")):
                            bound = alias.asname or alias.name.split(".", 1)[0]
                            if bound not in self.module_rebound_yaml_names:
                                module_uncond_non_pyyaml.add(bound)

        yaml_top_ctor_safe = self._is_sole_non_pyyaml_ctor_binding(
            has_any_pyyaml_or_ruamel_import, module_uncond_non_pyyaml
        )
        self.yaml_module_aliases = set(explicit_pyyaml_aliases)
        if "yaml" not in module_uncond_non_pyyaml and not yaml_top_ctor_safe:
            self.yaml_module_aliases.add("yaml")

    def _is_sole_non_pyyaml_ctor_binding(
        self, has_any_pyyaml_or_ruamel_import: bool, module_uncond_non_pyyaml: set[str]
    ) -> bool:
        if (
            has_any_pyyaml_or_ruamel_import
            or self.has_any_module_wildcard_import
            or ("yaml", "load") in self.monkeypatched_yaml_attrs
            or (None, "load") in self.monkeypatched_yaml_attrs
        ):
            return False
        top_yaml_ctor_nodes: list[ast.stmt] = []
        for st in self.tree.body:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == "yaml"
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id in module_uncond_non_pyyaml
            ):
                top_yaml_ctor_nodes.append(st)
            elif (
                isinstance(st, ast.AnnAssign)
                and isinstance(st.target, ast.Name)
                and st.target.id == "yaml"
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id in module_uncond_non_pyyaml
            ):
                top_yaml_ctor_nodes.append(st)
        if len(top_yaml_ctor_nodes) != 1:
            return False
        sole_ctor_node = top_yaml_ctor_nodes[0]
        for mst in _collect_module_scope_stmts(self.tree.body):
            if mst is sole_ctor_node:
                continue
            for inner in ast.walk(mst):
                if isinstance(inner, ast.Name) and inner.id == "yaml" and isinstance(inner.ctx, (ast.Store, ast.Del)):
                    return False
                if isinstance(inner, ast.Import):
                    if any((a.asname or a.name.split(".", 1)[0]) == "yaml" for a in inner.names):
                        return False
                elif isinstance(inner, ast.ImportFrom):
                    if any((a.asname or a.name) == "yaml" for a in inner.names):
                        return False
                elif isinstance(inner, ast.ExceptHandler) and inner.name == "yaml":
                    return False
                elif hasattr(ast, "MatchAs") and isinstance(inner, ast.MatchAs) and inner.name == "yaml":
                    return False
                elif hasattr(ast, "MatchStar") and isinstance(inner, ast.MatchStar) and inner.name == "yaml":
                    return False
                elif hasattr(ast, "MatchMapping") and isinstance(inner, ast.MatchMapping) and inner.rest == "yaml":
                    return False
        for st in self.tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and st.name == "yaml":
                return False
        for fd in self.func_defs:
            fd_params = {
                a.arg
                for a in (
                    fd.args.posonlyargs
                    + fd.args.args
                    + fd.args.kwonlyargs
                    + ([fd.args.vararg] if fd.args.vararg else [])
                    + ([fd.args.kwarg] if fd.args.kwarg else [])
                )
            }
            if "yaml" in fd_params:
                return False
            for sub in _iter_func_body_nodes(fd.body):
                if isinstance(sub, ast.Global) and "yaml" in sub.names:
                    return False
                if isinstance(sub, ast.Name) and sub.id == "yaml" and isinstance(sub.ctx, (ast.Store, ast.Del)):
                    return False
        return True

    def _record_stdlib_binding(self, bound: str, role: tuple[str, ...]) -> None:
        prev = self.stdlib_cb_bound_roles.get(bound)
        if prev is not None and prev != role:
            self.stdlib_cb_rebound_names.add(bound)
        else:
            self.stdlib_cb_bound_roles[bound] = role

    def _collect_module_block_def_names(self, stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.stdlib_cb_rebound_names.add(st.name)
            elif isinstance(st, ast.If):
                self._collect_module_block_def_names(st.body)
                self._collect_module_block_def_names(st.orelse)
            elif isinstance(st, _TRY_TYPES):
                self._collect_module_block_def_names(st.body)
                for h in st.handlers:
                    self._collect_module_block_def_names(h.body)
                self._collect_module_block_def_names(st.orelse)
                self._collect_module_block_def_names(st.finalbody)
            elif isinstance(st, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                self._collect_module_block_def_names(st.body)
                orelse = getattr(st, "orelse", None)
                if orelse:
                    self._collect_module_block_def_names(orelse)
            elif hasattr(st, "cases"):
                for mc in getattr(st, "cases", []):
                    self._collect_module_block_def_names(mc.body)

    def _collect_stdlib_bindings(self) -> None:
        self.stdlib_cb_rebound_names = set(self.module_rebound_yaml_names)
        self._collect_module_block_def_names(self.tree.body)
        self.stdlib_cb_mutated_attrs = {attr for _, attr in self.monkeypatched_yaml_attrs}

        for mst in _collect_module_scope_stmts(self.tree.body):
            if isinstance(mst, ast.Import):
                for alias in mst.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if alias.name == "logging":
                        self._record_stdlib_binding(bound, ("mod", "logging"))
                        self.logging_mod_aliases.add(bound)
                    elif alias.name == "logging.handlers":
                        if alias.asname:
                            self._record_stdlib_binding(alias.asname, ("mod", "logging.handlers"))
                            self.logging_handlers_aliases.add(alias.asname)
                        else:
                            self._record_stdlib_binding("logging", ("mod", "logging"))
                            self.logging_mod_aliases.add("logging")
                    elif alias.name.startswith("logging.") and not alias.asname:
                        self._record_stdlib_binding("logging", ("mod", "logging"))
                        self.logging_mod_aliases.add("logging")
                    elif alias.name == "socketserver":
                        self._record_stdlib_binding(bound, ("mod", "socketserver"))
                        self.socketserver_mod_aliases.add(bound)
                    elif alias.name == "http.server":
                        if alias.asname:
                            self._record_stdlib_binding(alias.asname, ("mod", "http.server"))
                            self.http_server_aliases.add(alias.asname)
                        else:
                            self._record_stdlib_binding("http", ("pkg", "http"))
                            self.http_pkg_aliases.add("http")
                    elif (alias.name == "http" or alias.name.startswith("http.")) and not alias.asname:
                        self._record_stdlib_binding("http", ("pkg", "http"))
                        self.http_pkg_aliases.add("http")
                    elif alias.name == "wsgiref.simple_server":
                        if alias.asname:
                            self._record_stdlib_binding(alias.asname, ("mod", "wsgiref.simple_server"))
                            self.wsgiref_simple_aliases.add(alias.asname)
                        else:
                            self._record_stdlib_binding("wsgiref", ("pkg", "wsgiref"))
                            self.wsgiref_pkg_aliases.add("wsgiref")
                    elif (alias.name == "wsgiref" or alias.name.startswith("wsgiref.")) and not alias.asname:
                        self._record_stdlib_binding("wsgiref", ("pkg", "wsgiref"))
                        self.wsgiref_pkg_aliases.add("wsgiref")
                    elif alias.name == "sys":
                        self._record_stdlib_binding(bound, ("mod", "sys"))
                        self.sys_mod_aliases.add(bound)
                    else:
                        self.stdlib_cb_rebound_names.add(bound)
            elif isinstance(mst, ast.ImportFrom):
                if any(alias.name == "*" for alias in mst.names):
                    self.has_module_wildcard_import = True
                elif mst.level == 0 and mst.module == "logging":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name == "handlers":
                            self._record_stdlib_binding(bound, ("mod", "logging.handlers"))
                            self.logging_handlers_aliases.add(bound)
                        elif alias.name in _STDLIB_LOGGING_HANDLERS:
                            self._record_stdlib_binding(bound, ("cls", "logging", alias.name))
                            self.logging_handler_classes[bound] = alias.name
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "logging.handlers":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name in _STDLIB_LOGGING_HANDLERS:
                            self._record_stdlib_binding(bound, ("cls", "logging.handlers", alias.name))
                            self.logging_handler_classes[bound] = alias.name
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "socketserver":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name in _STDLIB_SOCKETSERVER_CLASSES:
                            self._record_stdlib_binding(bound, ("cls", "socketserver", alias.name))
                            self.stdlib_server_classes[bound] = ("socketserver", alias.name)
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "http":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name == "server":
                            self._record_stdlib_binding(bound, ("mod", "http.server"))
                            self.http_server_aliases.add(bound)
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "http.server":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name in _STDLIB_HTTP_SERVER_CLASSES:
                            self._record_stdlib_binding(bound, ("cls", "http.server", alias.name))
                            self.stdlib_server_classes[bound] = ("http.server", alias.name)
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "wsgiref":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name == "simple_server":
                            self._record_stdlib_binding(bound, ("mod", "wsgiref.simple_server"))
                            self.wsgiref_simple_aliases.add(bound)
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "wsgiref.simple_server":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name in _STDLIB_WSGI_SERVER_CLASSES:
                            self._record_stdlib_binding(bound, ("cls", "wsgiref.simple_server", alias.name))
                            self.stdlib_server_classes[bound] = ("wsgiref.simple_server", alias.name)
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                elif mst.level == 0 and mst.module == "sys":
                    for alias in mst.names:
                        bound = alias.asname or alias.name
                        if alias.name == "exc_info":
                            self._record_stdlib_binding(bound, ("fn", "sys", "exc_info"))
                            self.sys_exc_info_aliases.add(bound)
                        elif alias.name == "exception":
                            self._record_stdlib_binding(bound, ("fn", "sys", "exception"))
                            self.sys_exception_aliases.add(bound)
                        else:
                            self.stdlib_cb_rebound_names.add(bound)
                else:
                    for alias in mst.names:
                        self.stdlib_cb_rebound_names.add(alias.asname or alias.name)
            elif isinstance(mst, ast.Delete):
                for dt in mst.targets:
                    for inner in ast.walk(dt):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Del):
                            self.stdlib_cb_rebound_names.add(inner.id)
                        elif isinstance(inner, ast.Attribute) and isinstance(inner.ctx, ast.Del):
                            self.stdlib_cb_mutated_attrs.add(inner.attr)

        for scope_node in ast.walk(self.tree):
            if isinstance(scope_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                g_names: set[str] = set()
                for sub_g in _iter_func_body_nodes(scope_node.body):
                    if isinstance(sub_g, ast.Global):
                        g_names.update(sub_g.names)
                if g_names:
                    for sub_g in _iter_func_body_nodes(scope_node.body):
                        if isinstance(sub_g, ast.Name) and isinstance(sub_g.ctx, (ast.Store, ast.Del)) and sub_g.id in g_names:
                            self.stdlib_cb_rebound_names.add(sub_g.id)
                        elif isinstance(sub_g, (ast.Import, ast.ImportFrom)):
                            for al_g in sub_g.names:
                                b_g = al_g.asname or al_g.name.split(".", 1)[0]
                                if b_g in g_names:
                                    self.stdlib_cb_rebound_names.add(b_g)
                        elif isinstance(sub_g, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub_g.name in g_names:
                            self.stdlib_cb_rebound_names.add(sub_g.name)
                        elif isinstance(sub_g, ast.ExceptHandler) and sub_g.name in g_names:
                            self.stdlib_cb_rebound_names.add(sub_g.name)
                        elif isinstance(sub_g, ast.AST):
                            for pat_attr in ("name", "rest"):
                                pv = getattr(sub_g, pat_attr, None)
                                if isinstance(pv, str) and pv in g_names and type(sub_g).__name__ in ("MatchAs", "MatchStar", "MatchMapping"):
                                    self.stdlib_cb_rebound_names.add(pv)
        for node_mut in ast.walk(self.tree):
            if isinstance(node_mut, ast.Attribute) and isinstance(node_mut.ctx, (ast.Store, ast.Del)):
                self.stdlib_cb_mutated_attrs.add(node_mut.attr)
            elif (
                isinstance(node_mut, ast.Call)
                and isinstance(node_mut.func, ast.Name)
                and node_mut.func.id in ("setattr", "delattr")
                and len(node_mut.args) >= 2
            ):
                if isinstance(node_mut.args[1], ast.Constant) and isinstance(node_mut.args[1].value, str):
                    self.stdlib_cb_mutated_attrs.add(node_mut.args[1].value)
                elif isinstance(node_mut.args[0], ast.Name):
                    self.stdlib_cb_rebound_names.add(node_mut.args[0].id)
                elif isinstance(node_mut.args[0], ast.Attribute):
                    self.stdlib_cb_mutated_attrs.add(node_mut.args[0].attr)

    def _is_stdlib_logging_handler_base(self, base: ast.expr) -> bool:
        if self.has_module_wildcard_import:
            return False
        if isinstance(base, ast.Name):
            orig_attr = self.logging_handler_classes.get(base.id)
            return (
                orig_attr is not None
                and base.id not in self.stdlib_cb_rebound_names
                and orig_attr not in self.stdlib_cb_mutated_attrs
            )
        if isinstance(base, ast.Attribute) and base.attr in _STDLIB_LOGGING_HANDLERS:
            if base.attr in self.stdlib_cb_mutated_attrs:
                return False
            val = base.value
            if isinstance(val, ast.Name):
                return (
                    val.id in (self.logging_mod_aliases | self.logging_handlers_aliases)
                    and val.id not in self.stdlib_cb_rebound_names
                )
            if (
                isinstance(val, ast.Attribute)
                and val.attr == "handlers"
                and "handlers" not in self.stdlib_cb_mutated_attrs
                and isinstance(val.value, ast.Name)
                and val.value.id in self.logging_mod_aliases
                and val.value.id not in self.stdlib_cb_rebound_names
            ):
                return True
        return False

    def _is_stdlib_socketserver_base(self, base: ast.expr) -> bool:
        if self.has_module_wildcard_import:
            return False
        if isinstance(base, ast.Name):
            spec = self.stdlib_server_classes.get(base.id)
            if spec is None or base.id in self.stdlib_cb_rebound_names:
                return False
            mod_name, orig_attr = spec
            if orig_attr in self.stdlib_cb_mutated_attrs:
                return False
            if mod_name == "http.server" and "server" in self.stdlib_cb_mutated_attrs:
                return False
            if mod_name == "wsgiref.simple_server" and "simple_server" in self.stdlib_cb_mutated_attrs:
                return False
            return True
        if isinstance(base, ast.Attribute):
            if base.attr in self.stdlib_cb_mutated_attrs:
                return False
            val = base.value
            if isinstance(val, ast.Name) and val.id not in self.stdlib_cb_rebound_names:
                if base.attr in _STDLIB_SOCKETSERVER_CLASSES and val.id in self.socketserver_mod_aliases:
                    return True
                if base.attr in _STDLIB_HTTP_SERVER_CLASSES and val.id in self.http_server_aliases:
                    return "server" not in self.stdlib_cb_mutated_attrs
                if base.attr in _STDLIB_WSGI_SERVER_CLASSES and val.id in self.wsgiref_simple_aliases:
                    return "simple_server" not in self.stdlib_cb_mutated_attrs
            elif isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
                if val.value.id in self.stdlib_cb_rebound_names:
                    return False
                if (
                    base.attr in _STDLIB_HTTP_SERVER_CLASSES
                    and val.attr == "server"
                    and "server" not in self.stdlib_cb_mutated_attrs
                    and val.value.id in self.http_pkg_aliases
                ):
                    return True
                if (
                    base.attr in _STDLIB_WSGI_SERVER_CLASSES
                    and val.attr == "simple_server"
                    and "simple_server" not in self.stdlib_cb_mutated_attrs
                    and val.value.id in self.wsgiref_pkg_aliases
                ):
                    return True
        return False

    def _collect_except_helpers_and_nullables(self) -> None:
        logging_handle_error_ids: set[int] = set()
        server_handle_error_ids: set[int] = set()
        for node_cls in self.tree.body:
            if not isinstance(node_cls, ast.ClassDef):
                continue
            if any(self._is_stdlib_logging_handler_base(b) for b in node_cls.bases):
                for cst in node_cls.body:
                    if (
                        isinstance(cst, ast.FunctionDef)
                        and cst.name == "handleError"
                        and not cst.decorator_list
                        and len(cst.args.posonlyargs) + len(cst.args.args) == 2
                    ):
                        logging_handle_error_ids.add(id(cst))
            if any(self._is_stdlib_socketserver_base(b) for b in node_cls.bases):
                for cst in node_cls.body:
                    if (
                        isinstance(cst, ast.FunctionDef)
                        and cst.name == "handle_error"
                        and not cst.decorator_list
                        and len(cst.args.posonlyargs) + len(cst.args.args) == 3
                    ):
                        server_handle_error_ids.add(id(cst))

        rmtree_error_callbacks: set[str] = set()
        call_site_lines_by_name: dict[str, set[int]] = {}
        handle_error_ref_lines: set[int] = set()
        server_handle_error_ref_lines: set[int] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute):
                if node.attr == "handleError":
                    handle_error_ref_lines.add(node.lineno)
                elif node.attr == "handle_error":
                    server_handle_error_ref_lines.add(node.lineno)
            elif isinstance(node, ast.Name):
                if node.id == "handleError":
                    handle_error_ref_lines.add(node.lineno)
                elif node.id == "handle_error":
                    server_handle_error_ref_lines.add(node.lineno)
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg in ("onerror", "onexc"):
                        if isinstance(kw.value, ast.Name):
                            rmtree_error_callbacks.add(kw.value.id)
                        elif isinstance(kw.value, ast.Attribute):
                            rmtree_error_callbacks.add(kw.value.attr)
                cname = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                )
                if cname:
                    call_site_lines_by_name.setdefault(cname, set()).add(node.lineno)

        except_ctx_lines: set[int] = set(self.except_lines)
        added_helper_ids: set[int] = set()
        all_handle_error_own_lines: set[int] = set()
        handle_error_own_lines_by_id: dict[int, set[int]] = {}
        all_server_handle_error_own_lines: set[int] = set()
        server_handle_error_own_lines_by_id: dict[int, set[int]] = {}
        for fdef in self.func_defs:
            if id(fdef) in logging_handle_error_ids:
                own_lns = {ln for sub in _iter_func_body_nodes(fdef.body) if (ln := getattr(sub, "lineno", None)) is not None}
                handle_error_own_lines_by_id[id(fdef)] = own_lns
                all_handle_error_own_lines.update(own_lns)
            if id(fdef) in server_handle_error_ids:
                own_lns = {ln for sub in _iter_func_body_nodes(fdef.body) if (ln := getattr(sub, "lineno", None)) is not None}
                server_handle_error_own_lines_by_id[id(fdef)] = own_lns
                all_server_handle_error_own_lines.update(own_lns)
        handle_error_external_lines = (
            call_site_lines_by_name.get("handleError", set()) | handle_error_ref_lines
        ) - all_handle_error_own_lines
        server_handle_error_external_lines = (
            call_site_lines_by_name.get("handle_error", set()) | server_handle_error_ref_lines
        ) - all_server_handle_error_own_lines
        for fdef in self.func_defs:
            arg_names = {a.arg for a in fdef.args.args + fdef.args.posonlyargs + fdef.args.kwonlyargs}
            is_logging_handle_error = id(fdef) in logging_handle_error_ids and handle_error_external_lines.issubset(except_ctx_lines)
            is_server_handle_error = id(fdef) in server_handle_error_ids and server_handle_error_external_lines.issubset(except_ctx_lines)
            if is_logging_handle_error:
                added_helper_ids.add(id(fdef))
                for ln in handle_error_own_lines_by_id[id(fdef)]:
                    self.except_helper_lines.add(ln)
                    except_ctx_lines.add(ln)
            elif is_server_handle_error:
                added_helper_ids.add(id(fdef))
                for ln in server_handle_error_own_lines_by_id[id(fdef)]:
                    self.except_helper_lines.add(ln)
                    except_ctx_lines.add(ln)
            elif "exc_info" in arg_names or fdef.name in rmtree_error_callbacks:
                added_helper_ids.add(id(fdef))
                for sub in ast.walk(fdef):
                    ln = getattr(sub, "lineno", None)
                    if ln is not None:
                        self.except_helper_lines.add(ln)
                        except_ctx_lines.add(ln)
        changed_exc = True
        while changed_exc:
            changed_exc = False
            for fdef in self.func_defs:
                if id(fdef) in added_helper_ids:
                    continue
                sites = call_site_lines_by_name.get(fdef.name)
                if sites and sites.issubset(except_ctx_lines):
                    added_helper_ids.add(id(fdef))
                    changed_exc = True
                    for sub in ast.walk(fdef):
                        ln = getattr(sub, "lineno", None)
                        if ln is not None:
                            self.except_helper_lines.add(ln)
                            except_ctx_lines.add(ln)

        for sub_n in ast.walk(self.tree):
            if isinstance(sub_n, ast.ImportFrom) and sub_n.level == 0 and sub_n.module in ("typing", "typing_extensions"):
                for al in sub_n.names:
                    if al.name in ("Optional", "Any", "Union"):
                        self.nullable_type_names.add(al.asname or al.name)
            elif isinstance(sub_n, ast.ImportFrom) and sub_n.level == 0 and sub_n.module == "types":
                for al in sub_n.names:
                    if al.name == "NoneType":
                        self.nullable_type_names.add(al.asname or al.name)
            elif isinstance(sub_n, ast.Assign):
                for tgt in sub_n.targets:
                    for inner in ast.walk(tgt):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                            self.nullable_type_names.add(inner.id)
                        elif isinstance(inner, ast.Attribute) and isinstance(inner.ctx, ast.Store):
                            self.nullable_type_names.add(inner.attr)
            elif isinstance(sub_n, ast.AnnAssign):
                if isinstance(sub_n.target, ast.Name):
                    self.nullable_type_names.add(sub_n.target.id)
                elif isinstance(sub_n.target, ast.Attribute):
                    self.nullable_type_names.add(sub_n.target.attr)
            elif isinstance(sub_n, ast.NamedExpr) and isinstance(sub_n.target, ast.Name):
                self.nullable_type_names.add(sub_n.target.id)
            elif (
                isinstance(sub_n, ast.Call)
                and isinstance(sub_n.func, ast.Name)
                and sub_n.func.id == "setattr"
                and len(sub_n.args) >= 2
                and isinstance(sub_n.args[1], ast.Constant)
                and isinstance(sub_n.args[1].value, str)
            ):
                self.nullable_type_names.add(sub_n.args[1].value)
            elif type(sub_n).__name__ == "TypeAlias":
                ta_name = getattr(sub_n, "name", None)
                if isinstance(ta_name, ast.Name):
                    self.nullable_type_names.add(ta_name.id)

    def _propagate_safe_yaml_loaders(self) -> None:
        for st in self.tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.module_func_def_names.add(st.name)

        global_mutated_names: set[str] = set()
        for fd in self.func_defs:
            for sub in _iter_func_body_nodes(fd.body):
                if isinstance(sub, ast.Global):
                    global_mutated_names.update(sub.names)

        def _is_safe_base(kind: str, root: str | None, bname: str, known_safe: set[str]) -> bool:
            if kind == "attr":
                if self._is_attr_monkeypatched(root, bname):
                    return False
                if root is not None and root in self.local_class_names:
                    return False
                return bname in _BASE_SAFE_YAML_LOADERS and (root is None or root in self.yaml_module_aliases)
            return bname in known_safe

        seed_safe = set(self.safe_yaml_loaders) - self.module_unsafe_names - global_mutated_names - self.module_func_def_names
        alias_safe: set[str] = set()
        subclass_safe: set[str] = set()
        unsafe_alias_names: set[str] = set(self.module_unsafe_names) | global_mutated_names | self.module_func_def_names
        max_fp_iters = max(8, len(self.module_assign_nodes) + len(self.class_bases) + 2)
        for _ in range(max_fp_iters):
            known = (seed_safe - unsafe_alias_names) | alias_safe | subclass_safe
            next_safe: set[str] = set()
            next_unsafe: set[str] = set(self.module_unsafe_names) | global_mutated_names | self.module_func_def_names
            for anode in self.module_assign_nodes:
                if isinstance(anode, ast.Assign):
                    if all(isinstance(t, ast.Name) for t in anode.targets) and self.is_safe_loader_value(anode.value, known):
                        for tgt in anode.targets:
                            if isinstance(tgt, ast.Name):
                                next_safe.add(tgt.id)
                    else:
                        for tgt in anode.targets:
                            for inner in ast.walk(tgt):
                                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                    next_unsafe.add(inner.id)
                elif isinstance(anode, ast.AnnAssign):
                    if (
                        isinstance(anode.target, ast.Name)
                        and anode.value is not None
                        and self.is_safe_loader_value(anode.value, known)
                    ):
                        next_safe.add(anode.target.id)
                    elif anode.value is not None:
                        for inner in ast.walk(anode.target):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                next_unsafe.add(inner.id)
            next_safe -= next_unsafe
            known_for_classes = (seed_safe - next_unsafe) | next_safe | subclass_safe
            next_sub: set[str] = set()
            for cname, bspecs in self.class_bases:
                if any(_is_safe_base(k, rt, bn, known_for_classes) for k, rt, bn in bspecs):
                    next_sub.add(cname)
                else:
                    next_unsafe.add(cname)
            next_sub -= next_unsafe
            if next_safe == alias_safe and next_sub == subclass_safe and next_unsafe == unsafe_alias_names:
                break
            alias_safe = next_safe
            subclass_safe = next_sub
            unsafe_alias_names = next_unsafe

        unsafe_top_level_funcs: set[str] = set(self.module_unsafe_names) | global_mutated_names
        self.module_unsafe_names.update(unsafe_alias_names)
        self.safe_yaml_loaders = (seed_safe - self.module_unsafe_names) | alias_safe | subclass_safe

        for anode in self.module_assign_nodes:
            targets = anode.targets if isinstance(anode, ast.Assign) else [anode.target]
            for tgt in targets:
                for inner in ast.walk(tgt):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        unsafe_top_level_funcs.add(inner.id)
        self.rebound_top_level_names = set(unsafe_top_level_funcs) | self.safe_yaml_loaders
        top_level_fdef_ids: set[int] = set()
        for stmt in self.tree.body:
            if isinstance(stmt, ast.FunctionDef):
                top_level_fdef_ids.add(id(stmt))
                if self._func_returns_only_safe_yaml_loader(stmt):
                    self.safe_yaml_loader_funcs.add(stmt.name)
                else:
                    unsafe_top_level_funcs.add(stmt.name)
            elif isinstance(stmt, ast.AsyncFunctionDef):
                top_level_fdef_ids.add(id(stmt))
                unsafe_top_level_funcs.add(stmt.name)
                self.rebound_top_level_names.add(stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                unsafe_top_level_funcs.add(stmt.name)
                self.rebound_top_level_names.add(stmt.name)
        for fd in self.func_defs:
            if id(fd) not in top_level_fdef_ids:
                unsafe_top_level_funcs.add(fd.name)
                self.rebound_top_level_names.add(fd.name)
        self.safe_yaml_loader_funcs -= unsafe_top_level_funcs

    def _collect_unreachable_bare_raises(self) -> None:
        always_raising_top_funcs: set[str] = set()
        top_func_def_counts: dict[str, int] = {}
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_func_def_counts[stmt.name] = top_func_def_counts.get(stmt.name, 0) + 1
        for stmt in self.tree.body:
            if (
                isinstance(stmt, ast.FunctionDef)
                and not stmt.decorator_list
                and top_func_def_counts.get(stmt.name) == 1
                and stmt.name not in self.rebound_top_level_names
                and not _contains_yield_in_frame(stmt)
                and _always_raises(stmt.body)
            ):
                always_raising_top_funcs.add(stmt.name)

        shadowed_builtin_decs: set[str] = set()
        for n_any in ast.walk(self.tree):
            if isinstance(n_any, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if n_any.name in ("staticmethod", "classmethod"):
                    shadowed_builtin_decs.add(n_any.name)
                if isinstance(n_any, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for a in n_any.args.posonlyargs + n_any.args.args + n_any.args.kwonlyargs:
                        if a.arg in ("staticmethod", "classmethod"):
                            shadowed_builtin_decs.add(a.arg)
            elif isinstance(n_any, ast.Name) and isinstance(n_any.ctx, ast.Store) and n_any.id in ("staticmethod", "classmethod"):
                shadowed_builtin_decs.add(n_any.id)
            elif isinstance(n_any, ast.ExceptHandler) and n_any.name in ("staticmethod", "classmethod"):
                shadowed_builtin_decs.add(n_any.name)
            elif hasattr(ast, "MatchAs") and isinstance(n_any, ast.MatchAs) and n_any.name in ("staticmethod", "classmethod"):
                shadowed_builtin_decs.add(n_any.name)
            elif hasattr(ast, "MatchStar") and isinstance(n_any, ast.MatchStar) and n_any.name in ("staticmethod", "classmethod"):
                shadowed_builtin_decs.add(n_any.name)
            elif hasattr(ast, "MatchMapping") and isinstance(n_any, ast.MatchMapping) and n_any.rest in ("staticmethod", "classmethod"):
                shadowed_builtin_decs.add(n_any.rest)
            elif isinstance(n_any, (ast.Import, ast.ImportFrom)):
                for alias in n_any.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if bound in ("staticmethod", "classmethod"):
                        shadowed_builtin_decs.add(bound)

        non_raising_class_method_names: set[str] = set()
        mutated_attr_names: set[str] = {attr for _, attr in self.monkeypatched_yaml_attrs}
        cls_candidate_methods: dict[int, set[str]] = {}
        for node_cls in ast.walk(self.tree):
            if isinstance(node_cls, ast.ClassDef):
                m_counts: dict[str, int] = {}
                cls_assigned: set[str] = set()
                for st, is_direct in _collect_cls_body_stmts(node_cls.body, direct=True):
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_counts[st.name] = m_counts.get(st.name, 0) + 1
                        if not is_direct:
                            non_raising_class_method_names.add(st.name)
                    elif isinstance(st, ast.ClassDef):
                        cls_assigned.add(st.name)
                    elif isinstance(st, ast.Assign):
                        for t in st.targets:
                            for inner in ast.walk(t):
                                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                    cls_assigned.add(inner.id)
                    elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                        for inner in ast.walk(st.target):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                cls_assigned.add(inner.id)
                    elif isinstance(st, (ast.Import, ast.ImportFrom)):
                        for alias in st.names:
                            cls_assigned.add(alias.asname or alias.name.split(".", 1)[0])
                cand: set[str] = set()
                for st in node_cls.body:
                    if isinstance(st, ast.AsyncFunctionDef):
                        non_raising_class_method_names.add(st.name)
                    elif isinstance(st, ast.FunctionDef):
                        allowed_decs = all(
                            isinstance(d, ast.Name)
                            and d.id in ("staticmethod", "classmethod")
                            and d.id not in shadowed_builtin_decs
                            for d in st.decorator_list
                        )
                        if (
                            allowed_decs
                            and not _contains_yield_in_frame(st)
                            and m_counts.get(st.name) == 1
                            and st.name not in cls_assigned
                            and st.name not in mutated_attr_names
                            and _always_raises(st.body)
                        ):
                            cand.add(st.name)
                        else:
                            non_raising_class_method_names.add(st.name)
                non_raising_class_method_names.update(cls_assigned)
                cls_candidate_methods[id(node_cls)] = cand
        cls_always_raising_methods: dict[int, set[str]] = {
            cid: names - non_raising_class_method_names for cid, names in cls_candidate_methods.items()
        }

        def _walk_stmts(
            stmts: list[ast.stmt],
            local_bound: set[str],
            reassigned: set[str],
            enclosing_cls: ast.ClassDef | None,
            first_param: str | None,
        ) -> None:
            cls_methods = cls_always_raising_methods.get(id(enclosing_cls), set()) if enclosing_cls is not None else set()
            for idx, st in enumerate(stmts):
                if (
                    isinstance(st, ast.Raise)
                    and st.exc is None
                    and idx > 0
                    and isinstance(stmts[idx - 1], ast.Expr)
                    and isinstance(stmts[idx - 1].value, ast.Call)
                ):
                    call_fn = stmts[idx - 1].value.func
                    if (
                        isinstance(call_fn, ast.Name)
                        and call_fn.id in always_raising_top_funcs
                        and call_fn.id not in local_bound
                    ):
                        self.unreachable_bare_raise_lines.add(st.lineno)
                    elif (
                        enclosing_cls is not None
                        and isinstance(call_fn, ast.Attribute)
                        and isinstance(call_fn.value, ast.Name)
                        and call_fn.attr in cls_methods
                    ):
                        recv = call_fn.value.id
                        if (first_param is not None and recv == first_param and first_param not in reassigned) or (
                            recv == enclosing_cls.name and recv not in local_bound
                        ):
                            self.unreachable_bare_raise_lines.add(st.lineno)
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_bound, fn_reassigned = _collect_local_bound_and_reassigned(st)
                    _walk_stmts(st.body, local_bound | fn_bound, fn_reassigned, None, None)
                elif isinstance(st, ast.ClassDef):
                    for cst in st.body:
                        if isinstance(cst, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            fn_bound, fn_reassigned = _collect_local_bound_and_reassigned(cst)
                            pos_args = cst.args.posonlyargs + cst.args.args
                            is_static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in cst.decorator_list)
                            f_param = None if is_static else (pos_args[0].arg if pos_args else None)
                            _walk_stmts(cst.body, local_bound | fn_bound, fn_reassigned, st, f_param)
                        else:
                            _walk_stmts([cst], local_bound, set(), st, None)
                elif isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    _walk_stmts(st.body, local_bound, reassigned, enclosing_cls, first_param)
                    if st.orelse:
                        _walk_stmts(st.orelse, local_bound, reassigned, enclosing_cls, first_param)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    _walk_stmts(st.body, local_bound, reassigned, enclosing_cls, first_param)
                elif isinstance(st, _TRY_TYPES):
                    _walk_stmts(st.body, local_bound, reassigned, enclosing_cls, first_param)
                    for h in st.handlers:
                        _walk_stmts(h.body, local_bound, reassigned, enclosing_cls, first_param)
                    if st.orelse:
                        _walk_stmts(st.orelse, local_bound, reassigned, enclosing_cls, first_param)
                    if st.finalbody:
                        _walk_stmts(st.finalbody, local_bound, reassigned, enclosing_cls, first_param)
                elif hasattr(st, "cases"):
                    for mc in getattr(st, "cases", []):
                        _walk_stmts(mc.body, local_bound, reassigned, enclosing_cls, first_param)

        _walk_stmts(self.tree.body, set(), set(), None, None)

    def _walk_func_outer_exprs(
        self,
        fdef: ast.FunctionDef | ast.AsyncFunctionDef,
        cur_safe: set[str],
        cur_unsafe: set[str],
        cur_yaml_aliases: set[str],
        cur_yaml_direct: dict[str, str],
        method_enclosing: tuple[set[str], set[str], set[str], dict[str, str]] | None,
    ) -> None:
        for expr in fdef.decorator_list:
            self._walk_scope_for_calls(expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
        for expr in fdef.args.defaults:
            self._walk_scope_for_calls(expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
        for expr in fdef.args.kw_defaults:
            if expr is not None:
                self._walk_scope_for_calls(expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
        if fdef.returns is not None:
            self._walk_scope_for_calls(fdef.returns, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
        for a in fdef.args.posonlyargs + fdef.args.args + fdef.args.kwonlyargs:
            if a.annotation is not None:
                self._walk_scope_for_calls(
                    a.annotation, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing
                )
        if fdef.args.vararg and fdef.args.vararg.annotation is not None:
            self._walk_scope_for_calls(
                fdef.args.vararg.annotation, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing
            )
        if fdef.args.kwarg and fdef.args.kwarg.annotation is not None:
            self._walk_scope_for_calls(
                fdef.args.kwarg.annotation, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing
            )

    def _walk_scope_for_calls(
        self,
        node_cur: ast.AST,
        cur_safe: set[str],
        cur_unsafe: set[str],
        cur_yaml_aliases: set[str],
        cur_yaml_direct: dict[str, str],
        method_enclosing: tuple[set[str], set[str], set[str], dict[str, str]] | None = None,
        cur_comp_bound: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        if isinstance(node_cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._walk_func_outer_exprs(node_cur, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
            if method_enclosing is not None:
                body_safe, body_unsafe, body_yaml_aliases, body_yaml_direct = method_enclosing
            else:
                body_safe, body_unsafe, body_yaml_aliases, body_yaml_direct = (
                    cur_safe,
                    cur_unsafe,
                    cur_yaml_aliases,
                    cur_yaml_direct,
                )

            loc_glob_nonloc: set[str] = set()
            loc_rebound_names: set[str] = set()
            loc_pyyaml_aliases: set[str] = set()
            loc_pyyaml_direct: dict[str, str] = {}
            for sub in _iter_func_body_nodes(node_cur.body, yield_nested_defs=True):
                if isinstance(sub, (ast.Global, ast.Nonlocal)):
                    loc_glob_nonloc.update(sub.names)
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    loc_rebound_names.add(sub.name)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        for inner in ast.walk(t):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                loc_rebound_names.add(inner.id)
                elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor)):
                    for inner in ast.walk(sub.target):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                            loc_rebound_names.add(inner.id)
                elif isinstance(sub, (ast.With, ast.AsyncWith)):
                    for item in sub.items:
                        if item.optional_vars is not None:
                            for inner in ast.walk(item.optional_vars):
                                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                    loc_rebound_names.add(inner.id)
                elif isinstance(sub, ast.ExceptHandler) and sub.name:
                    loc_rebound_names.add(sub.name)
                elif hasattr(ast, "MatchAs") and isinstance(sub, ast.MatchAs) and sub.name:
                    loc_rebound_names.add(sub.name)
                elif hasattr(ast, "MatchStar") and isinstance(sub, ast.MatchStar) and sub.name:
                    loc_rebound_names.add(sub.name)
                elif hasattr(ast, "MatchMapping") and isinstance(sub, ast.MatchMapping) and sub.rest:
                    loc_rebound_names.add(sub.rest)
                elif isinstance(sub, ast.Import):
                    for alias in sub.names:
                        if alias.name == "yaml" or (alias.name == "ruamel.yaml" and alias.asname):
                            loc_pyyaml_aliases.add(alias.asname or alias.name.split(".", 1)[0])
                elif isinstance(sub, ast.ImportFrom):
                    if sub.level == 0 and sub.module in ("yaml", "ruamel.yaml"):
                        for alias in sub.names:
                            if alias.name == "*":
                                loc_pyyaml_direct["load"] = "load"
                                loc_pyyaml_direct["unsafe_load"] = "unsafe_load"
                            elif alias.name in ("load", "unsafe_load"):
                                loc_pyyaml_direct[alias.asname or alias.name] = alias.name
                    elif sub.level == 0 and sub.module == "ruamel":
                        for alias in sub.names:
                            if alias.name == "yaml":
                                loc_pyyaml_aliases.add(alias.asname or alias.name)
            for nested_sub in ast.walk(node_cur):
                if nested_sub is node_cur:
                    continue
                if isinstance(nested_sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    n_nonloc: set[str] = set()
                    n_pyyaml_aliases: set[str] = set()
                    n_pyyaml_direct: dict[str, str] = {}
                    for nsub in _iter_func_body_nodes(nested_sub.body):
                        if isinstance(nsub, ast.Nonlocal):
                            n_nonloc.update(nsub.names)
                        elif isinstance(nsub, ast.Import):
                            for alias in nsub.names:
                                if alias.name == "yaml" or (alias.name == "ruamel.yaml" and alias.asname):
                                    n_pyyaml_aliases.add(alias.asname or alias.name.split(".", 1)[0])
                        elif isinstance(nsub, ast.ImportFrom):
                            if nsub.level == 0 and nsub.module in ("yaml", "ruamel.yaml"):
                                for alias in nsub.names:
                                    if alias.name in ("load", "unsafe_load"):
                                        n_pyyaml_direct[alias.asname or alias.name] = alias.name
                            elif nsub.level == 0 and nsub.module == "ruamel":
                                for alias in nsub.names:
                                    if alias.name == "yaml":
                                        n_pyyaml_aliases.add(alias.asname or alias.name)
                    loc_rebound_names.update(n_nonloc)
                    loc_pyyaml_aliases.update(n_nonloc & n_pyyaml_aliases)
                    for b_nm, b_kind in n_pyyaml_direct.items():
                        if b_nm in n_nonloc:
                            loc_pyyaml_direct[b_nm] = b_kind
            loc_uncond_non_pyyaml: set[str] = set()
            for st in node_cur.body:
                if isinstance(st, ast.ImportFrom) and _is_non_pyyaml_import_from(st):
                    for alias in st.names:
                        bound = alias.asname or alias.name
                        if bound not in loc_glob_nonloc and bound not in loc_rebound_names:
                            loc_uncond_non_pyyaml.add(bound)
                elif isinstance(st, ast.Import):
                    for alias in st.names:
                        if alias.name != "yaml" and not alias.name.startswith(("yaml.", "ruamel.")):
                            bound = alias.asname or alias.name.split(".", 1)[0]
                            if bound not in loc_glob_nonloc and bound not in loc_rebound_names:
                                loc_uncond_non_pyyaml.add(bound)
            child_yaml_aliases = (body_yaml_aliases - loc_uncond_non_pyyaml) | loc_pyyaml_aliases
            child_yaml_direct = {k: v for k, v in body_yaml_direct.items() if k not in loc_uncond_non_pyyaml}
            child_yaml_direct.update(loc_pyyaml_direct)

            loc_safe, loc_unsafe, _ = self._analyze_func_local_loaders(
                node_cur, body_safe, body_unsafe, yaml_aliases=child_yaml_aliases
            )
            child_safe = (body_safe - loc_unsafe) | loc_safe
            child_unsafe = (body_unsafe | loc_unsafe) - loc_safe
            for st in node_cur.body:
                self._walk_scope_for_calls(
                    st, child_safe, child_unsafe, child_yaml_aliases, child_yaml_direct, None, cur_comp_bound
                )
            return
        if isinstance(node_cur, ast.ClassDef):
            for expr in node_cur.decorator_list:
                self._walk_scope_for_calls(expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
            for expr in node_cur.bases:
                self._walk_scope_for_calls(expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
            for kw in node_cur.keywords:
                self._walk_scope_for_calls(
                    kw.value, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing
                )
            enclosing_for_methods = method_enclosing or (cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct)
            cls_unsafe: set[str] = set()
            cls_pyyaml_aliases: set[str] = set()
            cls_pyyaml_direct: dict[str, str] = {}
            for st, _ in _collect_cls_body_stmts(node_cur.body, direct=True):
                if isinstance(st, ast.Assign):
                    for t in st.targets:
                        for inner in ast.walk(t):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                cls_unsafe.add(inner.id)
                elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                    for inner in ast.walk(st.target):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                            cls_unsafe.add(inner.id)
                elif isinstance(st, ast.Import):
                    for alias in st.names:
                        if alias.name == "yaml" or (alias.name == "ruamel.yaml" and alias.asname):
                            cls_pyyaml_aliases.add(alias.asname or alias.name.split(".", 1)[0])
                elif isinstance(st, ast.ImportFrom):
                    if st.level == 0 and st.module in ("yaml", "ruamel.yaml"):
                        for alias in st.names:
                            if alias.name == "*":
                                cls_pyyaml_direct["load"] = "load"
                                cls_pyyaml_direct["unsafe_load"] = "unsafe_load"
                            elif alias.name in ("load", "unsafe_load"):
                                cls_pyyaml_direct[alias.asname or alias.name] = alias.name
                    elif st.level == 0 and st.module == "ruamel":
                        for alias in st.names:
                            if alias.name == "yaml":
                                cls_pyyaml_aliases.add(alias.asname or alias.name)
            cls_yaml_aliases = cur_yaml_aliases | cls_pyyaml_aliases
            cls_yaml_direct = {**cur_yaml_direct, **cls_pyyaml_direct}
            for st in node_cur.body:
                self._walk_scope_for_calls(
                    st,
                    cur_safe - cls_unsafe,
                    cur_unsafe | cls_unsafe,
                    cls_yaml_aliases,
                    cls_yaml_direct,
                    enclosing_for_methods,
                )
            return
        if isinstance(node_cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_unsafe: set[str] = set()
            for gen in node_cur.generators:
                for inner in ast.walk(gen.target):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        comp_unsafe.add(inner.id)
            comp_yaml_aliases = cur_yaml_aliases | ({"yaml"} & comp_unsafe)
            next_comp_bound = set(cur_comp_bound) | comp_unsafe
            for child in ast.iter_child_nodes(node_cur):
                self._walk_scope_for_calls(
                    child,
                    cur_safe - comp_unsafe,
                    cur_unsafe | comp_unsafe,
                    comp_yaml_aliases,
                    cur_yaml_direct,
                    method_enclosing,
                    next_comp_bound,
                )
            return
        if isinstance(node_cur, ast.Lambda):
            for expr in node_cur.args.defaults:
                self._walk_scope_for_calls(expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing)
            for expr in node_cur.args.kw_defaults:
                if expr is not None:
                    self._walk_scope_for_calls(
                        expr, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing
                    )
            lam_params = {a.arg for a in node_cur.args.posonlyargs + node_cur.args.args + node_cur.args.kwonlyargs}
            if node_cur.args.vararg is not None:
                lam_params.add(node_cur.args.vararg.arg)
            if node_cur.args.kwarg is not None:
                lam_params.add(node_cur.args.kwarg.arg)
            lam_base_safe, lam_base_unsafe, lam_base_aliases, lam_base_direct = (
                method_enclosing or (cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct)
            )
            self._walk_scope_for_calls(
                node_cur.body,
                lam_base_safe - lam_params,
                lam_base_unsafe | lam_params,
                lam_base_aliases,
                lam_base_direct,
                None,
                cur_comp_bound,
            )
            return
        if isinstance(node_cur, ast.Call):
            self.call_scope_safe[id(node_cur)] = cur_safe
            self.call_scope_unsafe[id(node_cur)] = cur_unsafe
            self.call_scope_yaml_aliases[id(node_cur)] = cur_yaml_aliases
            self.call_scope_yaml_direct[id(node_cur)] = cur_yaml_direct
            if cur_comp_bound:
                self.call_scope_comp_bound[id(node_cur)] = set(cur_comp_bound)
        for child in ast.iter_child_nodes(node_cur):
            self._walk_scope_for_calls(
                child, cur_safe, cur_unsafe, cur_yaml_aliases, cur_yaml_direct, method_enclosing, cur_comp_bound
            )

    def run_prescan(self) -> None:
        self._collect_ast_facts()
        self._collect_module_yaml_imports()
        self._collect_stdlib_bindings()
        self._collect_except_helpers_and_nullables()
        self.sys_guarded_bare_raise_lines = collect_sys_guarded_bare_raise_lines(
            self.tree,
            try_types=_TRY_TYPES,
            iter_func_body_nodes=_iter_func_body_nodes,
            has_module_wildcard_import=self.has_module_wildcard_import,
            nullable_type_names=self.nullable_type_names,
            stdlib_cb_mutated_attrs=self.stdlib_cb_mutated_attrs,
            stdlib_cb_rebound_names=self.stdlib_cb_rebound_names,
            sys_exc_info_aliases=self.sys_exc_info_aliases,
            sys_exception_aliases=self.sys_exception_aliases,
            sys_mod_aliases=self.sys_mod_aliases,
        )
        if _source_may_use_tarfile(self.src):
            tar_res = analyze_tarfile_scopes(self.tree, _TRY_TYPES)
            self.exact_tarfile_extract_call_ids = tar_res.exact_extract_call_ids
            self.exact_tarfile_extractall_call_ids = tar_res.exact_extractall_call_ids
            self.pep706_filtered_extract_call_ids = tar_res.pep706_filtered_extract_call_ids
        self._propagate_safe_yaml_loaders()
        self._collect_unreachable_bare_raises()
        self._walk_scope_for_calls(
            self.tree,
            self.safe_yaml_loaders,
            set(),
            self.yaml_module_aliases,
            self.yaml_direct_load_funcs,
        )

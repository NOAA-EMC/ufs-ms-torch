# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Save one compiled variant of a region, and load it in another process.

The route is ``torch._dynamo.aot_compile``: it takes the region's own backend and keeps its numerics. A saved variant
keeps Dynamo's guards on global values (a compaction rung, a policy switch, a constant), so ``guard_check`` tells which
variant a call fits. It also records what it was compiled from (``stale``): the checksums of the source lines Dynamo
inlined into it, and the plain values its guards read through the model's module globals. A variant whose sources
changed since is not used again.
"""
from __future__ import annotations

import contextlib
import copyreg
import functools
import hashlib
import importlib
import linecache
import pickle
import re
import time
import types
from collections.abc import Callable
from pathlib import Path

# The module global a guard reads from: G['__import_<module, "." as "_dot_">'].<name>..., or G['<name>']... of the
# region's own module.
_GLOBAL_ROOT = re.compile(r"^G\['(?:__import_(?P<alias>\w+?)'\]\.(?P<attr>\w+)|(?P<name>\w+)'\])")
_PLAIN = (bool, int, float, str, type(None))
# The module globals the kept guards of the variant being saved read, with their values while it compiles.
_compile_state: dict[str, object] | None = None
_compile_module: str | None = None
# What the global guards of the variant being saved read from the model's modules, kept or dropped: plain values by
# guard expression (as Dynamo writes it, over G), and the modules of expressions that cannot be evaluated again.
_compile_values: dict[str, object] | None = None
_compile_modules: set[str] | None = None
_GLOBAL_NAMES = re.compile(r"G\['(\w+)'\]")
_UNSET = object()


def _plain(value) -> bool:
    """A value made of Python scalars, strings and containers of them: saved by value, compared by value."""
    if isinstance(value, _PLAIN):
        return True
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    if isinstance(value, (tuple, list, frozenset, set)):
        return all(_plain(v) for v in value)
    return False


def value_text(value) -> str:
    """The text a plain value is recorded and compared by: ``repr``, with a set's members in sorted order (a string's
    hash, and so the order a set prints in, differs between processes)."""
    if isinstance(value, (set, frozenset)):
        return f"{type(value).__name__}({sorted(map(value_text, value))})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{value_text(k)}: {value_text(v)}" for k, v in value.items()) + "}"
    if type(value) in (tuple, list):
        return f"{type(value).__name__}({[value_text(v) for v in value]})"
    return repr(value)


def _global_root(name: str) -> tuple[str | None, str] | None:
    match = _GLOBAL_ROOT.match(name)
    if match is None:
        return None
    if match["alias"]:
        return match["alias"].replace("_dot_", "."), match["attr"]
    return _compile_module, match["name"]


def _note_global(name: str) -> None:
    root = _global_root(name)
    if root is None or _compile_state is None:
        return
    module, attr = root
    if module is None:
        return
    value = getattr(importlib.import_module(module), attr, _compile_state)
    if value is not _compile_state and _plain(value):
        _compile_state[f"{module}:{attr}"] = value


def _keep_global_values(entries):
    """Dynamo's default for a saved function drops every global guard; keep those on a global's value.
    Note each kept global guard's module global and value:
    Dynamo builds a loaded variant's guards from the values the loading process holds, so the loader sets these
    values while it loads (``load_variant``)."""
    from torch._dynamo.guards import CheckFunctionManager

    keep = [e.guard_type not in CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
            and (not e.is_global or e.guard_type in ("EQUALS_MATCH", "CONSTANT_MATCH")) for e in entries]
    for entry, kept in zip(entries, keep):
        if kept and entry.is_global:
            _note_global(entry.name)
        if entry.is_global and _compile_values is not None:
            _note_dependency(entry.name)
    return keep


class _Globals(dict):
    """``G`` of a guard expression: the region module's globals, and ``__import_<module>`` aliases."""

    def __init__(self, module: str):
        super().__init__()
        self.module = module

    def __missing__(self, key: str):
        if key.startswith("__import_"):
            return importlib.import_module(key.removeprefix("__import_").replace("_dot_", "."))
        return vars(importlib.import_module(self.module))[key]


def _guard_modules(expression: str, module: str) -> set[str]:
    return {name.removeprefix("__import_").replace("_dot_", ".") if name.startswith("__import_") else module
            for name in _GLOBAL_NAMES.findall(expression)}


def _guard_value(expression: str, module: str):
    """The value of a global guard expression in this process, or ``_UNSET``."""
    try:
        return eval(expression, {"G": _Globals(module), "dict": dict, "type": type, "len": len,  # noqa: S307
                                 "__builtins__": {}})
    except Exception:  # an expression this reader cannot evaluate: the caller falls back to module digests
        return _UNSET


def _note_dependency(name: str) -> None:
    """Note what a global guard of the variant being saved reads from the model's modules: a plain value by its
    expression, or the modules it names when it cannot be evaluated again. Code (functions, classes, modules) is
    covered by the inlined-source checksums and the region key; tensors and other objects are read live."""
    module = _compile_module
    if module is None:
        return
    roots = {m for m in _guard_modules(name, module) if _model_module(m)}
    if not roots:
        return
    value = _guard_value(name, module)
    if value is _UNSET:
        _compile_modules.update(roots)
    elif _plain(value):
        _compile_values[name] = value


def _model_module(name: str) -> bool:
    from mpas_pytorch.region_compile import _OWN_PACKAGES

    return name.split(".", 1)[0] in _OWN_PACKAGES


@functools.cache
def _module_lines(name: str) -> tuple[str, ...] | None:
    """The source lines of module ``name`` as this process reads them (None: no source)."""
    import inspect

    try:
        return tuple(inspect.getsource(importlib.import_module(name)).splitlines(keepends=True))
    except (ImportError, OSError, TypeError):
        return None


@functools.cache
def _definitions(module: str) -> dict[str, int | None]:
    """The first line (a decorator's included) of each function of ``module`` by qualified name; None for a name
    defined twice, whose lines alone say which one is meant."""
    import ast

    found: dict[str, int | None] = {}

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                    found[name] = None if name in found else first
                walk(child, name + ("." if isinstance(child, ast.ClassDef) else ".<locals>."))
            else:
                walk(child, prefix)

    walk(ast.parse("".join(_module_lines(module) or ())), "")
    return found


def _definition_at(module: str, first: int) -> str | None:
    return next((name for name, line in _definitions(module).items() if line == first), None)


def _module_digest(name: str) -> str | None:
    lines = _module_lines(name)
    return None if lines is None else hashlib.sha256("".join(lines).encode()).hexdigest()


def compiled_from(compiled) -> dict:
    """What a compiled variant was made from: its inlined source lines (module, first line, end line, checksum as
    Dynamo computes it, and the function's qualified name, None where the lines hold no named function) and what its
    guards read from the model's modules."""
    sources = sorted((s.module, s.firstlineno, s.lastlineno, s.checksum)
                     for s in compiled.source_info().inlined_sources)
    modules = {name: _module_digest(name) for name in sorted(_compile_modules or ())}
    values = {key: value_text(value) for key, value in sorted((_compile_values or {}).items())}
    # a guard expression is evaluated over the globals of the region's module (record["module"])
    return {"sources": [[*source, _definition_at(source[0], source[1])] for source in sources], "modules": modules,
            "values": values}


def stale(record: dict) -> str | None:
    """Why the variant of ``record`` (``save_variant``) no longer matches this process's source, or None: an inlined
    function whose text changed (an edit above it that only moves it does not count; a source without a name, or whose
    name was defined twice, must keep its place: a safe miss), a guarded value that differs now, or a module whose
    guarded globals could not be read back and whose content changed. A module without source counts as changed."""
    from torch._dynamo.package import _hash_source

    for module, first, end, checksum, *name in record.get("sources", ()):
        lines = _module_lines(module)
        if lines is not None and name and name[0] is not None:
            now = _definitions(module).get(name[0])
            if now is None:  # which text the name now means is not known from the lines
                return f"inlined source {module}:{name[0]} is gone or defined twice"
            first, end = now, now + end - first
        if lines is None or _hash_source("".join(lines[first - 1:end - 1])) != checksum:
            return f"inlined source {module}:{first}-{end} changed"
    for expression, value in record.get("values", {}).items():
        now = _guard_value(expression, record["module"])
        if now is _UNSET or value_text(now) != value:
            return f"value {expression} changed"
    for module, digest in record.get("modules", {}).items():
        if digest is None or _module_digest(module) != digest:
            return f"module {module} changed"
    return None


def state_path(path: Path) -> Path:
    return path.with_name(path.name + ".state")


@contextlib.contextmanager
def _module_state(state: dict[str, object]):
    """Set the module globals ``state`` names to its values for the block, then restore them."""
    missing = object()
    previous = []
    try:
        for key, value in state.items():
            module, attr = key.split(":")
            owner = importlib.import_module(module)
            previous.append((owner, attr, getattr(owner, attr, missing)))
            setattr(owner, attr, value)
        yield
    finally:
        for owner, attr, value in reversed(previous):
            if value is missing:
                delattr(owner, attr)
            else:
                setattr(owner, attr, value)


def _unwrapped(fn: Callable) -> Callable:
    while hasattr(fn, "func"):  # functools.partial
        fn = fn.func
    return fn


def _holds_tensor(value, depth: int = 0) -> bool:
    import dataclasses

    import torch

    if isinstance(value, torch.Tensor):
        return True
    if depth > 4:
        return False
    if isinstance(value, (dict, types.MappingProxyType)):
        return any(_holds_tensor(v, depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(v, depth + 1) for v in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_holds_tensor(getattr(value, f.name), depth + 1) for f in dataclasses.fields(value))
    return False


def closure_data(fn: Callable) -> dict[str, object]:
    """The payload ``fn`` carries rather than takes: the tensor-holding arguments bound by its ``functools.partial``
    wrappers (``partial:<depth>:<position or name>``) and closure cells (``closure:<name>``) of the function inside
    (a dycore region's mesh payload: indices, weights, masks, vertical coefficients). A saved variant keeps them as
    references (aot_compile's external data) and the loader binds the live region's under the same names: a variant
    computes with the running process's own payload, and its guards check it (``aot_compile`` would otherwise pickle the
    captured values, and another payload of the same shape would pass its guards)."""
    data, inner, depth = {}, fn, 0
    while isinstance(inner, functools.partial):
        for index, value in enumerate(inner.args):
            if _holds_tensor(value):
                data[f"partial:{depth}:{index}"] = value
        for name, value in inner.keywords.items():
            if _holds_tensor(value):
                data[f"partial:{depth}:{name}"] = value
        inner, depth = inner.func, depth + 1
    inner = _unwrapped(inner)
    code, cells = getattr(inner, "__code__", None), getattr(inner, "__closure__", None) or ()
    for name, cell in zip(code.co_freevars if code else (), cells):
        try:
            value = cell.cell_contents
        except ValueError:  # an empty cell
            continue
        if _holds_tensor(value):
            data[f"closure:{name}"] = value
    return data


def mappingproxy_from_dict(values: dict) -> types.MappingProxyType:
    """Rebuild a saved ``MappingProxyType`` (``mappingproxy`` is not importable by name, so pickle cannot name it)."""
    return types.MappingProxyType(values)


def _mappingproxy(proxy):
    return mappingproxy_from_dict, (dict(proxy),)


_MARK_PREFIXES = ("_dynamo_", "_has_dynamo_")


def rebuild_marked_tensor(rebuild: Callable, args: tuple, marks: dict):
    """A saved guard's example tensor with the Dynamo dimension marks it had when the variant compiled."""
    tensor = rebuild(*args)
    for name, value in marks.items():
        setattr(tensor, name, value)
    return tensor


@contextlib.contextmanager
def _keep_dimension_marks():
    """Keep each example tensor's Dynamo dimension marks (``maybe_mark_dynamic``) in the saved guards.

    Dynamo's guard-state pickler rebuilds a tensor from its metadata and drops its Python attributes (torch 2.15),
    so a loaded variant guards "no marks" and refuses every marked call (the radiation band regions')."""
    import torch
    from torch._dynamo.guards import GuardsStatePickler

    real = GuardsStatePickler.reducer_override

    def reducer_override(self, obj):
        reduced = real(self, obj)
        if isinstance(obj, torch.Tensor) and isinstance(reduced, tuple) and len(reduced) >= 2:
            marks = {name: value for name, value in getattr(obj, "__dict__", {}).items()
                     if name.startswith(_MARK_PREFIXES)}
            if marks:
                return (rebuild_marked_tensor, (reduced[0], reduced[1], marks), *reduced[2:])
        return reduced

    GuardsStatePickler.reducer_override = reducer_override
    try:
        yield
    finally:
        GuardsStatePickler.reducer_override = real


@contextlib.contextmanager
def _compile_empty_traces():
    """Make Dynamo compile a trace that runs no tensor operation, so aot_compile can save it.

    For such a frame Dynamo compiles no graph (torch 2.15: ``OutputGraph`` skips the compiler while ``count_calls``
    is 0 and the graph returns nothing), and aot_compile then fails with "backend_input must not be None".
    Counting at least one call makes
    Dynamo compile the empty graph; the saved variant keeps the trace's guards. A graph with calls counts as before."""
    from torch._dynamo import output_graph

    real = output_graph.count_calls
    output_graph.count_calls = lambda graph: max(1, real(graph))
    try:
        yield
    finally:
        output_graph.count_calls = real


def save_variant(fn: Callable, compile_kwargs: dict, args: tuple, kwargs: dict,
                 path: str | Path) -> tuple[Callable, dict]:
    """Compile ``fn`` as ``torch.compile(fn, **compile_kwargs)`` would for these arguments, and save it to ``path``.

    Returns the compiled function and its record: the sha256, the module that defines ``fn`` (the loader's global
    scope), the seconds, and what ``stale`` checks.
    """
    import torch

    inner = _unwrapped(fn)
    global _compile_state, _compile_module, _compile_modules, _compile_values
    start = time.perf_counter()
    _compile_state, _compile_module = {}, getattr(inner, "__module__", None)
    _compile_modules, _compile_values = set(), {}

    def aot_compile():
        # A new options dict each time: torch.compile pops guard_filter_fn out of the one it is given, so a retry
        # with the same dict would save Dynamo's default guards (an object's private _str among them).
        options = {**(compile_kwargs.get("options") or {}), "guard_filter_fn": _keep_global_values}
        return torch.compile(fn, **{**compile_kwargs, "fullgraph": True, "options": options}).aot_compile(
            (args, kwargs))

    try:
        with _keep_dimension_marks(), _compile_empty_traces():
            compiled = aot_compile()
    except torch._dynamo.exc.TensorifyScalarRestartAnalysis:
        # The trace made a Python float it could not turn into a tensor; torch.compile then traces again with that
        # float specialized, aot_compile does not (torch 2.15). Specialize floats and trace again, as it would.
        with torch._dynamo.config.patch(specialize_float=True), _keep_dimension_marks(), _compile_empty_traces():
            compiled = aot_compile()
    compile_seconds = time.perf_counter() - start
    made_from = compiled_from(compiled)
    state, _compile_state, _compile_module = _compile_state, None, None
    _compile_modules = _compile_values = None
    # Dycore plans keep static arguments in a MappingProxyType, which pickle refuses; it is rebuilt from a dict.
    copyreg.pickle(types.MappingProxyType, _mappingproxy)
    external = closure_data(fn)
    compiled.save_compiled_function(str(path), external_data=external)
    if state:
        state_path(Path(path)).write_bytes(pickle.dumps(state))
    data = Path(path).read_bytes()
    return compiled, {"sha256": hashlib.sha256(data).hexdigest(),
                      "module": getattr(inner, "__module__", None),
                      "compile_seconds": compile_seconds, **made_from}


@contextlib.contextmanager
def _source_lines_kept():
    """Torch records Python stacks while it loads a variant, and each record asks the file system whether the source
    files changed, which is slow on a parallel file system. The answers only choose the text of those stacks."""
    check, linecache.checkcache = linecache.checkcache, lambda filename=None: None
    try:
        yield
    finally:
        linecache.checkcache = check


def load_variant(path: str | Path, *, module: str | None, fn: Callable | None = None) -> Callable:
    """The variant saved at ``path``, bound to the global scope of ``module`` (the defining module of the region) and
    to the closure of ``fn``, the live region (``closure_data``; a variant saved with closure data needs it).

    Its guards are built while the module globals they read hold the values the variant compiled with (the
    ``.state`` file beside it), so they accept the calls it was compiled for whatever this process holds now."""
    import torch

    path = Path(path)
    state = pickle.loads(state_path(path).read_bytes()) if state_path(path).is_file() else {}
    with open(path, "rb") as f, _module_state(state), _source_lines_kept():
        return torch.compiler.load_compiled_function(
            f, f_globals=vars(importlib.import_module(module)) if module else None,
            external_data=closure_data(fn) if fn is not None else None)

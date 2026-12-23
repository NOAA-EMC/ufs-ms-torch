# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One entry point for compiling a region, so that a compile store can save and load it.

``compile_region(fn, key=..., **compile_kwargs)`` is ``torch.compile(fn, **compile_kwargs)`` unless a compiler is
installed (``install``): a compile store loads the variants it holds and saves the new ones
(``ufs_mpas_ccpp.compile.store``). ``region_key`` names a region the same way in every process of one code and
configuration: its stable description and a digest of the code it runs (``code_closure``), so another region's
addition or edit never moves its key, and its own edit makes it a new key. A region made again (another case's
payload in one process) has the same key: the stored variants of that key are bound to its own payload.
"""
from __future__ import annotations

import functools
import hashlib
from collections.abc import Callable
from typing import Any, TypeVar

import torch

_F = TypeVar("_F", bound=Callable[..., Any])

_compiler: Callable[[Callable, str, dict], Callable] | None = None


def region_key(stable: str, fn: Callable[..., Any]) -> str:
    """The store key of a region: ``stable@<digest of the code fn runs>`` (``code_digest``), the same each time the
    region is made."""
    return f"{stable}@{code_digest(fn)[:16]}"


def compile_region(fn: Callable, *, key: str, **compile_kwargs: Any) -> Callable:
    if _compiler is None:
        return torch.compile(fn, **compile_kwargs)
    return _compiler(fn, key, compile_kwargs)


def install(compiler: Callable[[Callable, str, dict], Callable] | None):
    """Install ``compiler`` (None: plain ``torch.compile``); return the previous one."""
    global _compiler
    previous, _compiler = _compiler, compiler
    return previous


def active() -> bool:
    """Whether a compile store is installed."""
    return _compiler is not None


# The model's packages: the dycore, the coupler and physics common code,
# and every ported scheme.
_OWN_PACKAGES = ("mpas_pytorch", "ufs_physics_common", "ufs_mpas_ccpp", "gfs_surface_layer_torch",
                 "noahmp_land_surface_torch", "rrtmgp_radiation_torch",
                 "sa_sas_deep_convection_torch", "sa_sas_shallow_convection_torch", "sa_tke_edmf_torch", "tempo_torch")
# Code a region reaches by name (through ``compile_policy``) that decides how long a compile takes, not what it makes:
# not in a key, so an edit of it leaves every stored region usable.
_COMPILE_TIME_ONLY = ("ufs_physics_common.compile_cost",)
_PLAIN_VALUES = (bool, int, float, complex, str, bytes, type(None))


def _owned(value: Any) -> bool:
    module = getattr(value, "__module__", None) or ""
    return module.split(".", 1)[0] in _OWN_PACKAGES and module not in _COMPILE_TIME_ONLY


def _plain(value: Any) -> bool:
    return isinstance(value, _PLAIN_VALUES) or (
        isinstance(value, tuple) and all(isinstance(item, _PLAIN_VALUES) for item in value))


@functools.cache
def _source(filename: str, obj: Any) -> str:
    """The source text of a class, or of a function by its code object. Many regions reach the same functions, and
    ``inspect`` tokenizes the text at each call. ``filename``: equal code objects of two files are two sources."""
    import inspect
    import linecache

    if inspect.isclass(obj):
        file = inspect.getsourcefile(obj)
        first = _class_lines(file).get(obj.__qualname__)
        if first is not None:
            return "".join(inspect.getblock(linecache.getlines(file)[first - 1:]))
    return inspect.getsource(obj)


@functools.cache
def _class_lines(file: str) -> dict[str, int | None]:
    """The first line (a decorator's included) of each class of ``file`` by qualified name; None for a name defined
    twice, which ``inspect`` settles. ``inspect.getsource`` parses the whole file again for each class (Python 3.12)."""
    import ast
    import linecache

    found: dict[str, int | None] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                name = prefix + child.name
                found[name] = None if name in found else min(
                    [child.lineno, *(d.lineno for d in child.decorator_list)])
                walk(child, name + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, prefix + child.name + ".<locals>.")
            else:
                walk(child, prefix)

    walk(ast.parse("".join(linecache.getlines(file))), "")
    return found


def code_closure(fn: Callable[..., Any]) -> dict[str, str]:
    """The source of ``fn`` and of every function and class of this repository's packages that it can reach by name
    (globals, attributes of package modules, closure cells, recursively), and the values of the plain constants
    (numbers, strings, tuples of them) it reads that way: what a call of ``fn`` runs, by qualified name.
    ``_COMPILE_TIME_ONLY`` modules are left out."""
    import inspect

    found: dict[str, str] = {}
    while isinstance(fn, functools.partial):  # a partial runs its function with its bound arguments
        show = lambda v: v if _plain(v) else type(v).__qualname__  # noqa: E731
        found[f"partial:{len(found)}"] = repr((tuple(map(show, fn.args)),
                                               sorted((k, show(v)) for k, v in fn.keywords.items())))
        fn = fn.func
    stack = [fn]
    while stack:
        obj = inspect.unwrap(stack.pop())
        name = f"{obj.__module__}.{obj.__qualname__}"
        if name in found:
            continue
        found[name] = _source(obj.__module__, obj) if inspect.isclass(obj) else _source(
            obj.__code__.co_filename, obj.__code__)
        if inspect.isclass(obj):
            continue
        names: set[str] = set()
        codes = [obj.__code__]
        while codes:
            code = codes.pop()
            names.update(code.co_names)
            codes.extend(c for c in code.co_consts if inspect.iscode(c))
        scopes = [(obj.__module__, obj.__globals__)]
        scopes += [(value.__name__, vars(value)) for value in map(obj.__globals__.get, sorted(names))
                   if inspect.ismodule(value) and value.__name__.split(".", 1)[0] in _OWN_PACKAGES]
        reached = [cell.cell_contents for cell in obj.__closure__ or ()]
        for module, namespace in scopes:
            for n in sorted(names & namespace.keys()):
                value = namespace[n]
                if _plain(value):
                    found[f"{module}:{n}"] = repr(value)
                else:
                    reached.append(value)
        stack.extend(value for value in reached if (inspect.isfunction(value) or inspect.isclass(value))
                     and _owned(value))
    return found


def code_digest(fn: Callable[..., Any]) -> str:
    """SHA-256 of ``code_closure(fn)``."""
    digest = hashlib.sha256()
    for part, text in sorted(code_closure(fn).items()):
        digest.update(part.encode() + b"\0" + text.encode() + b"\0")
    return digest.hexdigest()


def _mark_cacheable(name: str, fn: Callable[..., Any]) -> None:
    from torch._inductor import config

    config.unsafe_marked_cacheable_functions[name] = "ufs-ms-code:" + code_digest(fn)


def graph_node(fn: _F) -> _F:
    """``torch.compiler.allow_in_graph`` of ``fn`` (as ``fn``'s name), whose graphs the AOTAutograd cache may store
    and reuse.

    AOTAutograd (torch 2.15) refuses to cache a graph that calls an ``allow_in_graph`` function it does not know:
    every compiled region holding one is traced and partitioned again in every process. The first call (Dynamo
    calls the function on fake tensors when it traces a region, before AOTAutograd looks up the cache) marks it
    cacheable (``torch._inductor.config.unsafe_marked_cacheable_functions``) under the digest of its code closure
    (``code_closure``): a change to any code a call of ``fn`` runs changes the key of every graph that calls it.
    Inductor's own keys hold its configuration, this mark included, so such a change makes every graph compile
    again once; other source changes leave the keys alone. The graphs and their numerics are unchanged: a hit
    reloads what a cold trace saved.
    """
    marked = False

    @functools.wraps(fn)
    def node(*args: Any, **kwargs: Any) -> Any:
        nonlocal marked
        if not marked:
            _mark_cacheable(f"{node.__module__}.{node.__name__}", fn)
            marked = True
        return fn(*args, **kwargs)

    return torch.compiler.allow_in_graph(node)  # type: ignore[return-value]

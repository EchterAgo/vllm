# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Field-existence drift detector for the stat-logger record path.

The rebase of the fork metrics commits produced an engine-crash class bug
exactly once: ``vllm/v1/metrics/loggers.py`` dereferences fields on
``SchedulerStats`` / ``IterationStats`` (and their nested stats objects)
every scheduler step, and a field the rebase dropped or renamed turned
``record()`` into a per-step TypeError that killed the engine core.

This test statically parses the *live* ``loggers.py`` module (the one the
running engine imports) and asserts that every attribute dereferenced off
of a stats object actually exists on that object's class — the same shape
of cheap completeness guard used for lmcache field checks. If a future
rebase drops a field from ``vllm/v1/metrics/stats.py`` that the logger
still reads, this fails here instead of in production.
"""

import ast
import dataclasses
import inspect
import types
import typing

import vllm.v1.metrics.loggers as loggers_mod
import vllm.v1.metrics.stats as stats_mod
from vllm.v1.engine import FinishReason

UNKNOWN = object()

# Instance factories for stats classes whose constructors need arguments.
_INSTANTIATORS: dict[type, typing.Callable[[], object]] = {
    stats_mod.FinishedRequestStats: lambda: stats_mod.FinishedRequestStats(
        finish_reason=FinishReason.LENGTH
    ),
}

# Names that hold stats objects outside of annotations (loop targets over
# self collections, assignments to self attributes).
_BARE_NAME_TYPES: dict[str, type] = {
    "last_scheduler_stats": stats_mod.SchedulerStats,
}

# Self attributes in the loggers that hold stats objects.
_SELF_ATTR_TYPES: dict[str, type] = {
    "last_scheduler_stats": stats_mod.SchedulerStats,
}


def _is_checkable(obj: object) -> bool:
    """Classes whose attribute surface we can ground-truth."""
    return isinstance(obj, type) and (
        dataclasses.is_dataclass(obj) or obj.__module__ == stats_mod.__name__
    )


def _known_attrs(cls: type) -> frozenset[str]:
    names: set[str] = set(dir(cls))
    if dataclasses.is_dataclass(cls):
        names |= {f.name for f in dataclasses.fields(cls)}
    factory = _INSTANTIATORS.get(cls)
    try:
        instance = factory() if factory is not None else cls()  # type: ignore[call-arg]
    except Exception:
        return frozenset(names)
    if hasattr(instance, "__dict__"):
        names |= set(vars(instance))
    return frozenset(names)


_hint_cache: dict[type, dict[str, typing.Any]] = {}


def _field_type(cls: type, attr: str) -> typing.Any:
    if cls not in _hint_cache:
        try:
            _hint_cache[cls] = typing.get_type_hints(cls)
        except Exception:
            _hint_cache[cls] = {}
    return _hint_cache[cls].get(attr, UNKNOWN)


def _strip_optional(tp: typing.Any) -> typing.Any:
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        candidates = [arg for arg in typing.get_args(tp) if arg is not types.NoneType]
        return candidates[0] if len(candidates) == 1 else UNKNOWN
    return tp


class _StatsAttributeChecker:
    """Resolves attribute chains rooted at stats-typed names (params, locals
    assigned from stats fields, for-loop targets over stats lists) and checks
    every dereferenced attribute against the real class."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self.checked: set[tuple[str, str]] = set()

    # -- annotation / type resolution --------------------------------------

    def _resolve_annotation(self, node: ast.expr) -> typing.Any:
        obj: typing.Any = UNKNOWN
        if isinstance(node, ast.Name):
            obj = vars(loggers_mod).get(node.id, UNKNOWN)
        elif isinstance(node, ast.Attribute):
            parts: list[str] = []
            cur: ast.expr = node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name) and cur.id == "stats":
                obj = getattr(stats_mod, parts[-1], UNKNOWN)
        elif isinstance(node, ast.BinOp):  # X | None
            left = self._resolve_annotation(node.left)
            return left if left is not UNKNOWN else self._resolve_annotation(node.right)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            obj = vars(loggers_mod).get(node.value, UNKNOWN)
        return obj if _is_checkable(obj) else UNKNOWN

    @staticmethod
    def _container_elem(tp: typing.Any, kind: str) -> typing.Any:
        origin = typing.get_origin(tp)
        args = typing.get_args(tp)
        if kind == "iter":
            if origin in (list, set, tuple, frozenset) and args:
                return _strip_optional(args[0])
            return UNKNOWN
        if origin is dict and len(args) == 2:
            return _strip_optional(args[1])
        return UNKNOWN

    def _type_of(self, node: ast.expr, scope: dict[str, typing.Any]) -> typing.Any:
        if isinstance(node, ast.Name):
            return scope.get(node.id, _BARE_NAME_TYPES.get(node.id, UNKNOWN))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "values" and not node.args:
                base = self._type_of(node.func.value, scope)
                return self._container_elem(base, "values")
            return UNKNOWN
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return _SELF_ATTR_TYPES.get(node.attr, UNKNOWN)
            base = self._type_of(node.value, scope)
            if _is_checkable(base):
                self._check(base, node.attr, node)
                return _strip_optional(_field_type(base, node.attr))
            return UNKNOWN
        return UNKNOWN

    def _check(self, cls: type, attr: str, node: ast.AST) -> None:
        self.checked.add((cls.__name__, attr))
        if attr not in _known_attrs(cls):
            self.problems.append(
                f"loggers.py line {getattr(node, 'lineno', '?')}: {cls.__name__}"
                f".{attr} does not exist on the class the logger dereferences"
            )

    # -- traversal ----------------------------------------------------------

    def visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        scope: dict[str, typing.Any] = {}
        for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
            if arg.annotation is not None:
                tp = _strip_optional(self._resolve_annotation(arg.annotation))
                if _is_checkable(tp):
                    scope[arg.arg] = tp
        self._visit_body(node.body, scope)

    def _visit_body(self, body: list[ast.stmt], scope: dict[str, typing.Any]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                value_tp = _strip_optional(self._type_of(stmt.value, scope))
                targets = (
                    stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name):
                        if _is_checkable(value_tp):
                            scope[target.id] = value_tp
                        else:
                            scope.pop(target.id, None)
            elif isinstance(stmt, ast.For):
                elem = self._container_elem(self._type_of(stmt.iter, scope), "iter")
                if isinstance(stmt.target, ast.Name):
                    if _is_checkable(elem):
                        scope[stmt.target.id] = elem
                    else:
                        scope.pop(stmt.target.id, None)
            self._visit_scope(stmt, scope)

    def _visit_scope(self, node: ast.AST, scope: dict[str, typing.Any]) -> None:
        # Bind NamedExpr (`x := obj.field`) before validating derefs.
        for sub in ast.iter_child_nodes(node):
            self._bind_named_exprs(sub, scope)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Attribute):
                self._type_of(child, scope)  # checks every hop in the chain
            if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue  # own scope; visited via visit_func from the top walk
            self._visit_scope(child, scope)

    def _bind_named_exprs(self, node: ast.AST, scope: dict[str, typing.Any]) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                tp = _strip_optional(self._type_of(sub.value, scope))
                if _is_checkable(tp):
                    scope[sub.target.id] = tp
        return None


def _collect() -> tuple[list[str], set[tuple[str, str]]]:
    tree = ast.parse(inspect.getsource(loggers_mod))
    checker = _StatsAttributeChecker()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            checker.visit_func(node)
    return checker.problems, checker.checked


def test_logger_stats_attribute_derefs_all_exist():
    problems, checked = _collect()
    assert not problems, (
        "loggers.py reads stats fields that no longer exist "
        "(rebase dropped/renamed a field — this is the engine-crash class "
        "of bug):\n" + "\n".join(problems)
    )
    # Guard the guard: the checker must actually have walked the record path,
    # including the crash-class fields from the rebase bug.
    assert ("SchedulerStats", "num_prefill_tokens") in checked
    assert ("SchedulerStats", "num_preempted_reqs") in checked
    assert ("SchedulerStats", "prefix_cache_stats") in checked
    assert ("IterationStats", "prompt_token_stats") in checked
    assert ("IterationStats", "num_generation_tokens") in checked
    assert ("PrefixCacheStats", "hits") in checked
    assert len(checked) >= 25, f"drift detector checked only {len(checked)} attrs"


def test_fork_metrics_fields_have_usable_defaults():
    """The per-step record() path must survive a bare SchedulerStats()/
    IterationStats(): every field the logger dereferences on the scheduler
    step needs a usable default, or a stats payload missing it TypeErrors
    live in the engine."""
    sched = stats_mod.SchedulerStats()
    for attr in (
        "num_prefill_tokens",
        "num_preempted_reqs",
        "kv_cache_usage",
        "iteration_records",
        "prefix_cache_stats",
        "num_kv_fetch_reqs_by_stage",
        "waiting_lora_adapters",
        "running_lora_adapters",
        "kv_cache_eviction_events",
    ):
        assert hasattr(sched, attr), f"SchedulerStats lost {attr}"
    assert sched.num_prefill_tokens == 0
    it = stats_mod.IterationStats()
    for attr in (
        "num_generation_tokens",
        "prompt_token_stats",
        "finished_requests",
        "max_num_generation_tokens_iter",
        "n_params_iter",
        "time_to_first_tokens_iter",
        "inter_token_latencies_iter",
        "num_corrupted_reqs",
    ):
        assert hasattr(it, attr), f"IterationStats lost {attr}"
    assert it.num_prompt_tokens == it.prompt_token_stats.total == 0

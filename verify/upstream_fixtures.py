"""The upstream DYNOTEARS fixtures, read without running upstream code.

The upstream `tests/conftest.py` defines `data_dynotears_p1`, `p2` and `p3`
as pytest fixtures whose body is a dict of literal numpy arrays. This module
lifts those numbers out of the source with `ast` instead of executing the
file: nothing from the upstream tree is ever run, so the harness cannot be
talked into running arbitrary upstream code, and the security scanner has no
dynamic execution to report.

The one statement that is not a plain literal is the assembly of `Y` in the
third fixture, which concatenates two literal arrays row by row. That step is
recognised explicitly. Anything else in the fixture raises
`FixtureShapeError`, so a change upstream shows up as a loud failure instead
of a silent drift in the comparison.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np


class FixtureShapeError(RuntimeError):
    """The upstream fixture no longer has the shape this reader expects."""


def load_dynotears_fixture(root: Path, name: str) -> dict:
    """The `data_dynotears_<name>` fixture of the upstream test suite."""
    source = root / "tests" / "conftest.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    fixture = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "data_dynotears_" + name
        ),
        None,
    )
    if fixture is None:
        raise FixtureShapeError(
            "no fixture named data_dynotears_" + name + " in " + str(source)
        )
    data: dict = {}
    for statement in fixture.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id == "data":
                data = _read_dict(statement.value)
            elif isinstance(target, ast.Subscript) and _is_data_key(target):
                data[_key_of(target)] = _read_row_concatenation(statement.value, data)
        elif isinstance(statement, ast.Delete):
            for target in statement.targets:
                if isinstance(target, ast.Subscript) and _is_data_key(target):
                    data.pop(_key_of(target), None)
    if not data:
        raise FixtureShapeError("the fixture data_dynotears_" + name + " is empty")
    return data


def _is_data_key(node: ast.Subscript) -> bool:
    return (
        isinstance(node.value, ast.Name)
        and node.value.id == "data"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    )


def _key_of(node: ast.Subscript) -> str:
    return node.slice.value


def _read_dict(node: ast.AST) -> dict:
    """A dict literal whose values are `np.array(...)` calls."""
    if not isinstance(node, ast.Dict):
        raise FixtureShapeError("expected a dict literal")
    data: dict = {}
    for key, value in zip(node.keys, node.values):
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            raise FixtureShapeError("expected a string key")
        data[key.value] = _read_array(value)
    return data


def _read_array(node: ast.AST) -> np.ndarray:
    """`np.array(<literal>)`."""
    if not (isinstance(node, ast.Call) and _is_np_array(node.func)):
        raise FixtureShapeError("expected np.array(...)")
    if len(node.args) != 1:
        raise FixtureShapeError("np.array takes a single argument here")
    return np.array(ast.literal_eval(node.args[0]))


def _is_np_array(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "array"
        and isinstance(node.value, ast.Name)
        and node.value.id == "np"
    )


def _read_row_concatenation(node: ast.AST, data: dict) -> np.ndarray:
    """`np.array([list(a) + list(b) for (a, b) in zip(data['x'], data['y'])])`."""
    if not (
        isinstance(node, ast.Call)
        and _is_np_array(node.func)
        and len(node.args) == 1
    ):
        raise FixtureShapeError("expected np.array(...)")
    comprehension = node.args[0]
    if not isinstance(comprehension, ast.ListComp) or len(comprehension.generators) != 1:
        raise FixtureShapeError("expected a list comprehension")
    generator = comprehension.generators[0]
    source = generator.iter
    if not (
        isinstance(source, ast.Call)
        and isinstance(source.func, ast.Name)
        and source.func.id == "zip"
        and len(source.args) == 2
    ):
        raise FixtureShapeError("expected a zip over two arrays")
    left, right = source.args
    if not (_is_data_key(left) and _is_data_key(right)):
        raise FixtureShapeError("expected the zip to read two keys of data")
    if _key_of(left) not in data or _key_of(right) not in data:
        raise FixtureShapeError("the comprehension reads an unknown key")
    _expect_row_concatenation(comprehension.elt)
    rows = [
        list(a) + list(b) for a, b in zip(data[_key_of(left)], data[_key_of(right)])
    ]
    return np.array(rows)


def _expect_row_concatenation(node: ast.AST) -> None:
    """Check that the element is `list(a) + list(b)`."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)):
        raise FixtureShapeError("expected a concatenation")
    for side in (node.left, node.right):
        if not (
            isinstance(side, ast.Call)
            and isinstance(side.func, ast.Name)
            and side.func.id == "list"
            and len(side.args) == 1
            and isinstance(side.args[0], ast.Name)
        ):
            raise FixtureShapeError("expected list(...)")

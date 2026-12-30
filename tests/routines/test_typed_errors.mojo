# ===----------------------------------------------------------------------=== #
# NuMojo: Typed errors raised by routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""Check that routines report errors with the expected typed kind."""

from std.testing import TestSuite, assert_equal, assert_true

import numojo as nm
from numojo.prelude import *
from numojo.core.typed_error import ErrorKind, NumojoError


def test_index_error_from_sort() raises:
    """An out-of-range axis raises an index error from `sort`."""
    var a = nm.arange[f64](6.0).reshape(Shape(2, 3))
    try:
        _ = nm.sort(a, axis=5)
    except e:
        var text = String(e)
        assert_true(text.startswith("IndexError: "))
        assert_true("Axis 5 not in bound" in text)
        assert_true("[at sort]" in text)
        return
    raise Error("Expected sort with a bad axis to raise")


def test_shape_error_from_reshape() raises:
    """A size-changing reshape raises a shape error."""
    var a = nm.arange[f64](6.0)
    try:
        _ = a.reshape(Shape(4, 2))
    except e:
        assert_true(String(e).startswith("ShapeError: "))
        return
    raise Error("Expected reshape to a different size to raise")


def test_broadcast_error_from_broadcast_to() raises:
    """Incompatible broadcast targets raise a broadcast error."""
    var a = nm.arange[f64](3.0)
    try:
        _ = nm.broadcast_to(a, Shape(2, 4))
    except e:
        var text = String(e)
        assert_true(text.startswith("BroadcastError: "))
        assert_true("Cannot broadcast shape" in text)
        assert_true("[at broadcast_to]" in text)
        return
    raise Error("Expected broadcast_to to raise")


def test_value_error_from_randint() raises:
    """An empty random integer range raises a value error."""
    try:
        _ = nm.random.randint[nm.i64](Shape(3), low=5, high=1)
    except e:
        var text = String(e)
        assert_true(text.startswith("ValueError: "))
        assert_true("High must be greater than low." in text)
        assert_true("[at randint]" in text)
        return
    raise Error("Expected randint with high <= low to raise")


def test_value_error_from_copyto() raises:
    """A size mismatch in `copyto` raises a value error."""
    var dst = nm.zeros[f64](Shape(3))
    var src = nm.zeros[f64](Shape(4))
    try:
        nm.copyto(dst, src)
    except e:
        assert_true(String(e).startswith("ValueError: "))
        return
    raise Error("Expected copyto with mismatched sizes to raise")


def test_arithmetic_and_memory_factories() raises:
    """Kinds that no public path triggers still build correctly."""
    var arith = NumojoError.arithmetic("overflow", location="here")
    assert_true(arith.kind == ErrorKind.arithmetic)
    assert_equal(String(arith), "ArithmeticError: overflow [at here]")
    var mem = NumojoError.memory("bad layout")
    assert_true(mem.kind == ErrorKind.memory)
    assert_equal(String(mem), "MemoryError: bad layout")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

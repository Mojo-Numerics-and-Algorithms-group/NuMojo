# ===----------------------------------------------------------------------=== #
# NuMojo: Typed validation errors
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""Exercise typed validation errors and compatibility with legacy callers."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from numojo import NDArrayShape, Shape
from numojo import NumojoError as LegacyError
from numojo.core.indexing import Validator
from numojo.core.typed_error import ErrorKind, NumojoError


def _reshape(size: Int, shape: NDArrayShape) raises NumojoError:
    Validator.validate_reshape(size, shape)


def test_reshape_error() raises:
    """The typed error survives a wrapper without losing its metadata."""
    var shape = Shape(2, 3)
    _reshape(6, shape)
    try:
        _reshape(5, shape)
    except NumojoError as e:
        match e.kind:
            case .shape:
                assert_true("size 5" in e.message)
            case _:
                raise Error("Expected a shape error")
        assert_equal(e.location.value(), "Validator.validate_reshape")
        return
    raise Error("Expected an invalid reshape to raise NumojoError")


def test_bounds_error() raises:
    Validator.check_bounds(-3, 3)
    Validator.check_bounds(2, 3)
    with assert_raises(check=lambda (e: NumojoError) -> Bool: e.kind == .index):
        Validator.check_bounds(-4, 3)
    with assert_raises[NumojoError]():
        Validator.check_bounds(3, 3)


def _generic_check() raises:
    Validator.check_bounds(3, 3, axis=1)


def test_generic_error_handler() raises:
    """A caller with an untyped raises clause receives a plain diagnostic."""
    try:
        _generic_check()
    except Error as e:
        assert_equal(
            String(e),
            (
                "IndexError: Index 3 out of bounds for axis 1 with size"
                " 3 [at Validator.check_bounds]"
            ),
        )
        return
    raise Error("Expected an out-of-bounds index to raise")


def test_normalized_axes() raises:
    assert_equal(Validator.validate_and_normalize_axes(3, [-1, 0]), [2, 0])
    assert_equal(Validator.validate_and_normalize_axes(2, []), [0, 1])
    with assert_raises(check=lambda (e: NumojoError) -> Bool: e.kind == .index):
        _ = Validator.validate_and_normalize_axes(2, [2])
    with assert_raises(check=lambda (e: NumojoError) -> Bool: e.kind == .index):
        _ = Validator.validate_and_normalize_axes(2, [1, -1])


def _check_category(category: StringLiteral, kind: ErrorKind) raises:
    var labels = materialize[LegacyError.ErrorDict]()
    var legacy = LegacyError(category=category, message="bad", location="test")
    var typed = NumojoError(kind=kind, message="bad", location="test")
    assert_true(typed.kind == kind)
    assert_equal(legacy.category, labels[category])
    assert_equal(String(typed), legacy.category + ": bad [at test]")


def test_error_categories() raises:
    _check_category("index", ErrorKind.index)
    _check_category("shape", ErrorKind.shape)
    _check_category("broadcast", ErrorKind.broadcast)
    _check_category("memory", ErrorKind.memory)
    _check_category("value", ErrorKind.value)
    _check_category("arithmetic", ErrorKind.arithmetic)


def test_typed_factories() raises:
    var index = NumojoError.index("Bad index")
    assert_true(index.kind == .index)
    assert_equal(String(index), "IndexError: Bad index")
    var size = 5
    var shape = NumojoError.shape(t"Invalid size {size}")
    assert_true(shape.kind == .shape)
    assert_equal(String(shape), "ShapeError: Invalid size 5")


def test_legacy_messages() raises:
    var dynamic = LegacyError(category="value", message=String("Invalid input"))
    assert_equal(String(dynamic), "\033[31mValueError: Invalid input\033[0m")
    var size = 5
    var template = LegacyError(
        category="shape", message=t"Invalid size {size}", location="legacy"
    )
    assert_equal(
        String(Error(template)),
        "\033[31mShapeError: Invalid size 5 [at legacy]\033[0m",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

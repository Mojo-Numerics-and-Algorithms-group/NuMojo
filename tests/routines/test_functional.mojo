# ===----------------------------------------------------------------------=== #
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Test functional programming module `numojo.routines.functional`.
"""
from std.python import Python
from std.testing import TestSuite, assert_equal, assert_raises
from utils_for_test import check

import numojo as nm
from numojo.prelude import NDArray, Shape, f64
from numojo.routines.functional import (
    apply_along_axis_reduce,
    apply_along_axis_reduce_to_int,
    apply_along_axis_reduce_with_dtype,
    apply_along_axis_preserve,
    apply_along_axis_inplace,
    apply_along_axis_indices,
)


def test_apply_along_axis() raises:
    var np = Python.import_module("numpy")
    var a = nm.random.randn(Shape(4, 8, 16))
    var anp = a.to_numpy()
    var b = nm.reshape(a, a.shape, order="F")
    var bnp = b.to_numpy()

    for i in range(a.ndim):
        check(
            apply_along_axis_preserve[DType.float64, nm.sorting.quick_sort_1d](
                a, axis=i
            ),
            np.apply_along_axis(np.sort, axis=i, arr=anp),
            String(
                "`apply_along_axis` C-order array along axis {} is broken"
            ).format(i),
        )
        check(
            apply_along_axis_preserve[DType.float64, nm.sorting.quick_sort_1d](
                b, axis=i
            ),
            np.apply_along_axis(np.sort, axis=i, arr=bnp),
            String(
                "`apply_along_axis` F-order array along axis {} is broken"
            ).format(i),
        )


def _check_axis_slice[dtype: DType](a: NDArray[dtype]) raises:
    if a.unsafe_get(0) == 2:
        raise Error("first failing slice")
    if a.unsafe_get(0) == 1:
        raise Error("later failing slice")


def _reduce_slice[dtype: DType](a: NDArray[dtype]) raises -> Scalar[dtype]:
    _check_axis_slice(a)
    return a.unsafe_get(0)


def _reduce_slice_to_int[
    dtype: DType
](a: NDArray[dtype]) raises -> Scalar[DType.int]:
    _check_axis_slice(a)
    return 0


def _reduce_slice_with_dtype[
    dtype: DType, returned_dtype: DType
](a: NDArray[dtype]) raises -> Scalar[returned_dtype]:
    _check_axis_slice(a)
    return 0


def _preserve_slice[dtype: DType](a: NDArray[dtype]) raises -> NDArray[dtype]:
    _check_axis_slice(a)
    return a.copy()


def _check_slice_inplace[dtype: DType](mut a: NDArray[dtype]) raises:
    _check_axis_slice(a)


def _slice_indices[
    dtype: DType
](a: NDArray[dtype]) raises -> NDArray[DType.int]:
    _check_axis_slice(a)
    return nm.zeros[DType.int](a.shape)


def test_apply_along_axis_raises_first_slice_error() raises:
    # Along either axis, slice 0 succeeds and slices 1 and 2 raise distinct errors.
    var a = nm.array[f64](data=[0, 2, 1, 2, 0, 0, 1, 0, 0], shape=[3, 3])

    for axis in range(a.ndim):
        with assert_raises(contains="first failing slice"):
            _ = apply_along_axis_reduce[f64, _reduce_slice](a, axis)
        with assert_raises(contains="first failing slice"):
            _ = apply_along_axis_reduce_to_int[f64, _reduce_slice_to_int](
                a, axis
            )
        with assert_raises(contains="first failing slice"):
            _ = apply_along_axis_reduce_with_dtype[
                f64, DType.int, _reduce_slice_with_dtype
            ](a, axis)
        with assert_raises(contains="first failing slice"):
            _ = apply_along_axis_preserve[f64, _preserve_slice](a, axis)
        with assert_raises(contains="first failing slice"):
            apply_along_axis_inplace[f64, _check_slice_inplace](a, axis)
        with assert_raises(contains="first failing slice"):
            _ = apply_along_axis_indices[f64, _slice_indices](a, axis)


def _swap_slice_pair[dtype: DType](mut a: NDArray[dtype]) raises:
    var first = a.item(0)
    a.unsafe_set(0, a.item(1))
    a.unsafe_set(1, first)


def test_apply_along_axis_inplace_strided_view() raises:
    var backing = nm.arange[f64](0, 13)
    var view = backing.view_with_layout(Shape(2, 3), nm.NDArrayStrides(6, 2), 2)

    apply_along_axis_inplace[f64, _swap_slice_pair](view, axis=0)
    var expected = [0, 1, 8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6]
    for i in range(backing.size):
        assert_equal(backing.item(i), Scalar[f64](expected[i]))

    with assert_raises(contains="first failing slice"):
        apply_along_axis_inplace[f64, _check_slice_inplace](view, axis=1)
    with assert_raises(contains="first failing slice"):
        _ = apply_along_axis_preserve[f64, _preserve_slice](view, axis=1)


def test_extrema_raise_on_empty_input() raises:
    var empty = nm.empty[f64](Shape(0))
    var empty_rows = nm.empty[f64](Shape(2, 0))

    with assert_raises(contains="Cannot apply `max` to an empty array."):
        _ = nm.max(empty)
    with assert_raises(contains="Cannot apply `max` to an empty array."):
        _ = nm.max(empty_rows, axis=1)

    with assert_raises(contains="Cannot apply `min` to an empty array."):
        _ = nm.min(empty)
    with assert_raises(contains="Cannot apply `min` to an empty array."):
        _ = nm.min(empty_rows, axis=1)

    with assert_raises(contains="Cannot apply `argmax` to an empty array."):
        _ = nm.argmax(empty)
    with assert_raises(contains="Cannot apply `argmax` to an empty array."):
        _ = nm.argmax(empty_rows)
    with assert_raises(contains="Cannot apply `argmax` to an empty array."):
        _ = nm.argmax(empty_rows, axis=1)

    with assert_raises(contains="Cannot apply `argmin` to an empty array."):
        _ = nm.argmin(empty)
    with assert_raises(contains="Cannot apply `argmin` to an empty array."):
        _ = nm.argmin(empty_rows, axis=1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

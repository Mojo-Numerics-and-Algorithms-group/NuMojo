# ===----------------------------------------------------------------------=== #
# NuMojo: Functional
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Functional (numojo.routines.functional).
========================================
Functional programming utilities for array operations.

Implements functional utilities for NDArray operations such as `apply_along_axis`,
allowing application of functions along array axes.

Exports
-------
- `apply_along_axis_reduce`: Apply a reducing function along an axis.
- `apply_along_axis_reduce_with_dtype`: Apply a reducing function with explicit return dtype.
- `apply_along_axis_reduce_to_int`: Apply a reducing function returning integers.
- `apply_along_axis_preserve`: Apply a shape-preserving function along an axis.
- `apply_along_axis_inplace`: Apply a shape-preserving function in place.
- `apply_along_axis_indices`: Apply a function returning an index array along
  an axis.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm.functional import vectorize
from std.memory import unsafe_memcpy
from std.sys import simd_width_of

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.algorithm import parallelize

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.layout import Flags, NDArrayShape, NDArrayStrides
from numojo.core.ndarray import NDArray
from numojo.routines.creation import _0darray, arange

# ===----------------------------------------------------------------------=== #
# Apply Along Axis
# ===----------------------------------------------------------------------=== #

# The following overloads of `apply_along_axis` are for the case when the
# dimension of the input array is reduced.


# def apply_along_axis[
#     dtype: DType,
#     func1d: def[dtype_func: DType](NDArray[dtype_func]) raises thin -> Scalar[
#         dtype_func
#     ],
# ](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
#     """
#     Applies a function to a NDArray by axis and reduce that dimension.
#     When the array is 1-d, the returned array will be a 0-d array.

#     Parameters:
#         dtype: The data type of the input NDArray elements.
#         func1d: The function to apply to the NDArray.

#     Args:
#         a: The NDArray to apply the function to.
#         axis: The axis to apply the function to.

#     Returns:
#         The NDArray with the function applied to the input NDArray by axis.
#     """

#     # The iterator along the axis
#     var iterator = a.iter_along_axis(axis=axis)
#     # The final output array will have 1 less dimension than the input array
#     var res: NDArray[dtype]

#     if a.ndim == 1:
#         res = _0darray[dtype](0)
#         (res._buf.ptr).init_pointee_copy(func1d[dtype](a))

#     else:
#         res = NDArray[dtype](a.shape.pop(axis=axis))

#         @parameter
#         def parallelized_func(i: Int):
#             try:
#                 (res._buf.ptr + i).init_pointee_copy(
#                     func1d[dtype](iterator.ith(i))
#                 )
#             except e:
#                 print("Error in parallelized_func", e)

#         parallelize[parallelized_func](a.size // a.shape[axis])

#     return res^


def apply_along_axis_reduce_to_int[
    dtype: DType,
    func1d: def[dtype_func: DType](
        NDArray[dtype_func]
    ) capturing raises -> Scalar[DType.int],
](a: NDArray[dtype], axis: Int) raises -> NDArray[DType.int]:
    """Apply an `Int`-returning reduction along `axis`, removing it.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call collapsing that line to a single `DType.int` value. When `a`
    is 1-D, the result is a 0-d array. Used as the backend for
    `argmax`/`argmin`'s axis overloads.

    Parameters:
        dtype: The data type of the input NDArray elements.
        func1d: The reducing function to apply to each 1-D line.

    Args:
        a: The NDArray to apply the function to.
        axis: The axis to apply the function to.

    Returns:
        An integer array with `axis` removed.

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.ndarray import NDArray
    from numojo.routines.functional import apply_along_axis_reduce_to_int

    def count_positive[
        dtype_func: DType
    ](a: NDArray[dtype_func]) raises -> Scalar[DType.int]:
        var count = 0
        for i in range(a.size):
            if a.item(i) > 0:
                count += 1
        return Scalar[DType.int](count)

    def main() raises:
        var a = nm.fromstring[nm.f64]("[[1.0, -1.0, 2.0], [-1.0, -2.0, -3.0]]")
        var result = apply_along_axis_reduce_to_int[
            nm.f64, func1d=count_positive
        ](a, axis=1)
        print(result)  # [2, 0]
    ```
    """

    # The iterator along the axis
    var iterator = a.iter_along_axis(axis=axis)
    # The final output array will have 1 less dimension than the input array
    var res: NDArray[DType.int]

    if a.ndim == 1:
        res = _0darray[DType.int](0)
        res.unsafe_set(0, func1d[dtype](a))

    else:
        res = NDArray[DType.int](a.shape.pop(axis=axis))

        def parallelized_func(i: Int) {mut res, iterator}:
            try:
                res.unsafe_set(i, func1d[dtype](iterator.ith(i)))
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func, a.size // a.shape[axis])

    return res^


def apply_along_axis_reduce[
    dtype: DType,
    func1d: def[dtype_func: DType](
        NDArray[dtype_func]
    ) capturing raises -> Scalar[dtype_func],
](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """Apply a same-dtype-returning reduction along `axis`, removing it.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call collapsing that line to a single `Scalar[dtype]` value. When
    `a` is 1-D, the result is a 0-d array. Used as the backend for
    `max`/`min`'s axis overloads, among others.

    Parameters:
        dtype: The data type of the input NDArray elements.
        func1d: The reducing function to apply to each 1-D line.

    Args:
        a: The NDArray to apply the function to.
        axis: The axis to apply the function to.

    Returns:
        An array with `axis` removed, same dtype as `a`.

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.ndarray import NDArray
    from numojo.routines.functional import apply_along_axis_reduce

    def sum_1d[dtype_func: DType](a: NDArray[dtype_func]) raises -> Scalar[dtype_func]:
        var total = Scalar[dtype_func](0)
        for i in range(a.size):
            total += a.item(i)
        return total

    def main() raises:
        var a = nm.fromstring[nm.f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
        var result = apply_along_axis_reduce[nm.f64, func1d=sum_1d](a, axis=1)
        print(result)  # [6.0, 15.0]
    ```
    """
    # The iterator along the axis
    # The final output array will have 1 less dimension than the input array
    var res: NDArray[dtype]

    if a.ndim == 1:
        res = _0darray[dtype](0)
        res.unsafe_set(0, func1d[dtype](a))

    else:
        var new_shape = a.shape.pop(axis=axis)
        res = NDArray[dtype](new_shape)
        var iterator = a.iter_along_axis(axis=axis)

        # for i in range(a.size // a.shape[axis]):
        #     var ith = iterator.ith(i)
        #     var func_result = func1d[dtype](ith)
        #     res._buf.store(i, func_result)

        def parallelized_func(i: Int) {mut res, iterator}:
            try:
                res.unsafe_set(i, func1d[dtype](iterator.ith(i)))
            except e:
                print("Error in parallelized_func", e)
            # try:
            #     (res._buf.ptr + i).init_pointee_copy(
            #         func1d[dtype](iterator.ith(i))
            #     )
            # except e:
            #     print("Error in parallelized_func", e)

        parallelize(parallelized_func, a.size // a.shape[axis])

    return res^


def apply_along_axis_reduce_with_dtype[
    dtype: DType,
    returned_dtype: DType,
    func1d: def[dtype_func: DType, returned_dtype_func: DType](
        NDArray[dtype_func]
    ) capturing raises -> Scalar[returned_dtype_func],
](a: NDArray[dtype], axis: Int) raises -> NDArray[returned_dtype]:
    """Apply a different-dtype-returning reduction along `axis`, removing it.

    Like `apply_along_axis_reduce`, but `func1d` returns a different
    dtype than its input (e.g. a float mean of an integer array). Calls
    `func1d` once per 1-D line along `axis` (in parallel). When `a` is
    1-D, the result is a 0-d array. Used as the backend for `mean`'s
    and `var`'s axis overloads, among others.

    Parameters:
        dtype: The data type of the input NDArray elements.
        returned_dtype: The data type of the returned NDArray elements.
        func1d: The reducing function to apply to each 1-D line.

    Args:
        a: The NDArray to apply the function to.
        axis: The axis to apply the function to.

    Returns:
        An array with `axis` removed, of dtype `returned_dtype`.

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.ndarray import NDArray
    from numojo.routines.functional import apply_along_axis_reduce_with_dtype

    def mean_1d[
        dtype_func: DType, returned_dtype_func: DType
    ](a: NDArray[dtype_func]) raises -> Scalar[returned_dtype_func]:
        var total = Scalar[returned_dtype_func](0)
        for i in range(a.size):
            total += a.item(i).cast[returned_dtype_func]()
        return total / Scalar[returned_dtype_func](a.size)

    def main() raises:
        var a = nm.fromstring[nm.i32]("[[1, 2, 3], [4, 5, 6]]")
        var result = apply_along_axis_reduce_with_dtype[
            nm.i32, nm.f64, func1d=mean_1d
        ](a, axis=1)
        print(result)  # [2.0, 5.0]
    ```
    """

    # The iterator along the axis
    var iterator = a.iter_along_axis(axis=axis)
    # The final output array will have 1 less dimension than the input array
    var res: NDArray[returned_dtype]

    if a.ndim == 1:
        res = _0darray[returned_dtype](0)
        res.unsafe_set(0, func1d[dtype, returned_dtype](a))

    else:
        res = NDArray[returned_dtype](a.shape.pop(axis=axis))

        def parallelized_func(i: Int) {mut res, iterator}:
            try:
                res.unsafe_set(
                    i, func1d[dtype, returned_dtype](iterator.ith(i))
                )
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func, a.size // a.shape[axis])

    return res^


# The following overloads of `apply_along_axis` are for the case when the
# dimension of the input array is not reduced.


def apply_along_axis_preserve[
    dtype: DType,
    func1d: def[dtype_func: DType](
        NDArray[dtype_func]
    ) capturing raises -> NDArray[dtype_func],
](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """Apply a shape-preserving transform to each 1-D line along `axis`.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call returning a new line of the same length; the result has the
    same shape as `a`. Used as the backend for `sort`'s axis overload.

    Parameters:
        dtype: The data type of the input NDArray elements.
        func1d: The function to apply to each 1-D line; must return a
            line the same length as its input.

    Args:
        a: The NDArray to apply the function to.
        axis: The axis to apply the function to.

    Returns:
        An array the same shape as `a`.

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.ndarray import NDArray
    from numojo.routines.functional import apply_along_axis_preserve

    def reverse_1d[
        dtype_func: DType
    ](a: NDArray[dtype_func]) raises -> NDArray[dtype_func]:
        var result = NDArray[dtype_func](a.shape)
        for i in range(a.size):
            result.unsafe_set(i, a.unsafe_get(a.size - 1 - i))
        return result^

    def main() raises:
        var a = nm.fromstring[nm.f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
        var result = apply_along_axis_preserve[nm.f64, func1d=reverse_1d](
            a, axis=1
        )
        print(result)  # [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]
    ```
    """

    # The iterator along the axis
    var iterator = a.iter_along_axis(axis=axis)
    # The final output array will have the same shape as the input array
    var result: NDArray[dtype] = NDArray[dtype](a.shape)

    if a.is_c_contiguous() and (axis == a.ndim - 1):
        # The memory layout is C-contiguous
        def parallelized_func_c(i: Int) {mut result, iterator}:
            try:
                var elements: NDArray[dtype] = func1d[dtype](iterator.ith(i))
                unsafe_memcpy(
                    dest=result.unsafe_ptr().unsafe_offset(i * elements.size),
                    src=elements.unsafe_ptr(),
                    count=elements.size,
                )
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func_c, a.size // a.shape[axis])

    else:
        # The memory layout is not contiguous
        def parallelized_func(i: Int) {mut result, iterator, a, axis}:
            try:
                # The indices of the input array in each iteration
                var indices: NDArray[DType.int]
                # The elements of the input array in each iteration
                var elements: NDArray[dtype]
                # The array after applied the function
                var indices_elements = iterator.ith_with_offsets(i)
                indices = indices_elements[0].copy()
                elements = indices_elements[1].copy()
                # indices, elements = iterator.ith_with_offsets(i)

                var res_along_axis: NDArray[dtype] = func1d[dtype](elements)

                for j in range(a.shape[axis]):
                    result.unsafe_set(
                        Int(indices[j]), res_along_axis.unsafe_get(j)
                    )
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func, a.size // a.shape[axis])

    return result^


# The following overloads of `apply_along_axis` are for the case when the
# dimension of the input array is not reduced.
# The function is applied in-place to the input array.
# For example, `sort_inplace()`.


def apply_along_axis_inplace[
    dtype: DType,
    func1d: def[dtype_func: DType](
        mut NDArray[dtype_func]
    ) capturing raises -> None,
](mut a: NDArray[dtype], axis: Int) raises -> None:
    """Apply an in-place transform to each 1-D line along `axis`.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call mutating that line in place. Used as the backend for
    `sort_inplace`'s axis overload.

    Parameters:
        dtype: The data type of the input NDArray elements.
        func1d: The in-place function to apply to each 1-D line.

    Args:
        a: The NDArray to apply the function to, mutated in place.
        axis: The axis to apply the function to.

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.ndarray import NDArray
    from numojo.routines.functional import apply_along_axis_inplace

    def double_1d[dtype_func: DType](mut a: NDArray[dtype_func]) raises:
        for i in range(a.size):
            a.unsafe_set(i, a.unsafe_get(i) * 2)

    def main() raises:
        var a = nm.fromstring[nm.f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
        apply_along_axis_inplace[nm.f64, func1d=double_1d](a, axis=1)
        print(a)  # [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]
    ```
    """

    # The iterator along the axis
    var iterator = a.iter_along_axis(axis=axis)

    if a.is_c_contiguous() and (axis == a.ndim - 1):
        # The memory layout is C-contiguous
        def parallelized_func_c(i: Int) {mut a, iterator}:
            try:
                var elements: NDArray[dtype] = iterator.ith(i)
                func1d[dtype](elements)
                unsafe_memcpy(
                    dest=a.unsafe_ptr().unsafe_offset(i * elements.size),
                    src=elements.unsafe_ptr(),
                    count=elements.size,
                )
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func_c, a.size // a.shape[axis])

    else:
        # The memory layout is not contiguous
        def parallelized_func(i: Int) {mut a, iterator, axis}:
            try:
                # The indices of the input array in each iteration
                var indices: NDArray[DType.int]
                # The elements of the input array in each iteration
                var elements: NDArray[dtype]
                # The array after applied the function
                var indices_elements = iterator.ith_with_offsets(i)
                indices = indices_elements[0].copy()
                elements = indices_elements[1].copy()

                func1d[dtype](elements)

                for j in range(a.shape[axis]):
                    a.unsafe_set(Int(indices[j]), elements.unsafe_get(j))
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func, a.size // a.shape[axis])

    return None


def apply_along_axis_indices[
    dtype: DType,
    func1d: def[dtype_func: DType](
        NDArray[dtype_func]
    ) capturing raises -> NDArray[DType.int],
](a: NDArray[dtype], axis: Int) raises -> NDArray[DType.int]:
    """Apply an index-array-returning function to each 1-D line along `axis`.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call returning a line of indices the same length as its input; the
    result has the same shape as `a`. Used as the backend for
    `argsort`'s axis overload.

    Parameters:
        dtype: The data type of the input NDArray elements.
        func1d: The function to apply to each 1-D line; must return an
            index line the same length as its input.

    Args:
        a: The NDArray to apply the function to.
        axis: The axis to apply the function to.

    Returns:
        An index array (`DType.int`) the same shape as `a`.

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.ndarray import NDArray
    from numojo.routines.functional import apply_along_axis_indices

    def argreverse_1d[
        dtype_func: DType
    ](a: NDArray[dtype_func]) raises -> NDArray[DType.int]:
        var result = NDArray[DType.int](a.shape)
        for i in range(a.size):
            result.unsafe_set(i, a.size - 1 - i)
        return result^

    def main() raises:
        var a = nm.fromstring[nm.f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
        var result = apply_along_axis_indices[nm.f64, func1d=argreverse_1d](
            a, axis=1
        )
        print(result)  # [[2, 1, 0], [2, 1, 0]]
    ```
    """

    # The iterator along the axis
    var iterator = a.iter_along_axis(axis=axis)
    # The final output array will have the same shape as the input array
    var res = NDArray[DType.int](a.shape)

    if a.is_c_contiguous() and (axis == a.ndim - 1):
        # The memory layout is C-contiguous
        def parallelized_func_c(i: Int) {mut res, iterator}:
            try:
                var elements: NDArray[DType.int] = func1d[dtype](
                    iterator.ith(i)
                )
                unsafe_memcpy(
                    dest=res.unsafe_ptr().unsafe_offset(i * elements.size),
                    src=elements.unsafe_ptr(),
                    count=elements.size,
                )
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func_c, a.size // a.shape[axis])

    else:
        # The memory layout is not contiguous
        def parallelized_func(i: Int) {mut res, iterator, a, axis}:
            try:
                # The indices of the input array in each iteration
                var indices: NDArray[DType.int]
                # The elements of the input array in each iteration
                var elements: NDArray[dtype]
                # The array after applied the function
                var indices_elements = iterator.ith_with_offsets(i)
                indices = indices_elements[0].copy()
                elements = indices_elements[1].copy()

                var res_along_axis: NDArray[DType.int] = func1d[dtype](elements)

                for j in range(a.shape[axis]):
                    res.unsafe_set(
                        Int(indices[j]), res_along_axis.unsafe_get(j)
                    )
            except e:
                print("Error in parallelized_func", e)

        parallelize(parallelized_func, a.size // a.shape[axis])

    return res^


# ===----------------------------------------------------------------------=== #
# `vectorize`
#
# This section are OVERLOADS for the function `vectorize` that
# applies a function to scalars to arrays.
# It execute `func(a: Scalar, b: Scalar, *args, **kwargs)` where
# `func` operates on scalars.
# ===----------------------------------------------------------------------=== #

# """
# If a and b have the same shape and strides, the function will be applied
# element-wise to the two arrays.

# Else if a and b have the same shape and the strides are both 1 for axis -1 or 0
# (C or F contiguous is not sufficient due to broadcasted views),
# the function with be applied by axis -1 or axis 0.

# Else, conduct item-wise calculation.

# If a and b have different shape (including when b is scalar),
# conduct a broadcasting.
# """

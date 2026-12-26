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

Callbacks receive one-dimensional slices. Reductions visit empty slices when
the selected axis has length zero. Shape-preserving operations skip empty
arrays. Parallel calls propagate the first failure in logical slice order.

Exports
-------
- `apply_along_axis_reduce`: Apply a reducing function along an axis.
- `apply_along_axis_reduce_with_dtype`: Apply a reducing function with explicit return dtype.
- `apply_along_axis_reduce_to_int`: Apply a reducing function returning integers.
- `apply_along_axis_preserve`: Transform slices without changing shape.
- `apply_along_axis_inplace`: Write successful slices back to the input.
- `apply_along_axis_indices`: Return integer indices with the input shape.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.memory import unsafe_memcpy
from std.sys.info import num_performance_cores

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.algorithm import parallelize

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.layout import NDArrayShape, NDArrayStrides
from numojo.core.ndarray import NDArray
from numojo.routines.creation import _0darray


def _normalize_axis(axis: Int, ndim: Int) raises -> Int:
    var normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis ({}) is not in valid range [{}, {})."
                ).format(axis, -ndim, ndim),
                location="apply_along_axis",
            )
        )
    return normalized


def _dispatch_axis_slices(
    count: Int, callback: Some[def(Int) raises -> None], serial: Bool = False
) raises:
    if count == 0:
        return

    var tasks = 1 if serial else min(count, max(1, num_performance_cores()))
    if tasks == 1:
        for i in range(count):
            callback(i)
        return

    # MAX requires a non-raising worker. Each chunk writes its own slot and
    # stops at its first failure. Scanning contiguous chunks after the join
    # selects the earliest failing slice regardless of completion order.
    var errors = List[Optional[Error]](length=tasks, fill=None)
    var slots = errors.unsafe_ptr()
    var chunk_size = count // tasks
    var extra = count % tasks

    def worker(chunk: Int) {callback, slots, chunk_size, extra}:
        var start = chunk * chunk_size + min(chunk, extra)
        var end = start + chunk_size + Int(chunk < extra)
        try:
            for i in range(start, end):
                callback(i)
        except err:
            slots[unsafe_offset=chunk] = err^

    parallelize(worker, tasks)
    for i in range(tasks):
        if errors[i]:
            raise errors[i].take()


def _apply_axis_slices[
    dtype: DType
](
    a: NDArray[dtype],
    axis: Int,
    count: Int,
    callback: Some[def(Int, NDArray[dtype]) raises -> None],
) raises:
    if count == 0:
        return

    if a.shape[axis] == 0:
        # The iterator requires a nonzero extent, but an existing slice can be empty.
        def apply_empty(i: Int) raises {callback}:
            callback(i, NDArray[dtype](NDArrayShape(0)))

        _dispatch_axis_slices(count, apply_empty)
    else:
        var iterator = a.iter_along_axis(axis=axis)

        def apply_slice(i: Int) raises {iterator, callback}:
            callback(i, iterator.ith(i))

        _dispatch_axis_slices(count, apply_slice)


def _reduce_axis[
    dtype: DType, returned_dtype: DType
](
    a: NDArray[dtype],
    axis: Int,
    reduce: Some[def(NDArray[dtype]) raises -> Scalar[returned_dtype]],
) raises -> NDArray[returned_dtype]:
    var normalized = _normalize_axis(axis, a.ndim)
    if a.ndim == 1:
        return _0darray[returned_dtype](reduce(a))

    var result = NDArray[returned_dtype](a.shape.pop(axis=normalized))
    var dst = result.unsafe_ptr()

    def apply(i: Int, slice: NDArray[dtype]) raises {dst, reduce}:
        dst[unsafe_offset=i] = reduce(slice)

    _apply_axis_slices(a, normalized, result.size, apply)
    return result^


def _sum_or_prod_axis[
    dtype: DType, product: Bool
](
    a: NDArray[dtype],
    axis: Int,
    reduce: Some[def(NDArray[dtype]) raises -> Scalar[dtype]],
) raises -> NDArray[dtype]:
    """Reduce short dense lines directly to avoid allocating one array per line.
    """
    var dim = _normalize_axis(axis, a.ndim)
    var extent = a.shape[dim]
    # For longer lines, parallel dispatch and SIMD amortize the slice copy.
    comptime direct_limit = 256
    if (
        a.ndim == 1
        or a.size == 0
        or extent > direct_limit
        or not a.is_c_contiguous()
    ):
        return _reduce_axis[dtype, dtype](a, dim, reduce)

    # Each outer block contains extent rows of stride adjacent elements.
    # Splitting the output into blocks keeps division out of the hot loop.
    var result = NDArray[dtype](a.shape.pop(axis=dim))
    # Contiguity permits arbitrary strides on singleton dimensions.
    var stride = 1 if extent == 1 else Int(a.strides.unsafe_load(dim))
    for block in range(result.size // stride):
        var start = block * stride * extent
        for j in range(stride):
            var acc = a.unsafe_get(start + j)
            for k in range(1, extent):
                var value = a.unsafe_get(start + j + k * stride)
                comptime if product:
                    acc *= value
                else:
                    acc += value
            result.unsafe_set(block * stride + j, acc)
    return result^


def apply_along_axis_reduce_to_int[
    dtype: DType,
    func1d: def[dtype_func: DType](NDArray[dtype_func]) thin raises -> Scalar[
        DType.int
    ],
](a: NDArray[dtype], axis: Int) raises -> NDArray[DType.int]:
    """Apply an `Int`-returning reduction along `axis`, removing it.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call collapsing that line to a single `DType.int` value. When `a`
    is 1-D, the result is a 0-d array. Used as the backend for
    `argmax`/`argmin`'s axis overloads.

    If callbacks fail, raises the error from the first failing slice in
    logical order.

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

    def reduce(slice: NDArray[dtype]) raises -> Scalar[DType.int]:
        return func1d[dtype](slice)

    return _reduce_axis[dtype, DType.int](a, axis, reduce)


def apply_along_axis_reduce[
    dtype: DType,
    func1d: def[dtype_func: DType](NDArray[dtype_func]) thin raises -> Scalar[
        dtype_func
    ],
](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """Apply a same-dtype-returning reduction along `axis`, removing it.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call collapsing that line to a single `Scalar[dtype]` value. When
    `a` is 1-D, the result is a 0-d array. Used as the backend for
    `max`/`min`'s axis overloads, among others.

    If callbacks fail, raises the error from the first failing slice in
    logical order.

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

    def reduce(slice: NDArray[dtype]) raises -> Scalar[dtype]:
        return func1d[dtype](slice)

    return _reduce_axis[dtype, dtype](a, axis, reduce)


def apply_along_axis_reduce_with_dtype[
    dtype: DType,
    returned_dtype: DType,
    func1d: def[dtype_func: DType, returned_dtype_func: DType](
        NDArray[dtype_func]
    ) thin raises -> Scalar[returned_dtype_func],
](a: NDArray[dtype], axis: Int) raises -> NDArray[returned_dtype]:
    """Apply a different-dtype-returning reduction along `axis`, removing it.

    Like `apply_along_axis_reduce`, but `func1d` returns a different
    dtype than its input (e.g. a float mean of an integer array). Calls
    `func1d` once per 1-D line along `axis` (in parallel). When `a` is
    1-D, the result is a 0-d array. Used as the backend for `mean`'s
    and `var`'s axis overloads, among others.

    If callbacks fail, raises the error from the first failing slice in
    logical order.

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

    def reduce(slice: NDArray[dtype]) raises -> Scalar[returned_dtype]:
        return func1d[dtype, returned_dtype](slice)

    return _reduce_axis[dtype, returned_dtype](a, axis, reduce)


def _store_axis_slice[
    dtype: DType, origin: MutOrigin
](
    dst: Pointer[Scalar[dtype], origin],
    i: Int,
    axis: Int,
    shape: NDArrayShape,
    strides: NDArrayStrides,
    contiguous: Bool,
    slice: NDArray[dtype],
) raises:
    var extent = shape[axis]
    if slice.ndim != 1 or slice.size != extent:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "Axis callback must return a 1D array matching the slice"
                    " length."
                ),
                location="apply_along_axis",
            )
        )

    var src_stride = slice.strides[0]
    var dst_stride = strides[axis]

    if contiguous:
        var dest = dst.unsafe_offset(i * extent)
        if src_stride == 1:
            unsafe_memcpy(dest=dest, src=slice.unsafe_ptr(), count=extent)
        else:
            for j in range(extent):
                dest[unsafe_offset=j] = slice.unsafe_get(j * src_stride)
        return

    # The slice index enumerates the other axes in C order. Use the actual
    # destination strides so in-place updates also work on views.
    var offset = 0
    var remaining = i
    for dim in range(shape.ndim - 1, -1, -1):
        if dim != axis:
            offset += (remaining % shape[dim]) * strides[dim]
            remaining //= shape[dim]

    for j in range(extent):
        dst[unsafe_offset=offset + j * dst_stride] = slice.unsafe_get(
            j * src_stride
        )


def _transform_axis[
    dtype: DType, returned_dtype: DType
](
    a: NDArray[dtype],
    axis: Int,
    transform: Some[def(NDArray[dtype]) raises -> NDArray[returned_dtype]],
) raises -> NDArray[returned_dtype]:
    var normalized = _normalize_axis(axis, a.ndim)
    var result = NDArray[returned_dtype](a.shape)
    if a.size == 0:
        return result^

    var count = a.size // a.shape[normalized]
    var shape = result.shape
    var strides = result.strides
    var contiguous = normalized == result.ndim - 1
    var dst = result.unsafe_ptr()

    def apply(
        i: Int, slice: NDArray[dtype]
    ) raises {dst, normalized, shape, strides, contiguous, transform}:
        _store_axis_slice(
            dst, i, normalized, shape, strides, contiguous, transform(slice)
        )

    _apply_axis_slices(a, normalized, count, apply)
    return result^


def apply_along_axis_preserve[
    dtype: DType,
    func1d: def[dtype_func: DType](NDArray[dtype_func]) thin raises -> NDArray[
        dtype_func
    ],
](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """Apply a shape-preserving transform to each 1-D line along `axis`.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call returning a new line of the same length; the result has the
    same shape as `a`. Used as the backend for `sort`'s axis overload.

    If callbacks fail, raises the error from the first failing slice in
    logical order.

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

    def transform(slice: NDArray[dtype]) raises -> NDArray[dtype]:
        return func1d[dtype](slice)

    return _transform_axis[dtype, dtype](a, axis, transform)


def apply_along_axis_inplace[
    dtype: DType,
    func1d: def[dtype_func: DType](mut NDArray[dtype_func]) thin raises -> None,
](mut a: NDArray[dtype], axis: Int) raises -> None:
    """Apply an in-place transform to each 1-D line along `axis`.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call mutating that line in place. Used as the backend for
    `sort_inplace`'s axis overload.

    If callbacks fail, raises the error from the first failing slice in
    logical order.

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
    var normalized = _normalize_axis(axis, a.ndim)
    if a.size == 0:
        return

    var shape = a.shape
    var strides = a.strides
    var count = a.size // shape[normalized]
    var contiguous = a.is_c_contiguous() and normalized == a.ndim - 1
    # Arbitrary views can have overlapping slices even with nonzero strides.
    var serial = not (a.is_c_contiguous() or a.is_f_contiguous())

    var iterator = a.iter_along_axis(axis=normalized)
    var dst = a.unsafe_ptr()

    def apply(
        i: Int,
    ) raises {dst, iterator, normalized, shape, strides, contiguous}:
        var elements = iterator.ith(i)
        func1d[dtype](elements)
        _store_axis_slice(
            dst, i, normalized, shape, strides, contiguous, elements
        )

    _dispatch_axis_slices(count, apply, serial)


def apply_along_axis_indices[
    dtype: DType,
    func1d: def[dtype_func: DType](NDArray[dtype_func]) thin raises -> NDArray[
        DType.int
    ],
](a: NDArray[dtype], axis: Int) raises -> NDArray[DType.int]:
    """Apply an index-array-returning function to each 1-D line along `axis`.

    Calls `func1d` once per 1-D line along `axis` (in parallel), each
    call returning a line of indices the same length as its input; the
    result has the same shape as `a`. Used as the backend for
    `argsort`'s axis overload.

    If callbacks fail, raises the error from the first failing slice in
    logical order.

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

    def transform(slice: NDArray[dtype]) raises -> NDArray[DType.int]:
        return func1d[dtype](slice)

    return _transform_axis[dtype, DType.int](a, axis, transform)

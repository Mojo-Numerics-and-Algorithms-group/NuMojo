# ===----------------------------------------------------------------------=== #
# NuMojo: Averages routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Averages (numojo.routines.statistics.averages).
===============================================
Statistical averages and dispersion measures for arrays.

Implements mean, median, mode, variance, and standard deviation for NDArrays.

Exports
-------
- `mean`: Arithmetic mean.
- `median`: Median value.
- `mode`: Most frequent value.
- `var`/`variance`: Variance.
- `std`/`stddev`: Standard deviation.
- `mean_1d`, `median_1d`, `mode_1d`: Flat-buffer backend for the three
  functions above.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm import vectorize
from std.sys import simd_width_of
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.ndarray import NDArray
from numojo.routines.creation import _0darray
from numojo.routines.functional import (
    apply_along_axis_reduce,
    apply_along_axis_reduce_with_dtype,
)
from numojo.routines.manipulation import (
    _broadcast_back_to,
    ravel,
)
from numojo.routines.math.sums import sum
from numojo.routines.sorting import sort


def _empty_average[dtype: DType](name: StringLiteral) raises -> Scalar[dtype]:
    comptime if dtype.is_floating_point():
        return nan[dtype]()
    else:
        raise Error(
            NumojoError(
                category="value",
                message="Empty average requires a floating-point result",
                location=name,
            )
        )


def mean_1d[
    dtype: DType, //, returned_dtype: DType = DType.float64
](a: NDArray[dtype]) raises -> Scalar[returned_dtype]:
    """
    Calculate the arithmetic average of all items in an array.
    Regardless of the shape of input, it is treated as a 1-d array.
    It is the backend function for `mean`, with or without `axis`.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: A 1-d array.

    Returns:
        A scalar defaulting to float64.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *
        from numojo.routines.statistics.averages import mean_1d

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(mean_1d(a))
        ```
        Output:
        ```
        2.5
        ```
    """

    if a.size == 0:
        return _empty_average[returned_dtype]("mean")

    comptime if dtype.is_integral() or dtype == DType.bool:
        if not a.is_c_contiguous():
            return mean_1d[returned_dtype](a.contiguous())

        # Widen each lane before summing, including the SIMD reduction.
        var total = Float64(0)

        def accumulate[width: Int](i: Int) {mut total, a}:
            total += (
                a.unsafe_load[width=width](i).cast[DType.float64]().reduce_add()
            )

        vectorize[simd_width_of[DType.float64]()](a.size, accumulate)
        return (total / Float64(a.size)).cast[returned_dtype]()
    else:
        return sum(a).cast[returned_dtype]() / Scalar[returned_dtype](a.size)


def mean[
    dtype: DType, //, returned_dtype: DType = DType.float64
](a: NDArray[dtype]) raises -> Scalar[returned_dtype]:
    """
    Calculate the arithmetic average of all items in the array.

    Empty slices yield NaN for floating-point outputs.
    Integer inputs use Float64 for accumulation.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: The input array.

    Returns:
        A scalar defaulting to float64.

    Raises:
        NumojoError: If an empty slice requires an integer result.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.mean(a))
        ```
        Output:
        ```
        2.5
        ```
    """
    return mean_1d[returned_dtype](a)


def mean[
    dtype: DType, //, returned_dtype: DType = DType.float64
](a: NDArray[dtype], axis: Int) raises -> NDArray[returned_dtype]:
    """
    Mean of array elements over a given axis.

    Empty slices yield NaN for floating-point outputs.
    Integer inputs use Float64 for accumulation.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: The input array.
        axis: The axis along which the mean is performed.

    Returns:
        An NDArray of `returned_dtype` with the `axis` dimension removed.

    Raises:
        NumojoError: If `axis` is not in the range [-ndim, ndim).
        NumojoError: If an empty slice requires an integer result.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.mean(a, axis=0))
        ```
        Output:
        ```
        [2.0000 3.0000]
        1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    var normalized_axis = axis
    if axis < 0:
        normalized_axis += a.ndim
    if (normalized_axis < 0) or (normalized_axis >= a.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Error in `mean`: Axis {} not in bound [-{}, {})"
                ).format(axis, a.ndim, a.ndim),
                location="mean",
            )
        )

    return apply_along_axis_reduce_with_dtype[
        dtype, returned_dtype=returned_dtype, func1d=mean_1d
    ](a=a, axis=normalized_axis)


def median_1d[
    dtype: DType, //, returned_dtype: DType = DType.float64
](a: NDArray[dtype]) raises -> Scalar[returned_dtype]:
    """
    Median value of all items an array.
    Regardless of the shape of input, it is treated as a 1-d array.

    Parameters:
         dtype: The element type.
         returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: A 1-d array.

    Returns:
        The median of all items as a scalar of `returned_dtype`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *
        from numojo.routines.statistics.averages import median_1d

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(median_1d(a))
        ```
        Output:
        ```
        2.5
        ```
    """

    if a.size == 0:
        return _empty_average[returned_dtype]("median")

    var sorted_array = sort(a)

    if a.size % 2 == 1:
        return sorted_array.item(a.size // 2).cast[returned_dtype]()

    var left = sorted_array.item(a.size // 2 - 1)
    var right = sorted_array.item(a.size // 2)
    return (
        (left.cast[DType.float64]() + right.cast[DType.float64]()) / 2
    ).cast[returned_dtype]()


def median[
    dtype: DType, //, returned_dtype: DType = DType.float64
](a: NDArray[dtype]) raises -> Scalar[returned_dtype]:
    """
    Median value of all items of an array.

    Empty slices yield NaN for floating-point outputs.
    Integer inputs use Float64 for the middle-pair average.

    Parameters:
         dtype: The element type.
         returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: The input array, flattened before the median is computed.

    Returns:
        The median of all items as a scalar of `returned_dtype`.

    Raises:
        NumojoError: If an empty slice requires an integer result.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.median(a))
        ```
        Output:
        ```
        2.5
        ```
    """

    return median_1d[returned_dtype](a)


def median[
    dtype: DType, //, returned_dtype: DType = DType.float64
](a: NDArray[dtype], axis: Int) raises -> NDArray[returned_dtype]:
    """
    Returns median of the array elements along the given axis.

    Empty slices yield NaN for floating-point outputs.
    Integer inputs use Float64 for the middle-pair average.

    Parameters:
         dtype: The element type.
         returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: The input array.
        axis: The axis along which the median is performed.

    Returns:
        An NDArray of `returned_dtype` with the `axis` dimension removed.

    Raises:
        NumojoError: If `axis` is not in the range [-ndim, ndim).
        NumojoError: If an empty slice requires an integer result.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.median(a, axis=1))
        ```
        Output:
        ```
        [1.5000 3.5000]
        1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """
    var normalized_axis = axis
    if axis < 0:
        normalized_axis += a.ndim
    if (normalized_axis < 0) or (normalized_axis >= a.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Error in `mean`: Axis {} not in bound [-{}, {})"
                ).format(axis, a.ndim, a.ndim),
                location="median",
            )
        )
    return apply_along_axis_reduce_with_dtype[
        dtype, returned_dtype=returned_dtype, func1d=median_1d
    ](a=a, axis=normalized_axis)


def mode_1d[dtype: DType](a: NDArray[dtype]) raises -> Scalar[dtype]:
    """
    Returns mode of all items of an array.
    Regardless of the shape of input, it is treated as a 1-d array.

    Parameters:
        dtype: The element type.

    Args:
        a: The input array, treated as 1-d.

    Returns:
        The most frequent value as a scalar of `dtype`. If several values
        occur equally often, the smallest of them is returned.

    Raises:
        NumojoError: If the input is empty.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *
        from numojo.routines.statistics.averages import mode_1d

        def main() raises:
            var a = nm.array[i64]("[[1, 2, 2], [3, 3, 2]]")
            print(mode_1d(a))
        ```
        Output:
        ```
        2
        ```
    """

    if a.size == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Cannot compute the mode of an empty array",
                location="mode",
            )
        )
    var sorted_array: NDArray[dtype] = sort(a)
    var max_count = 0
    var mode_value = sorted_array.item(0)
    var current_count = 1

    for i in range(1, a.size):
        if sorted_array[i] == sorted_array[i - 1]:
            current_count += 1
        else:
            if current_count > max_count:
                max_count = current_count
                mode_value = sorted_array.item(i - 1)
            current_count = 1

    if current_count > max_count:
        mode_value = sorted_array.item(a.size - 1)

    return mode_value


def mode[dtype: DType](array: NDArray[dtype]) raises -> Scalar[dtype]:
    """
    Mode of all items of an array.

    Parameters:
        dtype: The element type.

    Args:
        array: The input array, flattened before the mode is computed.

    Returns:
        The most frequent value as a scalar of `dtype`. If several values
        occur equally often, the smallest of them is returned.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2, 2], [3, 3, 2]]")
            print(nm.mode(a))
        ```
        Output:
        ```
        2
        ```
    """

    return mode_1d(ravel(array))


def mode[dtype: DType](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """
    Returns mode of the array elements along the given axis.

    Parameters:
        dtype: The element type.

    Args:
        a: The input array.
        axis: The axis along which the mode is performed.

    Returns:
        An NDArray of `dtype` with the `axis` dimension removed. Ties are
        resolved in favor of the smallest value.

    Raises:
        NumojoError: If `axis` is not in the range [-ndim, ndim).

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2, 2], [3, 3, 2]]")
            print(nm.mode(a, axis=0))
        ```
        Output:
        ```
        [     1      2      2]
        1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
        ```
    """

    var normalized_axis = axis
    if axis < 0:
        normalized_axis += a.ndim
    if (normalized_axis < 0) or (normalized_axis >= a.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Error in `mean`: Axis {} not in bound [-{}, {})"
                ).format(axis, a.ndim, a.ndim),
                location="mode",
            )
        )

    return apply_along_axis_reduce[dtype, func1d=mode_1d](
        a=a, axis=normalized_axis
    )


def stddev[
    dtype: DType, //, returned_dtype: DType = DType.float64
](A: NDArray[dtype], ddof: Int = 0) raises -> Scalar[returned_dtype]:
    """
    Compute the standard deviation of all items in the array.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        A: The input array.
        ddof: Delta degree of freedom. The divisor is `size - ddof`.

    Returns:
        The standard deviation of all items as a scalar of `returned_dtype`.

    Raises:
        NumojoError: If `ddof` is not smaller than the number of elements.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.stddev(a))
        ```
        Output:
        ```
        1.118033988749895
        ```
    """

    return variance[returned_dtype](A, ddof=ddof) ** 0.5


def stddev[
    dtype: DType, //, returned_dtype: DType = DType.float64
](A: NDArray[dtype], axis: Int, ddof: Int = 0) raises -> NDArray[
    returned_dtype
]:
    """
    Computes the standard deviation along the axis.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        A: The input array.
        axis: The axis along which the standard deviation is computed.
        ddof: Delta degree of freedom. The divisor is `A.shape[axis] - ddof`.

    Returns:
        An NDArray of `returned_dtype` with the `axis` dimension removed.

    Raises:
        NumojoError: If the axis is out of bounds.
        NumojoError: If ddof is not smaller than the size of the axis.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.stddev(a, axis=0))
        ```
        Output:
        ```
        [1.0000 1.0000]
        1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    return variance[returned_dtype](A, axis=axis, ddof=ddof) ** Scalar[
        returned_dtype
    ](0.5)


def variance[
    dtype: DType, //, returned_dtype: DType = DType.float64
](A: NDArray[dtype], ddof: Int = 0) raises -> Scalar[returned_dtype]:
    """
    Compute the variance of all items in the array.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        A: The input array.
        ddof: Delta degree of freedom. The divisor is `size - ddof`.

    Returns:
        The variance of all items as a scalar of `returned_dtype`.

    Raises:
        NumojoError: If `ddof` is not smaller than the number of elements.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.variance(a))
            print(nm.variance(a, ddof=1))
        ```
        Output:
        ```
        1.25
        1.6666666666666667
        ```
    """

    if ddof >= A.size:
        raise Error(
            NumojoError(
                category="value",
                message=String("ddof {} should be smaller than size {}").format(
                    ddof, A.size
                ),
                location="variance",
            )
        )

    var deviations = A.astype[returned_dtype]() - mean[returned_dtype](A)
    return sum(deviations * deviations) / Scalar[returned_dtype](A.size - ddof)


def variance[
    dtype: DType, //, returned_dtype: DType = DType.float64
](A: NDArray[dtype], axis: Int, ddof: Int = 0) raises -> NDArray[
    returned_dtype
]:
    """
    Computes the variance along the axis.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        A: The input array.
        axis: The axis along which the variance is computed.
        ddof: Delta degree of freedom. The divisor is `A.shape[axis] - ddof`.

    Returns:
        An NDArray of `returned_dtype` with the `axis` dimension removed.

    Raises:
        NumojoError: If the axis is out of bounds.
        NumojoError: If ddof is not smaller than the size of the axis.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1, 2], [3, 4]]")
            print(nm.variance(a, axis=1))
        ```
        Output:
        ```
        [0.2500 0.2500]
        1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    var normalized_axis = axis
    if normalized_axis < 0:
        normalized_axis += A.ndim
    if (normalized_axis >= A.ndim) or (normalized_axis < 0):
        raise Error(
            NumojoError(
                category="index",
                message=String("Axis {} out of bounds!").format(axis),
                location="variance",
            )
        )

    if A.ndim == 1:
        return _0darray[returned_dtype](variance[returned_dtype](A, ddof=ddof))

    var extent = A.shape[normalized_axis]
    if A.size == 0:
        var result_shape = A.shape.pop(axis=normalized_axis)
        if result_shape.size() == 0:
            return NDArray[returned_dtype](result_shape)

    if ddof >= extent:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "ddof ({}) should be smaller than size ({}) of axis ({})"
                ).format(ddof, extent, normalized_axis),
                location="variance",
            )
        )

    var averages = mean[returned_dtype](A, axis=normalized_axis)
    var deviations = A.astype[returned_dtype]() - _broadcast_back_to(
        averages, A.shape, axis=normalized_axis
    )
    return sum(deviations * deviations, axis=normalized_axis) / Scalar[
        returned_dtype
    ](extent - ddof)

# ===----------------------------------------------------------------------=== #
# NuMojo: Array creation routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Creation routines (numojo.routines.creation).
=============================================
Functions for creating and initializing NDArray and ComplexNDArray objects.

This module provides convenient factory functions for creating arrays with various
initialization strategies (zeros, ones, empty, full, linspace, etc.) and helper
functions for array generation from Python objects and mathematical sequences.

Exports
-------
- `arange`: Evenly spaced values in interval.
- `linspace`: Values spaced linearly in interval.
- `logspace`: Values spaced logarithmically in interval.
- `zeros`: Array filled with zeros.
- `ones`: Array filled with ones.
- `full`: Array filled with constant value.
- `empty`: Uninitialized array.
- `array`: Create from Python object or scalar.
- `astype`: Cast an NDArray to a different dtype.
- `diag`: Extract a diagonal or construct a diagonal array.
- `diagflat`: Create a 2-D array with the flattened input as the diagonal.
- `empty_like`: Uninitialized array with the shape of another array.
- `eye`: 2-D array with ones on the diagonal.
- `fromstring`: Create from a string representation of an ndarray.
- `full_like`: Array filled with a constant value, shaped like another array.
- `geomspace`: Values spaced geometrically (log scale) in interval.
- `identity`: Square identity matrix.
- `meshgrid`: Coordinate matrices from coordinate vectors.
- `ones_like`: Array of ones with the shape of another array.
- `tri`: Lower triangular matrix of ones.
- `tril`: Zero out elements above the k-th diagonal.
- `triu`: Zero out elements below the k-th diagonal.
- `vander`: Vandermonde matrix.
- `zeros_like`: Array of zeros with the shape of another array.
"""

# TODO: Implement axis argument for creation functions.
# TODO: Separate `array(object)` and `NDArray.__init__(shape)`.
# TODO: Use `ShapeLike` trait to reduce function overloads.
# TODO: Simplify complex number overloads into real method composition.

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm import vectorize
from max.algorithm import parallelize
from std.math import pow
from std.collections import Dict
from std.collections.optional import Optional
from std.memory import (
    unsafe_memset_zero,
    unsafe_memset,
    unsafe_memcpy,
)
from std.python import PythonObject, Python
from std.sys import simd_width_of

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.complex.complex_ndarray import ComplexNDArray
from numojo.core.complex.complex_simd import ComplexSIMD
from numojo.core.dtype.complex_dtype import ComplexDType
from numojo.core.error import NumojoError
from numojo.core.layout import Flags, NDArrayShape
from numojo.core.layout.ndstrides import NDArrayStrides
from numojo.core.memory import DataContainer
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import ComplexScalar, Shape


# ===----------------------------------------------------------------------=== #
# Numerical ranges
# ===----------------------------------------------------------------------=== #
def arange[
    dtype: DType = DType.float64
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    step: Scalar[dtype] = Scalar[dtype](1),
) raises -> NDArray[dtype]:
    """
    Generate evenly spaced values within a given interval.

    Parameters:
        dtype: Datatype of the output array.

    Args:
        start: Start value (inclusive).
        stop: End value (exclusive).
        step: Step size between consecutive elements (default 1).

    Returns:
        A NDArray of `dtype` with elements in range [start, stop) with step increments.

    Examples:
        ```mojo
        import numojo as nm

        # Basic usage
        var arr = nm.arange[nm.f64](0.0, 10.0, 2.0)
        print(arr)  # [0.0, 2.0, 4.0, 6.0, 8.0]

        # With negative step
        var arr2 = nm.arange[nm.f64](10.0, 0.0, -2.0)
        print(arr2)  # [10.0, 8.0, 6.0, 4.0, 2.0]
        ```
    """
    var num: Int = ((stop - start) / step).__int__()
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))
    for idx in range(num):
        result.unsafe_set(idx, start + step * Scalar[dtype](idx))

    return result^


def arange[
    dtype: DType = DType.float64
](stop: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Generate evenly spaced values from 0 to stop.

    Overload with start=0 and step=1 for convenience.

    Parameters:
        dtype: Datatype of the output array.

    Args:
        stop: End value (exclusive).

    Returns:
        A NDArray of `dtype` with elements [0, 1, 2, ..., stop-1].

    Examples:
        ```mojo
        import numojo as nm

        var arr = nm.arange[nm.f64](5.0)
        print(arr)  # [0.0, 1.0, 2.0, 3.0, 4.0]
        ```
    """

    var size: Int = Int(stop)  # TODO: Handle negative values.
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(size))
    for i in range(size):
        result.unsafe_set(i, Scalar[dtype](i))

    return result^


def arange[
    cdtype: ComplexDType = ComplexDType.float64,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    step: ComplexSIMD[cdtype] = ComplexSIMD[cdtype](1, 1),
) raises -> ComplexNDArray[cdtype]:
    """
    Generate evenly spaced complex values within a given interval.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        start: Start value (inclusive).
        stop: End value (exclusive).
        step: Step size between consecutive elements (default 1+1j).

    Returns:
        A ComplexNDArray of `cdtype` with elements in range [start, stop) with step increments.

    Raises:
        NumojoError: If the real and imaginary parts imply a different number of elements.

    Examples:
        ```mojo
        import numojo as nm

        var start = nm.CScalar[nm.cf64](0.0, 0.0)
        var stop = nm.CScalar[nm.cf64](5.0, 5.0)
        var step = nm.CScalar[nm.cf64](1.0, 1.0)
        var arr = nm.arange[nm.cf64](start, stop, step)
        ```
    """
    var num_re: Int = ((stop.re - start.re) / step.re).__int__()
    var num_im: Int = ((stop.im - start.im) / step.im).__int__()
    if num_re != num_im:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "Number of real and imaginary parts are not equal {} != {}"
                ).format(num_re, num_im),
                location="arange",
            )
        )
    var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](Shape(num_re))
    for idx in range(num_re):
        result.store[width=1](
            idx,
            ComplexSIMD[cdtype](
                start.re + step.re * Scalar[cdtype.dtype](idx),
                start.im + step.im * Scalar[cdtype.dtype](idx),
            ),
        )

    return result^


def arange[
    cdtype: ComplexDType = ComplexDType.float64,
](stop: ComplexSIMD[cdtype]) raises -> ComplexNDArray[cdtype]:
    """
    Generate evenly spaced complex values from 0 to stop.

    Overload with start=0+0j and step=1+1j for convenience.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        stop: End value (exclusive).

    Returns:
        A ComplexNDArray of `cdtype` with elements from origin to stop.
    Raises:
        NumojoError: If the real and imaginary parts of `stop` are not equal.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var stop = nm.ComplexSIMD[cf64](3.0, 3.0)
            var arr = nm.arange[cf64](stop)
            print(arr)
        ```
        Output:
        ```
        [(0.00 + 0.00j) (1.00 + 1.00j) (2.00 + 2.00j)]
        1D-array  ShapeShape: (3)  ndim: 1  StridesStrides: (1)  ndim: 1  DType: cf64  C-cont: True  F-cont: True  own data: True
        ```
    """
    var size_re = Int(stop.re)
    var size_im = Int(stop.im)
    if size_re != size_im:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "Number of real and imaginary parts are not equal {} != {}"
                ).format(size_re, size_im),
                location="arange",
            )
        )

    var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](Shape(size_re))
    for i in range(size_re):
        result.store[width=1](
            i,
            ComplexSIMD[cdtype](Scalar[cdtype.dtype](i)),
        )

    return result^


# ===----------------------------------------------------------------------=== #
# Linear Spacing NDArray Generation
# ===----------------------------------------------------------------------=== #
def linspace[
    dtype: DType = DType.float64,
    parallel: Bool = False,
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    num: Int = 50,
    endpoint: Bool = True,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """
    Generate evenly spaced numbers over a specified interval.

    Parameters:
        dtype: Datatype of the output array (must be floating-point).
        parallel: Whether to use parallelization for computation (default False).

    Args:
        start: Starting value of the sequence.
        stop: End value of the sequence.
        num: Number of samples to generate (default 50).
        endpoint: Whether to include `stop` in the result (default True).

    Returns:
        A NDArray of `dtype` with `num` evenly spaced elements between `start` and `stop`.

    Examples:
        ```mojo
        import numojo as nm

        # Basic usage
        var arr = nm.linspace[nm.f64](0.0, 10.0, 5)
        print(arr)  # [0.0, 2.5, 5.0, 7.5, 10.0]

        # Without endpoint
        var arr2 = nm.linspace[nm.f64](0.0, 10.0, 5, endpoint=False)
        print(arr2)  # [0.0, 2.0, 4.0, 6.0, 8.0]

        # Parallel computation for large arrays
        var large = nm.linspace[nm.f64, parallel=True](0.0, 1000.0, 10000)
        ```
    """

    comptime if parallel:
        return _linspace_parallel[dtype](start, stop, num, endpoint)
    else:
        return _linspace_serial[dtype](start, stop, num, endpoint)


def _linspace_serial[
    dtype: DType = DType.float64
](
    start: SIMD[dtype, 1],
    stop: SIMD[dtype, 1],
    num: Int,
    endpoint: Bool = True,
) raises -> NDArray[dtype]:
    """
    Generate a linearly spaced NDArray of `num` elements between `start` and `stop` using naive for loop.

    Parameters:
        dtype: Datatype of the output NDArray elements.

    Args:
        start: The starting value of the NDArray.
        stop: The ending value of the NDArray.
        num: The number of elements in the NDArray.
        endpoint: Whether to include the `stop` value in the NDArray. Defaults to True.

    Returns:
        A NDArray of `dtype` with `num` linearly spaced elements between `start` and `stop`.
    """
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))

    if endpoint:
        var step: SIMD[dtype, 1] = (stop - start) / Scalar[dtype](num - 1)
        for i in range(num):
            result.unsafe_set(i, start + step * Scalar[dtype](i))

    else:
        var step: SIMD[dtype, 1] = (stop - start) / Scalar[dtype](num)
        for i in range(num):
            result.unsafe_set(i, start + step * Scalar[dtype](i))

    return result^


def _linspace_parallel[
    dtype: DType = DType.float64
](
    start: SIMD[dtype, 1], stop: SIMD[dtype, 1], num: Int, endpoint: Bool = True
) raises -> NDArray[dtype]:
    """
    Generate a linearly spaced NDArray of `num` elements between `start` and `stop` using parallelization.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        start: The starting value of the NDArray.
        stop: The ending value of the NDArray.
        num: The number of elements in the NDArray.
        endpoint: Whether to include the `stop` value in the NDArray. Defaults to True.

    Returns:
        A NDArray of `dtype` with `num` linearly spaced elements between `start` and `stop`.
    """
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))
    comptime nelts = simd_width_of[dtype]()

    if endpoint:
        var denominator: SIMD[dtype, 1] = Scalar[dtype](num) - 1.0
        var step: SIMD[dtype, 1] = (stop - start) / denominator

        def parallelized_linspace(
            idx: Int,
        ) {mut result, imm start, imm step} -> None:
            result.unsafe_set(idx, start + step * Scalar[dtype](idx))

        parallelize(parallelized_linspace, num)

    else:
        var step: SIMD[dtype, 1] = (stop - start) / Scalar[dtype](num)

        def parallelized_linspace1(
            idx: Int,
        ) {mut result, imm start, imm step} -> None:
            result.unsafe_set(idx, start + step * Scalar[dtype](idx))

        parallelize(parallelized_linspace1, num)

    return result^


def linspace[
    cdtype: ComplexDType = ComplexDType.float64,
    parallel: Bool = False,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int = 50,
    endpoint: Bool = True,
) raises -> ComplexNDArray[cdtype]:
    """
    Generate evenly spaced complex numbers over a specified interval.

    Parameters:
        cdtype: Complex datatype of the output array (must be floating-point).
        parallel: Whether to use parallelization for computation (default False).

    Args:
        start: Starting complex value of the sequence.
        stop: End complex value of the sequence.
        num: Number of samples to generate (default 50).
        endpoint: Whether to include `stop` in the result (default True).

    Returns:
        A ComplexNDArray of `cdtype` with `num` evenly spaced elements between `start` and `stop`.

    Examples:
        ```mojo
        import numojo as nm

        var start = nm.CScalar[nm.cf64](0.0, 0.0)
        var stop = nm.CScalar[nm.cf64](10.0, 10.0)
        var arr = nm.linspace[nm.cf64](start, stop, 5)
        ```
    """
    comptime assert (
        not cdtype.is_integral()
    ), "numojo.linspace requires floating-point complex dtype."

    comptime if parallel:
        return _linspace_parallel[cdtype](start, stop, num, endpoint)
    else:
        return _linspace_serial[cdtype](start, stop, num, endpoint)


def _linspace_serial[
    cdtype: ComplexDType = ComplexDType.float64,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int,
    endpoint: Bool = True,
) raises -> ComplexNDArray[cdtype]:
    """
    Generate a linearly spaced NDArray of `num` elements between `start` and `stop` using naive for loop.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        start: The starting value of the NDArray.
        stop: The ending value of the NDArray.
        num: The number of elements in the NDArray.
        endpoint: Whether to include the `stop` value in the NDArray. Defaults to True.

    Returns:
        A ComplexNDArray of `dtype` with `num` linearly spaced elements between `start` and `stop`.
    """
    comptime dtype: DType = cdtype.dtype
    var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](Shape(num))

    if endpoint:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](
            num - 1
        )
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](
            num - 1
        )
        for i in range(num):
            result.store[width=1](
                i,
                ComplexSIMD[cdtype](
                    start.re + step_re * Scalar[dtype](i),
                    start.im + step_im * Scalar[dtype](i),
                ),
            )

    else:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](num)
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](num)
        for i in range(num):
            result.store[width=1](
                i,
                ComplexSIMD[cdtype](
                    start.re + step_re * Scalar[dtype](i),
                    start.im + step_im * Scalar[dtype](i),
                ),
            )

    return result^


def _linspace_parallel[
    cdtype: ComplexDType = ComplexDType.float64,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int,
    endpoint: Bool = True,
) raises -> ComplexNDArray[cdtype]:
    """
    Generate a linearly spaced ComplexNDArray of `num` elements between `start` and `stop` using parallelization.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        start: The starting value of the ComplexNDArray.
        stop: The ending value of the ComplexNDArray.
        num: The number of elements in the ComplexNDArray.
        endpoint: Whether to include the `stop` value in the ComplexNDArray. Defaults to True.

    Returns:
        A ComplexNDArray of `dtype` with `num` linearly spaced elements between `start` and `stop`.
    """
    comptime dtype: DType = cdtype.dtype
    comptime nelts = simd_width_of[dtype]()
    var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](Shape(num))

    if endpoint:
        var denominator: Scalar[dtype] = Scalar[dtype](num) - 1.0
        var step_re: Scalar[dtype] = (stop.re - start.re) / denominator
        var step_im: Scalar[dtype] = (stop.im - start.im) / denominator

        # need better error handling here later
        def parallelized_linspace(
            idx: Int,
        ) {mut result, imm start, imm step_re, imm step_im} -> None:
            try:
                result.store[width=1](
                    idx,
                    ComplexSIMD[cdtype](
                        start.re + step_re * Scalar[dtype](idx),
                        start.im + step_im * Scalar[dtype](idx),
                    ),
                )
            except:
                print("Error in parallelized_linspace")

        parallelize(parallelized_linspace, num)

    else:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](num)
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](num)

        def parallelized_linspace1(
            idx: Int,
        ) {mut result, imm start, imm step_re, imm step_im} -> None:
            try:
                result.store[width=1](
                    idx,
                    ComplexSIMD[cdtype](
                        start.re + step_re * Scalar[dtype](idx),
                        start.im + step_im * Scalar[dtype](idx),
                    ),
                )
            except:
                print("Error in parallelized_linspace1")

        parallelize(parallelized_linspace1, num)

    return result^


# ===----------------------------------------------------------------------=== #
# Logarithmic Spacing NDArray Generation
# ===----------------------------------------------------------------------=== #
def logspace[
    dtype: DType = DType.float64,
    parallel: Bool = False,
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    num: Int,
    endpoint: Bool = True,
    base: Scalar[dtype] = 10.0,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """
    Generate logarithmically spaced numbers over a specified interval.

    The sequence starts at base^start and ends at base^stop.

    Parameters:
        dtype: Datatype of the output array (must be floating-point).
        parallel: Whether to use parallelization for computation (default False).

    Args:
        start: Base^start is the starting value of the sequence.
        stop: Base^stop is the final value of the sequence.
        num: Number of samples to generate.
        endpoint: Whether to include base^stop in the result (default True).
        base: The base of the logarithm (default 10.0).

    Returns:
        A NDArray of `dtype` with `num` logarithmically spaced elements.

    Examples:
        ```mojo
        import numojo as nm

        # Logarithmic spacing from 10^0 to 10^3
        var arr = nm.logspace[nm.f64](0.0, 3.0, 4)
        print(arr)  # [1.0, 10.0, 100.0, 1000.0]

        # Base 2 logarithmic spacing
        var arr2 = nm.logspace[nm.f64](0.0, 4.0, 5, base=2.0)
        print(arr2)  # [1.0, 2.0, 4.0, 8.0, 16.0]
        ```
    """

    comptime if parallel:
        return _logspace_parallel[dtype](
            start,
            stop,
            num,
            base,
            endpoint,
        )
    else:
        return _logspace_serial[dtype](
            start,
            stop,
            num,
            base,
            endpoint,
        )


def _logspace_serial[
    dtype: DType = DType.float64
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    num: Int,
    base: Scalar[dtype],
    endpoint: Bool = True,
) raises -> NDArray[dtype]:
    """
    Generate a logarithmic spaced NDArray of `num` elements between `start` and `stop` using naive for loop.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        start: The starting value of the NDArray.
        stop: The ending value of the NDArray.
        num: The number of elements in the NDArray.
        base: Base value of the logarithm, defaults to 10.
        endpoint: Whether to include the `stop` value in the NDArray. Defaults to True.

    Returns:
        A NDArray of `dtype` with `num` logarithmic spaced elements between `start` and `stop`.
    """
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))

    if endpoint:
        var step: Scalar[dtype] = (stop - start) / Scalar[dtype](num - 1)
        for i in range(num):
            result.unsafe_set(i, base ** (start + step * Scalar[dtype](i)))
    else:
        var step: Scalar[dtype] = (stop - start) / Scalar[dtype](num)
        for i in range(num):
            result.unsafe_set(i, base ** (start + step * Scalar[dtype](i)))
    return result^


def _logspace_parallel[
    dtype: DType = DType.float64
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    num: Int,
    base: Scalar[dtype],
    endpoint: Bool = True,
) raises -> NDArray[dtype]:
    """
    Generate a logarithmic spaced NDArray of `num` elements between `start` and `stop` using parallelization.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        start: The starting value of the NDArray.
        stop: The ending value of the NDArray.
        num: The number of elements in the NDArray.
        base: Base value of the logarithm, defaults to 10.
        endpoint: Whether to include the `stop` value in the NDArray. Defaults to True.

    Returns:
        A NDArray of `dtype` with `num` logarithmic spaced elements between `start` and `stop`.
    """
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))

    if endpoint:
        var step: Scalar[dtype] = (stop - start) / Scalar[dtype](num - 1)

        def parallelized_logspace(
            idx: Int,
        ) {mut result, start, base, step} -> None:
            result.unsafe_set(idx, base ** (start + step * Scalar[dtype](idx)))

        parallelize(parallelized_logspace, num)

    else:
        var step: Scalar[dtype] = (stop - start) / Scalar[dtype](num)

        def parallelized_logspace1(
            idx: Int,
        ) {mut result, base, start, step} -> None:
            result.unsafe_set(idx, base ** (start + step * Scalar[dtype](idx)))

        parallelize(parallelized_logspace1, num)

    return result^


def logspace[
    cdtype: ComplexDType = ComplexDType.float64,
    parallel: Bool = False,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int,
    endpoint: Bool = True,
    base: ComplexSIMD[cdtype] = ComplexSIMD[cdtype](10.0, 0.0),
) raises -> ComplexNDArray[cdtype] where cdtype.dtype.is_floating_point():
    """
    Generate logarithmically spaced complex numbers over a specified interval.

    The sequence starts at base^start and ends at base^stop.

    Parameters:
        cdtype: Complex datatype of the output array (must be floating-point).
        parallel: Whether to use parallelization for computation (default False).

    Args:
        start: Base^start is the starting complex value of the sequence.
        stop: Base^stop is the final complex value of the sequence.
        num: Number of samples to generate.
        endpoint: Whether to include base^stop in the result (default True).
        base: The complex base of the logarithm (default 10+0j).

    Returns:
        A ComplexNDArray of `cdtype` with `num` logarithmically spaced elements.

    Examples:
        ```mojo
        import numojo as nm

        var start = nm.ComplexSIMD[nm.cf64](0.0, 0.0)
        var stop = nm.ComplexSIMD[nm.cf64](2.0, 0.0)
        var values = nm.logspace[nm.cf64](start, stop, 3)
        # [1+0j, 10+0j, 100+0j]
        ```
    """
    if parallel:
        return _logspace_parallel[cdtype](
            start,
            stop,
            num,
            base,
            endpoint,
        )
    else:
        return _logspace_serial[cdtype](
            start,
            stop,
            num,
            base,
            endpoint,
        )


def _logspace_serial[
    cdtype: ComplexDType = ComplexDType.float64,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int,
    base: ComplexSIMD[cdtype],
    endpoint: Bool = True,
) raises -> ComplexNDArray[cdtype] where cdtype.dtype.is_floating_point():
    """
    Generate a logarithmic spaced ComplexNDArray of `num` elements between `start` and `stop` using naive for loop.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        start: The starting value of the ComplexNDArray.
        stop: The ending value of the ComplexNDArray.
        num: The number of elements in the ComplexNDArray.
        base: Base value of the logarithm, defaults to 10.
        endpoint: Whether to include the `stop` value in the ComplexNDArray. Defaults to True.

    Returns:
        A ComplexNDArray of `dtype` with `num` logarithmic spaced elements between `start` and `stop`.
    """
    comptime dtype: DType = cdtype.dtype
    var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](
        NDArrayShape(num)
    )

    if endpoint:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](
            num - 1
        )
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](
            num - 1
        )
        for i in range(num):
            var exponent = ComplexSIMD[cdtype](
                start.re + step_re * Scalar[dtype](i),
                start.im + step_im * Scalar[dtype](i),
            )
            result.store[1](
                i,
                base**exponent,
            )
    else:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](num)
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](num)
        for i in range(num):
            var exponent = ComplexSIMD[cdtype](
                start.re + step_re * Scalar[dtype](i),
                start.im + step_im * Scalar[dtype](i),
            )
            result.store[1](
                i,
                base**exponent,
            )
    return result^


def _logspace_parallel[
    cdtype: ComplexDType = ComplexDType.float64,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int,
    base: ComplexSIMD[cdtype],
    endpoint: Bool = True,
) raises -> ComplexNDArray[cdtype] where cdtype.dtype.is_floating_point():
    """
    Generate a logarithmic spaced ComplexNDArray of `num` elements between `start` and `stop` using parallelization.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        start: The starting value of the ComplexNDArray.
        stop: The ending value of the ComplexNDArray.
        num: The number of elements in the ComplexNDArray.
        base: Base value of the logarithm, defaults to 10.
        endpoint: Whether to include the `stop` value in the ComplexNDArray. Defaults to True.

    Returns:
        A ComplexNDArray of `dtype` with `num` logarithmic spaced elements between `start` and `stop`.
    """
    comptime dtype: DType = cdtype.dtype
    var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](
        NDArrayShape(num)
    )

    if endpoint:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](
            num - 1
        )
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](
            num - 1
        )

        def parallelized_logspace(
            idx: Int,
        ) {mut result, base, start, step_re, step_im} -> None:
            try:
                var exponent = ComplexSIMD[cdtype](
                    start.re + step_re * Scalar[dtype](idx),
                    start.im + step_im * Scalar[dtype](idx),
                )
                result.store[1](
                    idx,
                    base**exponent,
                )
            except:
                print("Error in parallelized_logspace")

        parallelize(parallelized_logspace, num)

    else:
        var step_re: Scalar[dtype] = (stop.re - start.re) / Scalar[dtype](num)
        var step_im: Scalar[dtype] = (stop.im - start.im) / Scalar[dtype](num)

        def parallelized_logspace1(
            idx: Int,
        ) {mut result, base, start, step_re, step_im} -> None:
            try:
                var exponent = ComplexSIMD[cdtype](
                    start.re + step_re * Scalar[dtype](idx),
                    start.im + step_im * Scalar[dtype](idx),
                )
                result.store[1](
                    idx,
                    base**exponent,
                )
            except:
                print("Error in parallelized_logspace")

        parallelize(parallelized_logspace1, num)

    return result^


# ! Outputs wrong values for Integer type, works fine for float type.
def geomspace[
    dtype: DType = DType.float64
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    num: Int,
    endpoint: Bool = True,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """
    Generate numbers spaced evenly on a log scale (geometric progression).

    Parameters:
        dtype: Datatype of the output array (must be floating-point).

    Args:
        start: The starting value of the sequence.
        stop: The final value of the sequence.
        num: Number of samples to generate.
        endpoint: Whether to include `stop` in the result (default True).

    Returns:
        A NDArray of `dtype` with `num` geometrically spaced elements between `start` and `stop`.

    Notes:
        This is similar to logspace, but with endpoints specified directly.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.geomspace[f64](1.0, 1000.0, 4)
            print(arr)
        ```
        Output:
        ```
        [1.0000 10.0000 100.0000 1000.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """
    var a: Scalar[dtype] = start

    if endpoint:
        var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))
        var base: Scalar[dtype] = stop / start
        var power: Scalar[dtype] = 1 / Scalar[dtype](num - 1)
        var r: Scalar[dtype] = base**power
        for i in range(num):
            result.unsafe_set(i, a * r**i)
        return result^

    else:
        var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(num))
        var base: Scalar[dtype] = stop / start
        var power: Scalar[dtype] = 1 / Scalar[dtype](num)
        var r: Scalar[dtype] = base**power
        for i in range(num):
            result.unsafe_set(i, a * r**i)
        return result^


def geomspace[
    cdtype: ComplexDType = ComplexDType.float64,
](
    start: ComplexSIMD[cdtype],
    stop: ComplexSIMD[cdtype],
    num: Int,
    endpoint: Bool = True,
) raises -> ComplexNDArray[cdtype] where cdtype.dtype.is_floating_point():
    """
    Generate complex numbers spaced evenly on a log scale (geometric progression).

    Parameters:
        cdtype: Complex datatype of the output array (must be floating-point).

    Args:
        start: The starting complex value of the sequence.
        stop: The final complex value of the sequence.
        num: Number of samples to generate.
        endpoint: Whether to include `stop` in the result (default True).

    Returns:
        A ComplexNDArray of `cdtype` with `num` geometrically spaced elements between `start` and `stop`.

    Notes:
        This is similar to logspace, but with endpoints specified directly.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var start = nm.ComplexSIMD[cf64](1.0, 0.0)
            var stop = nm.ComplexSIMD[cf64](16.0, 0.0)
            var values = nm.geomspace[cf64](start, stop, 5)
            print(values)
        ```
        Output:
        ```
        [(1.00 + 0.00j) (2.00 + 0.00j) (4.00 + 0.00j) (8.00 + 0.00j) (16.00 + 0.00j)]
        1D-array  ShapeShape: (5)  ndim: 1  StridesStrides: (1)  ndim: 1  DType: cf64  C-cont: True  F-cont: True  own data: True
        ```
    """
    comptime dtype: DType = cdtype.dtype
    var a: ComplexSIMD[cdtype] = start

    if endpoint:
        var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](
            NDArrayShape(num)
        )
        var base: ComplexSIMD[cdtype] = stop / start
        var power: Scalar[dtype] = 1 / Scalar[dtype](num - 1)
        var r: ComplexSIMD[cdtype] = base**power
        for i in range(num):
            result.store[1](i, a * r**i)
        return result^

    else:
        var result: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](
            NDArrayShape(num)
        )
        var base: ComplexSIMD[cdtype] = stop / start
        var power: Scalar[dtype] = 1 / Scalar[dtype](num)
        var r: ComplexSIMD[cdtype] = base**power
        for i in range(num):
            result.store[1](i, a * r**i)
        return result^


# ===----------------------------------------------------------------------=== #
# Commonly used NDArray Generation routines
# ===----------------------------------------------------------------------=== #
def empty[
    dtype: DType = DType.float64
](shape: NDArrayShape) raises -> NDArray[dtype]:
    """
    Generate an empty NDArray of given shape with arbitrary values.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape of the NDArray.

    Returns:
        A NDArray of `dtype` with given `shape`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.empty[f64](nm.Shape(2, 3))
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 3)  ndim: 2
        ```
    """
    return NDArray[dtype](shape=shape)


def empty[
    dtype: DType = DType.float64
](shape: List[Int]) raises -> NDArray[dtype]:
    """
    Generate an empty NDArray from a list of integers.

    Overload of `empty` that accepts a list of integers for the shape.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape as a list of integers.

    Returns:
        A NDArray of `dtype` with given `shape`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.empty[f64]([2, 3])
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 3)  ndim: 2
        ```
    """
    return empty[dtype](shape=NDArrayShape(shape))


def empty[
    dtype: DType = DType.float64
](shape: VariadicList[Int, _]) raises -> NDArray[dtype]:
    """
    Generate an empty NDArray from variadic integer arguments.

    Overload of `empty` that accepts variadic integers for the shape.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape as variadic integers.

    Returns:
        A NDArray of `dtype` with given `shape`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_empty(*dims: Int) raises -> NDArray[f64]:
            return nm.empty[f64](dims)


        def main() raises:
            var arr = make_empty(2, 3)
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 3)  ndim: 2
        ```
    """
    return empty[dtype](shape=NDArrayShape(shape))


def empty_like[
    dtype: DType = DType.float64
](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Generate an empty NDArray of the same shape as `array`.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        array: NDArray to be used as a reference for the shape.

    Returns:
        A NDArray of `dtype` with the same shape as `array`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.zeros[f64](nm.Shape(2, 3))
            var arr = nm.empty_like(source)
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 3)  ndim: 2
        ```
    """
    return NDArray[dtype](shape=array.shape)


def empty[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: NDArrayShape) raises -> ComplexNDArray[cdtype]:
    """
    Generate an empty ComplexNDArray of given shape with arbitrary values.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape of the ComplexNDArray.

    Returns:
        A ComplexNDArray of `dtype` with given `shape`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.empty[cf64](nm.Shape(2, 2))
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 2)  ndim: 2
        ```
    """
    return ComplexNDArray[cdtype](shape=shape)


def empty[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: List[Int]) raises -> ComplexNDArray[cdtype]:
    """
    Generate an empty ComplexNDArray from a list of integers.

    Overload of `empty` that accepts a list of integers for the shape.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as a list of integers.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.empty[cf64]([2, 2])
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 2)  ndim: 2
        ```
    """
    return empty[cdtype](shape=NDArrayShape(shape))


def empty[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: VariadicList[Int, _]) raises -> ComplexNDArray[cdtype]:
    """
    Generate an empty ComplexNDArray from variadic integer arguments.

    Overload of `empty` that accepts variadic integers for the shape.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as variadic integers.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_empty(*dims: Int) raises -> ComplexNDArray[cf64]:
            return nm.empty[cf64](dims)


        def main() raises:
            var arr = make_empty(2, 2)
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 2)  ndim: 2
        ```
    """
    return empty[cdtype](shape=NDArrayShape(shape))


def empty_like[
    cdtype: ComplexDType = ComplexDType.float64,
](array: ComplexNDArray[cdtype]) raises -> ComplexNDArray[cdtype]:
    """
    Generate an empty ComplexNDArray of the same shape as `array`.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        array: ComplexNDArray to be used as a reference for the shape.

    Returns:
        A ComplexNDArray of `dtype` with the same shape as `array`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.zeros[cf64](nm.Shape(2, 2))
            var arr = nm.empty_like(source)
            print(arr.shape)
        ```
        Output:
        ```
        Shape: (2, 2)  ndim: 2
        ```
    """
    return ComplexNDArray[cdtype](shape=array.shape)


def eye[dtype: DType = DType.float64](N: Int, M: Int) raises -> NDArray[dtype]:
    """
    Return a 2-D NDArray with ones on the diagonal and zeros elsewhere.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        N: Number of rows in the matrix.
        M: Number of columns in the matrix.

    Returns:
        A NDArray of `dtype` with size N x M and ones on the diagonals.

    Examples:
        ```mojo
        import numojo as nm

        var arr = nm.eye[nm.f64](3, 4)
        # [[1, 0, 0, 0],
        #  [0, 1, 0, 0],
        #  [0, 0, 1, 0]]
        ```
    """
    var result: NDArray[dtype] = zeros[dtype](NDArrayShape(N, M))
    var one: Scalar[dtype] = Scalar[dtype](1)
    for i in range(min(N, M)):
        result.store[1](i, i, val=one)
    return result^


def eye[
    cdtype: ComplexDType = ComplexDType.float64,
](N: Int, M: Int) raises -> ComplexNDArray[cdtype]:
    """
    Return a 2-D ComplexNDArray with ones on the diagonal and zeros elsewhere.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        N: Number of rows in the matrix.
        M: Number of columns in the matrix.

    Returns:
        A ComplexNDArray of `cdtype` with size N x M and ones on the diagonals.

    Examples:
        ```mojo
        import numojo as nm

        var result = nm.eye[nm.cf64](2, 3)
        # [[1+0j, 0+0j, 0+0j],
        #  [0+0j, 1+0j, 0+0j]]
        ```
    """
    var result: ComplexNDArray[cdtype] = zeros[cdtype](NDArrayShape(N, M))
    var one: ComplexSIMD[cdtype] = ComplexSIMD[cdtype](1, 0)
    for i in range(min(N, M)):
        result.store[1](i, i, val=one)
    return result^


def identity[dtype: DType = DType.float64](N: Int) raises -> NDArray[dtype]:
    """
    Generate an identity matrix of size N x N.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        N: Size of the square matrix.

    Returns:
        A NDArray of `dtype` with size N x N and ones on the diagonals.

    Examples:
        ```mojo
        import numojo as nm

        var I = nm.identity[nm.f64](3)
        # [[1, 0, 0],
        #  [0, 1, 0],
        #  [0, 0, 1]]
        ```
    """
    var result: NDArray[dtype] = zeros[dtype](NDArrayShape(N, N))
    var one: Scalar[dtype] = Scalar[dtype](1)
    for i in range(N):
        result.store[1](i, i, val=one)
    return result^


def identity[
    cdtype: ComplexDType = ComplexDType.float64,
](N: Int) raises -> ComplexNDArray[cdtype]:
    """
    Generate a complex identity matrix of size N x N.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        N: Size of the square matrix.

    Returns:
        A ComplexNDArray of `cdtype` with size N x N and ones on the diagonals.

    Examples:
        ```mojo
        import numojo as nm

        var result = nm.identity[nm.cf64](2)
        # [[1+0j, 0+0j],
        #  [0+0j, 1+0j]]
        ```
    """
    var result: ComplexNDArray[cdtype] = zeros[cdtype](NDArrayShape(N, N))
    var one: ComplexSIMD[cdtype] = ComplexSIMD[cdtype](1, 0)
    for i in range(N):
        result.store[1](i, i, val=one)
    return result^


def ones[
    dtype: DType = DType.float64
](shape: NDArrayShape) raises -> NDArray[dtype]:
    """
    Generate a NDArray filled with ones.

    Parameters:
        dtype: Datatype of the NDArray.

    Args:
        shape: Shape of the NDArray.

    Returns:
        A NDArray of `dtype` with given `shape` filled with ones.

    Examples:
        ```mojo
        import numojo as nm

        var arr = nm.ones[nm.f64](nm.Shape(2, 3))
        # [[1, 1, 1],
        #  [1, 1, 1]]
        ```
    """
    return full[dtype](shape=shape, fill_value=1)


def ones[
    dtype: DType = DType.float64
](shape: List[Int]) raises -> NDArray[dtype]:
    """
    Generate a NDArray filled with ones from a list of integers.

    Parameters:
        dtype: Datatype of the NDArray.

    Args:
        shape: Shape as a list of integers.

    Returns:
        A NDArray of `dtype` with given `shape` filled with ones.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.ones[f64]([2, 3])
            print(arr)
        ```
        Output:
        ```
        [[1.0000 1.0000 1.0000]
        [1.0000 1.0000 1.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return ones[dtype](shape=NDArrayShape(shape))


def ones[
    dtype: DType = DType.float64
](shape: VariadicList[Int, _]) raises -> NDArray[dtype]:
    """
    Generate a NDArray filled with ones from variadic integer arguments.

    Parameters:
        dtype: Datatype of the NDArray.

    Args:
        shape: Shape as variadic integers.

    Returns:
        A NDArray of `dtype` with given `shape` filled with ones.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_ones(*dims: Int) raises -> NDArray[f64]:
            return nm.ones[f64](dims)


        def main() raises:
            var arr = make_ones(2, 3)
            print(arr)
        ```
        Output:
        ```
        [[1.0000 1.0000 1.0000]
        [1.0000 1.0000 1.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return ones[dtype](shape=NDArrayShape(shape))


def ones_like[
    dtype: DType = DType.float64
](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Generate a NDArray of the same shape as `a` filled with ones.

    Parameters:
        dtype: Datatype of the NDArray.

    Args:
        array: NDArray to be used as a reference for the shape.

    Returns:
        A NDArray of `dtype` with the same shape as `a` filled with ones.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.zeros[f64](nm.Shape(2, 3))
            var arr = nm.ones_like(source)
            print(arr)
        ```
        Output:
        ```
        [[1.0000 1.0000 1.0000]
        [1.0000 1.0000 1.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return ones[dtype](shape=array.shape)


def ones[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: NDArrayShape) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray filled with ones.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape of the ComplexNDArray.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with ones.

    Examples:
        ```mojo
        import numojo as nm

        var result = nm.ones[nm.cf64](nm.Shape(2, 2))
        # [[1+0j, 1+0j],
        #  [1+0j, 1+0j]]
        ```
    """
    return full[cdtype](shape=shape, fill_value=ComplexSIMD[cdtype](1, 0))


def ones[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: List[Int]) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray filled with ones from a list of integers.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as a list of integers.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with ones.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.ones[cf64]([2, 2])
            print(arr)
        ```
        Output:
        ```
        [[(1.00 + 0.00j) (1.00 + 0.00j)]
        [(1.00 + 0.00j) (1.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return ones[cdtype](shape=NDArrayShape(shape))


def ones[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: VariadicList[Int, _]) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray filled with ones from variadic integer arguments.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as variadic integers.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with ones.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_ones(*dims: Int) raises -> ComplexNDArray[cf64]:
            return nm.ones[cf64](dims)


        def main() raises:
            var arr = make_ones(2, 2)
            print(arr)
        ```
        Output:
        ```
        [[(1.00 + 0.00j) (1.00 + 0.00j)]
        [(1.00 + 0.00j) (1.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return ones[cdtype](shape=NDArrayShape(shape))


def ones_like[
    cdtype: ComplexDType = ComplexDType.float64,
](array: ComplexNDArray[cdtype]) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray of the same shape as `array` filled with ones.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        array: ComplexNDArray to be used as a reference for the shape.

    Returns:
        A ComplexNDArray of `cdtype` with the same shape as `array` filled with ones.

    Examples:
        ```mojo
        import numojo as nm

        var source = nm.zeros[nm.cf64](nm.Shape(2, 2))
        var result = nm.ones_like(source)
        # [[1+0j, 1+0j],
        #  [1+0j, 1+0j]]
        ```
    """
    return full[cdtype](shape=array.shape, fill_value=ComplexSIMD[cdtype](1, 0))


def zeros[
    dtype: DType = DType.float64
](shape: NDArrayShape) raises -> NDArray[dtype]:
    """
    Generate a NDArray filled with zeros.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape of the NDArray.

    Returns:
        A NDArray of `dtype` with given `shape` filled with zeros.

    Examples:
        ```mojo
        import numojo as nm

        var arr = nm.zeros[nm.f64](nm.Shape(2, 3))
        # [[0, 0, 0],
        #  [0, 0, 0]]
        ```
    """
    return full[dtype](shape=shape, fill_value=0)


def zeros[
    dtype: DType = DType.float64
](shape: List[Int]) raises -> NDArray[dtype]:
    """
    Generate a NDArray filled with zeros from a list of integers.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape as a list of integers.

    Returns:
        A NDArray of `dtype` with given `shape` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.zeros[f64]([2, 3])
            print(arr)
        ```
        Output:
        ```
        [[0.0000 0.0000 0.0000]
        [0.0000 0.0000 0.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return zeros[dtype](shape=NDArrayShape(shape))


def zeros[
    dtype: DType = DType.float64
](shape: VariadicList[Int, _]) raises -> NDArray[dtype]:
    """
    Generate a NDArray filled with zeros from variadic integer arguments.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape as variadic integers.

    Returns:
        A NDArray of `dtype` with given `shape` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_zeros(*dims: Int) raises -> NDArray[f64]:
            return nm.zeros[f64](dims)


        def main() raises:
            var arr = make_zeros(2, 3)
            print(arr)
        ```
        Output:
        ```
        [[0.0000 0.0000 0.0000]
        [0.0000 0.0000 0.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return zeros[dtype](shape=NDArrayShape(shape))


def zeros_like[
    dtype: DType = DType.float64
](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Generate a NDArray of the same shape as `array` filled with zeros.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        array: NDArray to be used as a reference for the shape.

    Returns:
        A NDArray of `dtype` with the same shape as `array` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.ones[f64](nm.Shape(2, 3))
            var arr = nm.zeros_like(source)
            print(arr)
        ```
        Output:
        ```
        [[0.0000 0.0000 0.0000]
        [0.0000 0.0000 0.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return full[dtype](shape=array.shape, fill_value=0)


def zeros[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: NDArrayShape) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray filled with zeros.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape of the ComplexNDArray.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.zeros[cf64](nm.Shape(2, 2))
            print(arr)
        ```
        Output:
        ```
        [[(0.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (0.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return full[cdtype](shape=shape, fill_value=ComplexSIMD[cdtype](0, 0))


def zeros[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: List[Int]) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray filled with zeros from a list of integers.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as a list of integers.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.zeros[cf64]([2, 2])
            print(arr)
        ```
        Output:
        ```
        [[(0.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (0.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return zeros[cdtype](shape=NDArrayShape(shape))


def zeros[
    cdtype: ComplexDType = ComplexDType.float64,
](shape: VariadicList[Int, _]) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray filled with zeros from variadic integer arguments.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as variadic integers.

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_zeros(*dims: Int) raises -> ComplexNDArray[cf64]:
            return nm.zeros[cf64](dims)


        def main() raises:
            var arr = make_zeros(2, 2)
            print(arr)
        ```
        Output:
        ```
        [[(0.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (0.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return zeros[cdtype](shape=NDArrayShape(shape))


def zeros_like[
    cdtype: ComplexDType = ComplexDType.float64,
](array: ComplexNDArray[cdtype]) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray of the same shape as `array` filled with zeros.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        array: ComplexNDArray to be used as a reference for the shape.

    Returns:
        A ComplexNDArray of `cdtype` with the same shape as `array` filled with zeros.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.ones[cf64](nm.Shape(2, 2))
            var arr = nm.zeros_like(source)
            print(arr)
        ```
        Output:
        ```
        [[(0.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (0.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return full[cdtype](shape=array.shape, fill_value=ComplexSIMD[cdtype](0, 0))


def full[
    dtype: DType = DType.float64
](
    shape: NDArrayShape, fill_value: Scalar[dtype], order: String = "C"
) raises -> NDArray[dtype]:
    """
    Create a NDArray filled with a specified value.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape of the array.
        fill_value: Value to fill all elements with.
        order: Memory layout order ('C' for row-major or 'F' for column-major).

    Returns:
        A NDArray of `dtype` with given `shape` filled with `fill_value`.

    Examples:
        ```mojo
        import numojo as nm

        var arr = nm.full[nm.f64](nm.Shape(2, 3), fill_value=7.0)
        # [[7, 7, 7],
        #  [7, 7, 7]]
        ```
    """

    var A = NDArray[dtype](shape=shape, order=order)
    for i in range(A.size):
        A.unsafe_set(i, fill_value)
    return A^


def full[
    dtype: DType = DType.float64
](
    shape: List[Int], fill_value: Scalar[dtype], order: String = "C"
) raises -> NDArray[dtype]:
    """
    Create a NDArray filled with a specified value from a list of integers.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape as a list of integers.
        fill_value: Value to fill all elements with.
        order: Memory layout order ('C' or 'F').

    Returns:
        A NDArray of `dtype` with given `shape` filled with `fill_value`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.full[f64]([2, 2], fill_value=7.0)
            print(arr)
        ```
        Output:
        ```
        [[7.0000 7.0000]
        [7.0000 7.0000]]
        2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
        ```
    """
    return full[dtype](
        shape=NDArrayShape(shape), fill_value=fill_value, order=order
    )


def full[
    dtype: DType = DType.float64
](
    shape: VariadicList[Int, _], fill_value: Scalar[dtype], order: String = "C"
) raises -> NDArray[dtype]:
    """
    Create a NDArray filled with a specified value from variadic integer arguments.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        shape: Shape as variadic integers.
        fill_value: Value to fill all elements with.
        order: Memory layout order ('C' or 'F').

    Returns:
        A NDArray of `dtype` with given `shape` filled with `fill_value`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_full(*dims: Int) raises -> NDArray[f64]:
            return nm.full[f64](dims, fill_value=7.0)


        def main() raises:
            var arr = make_full(2, 3)
            print(arr)
        ```
        Output:
        ```
        [[7.0000 7.0000 7.0000]
        [7.0000 7.0000 7.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return full[dtype](
        shape=NDArrayShape(shape), fill_value=fill_value, order=order
    )


def full_like[
    dtype: DType = DType.float64
](
    array: NDArray[dtype], fill_value: Scalar[dtype], order: String = "C"
) raises -> NDArray[dtype]:
    """
    Generate a NDArray of the same shape as `array` filled with `fill_value`.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        array: NDArray to be used as a reference for the shape.
        fill_value: Value to fill the NDArray with.
        order: Memory layout order ('C' or 'F').

    Returns:
        A NDArray of `dtype` with the same shape as `array` filled with `fill_value`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.zeros[f64](nm.Shape(2, 2))
            var arr = nm.full_like(source, fill_value=3.0)
            print(arr)
        ```
        Output:
        ```
        [[3.0000 3.0000]
        [3.0000 3.0000]]
        2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
        ```
    """
    return full[dtype](shape=array.shape, fill_value=fill_value, order=order)


def full[
    cdtype: ComplexDType = ComplexDType.float64
](
    shape: NDArrayShape,
    fill_value: ComplexSIMD[cdtype],
    order: String = "C",
) raises -> ComplexNDArray[cdtype]:
    """
    Create a ComplexNDArray filled with a specified complex value.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape of the ComplexNDArray.
        fill_value: Complex value to fill all elements with.
        order: Memory layout order ('C' for row-major or 'F' for column-major).

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with `fill_value`.

    Examples:
        ```mojo
        import numojo as nm

        var val = nm.CScalar[nm.cf64](3.0, 4.0)
        var arr = nm.full[nm.cf64](nm.Shape(2, 2), fill_value=val)
        ```
    """
    var A = ComplexNDArray[cdtype](shape=shape, order=order)
    for i in range(A.size):
        A._re.unsafe_store[width=1](i, fill_value.re)
        A._im.unsafe_store[width=1](i, fill_value.im)
    return A^


def full[
    cdtype: ComplexDType = ComplexDType.float64
](
    shape: List[Int],
    fill_value: ComplexSIMD[cdtype],
    order: String = "C",
) raises -> ComplexNDArray[cdtype]:
    """
    Create a ComplexNDArray filled with a specified value from a list of integers.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as a list of integers.
        fill_value: Complex value to fill all elements with.
        order: Memory layout order ('C' or 'F').

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with `fill_value`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.full[cf64]([2, 2], fill_value=nm.CScalar[cf64](3.0, 4.0))
            print(arr)
        ```
        Output:
        ```
        [[(3.00 + 4.00j) (3.00 + 4.00j)]
        [(3.00 + 4.00j) (3.00 + 4.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return full[cdtype](
        shape=NDArrayShape(shape), fill_value=fill_value, order=order
    )


def full[
    cdtype: ComplexDType = ComplexDType.float64
](
    shape: VariadicList[Int, _],
    fill_value: ComplexSIMD[cdtype],
    order: String = "C",
) raises -> ComplexNDArray[cdtype]:
    """
    Create a ComplexNDArray filled with a specified value from variadic integer arguments.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        shape: Shape as variadic integers.
        fill_value: Complex value to fill all elements with.
        order: Memory layout order ('C' or 'F').

    Returns:
        A ComplexNDArray of `cdtype` with given `shape` filled with `fill_value`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def make_full(*dims: Int) raises -> ComplexNDArray[cf64]:
            return nm.full[cf64](dims, fill_value=nm.CScalar[cf64](3.0, 4.0))


        def main() raises:
            var arr = make_full(2, 2)
            print(arr)
        ```
        Output:
        ```
        [[(3.00 + 4.00j) (3.00 + 4.00j)]
        [(3.00 + 4.00j) (3.00 + 4.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return full[cdtype](
        shape=NDArrayShape(shape), fill_value=fill_value, order=order
    )


def full_like[
    cdtype: ComplexDType = ComplexDType.float64
](
    array: ComplexNDArray[cdtype],
    fill_value: ComplexSIMD[cdtype],
    order: String = "C",
) raises -> ComplexNDArray[cdtype]:
    """
    Generate a ComplexNDArray of the same shape as `array` filled with `fill_value`.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        array: ComplexNDArray to be used as a reference for the shape.
        fill_value: Complex value to fill the ComplexNDArray with.
        order: Memory layout order ('C' or 'F').

    Returns:
        A ComplexNDArray of `cdtype` with the same shape as `array` filled with `fill_value`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var source = nm.zeros[cf64](nm.Shape(2, 2))
            var arr = nm.full_like(source, fill_value=nm.CScalar[cf64](1.0, -1.0))
            print(arr)
        ```
        Output:
        ```
        [[(1.00 - 1.00j) (1.00 - 1.00j)]
        [(1.00 - 1.00j) (1.00 - 1.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return full[cdtype](shape=array.shape, fill_value=fill_value, order=order)


# ===----------------------------------------------------------------------=== #
# Building matrices
# ===----------------------------------------------------------------------=== #
def diag[
    dtype: DType = DType.float64
](v: NDArray[dtype], k: Int = 0) raises -> NDArray[dtype]:
    """
    Extract a diagonal or construct a diagonal NDArray.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        v: If 1-D, creates a 2-D array with v on the diagonal. If 2-D, extracts the diagonal.
        k: Diagonal offset (0 for main diagonal, positive for upper, negative for lower).

    Returns:
        If v is 1-D: A 2-D NDArray with v on the k-th diagonal.
        If v is 2-D: A 1-D NDArray containing the k-th diagonal.

    Raises:
        NumojoError: If `v` has more than two dimensions.

    Examples:
        ```mojo
        import numojo as nm

        # Create diagonal matrix from 1-D array
        var v = nm.arange[nm.f64](3.0)
        var diag_mat = nm.diag[nm.f64](v)
        # [[0, 0, 0],
        #  [0, 1, 0],
        #  [0, 0, 2]]

        # Extract diagonal from 2-D array
        var mat = nm.ones[nm.f64](nm.Shape(3, 3))
        var d = nm.diag[nm.f64](mat)
        # [1, 1, 1]
        ```
    """
    if v.ndim == 1:
        var v_c = v.contiguous()
        var n: Int = v_c.size
        var result: NDArray[dtype] = zeros[dtype](
            NDArrayShape(n + abs(k), n + abs(k))
        )
        if k >= 0:
            for i in range(n):
                result.unsafe_set(i * (n + abs(k) + 1) + k, v_c.unsafe_get(i))
            return result^
        else:
            for i in range(n):
                result.unsafe_set(
                    result.size - 1 - i * (result.shape[1] + 1) + k,
                    v_c.unsafe_get(n - 1 - i),
                )
        return result^
    elif v.ndim == 2:
        var v_c = v.contiguous()
        var m: Int = v_c.shape[0]
        var n: Int = v_c.shape[1]
        var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(n - abs(k)))
        if k >= 0:
            for i in range(n - abs(k)):
                result.unsafe_set(i, v_c.unsafe_get(i * (n + 1) + k))
        else:
            for i in range(n - abs(k)):
                result.unsafe_set(
                    m - abs(k) - 1 - i,
                    v_c.unsafe_get(v_c.size - 1 - i * (v_c.shape[1] + 1) + k),
                )
        return result^
    else:
        raise Error(
            NumojoError(
                category="shape",
                message="Arrays bigger than 2D are not supported.",
                location="diag",
            )
        )


def diag[
    cdtype: ComplexDType = ComplexDType.float64,
](v: ComplexNDArray[cdtype], k: Int = 0) raises -> ComplexNDArray[cdtype]:
    """
    Extract a diagonal or construct a diagonal ComplexNDArray.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        v: If 1-D, creates a 2-D array with v on the diagonal. If 2-D, extracts the diagonal.
        k: Diagonal offset (0 for main diagonal, positive for upper, negative for lower).

    Returns:
        If v is 1-D: A 2-D ComplexNDArray with v on the k-th diagonal.
        If v is 2-D: A 1-D ComplexNDArray containing the k-th diagonal.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var v = nm.ones[cf64](nm.Shape(3))
            var m = nm.diag[cf64](v)
            print(m)
            var d = nm.diag[cf64](m)
            print(d)
        ```
        Output:
        ```
        [[(1.00 + 0.00j) (0.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (1.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (0.00 + 0.00j) (1.00 + 0.00j)]]
        2D-array  ShapeShape: (3, 3)  ndim: 2  StridesStrides: (3, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        [(1.00 + 0.00j) (1.00 + 0.00j) (1.00 + 0.00j)]
        1D-array  ShapeShape: (3)  ndim: 1  StridesStrides: (1)  ndim: 1  DType: cf64  C-cont: True  F-cont: True  own data: True
        ```
    """
    return ComplexNDArray[cdtype](
        re=diag[cdtype.dtype](v._re, k),
        im=diag[cdtype.dtype](v._im, k),
    )


def diagflat[
    dtype: DType = DType.float64
](v: NDArray[dtype], k: Int = 0) raises -> NDArray[dtype]:
    """
    Create a 2-D array with the flattened input as the diagonal.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        v: NDArray to be flattened and used as the diagonal (any shape).
        k: Diagonal offset (0 for main diagonal, positive for upper, negative for lower).

    Returns:
        A 2-D NDArray with the flattened input as the k-th diagonal.

    Examples:
        ```mojo
        import numojo as nm

        var v = nm.arange[nm.f64](4.0).reshape(nm.Shape(2, 2))  # 2x2 array
        var d = nm.diagflat[nm.f64](v)  # Flattens to [0,1,2,3] then creates diagonal
        # [[0, 0, 0, 0],
        #  [0, 1, 0, 0],
        #  [0, 0, 2, 0],
        #  [0, 0, 0, 3]]
        ```
    """
    var n: Int = v.size
    var result: NDArray[dtype] = zeros[dtype](
        NDArrayShape(n + abs(k), n + abs(k))
    )
    if k >= 0:
        for i in range(n):
            result.store((n + k + 1) * i + k, v.unsafe_get(i))
    else:
        for i in range(n):
            result.store(
                result.size - 1 - (n + abs(k) + 1) * i + k,
                v.unsafe_get(v.size - 1 - i),
            )
    return result^


def diagflat[
    cdtype: ComplexDType = ComplexDType.float64,
](v: ComplexNDArray[cdtype], k: Int = 0) raises -> ComplexNDArray[cdtype]:
    """
    Create a 2-D complex array with the flattened input as the diagonal.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        v: ComplexNDArray to be flattened and used as the diagonal (any shape).
        k: Diagonal offset (0 for main diagonal, positive for upper, negative for lower).

    Returns:
        A 2-D ComplexNDArray with the flattened input as the k-th diagonal.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var v = nm.ones[cf64](nm.Shape(2))
            var d = nm.diagflat[cf64](v)
            print(d)
        ```
        Output:
        ```
        [[(1.00 + 0.00j) (0.00 + 0.00j)]
        [(0.00 + 0.00j) (1.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return ComplexNDArray[cdtype](
        re=diagflat[cdtype.dtype](v._re, k),
        im=diagflat[cdtype.dtype](v._im, k),
    )


def tri[
    dtype: DType = DType.float64
](N: Int, M: Int, k: Int = 0) raises -> NDArray[dtype]:
    """
    Generate a lower triangular matrix.

    Creates an array with ones on and below the k-th diagonal, zeros elsewhere.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        N: Number of rows in the matrix.
        M: Number of columns in the matrix.
        k: Diagonal offset (0 for main diagonal, positive shifts right, negative shifts left).

    Returns:
        A 2-D NDArray of shape (N, M) with ones on and below the k-th diagonal.

    Examples:
        ```mojo
        import numojo as nm

        # Lower triangular matrix
        var L = nm.tri[nm.f64](3, 3)
        # [[1, 0, 0],
        #  [1, 1, 0],
        #  [1, 1, 1]]

        # With offset
        var L2 = nm.tri[nm.f64](3, 3, k=1)
        # [[1, 1, 0],
        #  [1, 1, 1],
        #  [1, 1, 1]]
        ```
    """
    var result: NDArray[dtype] = zeros[dtype](NDArrayShape(N, M))
    for i in range(N):
        for j in range(M):
            if j <= i + k:
                result.store(i, j, val=Scalar[dtype](1))
    return result^


def tri[
    cdtype: ComplexDType = ComplexDType.float64,
](N: Int, M: Int, k: Int = 0) raises -> ComplexNDArray[cdtype]:
    """
    Generate a lower triangular complex matrix.

    Creates a complex array with ones on and below the k-th diagonal, zeros elsewhere.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        N: Number of rows in the matrix.
        M: Number of columns in the matrix.
        k: Diagonal offset (0 for main diagonal, positive shifts right, negative shifts left).

    Returns:
        A 2-D ComplexNDArray of shape (N, M) with ones on and below the k-th diagonal.

    Examples:
        ```mojo
        import numojo as nm

        var result = nm.tri[nm.cf64](2, 3)
        # [[1+0j, 0+0j, 0+0j],
        #  [1+0j, 1+0j, 0+0j]]
        ```
    """
    return ComplexNDArray[cdtype](
        re=tri[cdtype.dtype](N, M, k),
        im=zeros[cdtype.dtype](NDArrayShape(N, M)),
    )


def tril[
    dtype: DType = DType.float64
](m: NDArray[dtype], k: Int = 0) raises -> NDArray[dtype]:
    """
    Zero out elements above the k-th diagonal.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        m: NDArray to be zeroed out.
        k: Diagonal offset.

    Returns:
        A NDArray with elements above the k-th diagonal zeroed out.
    Raises:
        NumojoError: If `m` has fewer than two dimensions.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var m = nm.arange[f64](9.0).reshape(nm.Shape(3, 3))
            var lower = nm.tril[f64](m)
            print(lower)
        ```
        Output:
        ```
        [[0.0000 0.0000 0.0000]
        [3.0000 4.0000 0.0000]
        [6.0000 7.0000 8.0000]]
        2D-array  Shape: (3, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    var initial_offset: Int = 1
    var final_offset: Int = 1
    var result: NDArray[
        dtype
    ] = m.copy()  # * We should move this to be inplace operation perhaps.
    if m.ndim == 2:
        for i in range(m.shape[0]):
            for j in range(i + 1 + k, m.shape[1]):
                result.unsafe_set(i * m.shape[1] + j, Scalar[dtype](0))
    elif m.ndim >= 2:
        for i in range(m.ndim - 2):
            initial_offset *= m.shape[i]
        for i in range(m.ndim - 2, m.ndim):
            final_offset *= m.shape[i]
        for offset in range(initial_offset):
            for i in range(m.shape[-2]):
                for j in range(i + 1 + k, m.shape[-1]):
                    result.unsafe_set(
                        offset * final_offset + j + i * m.shape[-1],
                        Scalar[dtype](0),
                    )
    else:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "Arrays smaller than 2D are not supported for this"
                    " operation."
                ),
                location="triu",
            )
        )
    return result^


def tril[
    cdtype: ComplexDType = ComplexDType.float64,
](m: ComplexNDArray[cdtype], k: Int = 0) raises -> ComplexNDArray[cdtype]:
    """
    Zero out elements above the k-th diagonal.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        m: ComplexNDArray to be zeroed out.
        k: Diagonal offset.

    Returns:
        A ComplexNDArray with elements above the k-th diagonal zeroed out.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var m = nm.ones[cf64](nm.Shape(2, 2))
            var lower = nm.tril[cf64](m)
            print(lower)
        ```
        Output:
        ```
        [[(1.00 + 0.00j) (0.00 + 0.00j)]
        [(1.00 + 0.00j) (1.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return ComplexNDArray[cdtype](
        re=tril[cdtype.dtype](m._re, k),
        im=tril[cdtype.dtype](m._im, k),
    )


def triu[
    dtype: DType = DType.float64
](m: NDArray[dtype], k: Int = 0) raises -> NDArray[dtype]:
    """
    Zero out elements below the k-th diagonal.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        m: NDArray to be zeroed out.
        k: Diagonal offset.

    Returns:
        A NDArray with elements below the k-th diagonal zeroed out.
    Raises:
        NumojoError: If `m` has fewer than two dimensions.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var m = nm.arange[f64](9.0).reshape(nm.Shape(3, 3))
            var upper = nm.triu[f64](m)
            print(upper)
        ```
        Output:
        ```
        [[0.0000 1.0000 2.0000]
        [0.0000 4.0000 5.0000]
        [0.0000 0.0000 8.0000]]
        2D-array  Shape: (3, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    var initial_offset: Int = 1
    var final_offset: Int = 1
    var result: NDArray[dtype] = m.copy()
    if m.ndim == 2:
        for i in range(m.shape[0]):
            for j in range(0, i + k):
                result.unsafe_set(i * m.shape[1] + j, Scalar[dtype](0))
    elif m.ndim >= 2:
        for i in range(m.ndim - 2):
            initial_offset *= m.shape[i]
        for i in range(m.ndim - 2, m.ndim):
            final_offset *= m.shape[i]
        for offset in range(initial_offset):
            for i in range(m.shape[-2]):
                for j in range(0, i + k):
                    result.unsafe_set(
                        offset * final_offset + j + i * m.shape[-1],
                        Scalar[dtype](0),
                    )
    else:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "Arrays smaller than 2D are not supported for this"
                    " operation."
                ),
                location="tril",
            )
        )
    return result^


def triu[
    cdtype: ComplexDType = ComplexDType.float64,
](m: ComplexNDArray[cdtype], k: Int = 0) raises -> ComplexNDArray[cdtype]:
    """
    Zero out elements below the k-th diagonal.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        m: ComplexNDArray to be zeroed out.
        k: Diagonal offset.

    Returns:
        A ComplexNDArray with elements below the k-th diagonal zeroed out.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var m = nm.ones[cf64](nm.Shape(2, 2))
            var upper = nm.triu[cf64](m)
            print(upper)
        ```
        Output:
        ```
        [[(1.00 + 0.00j) (1.00 + 0.00j)]
        [(0.00 + 0.00j) (1.00 + 0.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    return ComplexNDArray[cdtype](
        re=triu[cdtype.dtype](m._re, k),
        im=triu[cdtype.dtype](m._im, k),
    )


def vander[
    dtype: DType = DType.float64
](
    x: NDArray[dtype], N: Optional[Int] = None, increasing: Bool = False
) raises -> NDArray[dtype]:
    """
    Generate a Vandermonde matrix.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        x: 1-D input array.
        N: Number of columns in the output. If N is not specified, a square array is returned.
        increasing: Order of the powers of the columns. If True, the powers increase from left to right, if False (the default) they are reversed.

    Returns:
        A Vandermonde matrix.
    Raises:
        NumojoError: If `x` is not one-dimensional.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var x = nm.arange[f64](3.0)
            var V = nm.vander(x)
            print(V)
        ```
        Output:
        ```
        [[0.0000 0.0000 1.0000]
        [1.0000 1.0000 1.0000]
        [4.0000 2.0000 1.0000]]
        2D-array  Shape: (3, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    if x.ndim != 1:
        raise Error(
            NumojoError(
                category="shape",
                message="x must be a 1-D array.",
                location="vander",
            )
        )

    var n_rows = x.size
    var n_cols = N.value() if N else n_rows
    var result: NDArray[dtype] = ones[dtype](NDArrayShape(n_rows, n_cols))
    for i in range(n_rows):
        var x_i = x.unsafe_get(i)
        if increasing:
            for j in range(n_cols):
                result.store(i, j, val=x_i**j)
        else:
            for j in range(n_cols - 1, -1, -1):
                result.store(i, n_cols - 1 - j, val=x_i**j)
    return result^


def vander[
    cdtype: ComplexDType = ComplexDType.float64,
](
    x: ComplexNDArray[cdtype],
    N: Optional[Int] = None,
    increasing: Bool = False,
) raises -> ComplexNDArray[cdtype]:
    """
    Generate a Complex Vandermonde matrix.

    Parameters:
        cdtype: Complex datatype of the output array.

    Args:
        x: 1-D input array.
        N: Number of columns in the output. If N is not specified, a square array is returned.
        increasing: Order of the powers of the columns. If True, the powers increase from left to right, if False (the default) they are reversed.

    Returns:
        A Complex Vandermonde matrix.

    Raises:
        NumojoError: If `x` is not one-dimensional.

    Examples:
        ```mojo
        import numojo as nm

        var x = nm.ComplexNDArray[nm.cf64](nm.Shape(2))
        x.itemset(0, nm.ComplexSIMD[nm.cf64](1.0, 1.0))
        x.itemset(1, nm.ComplexSIMD[nm.cf64](2.0, 0.0))
        var result = nm.vander(x, N=2)
        # [[1+1j, 1+0j],
        #  [2+0j, 1+0j]]
        ```
    """
    if x.ndim != 1:
        raise Error(
            NumojoError(
                category="shape",
                message="x must be a 1-D array.",
                location="vander",
            )
        )

    var n_rows = x.size
    var n_cols = N.value() if N else n_rows
    var result = ones[cdtype](NDArrayShape(n_rows, n_cols))
    for i in range(n_rows):
        var x_i = x.item(i)
        if increasing:
            for j in range(n_cols):
                result.store[1](i, j, val=x_i**j)
        else:
            for j in range(n_cols - 1, -1, -1):
                result.store[1](i, n_cols - 1 - j, val=x_i**j)
    return result^


# ===----------------------------------------------------------------------=== #
# Construct array by changing the data type
# ===----------------------------------------------------------------------=== #


# TODO: Check whether inplace cast is needed.
def astype[
    dtype: DType, //, target: DType
](a: NDArray[dtype]) raises -> NDArray[target]:
    """
    Cast an NDArray to a different dtype.

    Parameters:
        dtype: Data type of the input array, always inferred.
        target: Data type to cast the NDArray to.

    Args:
        a: NDArray to be casted.

    Returns:
        A NDArray with the same shape and strides as `a`
        but with elements casted to `target`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.arange[f64](4.0)
            var b = nm.astype[DType.float32](a)
            print(b)
        ```
        Output:
        ```
        [0.0000 1.0000 2.0000 3.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f32  order: C  own data: True
        ```
    """
    var array_order: String = "C" if a.is_c_contiguous() else "F"
    var result: NDArray[target] = NDArray[target](a.shape, order=array_order)

    comptime if target == DType.bool:

        def vectorized_astype[
            simd_width: Int
        ](idx: Int) {mut result, imm a} -> None:
            (result.unsafe_ptr().unsafe_offset(idx)).unsafe_strided_store[
                width=simd_width
            ](a.unsafe_load[width=simd_width](idx).cast[target](), 1)

        vectorize[a.width](a.size, vectorized_astype)

    else:
        comptime if target == DType.bool:

            def vectorized_astypenb_from_b[
                simd_width: Int
            ](idx: Int) {mut result, imm a} -> None:
                result.unsafe_store[width=simd_width](
                    idx,
                    a.unsafe_load[width=simd_width](idx).cast[target](),
                )

            vectorize[a.width](a.size, vectorized_astypenb_from_b)

        else:

            def vectorized_astypenb[
                simd_width: Int
            ](idx: Int) {mut result, imm a} -> None:
                result.unsafe_store[width=simd_width](
                    idx,
                    a.unsafe_load[width=simd_width](idx).cast[target](),
                )

            vectorize[a.width](a.size, vectorized_astypenb)

    return result^


def astype[
    cdtype: ComplexDType,
    //,
    target: ComplexDType,
](a: ComplexNDArray[cdtype]) raises -> ComplexNDArray[target]:
    """
    Cast a ComplexNDArray to a different dtype.

    Parameters:
        cdtype: Complex datatype of the input array.
        target: Complex datatype of the output array.

    Args:
        a: ComplexNDArray to be casted.

    Returns:
        A ComplexNDArray with the same shape and strides as `a`
        but with elements casted to `target`.
    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.ones[cf64](nm.Shape(2))
            var b = nm.astype[cf32](a)
            print(b)
        ```
        Output:
        ```
        [(1.00 + 0.00j) (1.00 + 0.00j)]
        1D-array  ShapeShape: (2)  ndim: 1  StridesStrides: (1)  ndim: 1  DType: cf32  C-cont: True  F-cont: True  own data: True
        ```
    """
    comptime target_dtype: DType = target.dtype
    return ComplexNDArray[target](
        re=astype[target_dtype](a._re),
        im=astype[target_dtype](a._im),
    )


# ===----------------------------------------------------------------------=== #
# Construct array from other objects
# ===----------------------------------------------------------------------=== #


def fromstring[
    dtype: DType = DType.float64
](text: String, order: String = "C",) raises -> NDArray[dtype]:
    """
    NDArray initialization from string representation of an ndarray.

    The shape can be inferred from the string representation.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        text: String representation of an ndarray.
        order: Memory order C or F.

    Returns:
        A NDArray of `dtype` with the shape and elements parsed from `text`.

    Raises:
        NumojoError: If the brackets in `text` are unmatched.

    Notes:
        The literals will be casted to the dtype of the NDArray.
        StringLiteral is also allowed as input as it is coerced to String type
        before it is passed into the function.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var A = nm.fromstring[DType.int8]("[[1, 2], [3, 4]]")
            print(A)
            var B = nm.fromstring[f32]("[0.5, -2.0, 3.25]")
            print(B)
        ```
        Output:
        ```
        [[     1      2]
        [     3      4]]
        2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: i8  order: C  own data: True
        [0.5000 -2.0000 3.2500]
        1D-array  Shape: (3)  Strides: (1)  DType: f32  order: C  own data: True
        ```
    """

    var data = List[Scalar[dtype]]()  # Inferred data buffer of the array
    var shape = List[Int]()  # Inferred shape of the array
    var bytes = text.as_bytes()
    var ndim = 0  # Inferred number_as_str of dimensions.
    var level = 0  # Current level of the array.
    var number_as_str: String = ""
    for i in range(len(bytes)):
        var b = bytes[i]
        if chr(Int(b)) == "[":
            level += 1
            ndim = max(ndim, level)
            if len(shape) < ndim:
                shape.append(0)
            shape[level - 1] = 0

        if (
            # TODO: Check that is_ascii_digit works as expected.
            chr(Int(b)).is_ascii_digit()
            or (chr(Int(b)) == ".")
            or (chr(Int(b)) == "-")
        ):
            number_as_str = number_as_str + chr(Int(b))
        if (chr(Int(b)) == ",") or (chr(Int(b)) == "]"):
            if number_as_str != "":
                var number = atof(number_as_str).cast[dtype]()
                data.append(number)  # Add the number to the data buffer
                number_as_str = ""  # Clean the number cache
                shape[len(shape) - 1] = shape[len(shape) - 1] + 1
        if chr(Int(b)) == "]":
            level = level - 1
            if level < 0:
                raise ("Unmatched left and right brackets!")
            if level > 0:
                shape[level - 1] = shape[level - 1] + 1
    var result: NDArray[dtype] = array[dtype](
        data=data, shape=shape, order=order
    )
    return result^


# def from_tensor[
#     dtype: DType = DType.float64
# ](data: Tensor[dtype]) raises -> NDArray[dtype]:
#     """
#     Create array from tensor.

#     Parameters:
#         dtype: Datatype of the NDArray elements.

#     Args:
#         data: Tensor.

#     Returns:
#         NDArray.
#     """

#     var ndim = data.shape().rank()
#     var shape = NDArrayShape(ndim=ndim, initialized=False)
#     for i in range(ndim):
#         (shape._buf + i).init_pointee_copy(data.shape()[i])

#     var a = NDArray[dtype](shape=shape)


#     return a


# def from_tensorC[
#     dtype: DType = DType.float64
# ](real: Tensor[dtype], imag: Tensor[dtype]) raises -> ComplexNDArray[cdtype]:
#     """
#     Create array from tensor.

#     Parameters:
#         dtype: Datatype of the NDArray elements.

#     Args:
#         real: Tensor.
#         imag: Tensor.

#     Returns:
#         ComplexNDArray constructed from real and imaginary tensors.
#     """

#     var ndim = real.shape().rank()
#     if ndim != imag.shape().rank():
#         raise ("Real and imaginary tensors must have the same rank!")
#     var shape = NDArrayShape(ndim=ndim, initialized=False)
#     for i in range(ndim):
#         (shape._buf + i).init_pointee_copy(real.shape()[i])

#     var a = ComplexNDArray[cdtype](shape=shape)


#     return a


# ===----------------------------------------------------------------------=== #
# Overloads of `array` function
# Construct array from various objects.
# - String
# - List of Scalars
# - Numpy array
# - Tensor
# ===----------------------------------------------------------------------=== #


def array[
    dtype: DType = DType.float64
](text: String, order: String = "C",) raises -> NDArray[dtype]:
    """
    Create an NDArray from a string representation of an ndarray.

    This overload is an alias of `fromstring`.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        text: String representation of an ndarray.
        order: Memory order C or F.

    Returns:
        A NDArray of `dtype` with the shape and elements parsed from `text`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.array[f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
            print(arr)
        ```
        Output:
        ```
        [[1.0000 2.0000 3.0000]
        [4.0000 5.0000 6.0000]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
        ```
    """
    return fromstring[dtype](text, order)


def array[
    dtype: DType = DType.float64
](
    data: List[Scalar[dtype]], shape: List[Int], order: String = "C"
) raises -> NDArray[dtype]:
    """
    Array creation with given data, shape and order.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        data: List of data.
        shape: List of shape.
        order: Memory order C or F.

    Returns:
        An Array of given data, shape and order.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.array[f16](data=[Scalar[f16](1), 2, 3, 4], shape=[2, 2])
            print(arr)
        ```
        Output:
        ```
        [[1.0000 2.0000]
        [3.0000 4.0000]]
        2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: f16  order: C  own data: True
        ```
    """
    var result: NDArray[dtype] = NDArray[dtype](NDArrayShape(shape), order)
    for i in range(result.size):
        result.unsafe_set(i, data[i])
    return result^


def array[
    cdtype: ComplexDType = ComplexDType.float64,
](
    data: List[ComplexScalar[cdtype]],
    shape: List[Int],
    order: String = "C",
) raises -> ComplexNDArray[cdtype]:
    """
    Array creation with given data, shape and order.

    Parameters:
        cdtype: Complex datatype of the ComplexNDArray elements.

    Args:
        data: List of complex data.
        shape: List of shape.
        order: Memory order C or F.

    Returns:
        A ComplexNDArray constructed from the complex data, shape and order.

    Raises:
        NumojoError: If the length of `data` does not match the product of `shape`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var arr = nm.array[cf64](
                data=[
                    CScalar[cf64](1, 1),
                    CScalar[cf64](2, 2),
                    CScalar[cf64](3, 3),
                    CScalar[cf64](4, 4),
                ],
                shape=[2, 2],
            )
            print(arr)
        ```
        Output:
        ```
        [[(1.00 + 1.00j) (2.00 + 2.00j)]
        [(3.00 + 3.00j) (4.00 + 4.00j)]]
        2D-array  ShapeShape: (2, 2)  ndim: 2  StridesStrides: (2, 1)  ndim: 2  DType: cf64  C-cont: True  F-cont: False  own data: True
        ```
    """
    var size: Int = 1
    for i in range(len(shape)):
        size = size * shape[i]
    if len(data) != size:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "Error in array: Real and imaginary data must have the same"
                    " length!"
                ),
                location="array",
            )
        )
    var A = ComplexNDArray[cdtype](shape=shape, order=order)
    for i in range(A.size):
        A._re.unsafe_set(i, data[i].re)
        A._im.unsafe_set(i, data[i].im)
    return A^


def array[
    dtype: DType = DType.float64
](data: PythonObject, order: String = "C") raises -> NDArray[dtype]:
    """
    Array creation from a Numpy array.

    Parameters:
        dtype: Datatype of the NDArray elements.

    Args:
        data: A Numpy array (PythonObject).
        order: Memory order C or F.

    Returns:
        An Array of given data, shape and order.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *
        from std.python import Python

        def main() raises:
            var np = Python.import_module("numpy")
            var np_arr = np.array(Python.list(1, 2, 3, 4))
            var arr = nm.array[f16](data=np_arr, order="C")
            print(arr)
        ```
        Output:
        ```
        [1.0000 2.0000 3.0000 4.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f16  order: C  own data: True
        ```
    """

    var len = Int(len(data.shape))
    var shape: List[Int] = List[Int]()
    for i in range(len):
        if Int(py=data.shape[i]) == 1:
            continue
        shape.append(Int(py=data.shape[i]))

    var np = Python.import_module("numpy")
    var np_dtype = np.float64
    if dtype == DType.float16:
        np_dtype = np.float16
    elif dtype == DType.float32:
        np_dtype = np.float32
    elif dtype == DType.int64:
        np_dtype = np.int64
    elif dtype == DType.int32:
        np_dtype = np.int32
    elif dtype == DType.int16:
        np_dtype = np.int16
    elif dtype == DType.int8:
        np_dtype = np.int8
    elif dtype == DType.int:
        np_dtype = np.intp
    elif dtype == DType.uint64:
        np_dtype = np.uint64
    elif dtype == DType.uint32:
        np_dtype = np.uint32
    elif dtype == DType.uint16:
        np_dtype = np.uint16
    elif dtype == DType.uint8:
        np_dtype = np.uint8
    elif dtype == DType.bool:
        np_dtype = np.bool_

    var array_shape: NDArrayShape = NDArrayShape(shape)
    var np_arr = np.array(
        data, dtype=np_dtype, order=PythonObject(order.upper())
    )
    var pointer = np_arr.__array_interface__[PythonObject("data")][
        0
    ].unsafe_get_as_pointer[dtype]()
    var A: NDArray[dtype] = NDArray[dtype](array_shape, order)
    unsafe_memcpy[Scalar[dtype]](dest=A.unsafe_ptr(), src=pointer, count=A.size)
    return A^


def array[
    cdtype: ComplexDType = ComplexDType.float64
](
    real: PythonObject, imag: PythonObject, order: String = "C"
) raises -> ComplexNDArray[cdtype]:
    """
    Array creation from given real and imaginary Numpy arrays.

    Parameters:
        cdtype: Complex datatype of the NDArray elements.

    Args:
        real: A Numpy array (PythonObject).
        imag: A Numpy array (PythonObject).
        order: Memory order C or F.

    Returns:
        A ComplexNDArray constructed from real and imaginary data, shape and order.

    Raises:
        NumojoError: If `real` and `imag` have different shapes.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *
        from std.python import Python

        def main() raises:
            var np = Python.import_module("numpy")
            var np_arr = np.array(Python.list(1, 2, 3, 4))
            var arr = nm.array[cf32](real=np_arr, imag=np_arr, order="C")
            print(arr)
        ```
        Output:
        ```
        [(1.00 + 1.00j) (2.00 + 2.00j) (3.00 + 3.00j) (4.00 + 4.00j)]
        1D-array  ShapeShape: (4)  ndim: 1  StridesStrides: (1)  ndim: 1  DType: cf32  C-cont: True  F-cont: True  own data: True
        ```
    """
    comptime dtype: DType = cdtype.dtype
    var len = Int(len(real.shape))
    var shape: List[Int] = List[Int]()
    if real.shape != imag.shape:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "Error in array: Real and imaginary data must have the same"
                    " shape!"
                ),
                location="array",
            )
        )
    for i in range(len):
        if Int(py=real.shape[i]) == 1:
            continue
        shape.append(Int(py=real.shape[i]))

    var np = Python.import_module("numpy")
    var np_dtype = np.float64
    if dtype == DType.float16:
        np_dtype = np.float16
    elif dtype == DType.float32:
        np_dtype = np.float32
    elif dtype == DType.int64:
        np_dtype = np.int64
    elif dtype == DType.int32:
        np_dtype = np.int32
    elif dtype == DType.int16:
        np_dtype = np.int16
    elif dtype == DType.int8:
        np_dtype = np.int8
    elif dtype == DType.int:
        np_dtype = np.intp
    elif dtype == DType.uint64:
        np_dtype = np.uint64
    elif dtype == DType.uint32:
        np_dtype = np.uint32
    elif dtype == DType.uint16:
        np_dtype = np.uint16
    elif dtype == DType.uint8:
        np_dtype = np.uint8
    elif dtype == DType.bool:
        np_dtype = np.bool_

    var array_shape: NDArrayShape = NDArrayShape(shape)
    var np_arr = np.array(
        real, dtype=np_dtype, order=PythonObject(order.upper())
    )
    var np_arr_imag = np.array(
        imag, dtype=np_dtype, order=PythonObject(order.upper())
    )
    var pointer = np_arr.__array_interface__[PythonObject("data")][
        0
    ].unsafe_get_as_pointer[dtype]()
    var pointer_imag = np_arr_imag.__array_interface__[PythonObject("data")][
        0
    ].unsafe_get_as_pointer[dtype]()
    var A: ComplexNDArray[cdtype] = ComplexNDArray[cdtype](array_shape, order)
    unsafe_memcpy[Scalar[dtype]](
        dest=A._re.unsafe_ptr(), src=pointer, count=A._re.size
    )
    unsafe_memcpy[Scalar[dtype]](
        dest=A._im.unsafe_ptr(), src=pointer_imag, count=A._im.size
    )
    return A^


def meshgrid[
    dtype: DType = DType.float64, indexing: String = "xy"
](*arrays: NDArray[dtype]) raises -> List[NDArray[dtype]]:
    """
    Generate coordinate matrices from coordinate vectors.

    Parameters:
        dtype: Datatype of the NDArray elements.
        indexing: Cartesian ('xy', default) or matrix ('ij') indexing of output.

    Args:
        arrays: 1-D input arrays representing the coordinates of a grid.

    Returns:
        A list of N-D coordinate arrays for evaluating expressions on an N-D grid.

    Raises:
        NumojoError: If fewer than two arrays are given or any array is not one-dimensional.

    Examples:
        ```mojo
        from numojo.routines.creation import meshgrid, arange
        from numojo.prelude import *

        var x = arange[f64](3.0)  # [0, 1, 2]
        var y = arange[f64](2.0)  # [0, 1]
        var grids = meshgrid[f64, indexing="xy"](x, y)
        # grids[0]: [[0, 1, 2],
        #            [0, 1, 2]]
        # grids[1]: [[0, 0, 0],
        #            [1, 1, 1]]
        ```
    """
    var n: Int = len(arrays)
    if n < 2:
        raise Error(
            NumojoError(
                category="value",
                message="meshgrid requires at least two input arrays.",
                location="meshgrid",
            )
        )
    for i in range(len(arrays)):
        if arrays[i].ndim != 1:
            raise Error(
                NumojoError(
                    category="value",
                    message="meshgrid only supports 1-D input arrays.",
                    location="meshgrid",
                )
            )

    var grids: List[NDArray[dtype]] = List[NDArray[dtype]](capacity=n)
    var final_shape: List[Int] = List[Int](capacity=n)

    comptime if indexing == "xy":
        final_shape.append(arrays[1].size)
        final_shape.append(arrays[0].size)
        for i in range(2, n):
            final_shape.append(arrays[i].size)
    else:
        for i in range(n):
            final_shape.append(arrays[i].size)

    for i in range(n):
        var grid: NDArray[dtype] = NDArray[dtype](Shape(final_shape))
        var broadcast_dim: Int = i

        comptime if indexing == "xy":
            if i == 0:
                broadcast_dim = 1
            elif i == 1:
                broadcast_dim = 0

        var dim_size: Int = arrays[i].size
        var outer_size: Int = 1
        var inner_size: Int = 1

        for j in range(broadcast_dim):
            outer_size *= final_shape[j]
        for j in range(broadcast_dim + 1, len(final_shape)):
            inner_size *= final_shape[j]

        # for outer in range(outer_size):
        def closure(
            outer: Int,
        ) {mut grid, arrays, i, dim_size, inner_size} -> None:
            for k in range(dim_size):
                for inner in range(inner_size):
                    var idx = (
                        outer * dim_size * inner_size + k * inner_size + inner
                    )
                    grid.unsafe_set(idx, arrays[i].unsafe_get(k))

        parallelize(closure, outer_size, outer_size)
        grids.append(grid^)

    return grids^


# ===----------------------------------------------------------------------=== #
# Internal functions
# ===----------------------------------------------------------------------=== #
# for creating a 0darray (only for internal use)
def _0darray[
    dtype: DType
](val: Scalar[dtype],) raises -> NDArray[dtype]:
    """
    Initialize a special 0darray (numojo scalar).
    The ndim is 0.
    The shape is unitialized (0-element shape).
    The strides is unitialized (0-element strides).
    The size is 1 (`=0!`).
    """

    var b = NDArray[dtype](
        shape=NDArrayShape(ndim=0, initialized=False),
        strides=NDArrayStrides(ndim=0, initialized=False),
        offset=0,
        ndim=0,
        size=1,
        flags=Flags(
            c_contiguous=True, f_contiguous=True, owndata=True, writeable=False
        ),
    )
    b._buf = DataContainer[dtype](1)
    b.unsafe_set(0, val)
    b.flags.OWNDATA = True
    return b^


def _0darray[
    cdtype: ComplexDType
](val: ComplexSIMD[cdtype],) raises -> ComplexNDArray[cdtype]:
    """
    Initialize an special 0d complexarray (numojo scalar).
    The ndim is 0.
    The shape is unitialized (0-element shape).
    The strides is unitialized (0-element strides).
    The size is 1 (`=0!`).
    """

    var b = ComplexNDArray[cdtype](
        shape=NDArrayShape(ndim=0, initialized=False),
        strides=NDArrayStrides(ndim=0, initialized=False),
        ndim=0,
        size=1,
        flags=Flags(
            c_contiguous=True, f_contiguous=True, owndata=True, writeable=False
        ),
    )
    # TODO: Initialize the values of buffers directly without going through copy, this also removes the need for MutExternalOrigin.
    b._re._buf = DataContainer[cdtype.dtype](1)
    b._im._buf = DataContainer[cdtype.dtype](1)
    b._re.unsafe_set(0, val.re)
    b._im.unsafe_set(0, val.im)
    b.flags.OWNDATA = True
    return b^

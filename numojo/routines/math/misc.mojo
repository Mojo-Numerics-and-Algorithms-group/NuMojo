# ===----------------------------------------------------------------------=== #
# NuMojo: Miscellaneous math routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Miscellaneous (numojo.routines.math.misc).
==========================================
Miscellaneous mathematical operations for NDArrays.

Element-wise mathematical operations including cube root, clipping, reciprocal
square root, square root, and scaling functions.

Exports
-------
- `cbrt`: Cube root.
- `clip`: Clip values to range.
- `rsqrt`: Reciprocal square root.
- `sqrt`: Square root.
- `scalb`: Scaling by exponent.
"""

# TODO: Implement same routines for Matrix.

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
import std.math.math as stdlib_math

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray
from numojo.routines import HostExecutor


# ===----------------------------------------------------------------------=== #
# Cube Root
# ===----------------------------------------------------------------------=== #


def cbrt[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise cube root of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `array**(1/3)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[8.0, 27.0, -8.0]")
        print(nm.cbrt(a))  # [2.0, 3.0, -2.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return stdlib_math.cbrt(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


# ===----------------------------------------------------------------------=== #
# Clipping
# ===----------------------------------------------------------------------=== #


def clip[
    dtype: DType, //
](
    a: NDArray[dtype], a_min: Scalar[dtype], a_max: Scalar[dtype]
) raises -> NDArray[dtype]:
    """Limit values in an array to the range `[a_min, a_max]`.

    If `a_min` is greater than `a_max`, every value ends up clamped to
    `a_max` (each element is first floored to `a_min`, then that result
    is capped to `a_max`, which is smaller).

    Parameters:
        dtype: The element type.

    Args:
        a: An NDArray.
        a_min: The minimum value.
        a_max: The maximum value.

    Returns:
        An NDArray with the clipped values.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[-2.0, 0.5, 3.0, 10.0]")
        print(nm.clip(a, 0.0, 5.0))  # [0.0, 0.5, 3.0, 5.0]
    ```
    """

    var result = a.contiguous()  # Owned, C-contiguous copy

    for i in range(result.size):
        if result.unsafe_get(i) < a_min:
            result.unsafe_set(i, a_min)
        if result.unsafe_get(i) > a_max:
            result.unsafe_set(i, a_max)

    return result^


# ===----------------------------------------------------------------------=== #
# Reciprocal Square Root
# ===----------------------------------------------------------------------=== #


def _mt_rsqrt[
    dtype: DType, simd_width: Int
](value: SIMD[dtype, simd_width]) -> SIMD[dtype, simd_width]:
    """
    Element-wise reciprocal square root of SIMD.

    Parameters:
        dtype: The element type.
        simd_width: The SIMD width.

    Args:
        value: A SIMD vector.

    Returns:
        A SIMD equal to 1/SIMD**(1/2).
    """
    return stdlib_math.sqrt(SIMD.__truediv__(SIMD[dtype, simd_width](1), value))


def rsqrt[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise reciprocal square root of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `1 / sqrt(array)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[4.0, 16.0]")
        print(nm.rsqrt(a))  # [0.5, 0.25]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return _mt_rsqrt(simd)

    return HostExecutor.apply_unary[dtype, _kernel](array)


def sqrt[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise square root of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `array**(1/2)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[4.0, 9.0, 16.0]")
        print(nm.sqrt(a))  # [2.0, 3.0, 4.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return stdlib_math.sqrt(simd)

    return HostExecutor.apply_unary[dtype, _kernel](array)


# ===----------------------------------------------------------------------=== #
# Scaling
# ===----------------------------------------------------------------------=== #


def scalb[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise `array1 * 2**array2`.

    Parameters:
        dtype: The element type.

    Args:
        array1: An NDArray.
        array2: An NDArray holding the (integral-valued) exponents.

    Returns:
        An NDArray with values equal to `scalb(array1, array2)`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 1.0, 1.0]")
        var n = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0]")
        print(nm.scalb(a, n))  # [2.0, 4.0, 8.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return stdlib_math.scalb(simd1, simd2)

    return HostExecutor.apply_binary_float[dtype, _kernel](array1, array2)

# ===----------------------------------------------------------------------=== #
# NuMojo: Rounding routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Rounding (numojo.routines.math.rounding).
=========================================
Rounding, truncation, and floating-point operations.

Element-wise rounding (floor, ceiling, truncation), absolute value, banker's
rounding, and next-after floating-point operations for NDArrays.

Exports
-------
- `tabs`: Absolute value.
- `tfloor`: Floor.
- `tceil`: Ceiling.
- `ttrunc`: Truncation.
- `tround`: Rounding.
- `roundeven`: Banker's rounding.
- `nextafter`: Next representable value.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nextafter as builtin_nextafter

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray
from numojo.routines import HostExecutor

# ===----------------------------------------------------------------------=== #
# Absolute Value
# ===----------------------------------------------------------------------=== #


def tabs[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise absolute value of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `abs(array)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[-1.0, 2.0, -3.0]")
        print(nm.tabs(a))  # [1.0, 2.0, 3.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return simd.__abs__()

    return HostExecutor.apply_unary[dtype, _kernel](array)


# ===----------------------------------------------------------------------=== #
# Rounding (NDArray)
# ===----------------------------------------------------------------------=== #


def tfloor[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise floor of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `floor(array)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.2, -1.2, 2.8]")
        print(nm.tfloor(a))  # [1.0, -2.0, 2.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return simd.__floor__()

    return HostExecutor.apply_unary[dtype, _kernel](array)


def tceil[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise ceiling of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `ceil(array)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.2, -1.2, 2.8]")
        print(nm.tceil(a))  # [2.0, -1.0, 3.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return simd.__ceil__()

    return HostExecutor.apply_unary[dtype, _kernel](array)


def ttrunc[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise truncation of an NDArray toward zero.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `trunc(array)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.8, -1.8, 2.2]")
        print(nm.ttrunc(a))  # [1.0, -1.0, 2.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return simd.__trunc__()

    return HostExecutor.apply_unary[dtype, _kernel](array)


def tround[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise rounding of an NDArray to the nearest whole number.

    Ties (values exactly halfway between two integers) round to even,
    the same as `roundeven` below -- both currently use the same
    underlying SIMD rounding.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        An NDArray equal to `round(array)`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.5, 1.5, 2.5, 1.7]")
        print(nm.tround(a))  # [0.0, 2.0, 2.0, 2.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return simd.__round__()

    return HostExecutor.apply_unary[dtype, _kernel](array)


def roundeven[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise banker's rounding (ties to even) of an NDArray.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise rounding of `array` to the nearest integer with ties to even.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.5, 1.5, 2.5, 1.7]")
        print(nm.roundeven(a))  # [0.0, 2.0, 2.0, 2.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) capturing -> SIMD[dtype, simd_w]:
        return simd.__round__()

    return HostExecutor.apply_unary[dtype, _kernel](array)


# def round_half_down[
#     dtype: DType
# ](NDArray: NDArray[dtype]) -> NDArray[dtype]:
#     """
#     Rounds ties towards the smaller integer.

#     Parameters:
#         dtype: The dtype of the input and output array.
#         backend: Sets utility function origin, defaults to `Vectorized`.

#     Args:
#         NDArray: array to perform rounding on.

#     Returns:
#     The element-wise rounding of x evaluating ties towards the smaller integer.
#     """
#     return backend().math_func_1_array_in_one_array_out[
#         dtype, SIMD.__round_half_down
#     ](NDArray)


# def round_half_up[
#     dtype: DType
# ](NDArray: NDArray[dtype]) -> NDArray[dtype]:
#     """
#     Rounds ties towards the larger integer.

#     Parameters:
#         dtype: The dtype of the input and output array.
#         backend: Sets utility function origin, defaults to `Vectorized`.

#     Args:
#         NDArray: array to perform rounding on.

#     Returns:
#     The element-wise rounding of x evaluating ties towards the larger integer.
#     """
#     return backend().math_func_1_array_in_one_array_out[
#         dtype, math.round_half_up
#     ](NDArray)

# ===----------------------------------------------------------------------=== #
# Next After
# ===----------------------------------------------------------------------=== #


def nextafter[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Compute the next representable value after one array toward another.

    For each pair of elements, returns the adjacent floating-point value
    one ULP away from `array1[i]`, in the direction of `array2[i]`.

    Parameters:
        dtype: The element type.

    Args:
        array1: The starting values.
        array2: The direction to step toward.

    Returns:
        The element-wise nextafter of `array1` toward `array2`.

    Constraints:
        Datatype `dtype` must be a floating-point type.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f32]("[1.0, 1.0]")
        var b = nm.fromstring[nm.f32]("[2.0, 0.0]")
        var r = nm.nextafter(a, b)
        print(r.item(0), r.item(1))  # 1.0000001 0.99999994
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) capturing -> SIMD[
        dtype, simd_w
    ]:
        return builtin_nextafter(simd1, simd2)

    return HostExecutor.apply_binary[dtype, _kernel](array1, array2)

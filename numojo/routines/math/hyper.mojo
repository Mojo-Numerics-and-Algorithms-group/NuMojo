# ===----------------------------------------------------------------------=== #
# NuMojo: Hyperbolic routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Hyperbolic (numojo.routines.math.hyper).
========================================
Hyperbolic and inverse hyperbolic trigonometric functions.

Element-wise hyperbolic functions (sinh, cosh, tanh) and their inverses
(asinh, acosh, atanh) for NDArrays.

Exports
-------
- `sinh`, `cosh`, `tanh`: Hyperbolic functions.
- `asinh`, `acosh`, `atanh`: Inverse hyperbolic functions.
- `arcsinh`, `arccosh`, `arctanh`: NumPy-spelling aliases for the three
  inverse hyperbolic functions above.
"""

# TODO: Add dtype support in backends for better type handling.

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
import std.math as math

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray
from numojo.routines import HostExecutor

# ===----------------------------------------------------------------------=== #
# Inverse Hyperbolic Trig (NDArray)
# ===----------------------------------------------------------------------=== #


def acosh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise inverse hyperbolic cosine.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values `>= 1`.

    Returns:
        The element-wise `acosh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 2.0]")
        print(nm.acosh(a))  # [0.0, 1.3169579...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.acosh(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def arccosh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `acosh`; NumPy spells this function `arccosh`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values `>= 1`.

    Returns:
        The element-wise `acosh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 2.0]")
        print(nm.arccosh(a))  # [0.0, 1.3169579...]
    ```
    """
    return acosh(array)


def asinh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise inverse hyperbolic sine.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `asinh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.asinh(a))  # [0.0, 0.8813736...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.asinh(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def arcsinh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `asinh`; NumPy spells this function `arcsinh`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `asinh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.arcsinh(a))  # [0.0, 0.8813736...]
    ```
    """
    return asinh(array)


def atanh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise inverse hyperbolic tangent.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values in `(-1, 1)`.

    Returns:
        The element-wise `atanh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 0.5]")
        print(nm.atanh(a))  # [0.0, 0.5493061...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.atanh(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def arctanh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `atanh`; NumPy spells this function `arctanh`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values in `(-1, 1)`.

    Returns:
        The element-wise `atanh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 0.5]")
        print(nm.arctanh(a))  # [0.0, 0.5493061...]
    ```
    """
    return atanh(array)


# ===----------------------------------------------------------------------=== #
# Hyperbolic Trig (NDArray)
# ===----------------------------------------------------------------------=== #


def cosh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise hyperbolic cosine.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `cosh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.cosh(a))  # [1.0, 1.5430806...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.cosh(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def sinh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise hyperbolic sine.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `sinh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.sinh(a))  # [0.0, 1.1752012...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.sinh(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def tanh[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise hyperbolic tangent.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `tanh` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.tanh(a))  # [0.0, 0.7615941...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.tanh(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)

# ===----------------------------------------------------------------------=== #
# NuMojo: Trigonometric routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Trigonometric routines (numojo.routines.math.trig).
===================================================
Trigonometric and inverse trigonometric functions for arrays.

Element-wise trigonometric functions (sin, cos, tan) and their inverse/hyperbolic
variants (arcsin, arccos, arctan, atan2, sinh, cosh, tanh, etc.) for NDArrays.

Exports
-------
- Circular: `sin`, `cos`, `tan`, `asin`/`arcsin`, `acos`/`arccos`,
  `atan`/`arctan`, `atan2`.
- Utilities: `hypot`, `hypot_fma`.
- Angle conversions: `degrees`/`rad2deg`, `radians`/`deg2rad`.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
import std.math as math

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray
from numojo.routines import HostExecutor
from numojo.routines.constants import Constants
from numojo.routines.math.arithmetic import fma
from numojo.routines.math.misc import sqrt

# ===----------------------------------------------------------------------=== #
# Inverse Trig (NDArray)
# ===----------------------------------------------------------------------=== #


def acos[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise inverse cosine.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values in `[-1, 1]`.

    Returns:
        The element-wise `acos` of `array`, in radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 0.0]")
        print(nm.acos(a))  # [0.0, 1.5707963...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.acos(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def arccos[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `acos`; NumPy spells this function `arccos`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values in `[-1, 1]`.

    Returns:
        The element-wise `acos` of `array`, in radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 0.0]")
        print(nm.arccos(a))  # [0.0, 1.5707963...]
    ```
    """
    return acos(array)


def asin[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise inverse sine.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values in `[-1, 1]`.

    Returns:
        The element-wise `asin` of `array`, in radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.asin(a))  # [0.0, 1.5707963...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.asin(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def arcsin[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `asin`; NumPy spells this function `arcsin`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray; defined for values in `[-1, 1]`.

    Returns:
        The element-wise `asin` of `array`, in radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.arcsin(a))  # [0.0, 1.5707963...]
    ```
    """
    return asin(array)


def atan[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise inverse tangent.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `atan` of `array`, in radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.atan(a))  # [0.0, 0.7853981...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.atan(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def arctan[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `atan`; NumPy spells this function `arctan`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray.

    Returns:
        The element-wise `atan` of `array`, in radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.0]")
        print(nm.arctan(a))  # [0.0, 0.7853981...]
    ```
    """
    return atan(array)


def atan2[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise two-argument inverse tangent, `atan2(array1, array2)`.

    Like `atan(array1 / array2)`, but using the sign of both arguments
    to pick the correct quadrant (so it's defined even where
    `array2 == 0`).

    Parameters:
        dtype: The element type.

    Args:
        array1: The y-coordinates.
        array2: The x-coordinates.

    Returns:
        The element-wise `atan2` of `array1` and `array2`, in radians.

    Constraints:
        Both arrays must have the same shapes.

    References:
        https://en.wikipedia.org/wiki/Atan2.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var y = nm.fromstring[nm.f64]("[1.0, 1.0]")
        var x = nm.fromstring[nm.f64]("[1.0, -1.0]")
        print(nm.atan2(y, x))  # [0.7853981..., 2.3561944...]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.atan2(simd1, simd2)

    return HostExecutor.apply_binary_float[dtype, _kernel](array1, array2)


def cos[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise cosine (`array` in radians).

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray, in radians.

    Returns:
        The element-wise `cos` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 3.14159265358979]")
        print(nm.cos(a))  # [1.0, -1.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.cos(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def sin[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise sine (`array` in radians).

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray, in radians.

    Returns:
        The element-wise `sin` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 1.5707963267949]")
        print(nm.sin(a))  # [0.0, 1.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.sin(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def tan[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise tangent (`array` in radians).

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray, in radians.

    Returns:
        The element-wise `tan` of `array`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[0.0, 0.78539816339745]")
        print(nm.tan(a))  # [0.0, 1.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.tan(simd)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


# ===----------------------------------------------------------------------=== #
# Trig (NDArray)
# ===----------------------------------------------------------------------=== #
def hypot[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Element-wise `sqrt(array1**2 + array2**2)`, computed without overflow.

    Parameters:
        dtype: The element type.

    Args:
        array1: One leg of the right triangle.
        array2: The other leg.

    Returns:
        The element-wise hypotenuse of `array1` and `array2`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[3.0]")
        var b = nm.fromstring[nm.f64]("[4.0]")
        print(nm.hypot(a, b))  # [5.0]
    ```
    """

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return math.hypot(simd1, simd2)

    return HostExecutor.apply_binary_float[dtype, _kernel](array1, array2)


def hypot_fma[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """Element-wise `sqrt(array1**2 + array2**2)`, via fused multiply-add.

    Unlike `hypot`, this does not guard against intermediate overflow;
    it's a more direct (and sometimes faster) computation via `fma`.

    Parameters:
        dtype: The element type.

    Args:
        array1: One leg of the right triangle.
        array2: The other leg.

    Returns:
        The element-wise hypotenuse of `array1` and `array2`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[3.0]")
        var b = nm.fromstring[nm.f64]("[4.0]")
        print(nm.hypot_fma(a, b))  # [5.0]
    ```
    """
    var array2_squared = fma[dtype](array2, array2, SIMD[dtype, 1](0))
    return sqrt[dtype](fma[dtype](array1, array1, array2_squared))


# ===----------------------------------------------------------------------=== #
# Angle conversions (NDArray)
# ===----------------------------------------------------------------------=== #
def radians[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Convert angles from degrees to radians, element-wise.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray of angles in degrees.

    Returns:
        The element-wise conversion of `array` to radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[180.0, 90.0]")
        print(nm.radians(a))  # [3.1415926..., 1.5707963...]
    ```
    """

    comptime factor = Constants.pi / 180

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return simd * Scalar[dtype](factor)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def deg2rad[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `radians`; NumPy spells this function `deg2rad`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray of angles in degrees.

    Returns:
        The element-wise conversion of `array` to radians.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[180.0, 90.0]")
        print(nm.deg2rad(a))  # [3.1415926..., 1.5707963...]
    ```
    """
    return radians(array)


def degrees[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Convert angles from radians to degrees, element-wise.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray of angles in radians.

    Returns:
        The element-wise conversion of `array` to degrees.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[3.14159265358979, 1.5707963267949]")
        print(nm.degrees(a))  # [180.0, 90.0]
    ```
    """

    comptime factor = 180 / Constants.pi

    def _kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w]) {} -> SIMD[
        dtype, simd_w
    ] where dtype.is_floating_point():
        return simd * Scalar[dtype](factor)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def rad2deg[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Alias for `degrees`; NumPy spells this function `rad2deg`.

    Parameters:
        dtype: The element type.

    Args:
        array: An NDArray of angles in radians.

    Returns:
        The element-wise conversion of `array` to degrees.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[3.14159265358979, 1.5707963267949]")
        print(nm.rad2deg(a))  # [180.0, 90.0]
    ```
    """
    return degrees(array)

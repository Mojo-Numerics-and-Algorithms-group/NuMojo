# ===----------------------------------------------------------------------=== #
# NuMojo: Arithmetic operations
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Arithmetic routines (numojo.routines.math.arithmetic).
======================================================
Basic arithmetic operations: addition, subtraction, multiplication, division, and related functions.

This module provides element-wise arithmetic operations for NDArrays supporting both
array-array and array-scalar operations.

Exports
-------
- `add`: Element-wise addition.
- `sub`: Element-wise subtraction.
- `mul`: Element-wise multiplication.
- `div`: Element-wise division.
- `floor_div`: Element-wise floor division.
- `mod`: Element-wise modulo.
- `remainder`: Element-wise remainder.
- `fma`: Fused multiply-add.
- `gcd`, `lcm`: Element-wise greatest common divisor / least common multiple.
- `divmod`: Element-wise quotient and remainder, together.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.simd import FastMathFlag
from std.utils import Variant

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.ndarray import NDArray
from numojo.routines import HostExecutor

# ===----------------------------------------------------------------------=== #
# Addition
# ===----------------------------------------------------------------------=== #


def add[
    dtype: DType,
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Perform addition on two arrays.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        The element-wise sum of `array1` and `array2`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.add(a, b))
        ```
        Output:
        ```
        [9.0000 -5.0000 3.5000 -7.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def add_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 + simd2

    return HostExecutor.apply_binary[dtype, add_kernel](array1, array2)


def add[
    dtype: DType,
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Perform addition between an array and a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        The element-wise sum of `array` and `scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.add(a, Scalar[f64](1.5)))
        ```
        Output:
        ```
        [8.5000 -5.5000 7.0000 -4.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def add_kernel[
        dtype: DType, simd_w: Int
    ](simd: SIMD[dtype, simd_w], scalar_simd: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd + scalar_simd

    return HostExecutor.apply_binary[dtype, add_kernel](array, scalar)


def add[
    dtype: DType,
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Perform addition between a scalar and an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        The element-wise sum of `scalar` and `array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.add(Scalar[f64](1.5), a))
        ```
        Output:
        ```
        [8.5000 -5.5000 7.0000 -4.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def add_kernel[
        dtype: DType, simd_w: Int
    ](scalar_simd: SIMD[dtype, simd_w], simd: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return scalar_simd + simd

    return HostExecutor.apply_binary[dtype, add_kernel](scalar, array)


def add[
    dtype: DType,
](var *values: Variant[NDArray[dtype], Scalar[dtype]]) raises -> NDArray[dtype]:
    """
    Perform addition on a list of arrays and scalars.

    Parameters:
        dtype: The element type.

    Args:
        values: A list of arrays or Scalars to be added.

    Returns:
        The element-wise sum of all arrays and scalars in `values`.

    Raises:
        NumojoError: If there are no arrays in the input values.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.add[f64](a.copy(), b.copy()))
        ```
        Output:
        ```
        [9.0000 -5.0000 3.5000 -7.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """
    var array_list: List[NDArray[dtype]] = List[NDArray[dtype]]()
    var scalar_part: Scalar[dtype] = 0
    for i in range(len(values)):
        if values[i].isa[NDArray[dtype]]():
            # TODO: Figure out how to remove this unnecessary copy here (even though we take values as owned.
            array_list.append(values[i].copy().unsafe_unwrap[NDArray[dtype]]())
        elif values[i].isa[Scalar[dtype]]():
            scalar_part += values[i].copy().unsafe_unwrap[Scalar[dtype]]()
    if len(array_list) == 0:
        raise Error(
            NumojoError(
                category="value",
                message=(
                    "math:arithmetic:add(*values:Variant[NDArray[dtype],Scalar[dtype]]):"
                    " No arrays in arguaments"
                ),
                location="add",
            )
        )
    var result_array: NDArray[dtype] = NDArray[dtype](array_list[0].shape)
    for array in array_list:
        result_array = add[dtype](result_array, array)
    result_array = add[dtype](result_array, scalar_part)

    return result_array^


# ===----------------------------------------------------------------------=== #
# Subtraction
# ===----------------------------------------------------------------------=== #


def sub[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Perform subtraction on two arrays.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        The element-wise difference of `array1` and `array2`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.sub(a, b))
        ```
        Output:
        ```
        [5.0000 -9.0000 7.5000 -3.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def sub_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 - simd2

    return HostExecutor.apply_binary[dtype, sub_kernel](array1, array2)


def sub[
    dtype: DType,
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Perform subtraction between an array and a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        The element-wise difference of `array` and `scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.sub(a, Scalar[f64](1.5)))
        ```
        Output:
        ```
        [5.5000 -8.5000 4.0000 -7.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def sub_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 - simd2

    return HostExecutor.apply_binary[dtype, sub_kernel](array, scalar)


def sub[
    dtype: DType,
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Perform subtraction between a scalar and an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        The element-wise difference of `scalar` and `array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.sub(Scalar[f64](1.0), a))
        ```
        Output:
        ```
        [-6.0000 8.0000 -4.5000 6.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def sub_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 - simd2

    return HostExecutor.apply_binary[dtype, sub_kernel](scalar, array)


# ===----------------------------------------------------------------------=== #
# Modulo
# ===----------------------------------------------------------------------=== #


def mod[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise modulo of `array1` and `array2`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `array1 % array2`.

    Notes:
        The result has the same sign as the divisor, following Python's `%` semantics.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mod(a, b))
        ```
        Output:
        ```
        [1.0000 1.0000 -0.5000 -1.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mod_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 % simd2

    return HostExecutor.apply_binary[dtype, mod_kernel](array1, array2)


def mod[
    dtype: DType,
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise modulo between an array and a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        A NDArray equal to `array % scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mod(a, Scalar[f64](2.0)))
        ```
        Output:
        ```
        [1.0000 1.0000 1.5000 0.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mod_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 % simd2

    return HostExecutor.apply_binary[dtype, mod_kernel](array, scalar)


def mod[
    dtype: DType,
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise modulo between a scalar and an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        A NDArray equal to `scalar % array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mod(Scalar[f64](7.0), b))
        ```
        Output:
        ```
        [1.0000 1.0000 -1.0000 -1.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mod_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 % simd2

    return HostExecutor.apply_binary[dtype, mod_kernel](scalar, array)


# ===----------------------------------------------------------------------=== #
# Greatest common divisor / least common multiple
# ===----------------------------------------------------------------------=== #


def gcd[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_integral():
    """
    Element-wise greatest common divisor of `array1` and `array2`.

    Parameters:
        dtype: The element type. Must be an integral type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `gcd(array1, array2)`. `gcd(0, 0)` is `0`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[12, -12, 18, 7]")
            var b = nm.array[i64]("[8, 8, -12, -3]")
            print(nm.gcd(a, b))
        ```
        Output:
        ```
        [     4      4      6      1]
        1D-array  Shape: (4)  Strides: (1)  DType: i64  order: C  own data: True
        ```
    """

    def gcd_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        var a = simd1.__abs__()
        var b = simd2.__abs__()
        comptime iterations = 64
        for _ in range(iterations):
            var active = b.ne(SIMD[dtype, simd_w](0))
            var divisor = active.select(b, SIMD[dtype, simd_w](1))
            var r = a % divisor
            var new_a = active.select(b, a)
            var new_b = active.select(r, SIMD[dtype, simd_w](0))
            a = new_a
            b = new_b
        return a

    return HostExecutor.apply_binary[dtype, gcd_kernel](array1, array2)


def lcm[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_integral():
    """
    Element-wise least common multiple of `array1` and `array2`.

    Parameters:
        dtype: The element type. Must be an integral type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `lcm(array1, array2)`. `lcm(0, 0)` is `0`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[12, -12, 18, 7]")
            var b = nm.array[i64]("[8, 8, -12, -3]")
            print(nm.lcm(a, b))
        ```
        Output:
        ```
        [    24     24     36     21]
        1D-array  Shape: (4)  Strides: (1)  DType: i64  order: C  own data: True
        ```
    """

    def lcm_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        var a = simd1.__abs__()
        var b = simd2.__abs__()
        var x = a
        var y = b
        comptime iterations = 64
        for _ in range(iterations):
            var active = y.ne(SIMD[dtype, simd_w](0))
            var divisor = active.select(y, SIMD[dtype, simd_w](1))
            var r = x % divisor
            var new_x = active.select(y, x)
            var new_y = active.select(r, SIMD[dtype, simd_w](0))
            x = new_x
            y = new_y
        var g = x
        var nonzero = g.ne(SIMD[dtype, simd_w](0))
        var safe_g = nonzero.select(g, SIMD[dtype, simd_w](1))
        var result = (a // safe_g) * b
        return nonzero.select(result, SIMD[dtype, simd_w](0))

    return HostExecutor.apply_binary[dtype, lcm_kernel](array1, array2)


# ===----------------------------------------------------------------------=== #
# Multiplication
# ===----------------------------------------------------------------------=== #


def mul[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise product of `array1` and `array2`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `array1 * array2`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mul(a, b))
        ```
        Output:
        ```
        [14.0000 -14.0000 -11.0000 11.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mul_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 * simd2

    return HostExecutor.apply_binary[dtype, mul_kernel](array1, array2)


def mul[
    dtype: DType,
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise product of an array and a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        The element-wise product of `array` and `scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mul(a, Scalar[f64](2.0)))
        ```
        Output:
        ```
        [14.0000 -14.0000 11.0000 -11.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mul_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 * simd2

    return HostExecutor.apply_binary[dtype, mul_kernel](array, scalar)


def mul[
    dtype: DType,
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise product of a scalar and an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        The element-wise product of `scalar` and `array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mul(Scalar[f64](2.0), a))
        ```
        Output:
        ```
        [14.0000 -14.0000 11.0000 -11.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mul_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 * simd2

    return HostExecutor.apply_binary[dtype, mul_kernel](scalar, array)


def mul[
    dtype: DType,
](var *values: Variant[NDArray[dtype], Scalar[dtype]]) raises -> NDArray[dtype]:
    """
    Element-wise product of a list of arrays and scalars.

    Parameters:
        dtype: The element type.

    Args:
        values: A list of arrays or Scalars to be multiplied.

    Returns:
        The element-wise product of all arrays and scalars in `values`.

    Raises:
        NumojoError: If there are no arrays in the input values.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.mul[f64](a.copy(), b.copy(), Scalar[f64](3.0)))
        ```
        Output:
        ```
        [42.0000 -42.0000 -33.0000 33.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """
    var array_list: List[NDArray[dtype]] = List[NDArray[dtype]]()
    var scalar_part: Scalar[dtype] = 1
    for i in range(len(values)):
        if values[i].isa[NDArray[dtype]]():
            array_list.append(values[i].copy().unsafe_unwrap[NDArray[dtype]]())
        elif values[i].isa[Scalar[dtype]]():
            scalar_part *= values[i].copy().unsafe_unwrap[Scalar[dtype]]()
    if len(array_list) == 0:
        raise Error(
            NumojoError(
                category="value",
                message=(
                    "math:arithmetic:mul(*values:Variant[NDArray[dtype],Scalar[dtype]]):"
                    " No arrays in arguments"
                ),
                location="mul",
            )
        )
    var result_array: NDArray[dtype] = array_list[0].copy()
    for i in range(1, len(array_list)):
        result_array = mul[dtype](result_array, array_list[i])
    result_array = mul[dtype](result_array, scalar_part)

    return result_array^


# ===----------------------------------------------------------------------=== #
# Division
# ===----------------------------------------------------------------------=== #


def div[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise true division of `array1` by `array2`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `array1 / array2`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.div(a, b))
        ```
        Output:
        ```
        [3.5000 -3.5000 -2.7500 2.7500]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def truediv_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 / simd2

    return HostExecutor.apply_binary[dtype, truediv_kernel](array1, array2)


def div[
    dtype: DType,
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise true division of an array by a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        The element-wise quotient of `array` and `scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.div(a, Scalar[f64](2.0)))
        ```
        Output:
        ```
        [3.5000 -3.5000 2.7500 -2.7500]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def truediv_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 / simd2

    return HostExecutor.apply_binary[dtype, truediv_kernel](array, scalar)


def div[
    dtype: DType,
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise true division of a scalar by an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        The element-wise quotient of `scalar` and `array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.div(Scalar[f64](1.0), b))
        ```
        Output:
        ```
        [0.5000 0.5000 -0.5000 -0.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def truediv_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 / simd2

    return HostExecutor.apply_binary[dtype, truediv_kernel](scalar, array)


# ===----------------------------------------------------------------------=== #
# Floor Division
# ===----------------------------------------------------------------------=== #


def floor_div[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise floor division of `array1` by `array2`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `array1 // array2`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.floor_div(a, b))
        ```
        Output:
        ```
        [3.0000 -4.0000 -3.0000 2.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def floordiv_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 // simd2

    return HostExecutor.apply_binary[dtype, floordiv_kernel](array1, array2)


def floor_div[
    dtype: DType,
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise floor division of an array by a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        A NDArray equal to `array // scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.floor_div(a, Scalar[f64](2.0)))
        ```
        Output:
        ```
        [3.0000 -4.0000 2.0000 -3.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def floordiv_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 // simd2

    return HostExecutor.apply_binary[dtype, floordiv_kernel](array, scalar)


def floor_div[
    dtype: DType,
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise floor division of a scalar by an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        A NDArray equal to `scalar // array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.floor_div(Scalar[f64](7.0), b))
        ```
        Output:
        ```
        [3.0000 3.0000 -4.0000 -4.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def floordiv_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 // simd2

    return HostExecutor.apply_binary[dtype, floordiv_kernel](scalar, array)


# ===----------------------------------------------------------------------=== #
# Divmod
# ===----------------------------------------------------------------------=== #


def divmod[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> Tuple[
    NDArray[dtype], NDArray[dtype]
]:
    """
    Element-wise quotient and remainder of array1 and array2.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A tuple `(quotient, remainder)` equal to
        `(floor_div(array1, array2), mod(array1, array2))`.

    Constraints:
        Both arrays must have the same shapes.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring("[7.0, -7.0]")
        var b = nm.fromstring("[2.0, 2.0]")
        var result = nm.divmod(a, b)
        print(result[0])  # [3.0, -4.0]
        print(result[1])  # [1.0, 1.0]
    ```
    """
    return Tuple(floor_div(array1, array2), mod(array1, array2))


# ===----------------------------------------------------------------------=== #
# Fused Multiply-Add
# ===----------------------------------------------------------------------=== #


def fma[
    dtype: DType
](
    array1: NDArray[dtype], array2: NDArray[dtype], array3: NDArray[dtype]
) raises -> NDArray[dtype]:
    """
    Element-wise fused multiply-add: `array1 * array2 + array3`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.
        array3: A NDArray.

    Returns:
        A new NDArray equal to `array1 * array2 + array3`, computed element-wise.

    Constraints:
        All three arrays must have the same shape.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            var c = nm.array[f64]("[1.0, 1.0, 1.0, 1.0]")
            print(nm.fma(a, b, c))
        ```
        Output:
        ```
        [15.0000 -13.0000 -10.0000 12.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """
    # TODO: Support passing through the FastMathFlag parameter
    # For now, FastMathFlag.CONTRACT is was default prior to this error.

    def fma_kernel[
        dtype: DType, simd_w: Int
    ](
        simd1: SIMD[dtype, simd_w],
        simd2: SIMD[dtype, simd_w],
        simd3: SIMD[dtype, simd_w],
    ) -> SIMD[dtype, simd_w]:
        return simd1.fma(simd2, simd3)

    return HostExecutor.apply_ternary[dtype, fma_kernel](array1, array2, array3)


def fma[
    dtype: DType
](
    array1: NDArray[dtype], array2: NDArray[dtype], simd: SIMD[dtype, 1]
) raises -> NDArray[dtype]:
    """
    Element-wise fused multiply-add of two arrays and a scalar: `array1 * array2 + simd`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.
        simd: A scalar added to each element of the product.

    Returns:
        A new NDArray equal to `array1 * array2 + simd`, computed element-wise.

    Constraints:
        Both arrays must have the same shape.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.fma(a, b, Scalar[f64](1.0)))
        ```
        Output:
        ```
        [15.0000 -13.0000 -10.0000 12.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def fma_kernel[
        dtype: DType, simd_w: Int
    ](
        simd1: SIMD[dtype, simd_w],
        simd2: SIMD[dtype, simd_w],
        simd3: SIMD[dtype, simd_w],
    ) -> SIMD[dtype, simd_w]:
        return simd1.fma(simd2, simd3)

    return HostExecutor.apply_ternary[dtype, fma_kernel](array1, array2, simd)


# ===----------------------------------------------------------------------=== #
# Remainder
# ===----------------------------------------------------------------------=== #


def remainder[
    dtype: DType
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise remainder of `array1` divided by `array2`.

    Parameters:
        dtype: The element type.

    Args:
        array1: A NDArray.
        array2: A NDArray.

    Returns:
        A NDArray equal to `array1 % array2`.

    Constraints:
        Both arrays must have the same shapes.

    Notes:
        Same result as `mod`: the result has the same sign as the divisor.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.remainder(a, b))
        ```
        Output:
        ```
        [1.0000 1.0000 -0.5000 -1.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mod_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 % simd2

    return HostExecutor.apply_binary[dtype, mod_kernel](array1, array2)


def remainder[
    dtype: DType
](array: NDArray[dtype], scalar: Scalar[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise remainder of an array divided by a scalar.

    Parameters:
        dtype: The element type.

    Args:
        array: A NDArray.
        scalar: A Scalar.

    Returns:
        A NDArray equal to `array % scalar`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.remainder(a, Scalar[f64](2.0)))
        ```
        Output:
        ```
        [1.0000 1.0000 1.5000 0.5000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mod_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 % simd2

    return HostExecutor.apply_binary[dtype, mod_kernel](array, scalar)


def remainder[
    dtype: DType
](scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Element-wise remainder of a scalar divided by an array.

    Parameters:
        dtype: The element type.

    Args:
        scalar: A Scalar.
        array: A NDArray.

    Returns:
        A NDArray equal to `scalar % array`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[7.0, -7.0, 5.5, -5.5]")
            var b = nm.array[f64]("[2.0, 2.0, -2.0, -2.0]")
            print(nm.remainder(Scalar[f64](7.0), b))
        ```
        Output:
        ```
        [1.0000 1.0000 -1.0000 -1.0000]
        1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
        ```
    """

    def mod_kernel[
        dtype: DType, simd_w: Int
    ](simd1: SIMD[dtype, simd_w], simd2: SIMD[dtype, simd_w]) -> SIMD[
        dtype, simd_w
    ]:
        return simd1 % simd2

    return HostExecutor.apply_binary[dtype, mod_kernel](scalar, array)

# ===----------------------------------------------------------------------=== #
# NuMojo: Summation routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Summation (numojo.routines.math.sums).
======================================
Sum reductions and cumulative sums for arrays.

Computes sum reductions along axes and cumulative sums for NDArrays, with
both flattened and axis-aware variants.

Exports
-------
- `sum`: Sum of all elements or along an axis.
- `cumsum`: Cumulative sum along an axis or flattened.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm import vectorize
from std.sys import simd_width_of

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.indexing import TraverseMethods
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import Shape
from numojo.routines.functional import _sum_or_prod_axis


def sum[dtype: DType](A: NDArray[dtype]) raises -> Scalar[dtype]:
    """Return the sum of all elements in `A`, flattened.

    The accumulator is `dtype`, so an integer `A` can silently overflow
    rather than widen, the same as NumPy's unsafe-casting default.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray.

    Returns:
        The sum of every element in `A`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0, 4.0]")
        print(nm.sum(a))  # 10.0
    ```
    """

    if not A.is_c_contiguous():
        return sum(A.contiguous())
    comptime width: Int = simd_width_of[dtype]()
    var result: Scalar[dtype] = Scalar[dtype](0)

    def cal_vec[width: Int](i: Int) {mut result, A}:
        result += A.unsafe_load[width=width](i).reduce_add()

    vectorize[width](A.size, cal_vec)
    return result


def sum[dtype: DType](A: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """Return the sum of `A`'s elements along `axis`.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray with at least one dimension.
        axis: The axis to reduce over. Negative values count from the
            end.

    Returns:
        An array with `axis` removed, holding the sum along it.
        Reducing a vector returns a 0-D array.

    Raises:
        NumojoError: If `axis` is out of range for `A.ndim`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.arange[nm.f64](1, 7).reshape(nm.Shape(2, 3))
        print(nm.sum(a, axis=0))  # [5.0, 7.0, 9.0]
    ```
    """

    def reduce(line: NDArray[dtype]) raises -> Scalar[dtype]:
        return sum(line)

    return _sum_or_prod_axis[dtype, product=False](A, axis, reduce)


def cumsum[dtype: DType](A: NDArray[dtype]) raises -> NDArray[dtype]:
    """Return the cumulative sum of `A`'s elements, flattened.

    `result[i]` is the sum of `A`'s first `i + 1` elements in flat
    (row-major) order.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray; flattened before the cumulative sum.

    Returns:
        A 1-D array of the same length as `A`, holding its running sum.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0, 4.0]")
        print(nm.cumsum(a))  # [1.0, 3.0, 6.0, 10.0]
    ```
    """

    if A.ndim == 1:
        var B = A.contiguous()
        for i in range(A.size - 1):
            B.unsafe_set(i + 1, B.unsafe_get(i + 1) + B.unsafe_get(i))
        return B^

    else:
        return cumsum(A.flatten(), axis=-1)


# Why do we do in inplace operation here?
def cumsum[
    dtype: DType
](A: NDArray[dtype], var axis: Int) raises -> NDArray[dtype]:
    """Return the cumulative sum of `A`'s elements along `axis`.

    Each 1-D line along `axis` is accumulated independently, so the
    output has the same shape as `A`.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray.
        axis: The axis to accumulate along. Negative values count from
            the end.

    Returns:
        An array the same shape as `A`, holding the running sum along
        `axis`.

    Raises:
        NumojoError: If `axis` is out of range for `A.ndim`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.arange[nm.f64](1, 7).reshape(nm.Shape(2, 3))
        print(nm.cumsum(a, axis=1))  # [[1.0, 3.0, 6.0], [4.0, 9.0, 15.0]]
    ```
    """
    # TODO: Reduce copies if possible.
    var B: NDArray[dtype] = A.contiguous()
    if axis < 0:
        axis += A.ndim
    if (axis < 0) or (axis >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Invalid index: index out of bound [0, {})."
                ).format(A.ndim),
                location="cumsum",
            )
        )

    var I = NDArray[DType.int](Shape(A.size))
    var ptr = I.unsafe_ptr()

    var _shape = B.shape.move_axis_to_end(axis)
    var _strides = B.strides.move_axis_to_end(axis)

    TraverseMethods.traverse_buffer_according_to_shape_and_strides(
        ptr, _shape, _strides
    )

    for i in range(0, B.size, B.shape[axis]):
        for j in range(B.shape[axis] - 1):
            var next = Int(I.unsafe_get(i + j + 1))
            var current = Int(I.unsafe_get(i + j))
            B.unsafe_set(next, B.unsafe_get(next) + B.unsafe_get(current))

    return B^

# ===----------------------------------------------------------------------=== #
# NuMojo: Product routines
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Products (numojo.routines.math.products).
=========================================
Product reductions and cumulative products for arrays.

Computes products along axes and cumulative products for NDArrays, with
both flattened and axis-aware variants.

Exports
-------
- `prod`: Product of all elements or along an axis.
- `cumprod`: Cumulative product along an axis or flattened.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm.functional import vectorize
from std.sys import simd_width_of

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.indexing import TraverseMethods
from numojo.core.layout.ndshape import NDArrayShape
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import Shape
from numojo.routines.creation import ones


def prod[dtype: DType](A: NDArray[dtype]) raises -> Scalar[dtype]:
    """Return the product of all elements in `A`, flattened.

    The accumulator is `dtype`, so an integer `A` can silently overflow
    rather than widen, the same as NumPy's unsafe-casting default.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray.

    Returns:
        The product of every element in `A`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0, 4.0]")
        print(nm.prod(a))  # 24.0
    ```
    """

    if not A.is_c_contiguous():
        return prod(A.contiguous())
    comptime width: Int = simd_width_of[dtype]()
    var res = Scalar[dtype](1)

    def cal_vec[width: Int](i: Int) {mut res, A}:
        res *= A.unsafe_load[width=width](i).reduce_mul()

    vectorize[width](A.size, cal_vec)
    return res


def prod[
    dtype: DType
](A: NDArray[dtype], var axis: Int) raises -> NDArray[dtype]:
    """Return the product of `A`'s elements along `axis`.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray.
        axis: The axis to reduce over. Negative values count from the
            end.

    Returns:
        An array with `axis` removed, holding the product along it.

    Raises:
        NumojoError: If `axis` is out of range for `A.ndim`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.arange[nm.f64](1, 7).reshape(nm.Shape(2, 3))
        print(nm.prod(a, axis=0))  # [4.0, 10.0, 18.0]
    ```
    """

    if axis < 0:
        axis += A.ndim
    if (axis < 0) or (axis >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Invalid index: index out of bound [0, {})."
                ).format(A.ndim),
                location="prod",
            )
        )

    var result_shape: List[Int] = List[Int]()
    var size_of_axis: Int = A.shape[axis]
    var slices: List[Slice] = List[Slice]()
    for i in range(A.ndim):
        if i != axis:
            result_shape.append(A.shape[i])
            slices.append(Slice(0, A.shape[i]))
        else:
            slices.append(Slice(0, 0))  # Temp value
    var result: NDArray[dtype] = ones[dtype](NDArrayShape(result_shape))
    for i in range(size_of_axis):
        slices[axis] = Slice(i, i + 1)
        # TODO: Modify slicing getter to avoid a copy.
        var arr_slice: NDArray[dtype] = A._getitem_list_slices(slices.copy())
        result *= arr_slice

    return result^


def cumprod[dtype: DType](A: NDArray[dtype]) raises -> NDArray[dtype]:
    """Return the cumulative product of `A`'s elements, flattened.

    `result[i]` is the product of `A`'s first `i + 1` elements in flat
    (row-major) order.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray; flattened before the cumulative product.

    Returns:
        A 1-D array of the same length as `A`, holding its running
        product.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0, 4.0]")
        print(nm.cumprod(a))  # [1.0, 2.0, 6.0, 24.0]
    ```
    """

    if A.ndim == 1:
        var B = A.contiguous()
        for i in range(A.size - 1):
            B.unsafe_set(i + 1, B.unsafe_get(i + 1) * B.unsafe_get(i))
        return B^

    else:
        return cumprod(A.flatten(), axis=-1)


def cumprod[
    dtype: DType
](A: NDArray[dtype], var axis: Int) raises -> NDArray[dtype]:
    """Return the cumulative product of `A`'s elements along `axis`.

    Each 1-D line along `axis` is accumulated independently, so the
    output has the same shape as `A`.

    Parameters:
        dtype: The element type.

    Args:
        A: An NDArray.
        axis: The axis to accumulate along. Negative values count from
            the end.

    Returns:
        An array the same shape as `A`, holding the running product
        along `axis`.

    Raises:
        NumojoError: If `axis` is out of range for `A.ndim`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.arange[nm.f64](1, 7).reshape(nm.Shape(2, 3))
        print(nm.cumprod(a, axis=1))  # [[1.0, 2.0, 6.0], [4.0, 20.0, 120.0]]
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
                location="cumprod",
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
            B.unsafe_set(next, B.unsafe_get(next) * B.unsafe_get(current))

    return B^

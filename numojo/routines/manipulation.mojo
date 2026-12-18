# ===----------------------------------------------------------------------=== #
# NuMojo: Manipulation
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Manipulation routines (numojo.routines.manipulation).
=====================================================
Array shape and layout manipulation operations.

Routines for reshaping, transposing, broadcasting, flipping, concatenating,
and other shape-changing operations on arrays.

Exports
-------
- `reshape`, `ravel`, `expand_dims`, `atleast_1d`, `atleast_2d`,
  `atleast_3d`: Shape changes.
- `transpose`, `swapaxes`, `moveaxis`, `permute_dims`, `matrix_transpose`,
  `squeeze`, `flip`, `flipud`, `fliplr`, `roll`: Layout changes.
- `broadcast_to`, `broadcast_shapes`, `broadcast_arrays`: Broadcasting.
- `repeat`, `tile`, `pad`: Repeating and padding.
- `rot90`: Rotating an array by 90 degrees in a plane.
- `split`, `array_split`, `dsplit`, `hsplit`, `vsplit`: Splitting.
- `concatenate`, `stack`, `dstack`, `hstack`, `vstack`, `row_stack`,
  `column_stack`: Joining.
- `delete`, `append`: Removing and adding elements.
- `copyto`: Copying array values.
- `ndim`, `shape`, `size`: Array properties.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm import vectorize
from std.collections.optional import Optional
from std.memory import unsafe_memcpy
from std.sys import simd_width_of

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.complex import ComplexNDArray
from numojo.core.dtype.complex_dtype import ComplexDType
from numojo.core.error import NumojoError
from numojo.core.indexing import TraverseMethods
from numojo.core.indexing.utility import _list_of_flipped_range
from numojo.core.layout import NDArrayShape, NDArrayStrides
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import Shape

# ===----------------------------------------------------------------------=== #
# Basic operations
# ===----------------------------------------------------------------------=== #


def copyto[dtype: DType](mut dst: NDArray[dtype], src: NDArray[dtype]) raises:
    """
    Copies the array from src to dst.

    Parameters:
        dtype: The shared element type of both arrays.

    Args:
        dst: The destination array.
        src: The source array.

    Raises:
        NumojoError: If the source and destination sizes differ.

    Examples:
        `copyto(destination, source)` copies every value into `destination`.
    """
    if dst.size != src.size:
        raise NumojoError(
            category="value",
            message=(
                t"`copyto`: size mismatch (dst: {dst.size}, src: {src.size})."
            ),
            location="copyto()",
        )

    if dst.is_c_contiguous() and src.is_c_contiguous():
        unsafe_memcpy(
            dest=dst.unsafe_ptr(),
            src=src.unsafe_ptr(),
            count=src.size,
        )
    else:
        for i in range(dst.size):
            var remainder = i
            var src_offset = src.offset
            var dst_offset = dst.offset
            for dim in range(dst.ndim - 1, -1, -1):
                var coord = remainder % dst.shape[dim]
                remainder = remainder // dst.shape[dim]
                src_offset += coord * src.strides[dim]
                dst_offset += coord * dst.strides[dim]
            dst.unsafe_set(
                dst_offset - dst.offset, src.unsafe_get(src_offset - src.offset)
            )


def ndim[dtype: DType](array: NDArray[dtype]) -> Int:
    """
    Returns the number of dimensions of the NDArray.

    Parameters:
        dtype: The element type of the NDArray.

    Args:
        array: A NDArray.

    Returns:
        The number of dimensions of the NDArray.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
            print(nm.ndim(a))
        ```
        Output:
        ```
        2
        ```
    """
    return array.ndim


def ndim[cdtype: ComplexDType](array: ComplexNDArray[cdtype]) -> Int:
    """
    Returns the number of dimensions of the ComplexNDArray.

    Parameters:
        cdtype: The complex element type of the ComplexNDArray.

    Args:
        array: A ComplexNDArray.

    Returns:
        The number of dimensions of the ComplexNDArray.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var c = ComplexNDArray[cf64](Shape(2, 3))
            print(nm.ndim(c))
        ```
        Output:
        ```
        2
        ```
    """
    return array.ndim


def shape[dtype: DType](array: NDArray[dtype]) -> NDArrayShape:
    """
    Returns the shape of the NDArray.

    Parameters:
        dtype: The element type of the NDArray.

    Args:
        array: A NDArray.

    Returns:
        The shape of the NDArray.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
            print(nm.shape(a))
        ```
        Output:
        ```
        Shape: (2, 3)  ndim: 2
        ```
    """
    return array.shape


def shape[cdtype: ComplexDType](array: ComplexNDArray[cdtype]) -> NDArrayShape:
    """
    Returns the shape of the ComplexNDArray.

    Parameters:
        cdtype: The complex element type of the ComplexNDArray.

    Args:
        array: A ComplexNDArray.

    Returns:
        The shape of the ComplexNDArray.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var c = ComplexNDArray[cf64](Shape(2, 3))
            print(nm.shape(c))
        ```
        Output:
        ```
        Shape: (2, 3)  ndim: 2
        ```
    """
    return array.shape


def size[dtype: DType](array: NDArray[dtype], axis: Int) raises -> Int:
    """
    Returns the length of the NDArray along the given axis.

    Parameters:
        dtype: The element type of the NDArray.

    Args:
        array: A NDArray.
        axis: The axis to get the size of.

    Returns:
        The length of the NDArray along `axis`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[f64]("[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]")
            print(nm.size(a, axis=1))
        ```
        Output:
        ```
        3
        ```
    """
    return array.shape[axis]


def size[
    cdtype: ComplexDType
](array: ComplexNDArray[cdtype], axis: Int) raises -> Int:
    """
    Returns the length of the ComplexNDArray along the given axis.

    Parameters:
        cdtype: The complex element type of the ComplexNDArray.

    Args:
        array: A ComplexNDArray.
        axis: The axis to get the size of.

    Returns:
        The length of the ComplexNDArray along `axis`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var c = ComplexNDArray[cf64](Shape(2, 3))
            print(nm.size(c, axis=0))
        ```
        Output:
        ```
        2
        ```
    """
    return array.shape[axis]


# ===----------------------------------------------------------------------=== #
# Changing array shape
# ===----------------------------------------------------------------------=== #


def reshape[
    dtype: DType
](
    A: NDArray[dtype], shape: NDArrayShape, order: String = "C"
) raises -> NDArray[dtype]:
    """
    Returns an array of the same data with a new shape.

    Parameters:
        dtype: The element type of the array.

    Args:
        A: A NDArray.
        shape: New shape.
        order: "C" or "F". Read in this order from the original array and
            write in this order into the new array.

    Returns:
        Array of the same data with a new shape.

    Raises:
        NumojoError: If the number of elements do not match.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.arange[i64](0, 6, 1)
            print(nm.reshape(a, Shape(2, 3)))
        ```
        Output:
        ```
        [[     0      1      2]
        [     3      4      5]]
        2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: i64  order: C  own data: True
        ```
    """
    if A.size != shape.size():
        raise Error(
            NumojoError(
                category="shape",
                message="Cannot reshape: Number of elements do not match.",
                location="reshape",
            )
        )

    # View safety guard: ensure input is C-contiguous before memcpy.
    if not A.is_c_contiguous():
        return reshape(A.contiguous(), shape, order)

    var array_order: String = String("C") if A.is_c_contiguous() else String(
        "F"
    )

    var B: NDArray[dtype]
    if array_order != order:
        var temp: NDArray[dtype] = ravel(A, order=order)
        B = NDArray[dtype](shape=shape, order=order)
        unsafe_memcpy(dest=B.unsafe_ptr(), src=temp.unsafe_ptr(), count=A.size)
    else:
        # Write in this order into the new array
        B = NDArray[dtype](shape=shape, order=order)
        unsafe_memcpy(dest=B.unsafe_ptr(), src=A.unsafe_ptr(), count=A.size)

    return B^


def ravel[
    dtype: DType
](a: NDArray[dtype], order: String = "C") raises -> NDArray[dtype]:
    """
    Returns the raveled version of the NDArray.

    Parameters:
        dtype: The element type of the array.

    Args:
        a: NDArray.
        order: The order to flatten the array.

    Returns:
        A contiguous flattened array.

    Raises:
        NumojoError: If `order` is neither "C" nor "F".

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2, 3], [4, 5, 6]]")
            print(nm.ravel(a))
        ```
        Output:
        ```
        [     1      2      3      4      5      6]
        1D-array  Shape: (6)  Strides: (1)  DType: i64  order: C  own data: True
        ```
    """

    # View safety guard: ensure input is C-contiguous before memcpy.
    if not a.is_c_contiguous():
        return ravel(a.contiguous(), order)

    var axis: Int
    if order == "C":
        axis = a.ndim - 1
    elif order == "F":
        axis = 0
    else:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "\nError in `ravel()`: Invalid order: {}"
                ).format(order),
                location="ravel",
            )
        )
    if a.size == 0:
        return NDArray[dtype](Shape(0))
    var iterator = a.iter_along_axis(axis=axis, order=order)
    var res: NDArray[dtype] = NDArray[dtype](Shape(a.size))
    var length_of_elements = a.shape[axis]
    var length_of_iterator = a.size // length_of_elements

    for i in range(length_of_iterator):
        var sub = iterator.ith(i)
        unsafe_memcpy(
            dest=res.unsafe_ptr().unsafe_offset(i * length_of_elements),
            src=sub.unsafe_ptr(),
            count=length_of_elements,
        )

    return res^


def expand_dims[
    dtype: DType
](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """
    Inserts a new axis of size 1 at the given position.

    Parameters:
        dtype: DType.

    Args:
        a: A NDArray.
        axis: Position in the resulting array's shape where the new axis
            is placed. Supports negative indices, counted from
            `a.ndim + 1` (the resulting array's rank).

    Returns:
        A new array with the same data and one additional dimension of
        size 1.

    Raises:
        NumojoError: If the axis is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.array[nm.i32]("[1, 2, 3]")
        print(nm.expand_dims(a, axis=0).shape)  # [1, 3]
        print(nm.expand_dims(a, axis=1).shape)  # [3, 1]
        ```
    """
    var result_ndim = a.ndim + 1
    var normalized_axis = axis
    if normalized_axis < 0:
        normalized_axis += result_ndim
    if (normalized_axis < 0) or (normalized_axis >= result_ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -result_ndim, result_ndim),
                location="expand_dims",
            )
        )

    var new_shape = List[Int]()
    for i in range(result_ndim):
        if i == normalized_axis:
            new_shape.append(1)
        elif i < normalized_axis:
            new_shape.append(a.shape[i])
        else:
            new_shape.append(a.shape[i - 1])

    return reshape(a, NDArrayShape(new_shape))


def atleast_1d[dtype: DType](a: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Views the input as an array with at least one dimension.

    A 0-d array is reshaped to shape `(1,)`; arrays that already have
    1 or more dimensions are returned unchanged.

    Parameters:
        dtype: DType.

    Args:
        a: A NDArray.

    Returns:
        An array with `ndim >= 1`.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.array[nm.i32]("[1, 2, 3]")
        print(nm.atleast_1d(a).shape)  # [3]
        ```
    """
    if a.ndim >= 1:
        return a.copy()
    return reshape(a, NDArrayShape(1))


def atleast_2d[dtype: DType](a: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Views the input as an array with at least two dimensions.

    A 0-d or 1-d array of size `n` is reshaped to shape `(1, n)`; arrays
    that already have 2 or more dimensions are returned unchanged.

    Parameters:
        dtype: DType.

    Args:
        a: A NDArray.

    Returns:
        An array with `ndim >= 2`.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.array[nm.i32]("[1, 2, 3]")
        print(nm.atleast_2d(a).shape)  # [1, 3]
        ```
    """
    if a.ndim >= 2:
        return a.copy()
    if a.ndim == 1:
        return reshape(a, NDArrayShape(1, a.shape[0]))
    return reshape(a, NDArrayShape(1, 1))


def atleast_3d[dtype: DType](a: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Views the input as an array with at least three dimensions.

    Follows numpy's convention: a 1-d array of size `n` becomes shape
    `(1, n, 1)`; a 2-d array of shape `(m, n)` becomes shape `(m, n, 1)`;
    a 0-d array becomes shape `(1, 1, 1)`. Arrays that already have 3 or
    more dimensions are returned unchanged.

    Parameters:
        dtype: DType.

    Args:
        a: A NDArray.

    Returns:
        An array with `ndim >= 3`.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.array[nm.i32]("[[1, 2], [3, 4]]")
        print(nm.atleast_3d(a).shape)  # [2, 2, 1]
        ```
    """
    if a.ndim >= 3:
        return a.copy()
    if a.ndim == 2:
        return reshape(a, NDArrayShape(a.shape[0], a.shape[1], 1))
    if a.ndim == 1:
        return reshape(a, NDArrayShape(1, a.shape[0], 1))
    return reshape(a, NDArrayShape(1, 1, 1))


# ===----------------------------------------------------------------------=== #
# Transpose-like operations
# ===----------------------------------------------------------------------=== #


# TODO: Remove this one if the following function is working well:
# `numojo.core.utility.TraverseMethods.traverse_buffer_according_to_shape_and_strides`
def _set_values_according_to_shape_and_strides(
    mut I: NDArray[DType.int],
    mut index: Int,
    current_dim: Int,
    previous_sum: Int,
    new_shape: NDArrayShape,
    new_strides: NDArrayStrides,
) raises:
    """
    Auxiliary function for `transpose` that set values according to new shape'
    and strides for variadic number of dimensions.
    """
    for index_of_axis in range(new_shape[current_dim]):
        var current_sum = (
            previous_sum + index_of_axis * new_strides[current_dim]
        )
        if current_dim >= new_shape.ndim - 1:
            I.unsafe_set(index, Scalar[DType.int](current_sum))
            index = index + 1
        else:
            _set_values_according_to_shape_and_strides(
                I,
                index,
                current_dim + 1,
                current_sum,
                new_shape,
                new_strides,
            )


def transpose[
    dtype: DType
](A: NDArray[dtype], axes: List[Int]) raises -> NDArray[dtype]:
    """
    Transpose an array of any number of dimensions by permuting its axes.

    If `axes` is not given, see the overload of `transpose` without `axes`.

    Parameters:
        dtype: The element type of the array.

    Args:
        A: The array to transpose.
        axes: A permutation of `range(A.ndim)`. Axis `i` of the result is
            axis `axes[i]` of `A`.

    Returns:
        A new array with its axes permuted according to `axes`.

    Raises:
        NumojoError: If the length of `axes` differs from `A.ndim`, or if
            `axes` does not contain every index in `range(A.ndim)`.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[[1, 2, 3], [4, 5, 6]]]")
            print(nm.transpose(a, axes=[2, 1, 0]))
        ```
        Output:
        ```
        [[[     1]
         [     4]]
        [[     2]
         [     5]]
        [[     3]
         [     6]]]
        3D-array  Shape: (3, 2, 1)  Strides: (2, 1, 1)  DType: i64  order: C  own data: True
        ```
    """
    if len(axes) != A.ndim:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "Length of `axes` ({}) does not match `ndim` of array ({})"
                ).format(len(axes), A.ndim),
                location="transpose",
            )
        )

    for i in range(A.ndim):
        if i not in axes:
            raise Error(
                NumojoError(
                    category="value",
                    message=String(
                        "`axes` is not a valid permutation of axes of the"
                        " array. It does not contain index {}"
                    ).format(i),
                    location="transpose",
                )
            )

    # View safety guard: ensure input is C-contiguous.
    if not A.is_c_contiguous():
        return transpose(A.contiguous(), axes)

    var new_shape: NDArrayShape = NDArrayShape(shape=A.shape)
    for i in range(A.ndim):
        new_shape.unsafe_set(i, A.shape[axes[i]])

    var new_strides: NDArrayStrides = NDArrayStrides(strides=A.strides)
    for i in range(A.ndim):
        new_strides.unsafe_set(i, A.strides[axes[i]])

    var array_order: String = "C" if A.is_c_contiguous() else "F"
    var I = NDArray[DType.int](Shape(A.size), order=array_order)
    var ptr = I.unsafe_ptr()
    TraverseMethods.traverse_buffer_according_to_shape_and_strides(
        ptr, new_shape, new_strides
    )

    var B = NDArray[dtype](new_shape, order=array_order)
    for i in range(B.size):
        B.unsafe_set(i, A.unsafe_get(Int(I.unsafe_get(i))))
    return B^


# TODO: Make this operation in place to match numpy.
def transpose[dtype: DType](A: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    (overload) Transpose the array when `axes` is not given.
    If `axes` is not given, it is equal to flipping the axes.
    See docstring of `transpose`.

    Parameters:
        dtype: The element type of the array.

    Args:
        A: The array to transpose.

    Returns:
        A new array with the axes reversed.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2, 3], [4, 5, 6]]")
            print(nm.transpose(a))
        ```
        Output:
        ```
        [[     1      4]
        [     2      5]
        [     3      6]]
        2D-array  Shape: (3, 2)  Strides: (2, 1)  DType: i64  order: C  own data: True
        ```
    """
    if A.ndim == 1:
        return A.copy()
    # View safety guard: ensure input is C-contiguous.
    if not A.is_c_contiguous():
        return transpose(A.contiguous())
    if A.ndim == 2:
        var array_order = "C" if A.is_c_contiguous() else "F"
        var B = NDArray[dtype](Shape(A.shape[1], A.shape[0]), order=array_order)
        if A.shape[0] == 1 or A.shape[1] == 1:
            unsafe_memcpy(dest=B.unsafe_ptr(), src=A.unsafe_ptr(), count=A.size)
        else:
            for i in range(B.shape[0]):
                for j in range(B.shape[1]):
                    B._setitem(i, j, val=A._getitem(j, i))
        return B^
    else:
        var flipped_axes = List[Int]()
        for i in range(A.ndim - 1, -1, -1):
            flipped_axes.append(i)

        return transpose(A, axes=flipped_axes)


def swapaxes[
    dtype: DType
](A: NDArray[dtype], axis1: Int, axis2: Int) raises -> NDArray[dtype]:
    """
    Interchange two axes of an array.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        axis1: First axis. Supports negative indices.
        axis2: Second axis. Supports negative indices.

    Returns:
        An array with `axis1` and `axis2` interchanged.

    Raises:
        NumojoError: If either axis is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.random.rand(2, 3, 4)
        print(nm.swapaxes(a, 0, 2).shape)  # [4, 3, 2]
        ```
    """
    var ax1 = axis1
    if ax1 < 0:
        ax1 += A.ndim
    var ax2 = axis2
    if ax2 < 0:
        ax2 += A.ndim
    if (ax1 < 0) or (ax1 >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis1 out of range: got {}, expected {} <= axis1 < {}."
                ).format(axis1, -A.ndim, A.ndim),
                location="swapaxes",
            )
        )
    if (ax2 < 0) or (ax2 >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis2 out of range: got {}, expected {} <= axis2 < {}."
                ).format(axis2, -A.ndim, A.ndim),
                location="swapaxes",
            )
        )

    var axes = List[Int]()
    for i in range(A.ndim):
        axes.append(i)
    var temp = axes[ax1]
    axes[ax1] = axes[ax2]
    axes[ax2] = temp

    return transpose(A, axes)


def _normalize_axis_list(
    axis: List[Int], ndim: Int, name: String, location: String
) raises -> List[Int]:
    """Auxiliary function that normalizes a list of (possibly negative)
    axes and checks bounds and uniqueness."""
    var normalized = List[Int]()
    for i in range(len(axis)):
        var ax = axis[i]
        if ax < 0:
            ax += ndim
        if (ax < 0) or (ax >= ndim):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "{}: axis out of range: got {}, expected {} <= axis"
                        " < {}."
                    ).format(name, axis[i], -ndim, ndim),
                    location=location,
                )
            )
        if ax in normalized:
            raise Error(
                NumojoError(
                    category="value",
                    message=String("{}: repeated axis {}.").format(name, ax),
                    location=location,
                )
            )
        normalized.append(ax)
    return normalized^


def moveaxis[
    dtype: DType
](
    A: NDArray[dtype], source: List[Int], destination: List[Int]
) raises -> NDArray[dtype]:
    """
    Moves axes of an array to new positions. Other axes remain in their
    original order.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        source: Original positions of the axes to move. Supports negative
            indices.
        destination: Destination positions for each of the original axes.
            Supports negative indices.

    Returns:
        An array with moved axes.

    Raises:
        NumojoError: If `source` and `destination` do not have the same
            number of elements, or if an axis is out of bound / repeated.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.random.rand(2, 3, 4, 5)
        print(nm.moveaxis(a, [0], [-1]).shape)  # [3, 4, 5, 2]
        print(nm.moveaxis(a, [0, 1], [-1, -2]).shape)  # [4, 5, 3, 2]
        ```
    """
    if len(source) != len(destination):
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "`source` ({} elements) and `destination` ({} elements)"
                    " must have the same number of elements."
                ).format(len(source), len(destination)),
                location="moveaxis",
            )
        )

    var norm_source = _normalize_axis_list(source, A.ndim, "source", "moveaxis")
    var norm_dest = _normalize_axis_list(
        destination, A.ndim, "destination", "moveaxis"
    )

    var order = List[Int]()
    for i in range(A.ndim):
        if i not in norm_source:
            order.append(i)

    # Sort (destination, source) pairs by destination (ascending) and
    # insert each source axis at its destination position, matching numpy's
    # `moveaxis` implementation.
    var n = len(norm_dest)
    for i in range(n):
        var min_idx = i
        for j in range(i + 1, n):
            if norm_dest[j] < norm_dest[min_idx]:
                min_idx = j
        if min_idx != i:
            var tmp_dest = norm_dest[i]
            norm_dest[i] = norm_dest[min_idx]
            norm_dest[min_idx] = tmp_dest
            var tmp_src = norm_source[i]
            norm_source[i] = norm_source[min_idx]
            norm_source[min_idx] = tmp_src

    for i in range(n):
        order.insert(norm_dest[i], norm_source[i])

    return transpose(A, order)


def moveaxis[
    dtype: DType
](A: NDArray[dtype], source: Int, destination: Int) raises -> NDArray[dtype]:
    """
    (overload) Moves a single axis of an array to a new position.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        source: Original position of the axis to move. Supports negative
            indices.
        destination: Destination position for the axis. Supports negative
            indices.

    Returns:
        An array with the axis moved to its new position.

    Raises:
        NumojoError: If the axis is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.random.rand(2, 3, 4, 5)
        print(nm.moveaxis(a, 0, -1).shape)  # [3, 4, 5, 2]
        ```
    """
    var src: List[Int] = [source]
    var dest: List[Int] = [destination]
    return moveaxis(A, src, dest)


def permute_dims[
    dtype: DType
](a: NDArray[dtype], axes: List[Int]) raises -> NDArray[dtype]:
    """Permutes the axes of an array.

    Parameters:
        dtype: The data type of the array.

    Args:
        a: The input array.
        axes: A permutation of every axis. Negative axes are supported.

    Returns:
        A zero-copy view with axes arranged in the requested order.

    Raises:
        NumojoError: If `axes` is not a valid permutation of all axes.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](24).reshape(nm.Shape(2, 3, 4))
        var result = nm.permute_dims(a, [Int(2), 0, 1])
        print(result.shape)  # [4, 2, 3]
        ```
    """
    var new_shape = a.shape.permute(axes)
    var new_strides = a.strides.permute(axes)
    return a.view_with_layout(new_shape, new_strides, a.offset)


def matrix_transpose[dtype: DType](a: NDArray[dtype]) raises -> NDArray[dtype]:
    """Transposes the two innermost dimensions of an array.

    Parameters:
        dtype: The data type of the array.

    Args:
        a: The input array with at least two dimensions.

    Returns:
        A zero-copy view with its last two axes exchanged.

    Raises:
        NumojoError: If the input has fewer than two dimensions.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](24).reshape(nm.Shape(2, 3, 4))
        print(nm.matrix_transpose(a).shape)  # [2, 4, 3]
        ```
    """
    if a.ndim < 2:
        raise Error(
            NumojoError(
                category="value",
                message=(
                    "matrix_transpose requires an array of at least rank 2."
                ),
                location="matrix_transpose",
            )
        )

    var axes = List[Int]()
    for i in range(a.ndim):
        axes.append(i)
    axes[a.ndim - 2] = a.ndim - 1
    axes[a.ndim - 1] = a.ndim - 2
    return permute_dims(a, axes)


def _squeeze_axes[
    dtype: DType
](a: NDArray[dtype], axes: List[Int], all_singletons: Bool) raises -> NDArray[
    dtype
]:
    """Returns a view with selected singleton dimensions removed.

    Parameters:
        dtype: The data type of the array.

    Args:
        a: The input array.
        axes: The dimensions to remove when `all_singletons` is false.
        all_singletons: Whether to remove every dimension of size one.

    Returns:
        A zero-copy view with the selected singleton dimensions removed.

    Raises:
        NumojoError: If an axis is invalid, repeated, or does not have size one.
    """
    var normalized_axes = List[Int]()
    if not all_singletons:
        normalized_axes = _normalize_axis_list(axes, a.ndim, "axis", "squeeze")
        for i in range(len(normalized_axes)):
            var axis = normalized_axes[i]
            if a.shape[axis] != 1:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Cannot squeeze axis {} with size {}; expected"
                            " size 1."
                        ).format(axis, a.shape[axis]),
                        location="squeeze",
                    )
                )

    var output_ndim = a.ndim
    if all_singletons:
        for axis in range(a.ndim):
            if a.shape[axis] == 1:
                output_ndim -= 1
    else:
        output_ndim -= len(normalized_axes)

    var output_shape = NDArrayShape(ndim=output_ndim, initialized=False)
    var output_strides = NDArrayStrides(ndim=output_ndim, initialized=False)
    var output_axis = 0
    for axis in range(a.ndim):
        var remove_axis = (
            a.shape[axis] == 1 if all_singletons else axis in normalized_axes
        )
        if not remove_axis:
            output_shape.unsafe_set(output_axis, a.shape[axis])
            output_strides.unsafe_set(output_axis, a.strides[axis])
            output_axis += 1

    return a.view_with_layout(output_shape, output_strides, a.offset)


def squeeze[dtype: DType](a: NDArray[dtype]) raises -> NDArray[dtype]:
    """Removes every dimension of size one from an array.

    Parameters:
        dtype: The data type of the array.

    Args:
        a: The input array.

    Returns:
        A zero-copy view with every singleton dimension removed.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.ones[nm.i32](nm.Shape(1, 3, 1))
        print(nm.squeeze(a).shape)  # [3]
        ```
    """
    return _squeeze_axes(a, List[Int](), True)


def squeeze[
    dtype: DType
](a: NDArray[dtype], axis: Int) raises -> NDArray[dtype]:
    """Removes one singleton dimension from an array.

    Parameters:
        dtype: The data type of the array.

    Args:
        a: The input array.
        axis: The dimension to remove. Negative axes are supported.

    Returns:
        A zero-copy view with the requested singleton dimension removed.

    Raises:
        NumojoError: If `axis` is invalid or does not have size one.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.ones[nm.i32](nm.Shape(2, 1, 3))
        print(nm.squeeze(a, 1).shape)  # [2, 3]
        ```
    """
    var axes: List[Int] = [axis]
    return _squeeze_axes(a, axes, False)


def squeeze[
    dtype: DType
](a: NDArray[dtype], axes: List[Int]) raises -> NDArray[dtype]:
    """Removes multiple singleton dimensions from an array.

    Parameters:
        dtype: The data type of the array.

    Args:
        a: The input array.
        axes: The dimensions to remove. Negative axes are supported.

    Returns:
        A zero-copy view with the requested singleton dimensions removed.

    Raises:
        NumojoError: If an axis is invalid, repeated, or does not have size one.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.ones[nm.i32](nm.Shape(1, 2, 1))
        print(nm.squeeze(a, [Int(0), 2]).shape)  # [2]
        ```
    """
    return _squeeze_axes(a, axes, False)


def broadcast_shapes(*shapes: NDArrayShape) raises -> NDArrayShape:
    """Computes the shape produced by broadcasting input shapes together.

    Args:
        shapes: The shapes to combine according to broadcasting rules.

    Returns:
        The common broadcast shape, or an empty shape when no inputs are given.

    Raises:
        NumojoError: If the input shapes are not broadcast-compatible.

    Examples:
        ```mojo
        import numojo as nm

        print(nm.broadcast_shapes(nm.Shape(3, 1), nm.Shape(1, 4)))
        # [3, 4]
        ```
    """
    var result = NDArrayShape()
    for i in range(len(shapes)):
        result = result.broadcast(shapes[i])
    return result


def broadcast_to[
    dtype: DType
](a: NDArray[dtype], shape: NDArrayShape) raises -> NDArray[dtype]:
    """
    Returns a non-owning view of `a` broadcast to `shape`, following NumPy
    broadcasting rules (trailing-dimension alignment, size-1 dims stretch).

    Parameters:
        dtype: The element type of the array.

    Args:
        a: The array to broadcast.
        shape: The target shape.

    Returns:
        A broadcast view of `a` with shape `shape`.

    Raises:
        NumojoError: If `a.shape` cannot be broadcast to `shape`.

    Notes:
        The returned array shares the underlying buffer with `a` (refcounted,
        zero-copy): broadcast dimensions get stride 0, so no new memory is
        allocated. Because stride-0 dimensions are never C-contiguous, any
        operation that needs a flat contiguous buffer (e.g. SIMD elementwise
        kernels) will materialize the view via `.contiguous()` on demand.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[1, 2, 3]")
            print(nm.broadcast_to(a, Shape(2, 3)))
        ```
        Output:
        ```
        [[     1      2      3]
        [     1      2      3]]
        2D-array  Shape: (2, 3)  Strides: (0, 1)  DType: i64  order: non-contiguous  own data: False
        ```
    """
    if a.shape.ndim > shape.ndim:
        raise Error(
            NumojoError(
                category="broadcast",
                message=String("Cannot broadcast shape {} to shape {}!").format(
                    a.shape, shape
                ),
                location="broadcast_to",
            )
        )

    # Nested views are not yet lifetime-safe. Materialize a stable owner before
    # adding stride-zero broadcast dimensions to a non-C-contiguous input.
    if not a.is_c_contiguous():
        return broadcast_to(a.contiguous(), shape)

    var b_strides = NDArrayStrides(ndim=shape.ndim, initialized=False)

    for i in range(a.shape.ndim):
        if a.shape[a.shape.ndim - 1 - i] == shape[shape.ndim - 1 - i]:
            b_strides[shape.ndim - 1 - i] = a.strides[a.shape.ndim - 1 - i]
        elif a.shape[a.shape.ndim - 1 - i] == 1:
            b_strides[shape.ndim - 1 - i] = 0
        else:
            raise Error(
                NumojoError(
                    category="broadcast",
                    message=String(
                        "Cannot broadcast shape {} to shape {}!"
                    ).format(a.shape, shape),
                    location="broadcast_to",
                )
            )
    for i in range(shape.ndim - a.shape.ndim):
        b_strides[i] = 0

    # view.
    return a.view_with_layout(shape, b_strides, a.offset)


def broadcast_arrays[
    dtype: DType
](*arrays: NDArray[dtype]) raises -> List[NDArray[dtype]]:
    """Broadcasts arrays against each other.

    Parameters:
        dtype: The shared data type of the arrays.

    Args:
        arrays: The arrays to broadcast to a common shape.

    Returns:
        Broadcasted arrays with a common shape, or an empty list when no inputs
        are given. Inputs that are already C-contiguous produce zero-copy views;
        other layouts are materialized for safe view ownership.

    Raises:
        NumojoError: If the input shapes are not broadcast-compatible.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.ones[nm.i32](nm.Shape(3, 1))
        var b = nm.ones[nm.i32](nm.Shape(1, 4))
        var arrays = nm.broadcast_arrays(a, b)
        print(arrays[0].shape, arrays[1].shape)  # [3, 4] [3, 4]
        ```
    """
    var result = List[NDArray[dtype]]()
    if len(arrays) == 0:
        return result^

    var common_shape = NDArrayShape()
    for i in range(len(arrays)):
        common_shape = common_shape.broadcast(arrays[i].shape)
    for i in range(len(arrays)):
        result.append(broadcast_to(arrays[i], common_shape))
    return result^


def _broadcast_back_to[
    dtype: DType
](a: NDArray[dtype], shape: NDArrayShape, axis: Int) raises -> NDArray[dtype]:
    """
    Returns a zero-copy view of `a` broadcast back to `shape`.

    If array `b` is the result of array `a` operated along an axis,
    it has one dimension less than `a`.
    This function can broadcast `b` back to the shape of `a`.
    It is a temporary function and should not be used by users.
    Whether broadcasting is possible or not is not checked.
    """

    if not a.is_c_contiguous():
        return _broadcast_back_to(a.contiguous(), shape, axis)

    var a_shape = shape
    a_shape[axis] = 1

    var b_strides = NDArrayStrides(a_shape)
    b_strides[axis] = 0

    return a.view_with_layout(shape, b_strides, a.offset)


# ===----------------------------------------------------------------------=== #
# Rearranging elements
# ===----------------------------------------------------------------------=== #


def flip[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Reverses the array along all axes, keeping its shape.

    Parameters:
        dtype: DType.

    Args:
        array: A NDArray.

    Returns:
        Flipped array.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2], [3, 4]]")
            print(nm.flip(a))
        ```
        Output:
        ```
        [[     4      3]
        [     2      1]]
        2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: i64  order: C  own data: True
        ```
    """
    var A = array.contiguous()  # Owned, C-contiguous copy
    for i in range(A.size // 2):
        var temp = A.unsafe_get(i)
        A.unsafe_set(i, A.unsafe_get(A.size - 1 - i))
        A.unsafe_set(A.size - 1 - i, temp)

    return A^


def flip[
    dtype: DType
](array: NDArray[dtype], var axis: Int) raises -> NDArray[dtype]:
    """
    Returns flipped array along the given axis.

    Parameters:
        dtype: DType.

    Args:
        array: A NDArray.
        axis: Axis along which to flip.

    Returns:
        Flipped array along the given axis.

    Raises:
        NumojoError: If `axis` is out of bounds for the array.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2], [3, 4]]")
            print(nm.flip(a, axis=0))
        ```
        Output:
        ```
        [[     3      4]
        [     1      2]]
        2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: i64  order: C  own data: True
        ```
    """
    var A = array.contiguous()  # Owned, C-contiguous copy
    if axis < 0:
        axis += A.ndim
    if (axis < 0) or (axis >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Invalid index: index out of bound [0, {})."
                ).format(A.ndim),
                location="flip",
            )
        )

    var I = NDArray[DType.int](Shape(A.size))
    var ptr = I.unsafe_ptr()

    TraverseMethods.traverse_buffer_according_to_shape_and_strides(
        ptr, A.shape.move_axis_to_end(axis), A.strides.move_axis_to_end(axis)
    )

    for i in range(0, A.size, A.shape[axis]):
        for j in range(A.shape[axis] // 2):
            var left = Int(I.unsafe_get(i + j))
            var right = Int(I.unsafe_get(i + A.shape[axis] - 1 - j))
            var temp = A.unsafe_get(left)
            A.unsafe_set(left, A.unsafe_get(right))
            A.unsafe_set(right, temp)

    return A^


def flipud[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Reverses the order of elements along axis 0 (up/down).

    Parameters:
        dtype: DType.

    Args:
        array: A NDArray.

    Returns:
        A new array with the elements along axis 0 reversed.

    Raises:
        NumojoError: If the array has zero dimensions.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.array[nm.i32]("[[1, 2], [3, 4]]")
        print(nm.flipud(a))  # [[3, 4], [1, 2]]
        ```
    """
    if array.ndim < 1:
        raise Error(
            NumojoError(
                category="shape",
                message="Input array must have at least 1 dimension.",
                location="flipud",
            )
        )
    return flip(array, axis=0)


def fliplr[dtype: DType](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Reverses the order of elements along axis 1 (left/right).

    Parameters:
        dtype: DType.

    Args:
        array: A NDArray.

    Returns:
        A new array with the elements along axis 1 reversed.

    Raises:
        NumojoError: If the array has fewer than 2 dimensions.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.array[nm.i32]("[[1, 2], [3, 4]]")
        print(nm.fliplr(a))  # [[2, 1], [4, 3]]
        ```
    """
    if array.ndim < 2:
        raise Error(
            NumojoError(
                category="shape",
                message="Input array must have at least 2 dimensions.",
                location="fliplr",
            )
        )
    return flip(array, axis=1)


def roll[
    dtype: DType
](A: NDArray[dtype], shift: Int, axis: Int) raises -> NDArray[dtype]:
    """
    Rolls array elements along a given axis. Elements that roll beyond the
    last position are re-introduced at the first.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        shift: The number of places by which elements are shifted. Can be
            negative, in which case elements are shifted towards the
            beginning.
        axis: Axis along which elements are shifted. Supports negative
            indices.

    Returns:
        An array with the same shape as `A`, with elements shifted along
        `axis`.

    Raises:
        NumojoError: If the axis is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 10, 1)
        print(nm.roll(a, 2, axis=0))  # [8, 9, 0, 1, 2, 3, 4, 5, 6, 7]
        print(nm.roll(a, -2, axis=0))  # [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
        ```
    """
    var ax = axis
    if ax < 0:
        ax += A.ndim
    if (ax < 0) or (ax >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -A.ndim, A.ndim),
                location="roll",
            )
        )

    var a_contiguous = A.contiguous()
    var n = a_contiguous.shape[ax]
    if n == 0:
        return a_contiguous^

    var offset = shift % n
    if offset < 0:
        offset += n
    if offset == 0:
        return a_contiguous^

    var result = NDArray[dtype](a_contiguous.shape)
    for flat_idx in range(result.size):
        var remainder = flat_idx
        var src_flat = 0
        for d in range(a_contiguous.ndim):
            var coord = remainder // result.strides[d]
            remainder = remainder % result.strides[d]
            if d == ax:
                coord = (coord - offset) % n
                if coord < 0:
                    coord += n
            src_flat += coord * a_contiguous.strides[d]
        result.unsafe_set(flat_idx, a_contiguous.unsafe_get(src_flat))

    return result^


def roll[dtype: DType](A: NDArray[dtype], shift: Int) raises -> NDArray[dtype]:
    """
    (overload) Rolls array elements. The array is flattened before
    shifting, and then restored to its original shape.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        shift: The number of places by which elements are shifted.

    Returns:
        An array with the same shape as `A`, with elements shifted.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 6, 1)
        var b = nm.reshape(a, nm.Shape(2, 3))
        print(nm.roll(b, 1))  # [[5, 0, 1], [2, 3, 4]]
        ```
    """
    var flat = ravel(A, order="C")
    var rolled = roll(flat, shift, axis=0)
    return reshape(rolled, A.shape, order="C")


def roll[
    dtype: DType
](A: NDArray[dtype], shift: List[Int], axis: List[Int]) raises -> NDArray[
    dtype
]:
    """
    (overload) Rolls array elements along multiple axes. If the same axis
    is repeated, the shifts accumulate.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        shift: The number of places by which elements are shifted, one per
            entry of `axis`.
        axis: Axes along which elements are shifted. Supports negative
            indices.

    Returns:
        An array with the same shape as `A`, with elements shifted along
        the given axes.

    Raises:
        NumojoError: If `shift` and `axis` do not have the same number of
            elements, or if an axis is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.reshape(nm.arange[nm.i32](0, 12, 1), nm.Shape(3, 4))
        var shift: List[Int] = [1, -1]
        var axis: List[Int] = [0, 1]
        print(nm.roll(a, shift, axis))
        ```
    """
    if len(shift) != len(axis):
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "`shift` ({} elements) and `axis` ({} elements) must"
                    " have the same number of elements."
                ).format(len(shift), len(axis)),
                location="roll",
            )
        )

    var accumulated = List[Int]()
    for _ in range(A.ndim):
        accumulated.append(0)

    for i in range(len(axis)):
        var ax = axis[i]
        if ax < 0:
            ax += A.ndim
        if (ax < 0) or (ax >= A.ndim):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Axis out of range: got {}, expected {} <= axis < {}."
                    ).format(axis[i], -A.ndim, A.ndim),
                    location="roll",
                )
            )
        accumulated[ax] += shift[i]

    var result = A.copy()
    for ax in range(A.ndim):
        if accumulated[ax] != 0:
            result = roll(result, accumulated[ax], axis=ax)
    return result^


# ===----------------------------------------------------------------------=== #
# Repeating and padding
# ===----------------------------------------------------------------------=== #


def _repeat_along_axis[
    dtype: DType
](A: NDArray[dtype], repeats: List[Int], axis: Int) raises -> NDArray[dtype]:
    """Internal: repeats slices of a C-contiguous array `A` along `axis`,
    where `repeats[i]` is the number of times the `i`-th slice along that
    axis is repeated."""
    var total: Int = 0
    for i in range(len(repeats)):
        if repeats[i] < 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="`repeats` must be non-negative.",
                    location="repeat",
                )
            )
        total += repeats[i]

    var new_shape_list = List[Int]()
    for d in range(A.ndim):
        if d == axis:
            new_shape_list.append(total)
        else:
            new_shape_list.append(A.shape[d])
    var result = NDArray[dtype](NDArrayShape(new_shape_list))

    # Map each output coordinate along `axis` back to a source coordinate.
    var src_of = List[Int]()
    for i in range(len(repeats)):
        for _ in range(repeats[i]):
            src_of.append(i)

    for flat_idx in range(result.size):
        var remainder = flat_idx
        var src_flat = 0
        for d in range(A.ndim):
            var coord = remainder // result.strides[d]
            remainder = remainder % result.strides[d]
            if d == axis:
                coord = src_of[coord]
            src_flat += coord * A.strides[d]
        result.unsafe_set(flat_idx, A.unsafe_get(src_flat))

    return result^


def repeat[
    dtype: DType
](A: NDArray[dtype], repeats: Int, axis: Int) raises -> NDArray[dtype]:
    """
    Repeats each slice of an array along the given axis a fixed number of
    times.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        repeats: The number of repetitions for each slice. Must be
            non-negative.
        axis: The axis along which to repeat. Supports negative indices.

    Returns:
        An array with each slice along `axis` repeated `repeats` times.

    Raises:
        NumojoError: If `repeats` is negative or `axis` is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.reshape(nm.arange[nm.i32](0, 6, 1), nm.Shape(2, 3))
        print(nm.repeat(a, 2, axis=0).shape)  # [4, 3]
        ```
    """
    var ax = axis
    if ax < 0:
        ax += A.ndim
    if (ax < 0) or (ax >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -A.ndim, A.ndim),
                location="repeat",
            )
        )

    var A_c = A.contiguous()
    var repeats_list = List[Int]()
    for _ in range(A_c.shape[ax]):
        repeats_list.append(repeats)

    return _repeat_along_axis(A_c, repeats_list, ax)


def repeat[
    dtype: DType
](A: NDArray[dtype], repeats: List[Int], axis: Int) raises -> NDArray[dtype]:
    """
    (overload) Repeats each slice of an array along the given axis a
    variable number of times, one count per slice.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        repeats: The number of repetitions for each slice along `axis`.
            Must have the same length as `A.shape[axis]`, and all values
            must be non-negative.
        axis: The axis along which to repeat. Supports negative indices.

    Returns:
        An array with each slice along `axis` repeated according to
        `repeats`.

    Raises:
        NumojoError: If the length of `repeats` does not match
            `A.shape[axis]`, if any value of `repeats` is negative, or if
            `axis` is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        var repeats: List[Int] = [1, 2, 3]
        print(nm.repeat(a, repeats, axis=0))  # [0, 1, 1, 2, 2, 2]
        ```
    """
    var ax = axis
    if ax < 0:
        ax += A.ndim
    if (ax < 0) or (ax >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -A.ndim, A.ndim),
                location="repeat",
            )
        )

    var A_c = A.contiguous()
    if len(repeats) != A_c.shape[ax]:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "`repeats` ({} elements) must match the length of axis"
                    " {} ({})."
                ).format(len(repeats), axis, A_c.shape[ax]),
                location="repeat",
            )
        )

    return _repeat_along_axis(A_c, repeats, ax)


def repeat[
    dtype: DType
](A: NDArray[dtype], repeats: Int) raises -> NDArray[dtype]:
    """
    (overload) Repeats each element of a flattened array a fixed number of
    times.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        repeats: The number of repetitions for each element. Must be
            non-negative.

    Returns:
        A 1-d array with each element of the flattened `A` repeated
        `repeats` times.

    Raises:
        NumojoError: If `repeats` is negative.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        print(nm.repeat(a, 2))  # [0, 0, 1, 1, 2, 2]
        ```
    """
    var flat = ravel(A, order="C")
    return repeat(flat, repeats, axis=0)


def repeat[
    dtype: DType
](A: NDArray[dtype], repeats: List[Int]) raises -> NDArray[dtype]:
    """
    (overload) Repeats each element of a flattened array a variable number
    of times, one count per element.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        repeats: The number of repetitions for each element of the
            flattened `A`. Must have the same length as `A.size`, and all
            values must be non-negative.

    Returns:
        A 1-d array with each element of the flattened `A` repeated
        according to `repeats`.

    Raises:
        NumojoError: If the length of `repeats` does not match `A.size`,
            or if any value of `repeats` is negative.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        var repeats: List[Int] = [1, 2, 3]
        print(nm.repeat(a, repeats))  # [0, 1, 1, 2, 2, 2]
        ```
    """
    var flat = ravel(A, order="C")
    if len(repeats) != flat.size:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "`repeats` ({} elements) must match the size of `A` ({})."
                ).format(len(repeats), flat.size),
                location="repeat",
            )
        )
    return repeat(flat, repeats, axis=0)


def tile[dtype: DType](A: NDArray[dtype], reps: Int) raises -> NDArray[dtype]:
    """
    (overload) Tiles `A` with a single repeat count applied to the last
    axis. See docstring of `tile`.

    Parameters:
        dtype: The element type of the array.

    Args:
        A: A NDArray.
        reps: The number of repetitions along the last axis.

    Returns:
        The tiled array.

    Raises:
        NumojoError: If `reps` is negative.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[[1, 2], [3, 4]]")
            print(nm.tile(a, 2))
        ```
        Output:
        ```
        [[     1      2      1      2]
        [     3      4      3      4]]
        2D-array  Shape: (2, 4)  Strides: (4, 1)  DType: i64  order: C  own data: True
        ```
    """
    var reps_list: List[Int] = [reps]
    return tile(A, reps_list)


def tile[
    dtype: DType
](A: NDArray[dtype], reps: List[Int]) raises -> NDArray[dtype]:
    """
    Constructs an array by repeating `A` the number of times given by
    `reps`.

    If `len(reps) < A.ndim`, `reps` is left-padded with `1`s to `A.ndim`
    elements. If `len(reps) > A.ndim`, `A` is first promoted to
    `len(reps)` dimensions by prepending size-1 axes.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        reps: The number of repetitions along each axis, aligned to the
            trailing axes of `A` (i.e. like broadcasting). All values
            must be non-negative.

    Returns:
        The tiled array.

    Raises:
        NumojoError: If any value of `reps` is negative.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        print(nm.tile(a, [Int(2)]))  # [0, 1, 2, 0, 1, 2]
        ```
    """
    for r in reps:
        if r < 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="`reps` must be non-negative.",
                    location="tile",
                )
            )

    var d = max(A.ndim, len(reps))

    var full_reps = List[Int]()
    for _ in range(d - len(reps)):
        full_reps.append(1)
    for r in reps:
        full_reps.append(r)

    var full_shape = List[Int]()
    for _ in range(d - A.ndim):
        full_shape.append(1)
    for i in range(A.ndim):
        full_shape.append(A.shape[i])

    var A_c = reshape(A, NDArrayShape(full_shape)).contiguous()

    var new_shape_list = List[Int]()
    for i in range(d):
        new_shape_list.append(full_shape[i] * full_reps[i])
    var result = NDArray[dtype](NDArrayShape(new_shape_list))

    for flat_idx in range(result.size):
        var remainder = flat_idx
        var src_flat = 0
        for i in range(d):
            var coord = remainder // result.strides[i]
            remainder = remainder % result.strides[i]
            var src_coord = coord % full_shape[i]
            src_flat += src_coord * A_c.strides[i]
        result.unsafe_set(flat_idx, A_c.unsafe_get(src_flat))

    return result^


def rot90[
    dtype: DType
](
    a: NDArray[dtype], k: Int = 1, axes: Optional[List[Int]] = None
) raises -> NDArray[dtype]:
    """
    Rotates an array by 90 degrees in the plane specified by `axes`.

    Parameters:
        dtype: DType.

    Args:
        a: A NDArray with at least two dimensions.
        k: The number of times to rotate by 90 degrees. May be negative.
        axes: The two axes defining the plane of rotation. Defaults to
            `(0, 1)` if not given. Supports negative indices.

    Returns:
        The rotated array.

    Raises:
        NumojoError: If `axes` does not contain exactly two distinct,
            in-bound axes.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.reshape(nm.arange[nm.i32](0, 4, 1), nm.Shape(2, 2))
        print(nm.rot90(a))  # [[1, 3], [0, 2]]
        ```
    """
    var ax_list: List[Int]
    if axes:
        # TODO: Move out of optional instead?
        ax_list = axes.value().copy()
    else:
        ax_list = [0, 1]

    if len(ax_list) != 2:
        raise Error(
            NumojoError(
                category="value",
                message="`axes` must contain exactly two elements.",
                location="rot90",
            )
        )

    var ax0 = ax_list[0]
    var ax1 = ax_list[1]
    if ax0 < 0:
        ax0 += a.ndim
    if ax1 < 0:
        ax1 += a.ndim
    if (
        (ax0 < 0)
        or (ax0 >= a.ndim)
        or (ax1 < 0)
        or (ax1 >= a.ndim)
        or (ax0 == ax1)
    ):
        raise Error(
            NumojoError(
                category="value",
                message="`axes` must be two distinct, in-bound axes.",
                location="rot90",
            )
        )

    var kk = k % 4
    if kk < 0:
        kk += 4

    if kk == 0:
        return a.contiguous()
    if kk == 2:
        return flip(flip(a, ax0), ax1)

    var perm = List[Int]()
    for i in range(a.ndim):
        perm.append(i)
    perm[ax0] = ax1
    perm[ax1] = ax0

    if kk == 1:
        return permute_dims(flip(a, ax1), perm).contiguous()
    else:
        return flip(permute_dims(a, perm), ax1)


def _pad_map_coord(coord: Int, size: Int, mode: String) raises -> Int:
    """Internal: for a padded coordinate `coord` (already offset by
    `before`) outside `[0, size)`, maps it back into a valid source
    coordinate according to boundary `mode`."""
    if (coord >= 0) and (coord < size):
        return coord
    if size <= 0:
        return 0
    if mode == "edge":
        if coord < 0:
            return 0
        return size - 1
    elif mode == "wrap":
        var m = coord % size
        if m < 0:
            m += size
        return m
    elif mode == "reflect":
        if size == 1:
            return 0
        var period = 2 * (size - 1)
        var m = coord % period
        if m < 0:
            m += period
        if m >= size:
            m = period - m
        return m
    elif mode == "symmetric":
        var period = 2 * size
        var m = coord % period
        if m < 0:
            m += period
        if m >= size:
            m = period - 1 - m
        return m
    else:
        raise Error(
            NumojoError(
                category="value",
                message=String("Unsupported `mode` for `pad`: {}").format(mode),
                location="pad",
            )
        )


def pad[
    dtype: DType
](
    A: NDArray[dtype],
    pad_width: List[List[Int]],
    mode: String = "constant",
    constant_values: Scalar[dtype] = 0,
) raises -> NDArray[dtype]:
    """
    Pads an array.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        pad_width: Number of values padded to the edges of each axis, as
            `[before, after]` pairs. A single `[before, after]` pair
            broadcasts to every axis; otherwise one pair per axis of `A`
            is required.
        mode: Padding mode. One of `"constant"`, `"edge"`, `"reflect"`,
            `"symmetric"`, or `"wrap"`.
        constant_values: The value to pad with when `mode` is
            `"constant"`. Ignored otherwise.

    Returns:
        The padded array.

    Raises:
        NumojoError: If `pad_width` has an invalid length or contains
            negative values, or if `mode` is not supported.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        var width: List[Int] = [1, 2]
        var pad_width = List[List[Int]]()
        pad_width.append(width)
        print(nm.pad(a, pad_width))  # [0, 0, 1, 2, 0, 0]
        print(nm.pad(a, pad_width, mode="edge"))  # [0, 0, 1, 2, 2, 2]
        ```
    """
    var widths: List[List[Int]]
    if len(pad_width) == 1:
        widths = List[List[Int]]()
        for _ in range(A.ndim):
            widths.append(pad_width[0].copy())
    elif len(pad_width) == A.ndim:
        widths = pad_width.copy()
    else:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "`pad_width` must have 1 or `A.ndim` ({}) entries, got {}."
                ).format(A.ndim, len(pad_width)),
                location="pad",
            )
        )

    var new_shape_list = List[Int]()
    for d in range(A.ndim):
        if len(widths[d]) != 2:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Each entry of `pad_width` must be a `[before,"
                        " after]` pair."
                    ),
                    location="pad",
                )
            )
        if (widths[d][0] < 0) or (widths[d][1] < 0):
            raise Error(
                NumojoError(
                    category="value",
                    message="`pad_width` values must be non-negative.",
                    location="pad",
                )
            )
        new_shape_list.append(widths[d][0] + A.shape[d] + widths[d][1])

    if (
        (mode != "constant")
        and (mode != "edge")
        and (mode != "wrap")
        and (mode != "reflect")
        and (mode != "symmetric")
    ):
        raise Error(
            NumojoError(
                category="value",
                message=String("Unsupported `mode` for `pad`: {}").format(mode),
                location="pad",
            )
        )

    var A_c = A.contiguous()
    var result = NDArray[dtype](NDArrayShape(new_shape_list))

    if mode == "constant":
        result.fill(constant_values)
        for flat_idx in range(A_c.size):
            var remainder = flat_idx
            var dst_flat = 0
            for d in range(A_c.ndim):
                var coord = remainder // A_c.strides[d]
                remainder = remainder % A_c.strides[d]
                dst_flat += (coord + widths[d][0]) * result.strides[d]
            result.unsafe_set(dst_flat, A_c.unsafe_get(flat_idx))
    else:
        for flat_idx in range(result.size):
            var remainder = flat_idx
            var src_flat = 0
            for d in range(A_c.ndim):
                var coord = remainder // result.strides[d]
                remainder = remainder % result.strides[d]
                var src_coord = _pad_map_coord(
                    coord - widths[d][0], A_c.shape[d], mode
                )
                src_flat += src_coord * A_c.strides[d]
            result.unsafe_set(flat_idx, A_c.unsafe_get(src_flat))

    return result^


def pad[
    dtype: DType
](
    A: NDArray[dtype],
    pad_width: Int,
    mode: String = "constant",
    constant_values: Scalar[dtype] = 0,
) raises -> NDArray[dtype]:
    """
    (overload) Pads every axis of an array with the same number of
    elements on both sides. See docstring of `pad`.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        pad_width: Number of values padded to both edges of every axis.
            Must be non-negative.
        mode: Padding mode. One of `"constant"`, `"edge"`, `"reflect"`,
            `"symmetric"`, or `"wrap"`.
        constant_values: The value to pad with when `mode` is
            `"constant"`. Ignored otherwise.

    Returns:
        The padded array.

    Raises:
        NumojoError: If `pad_width` is negative, or if `mode` is not
            supported.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        print(nm.pad(a, 2))  # [0, 0, 0, 1, 2, 0, 0]
        ```
    """
    var pair: List[Int] = [pad_width, pad_width]
    var widths = List[List[Int]]()
    widths.append(pair^)
    return pad(A, widths, mode, constant_values)


# ===----------------------------------------------------------------------=== #
# Splitting arrays
# ===----------------------------------------------------------------------=== #


def _norm_split_bound(idx: Int, n: Int) -> Int:
    """Internal: normalizes a split boundary the same way Python slicing
    normalizes `start`/`stop` (negative indices count from the end,
    out-of-range values are clamped to `[0, n]`)."""
    var i = idx
    if i < 0:
        i += n
    if i < 0:
        i = 0
    if i > n:
        i = n
    return i


def _axis_slice_copy[
    dtype: DType
](A: NDArray[dtype], start: Int, end: Int, axis: Int) raises -> NDArray[dtype]:
    """Internal: copies the half-open range `[start, end)` of a
    C-contiguous array `A` along `axis`. `start`/`end` must already be
    normalized; `end < start` yields an empty slice, matching Python slice
    semantics."""
    var length = max(end - start, 0)
    var new_shape_list = List[Int]()
    for d in range(A.ndim):
        if d == axis:
            new_shape_list.append(length)
        else:
            new_shape_list.append(A.shape[d])
    var result = NDArray[dtype](NDArrayShape(new_shape_list))

    for flat_idx in range(result.size):
        var remainder = flat_idx
        var src_flat = 0
        for d in range(A.ndim):
            var coord = remainder // result.strides[d]
            remainder = remainder % result.strides[d]
            if d == axis:
                coord += start
            src_flat += coord * A.strides[d]
        result.unsafe_set(flat_idx, A.unsafe_get(src_flat))

    return result^


def _split_at_indices[
    dtype: DType
](A: NDArray[dtype], indices: List[Int], axis: Int) raises -> List[
    NDArray[dtype]
]:
    """Internal: splits `A` along `axis` at the given boundary indices
    (not required to be sorted; negative/out-of-range values are
    normalized like Python slice bounds)."""
    var A_c = A.contiguous()
    var n = A_c.shape[axis]

    var points = List[Int]()
    points.append(0)
    for i in range(len(indices)):
        points.append(indices[i])
    points.append(n)

    var result = List[NDArray[dtype]]()
    for i in range(len(points) - 1):
        var start = _norm_split_bound(points[i], n)
        var end = _norm_split_bound(points[i + 1], n)
        result.append(_axis_slice_copy(A_c, start, end, axis))

    return result^


def split[
    dtype: DType
](A: NDArray[dtype], sections: Int, axis: Int = 0) raises -> List[
    NDArray[dtype]
]:
    """
    Splits an array into `sections` equal arrays along `axis`.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        sections: The number of equal sections to split the array into.
            Must divide `A.shape[axis]` evenly.
        axis: The axis along which to split. Supports negative indices.
            Defaults to 0.

    Returns:
        A list of `sections` arrays.

    Raises:
        NumojoError: If `sections` is not positive, if `axis` is out of
            bound, or if `A.shape[axis]` is not evenly divisible by
            `sections`.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 6, 1)
        var parts = nm.split(a, 3)
        print(parts[0])  # [0, 1]
        print(parts[1])  # [2, 3]
        print(parts[2])  # [4, 5]
        ```
    """
    var ax = axis
    if ax < 0:
        ax += A.ndim
    if (ax < 0) or (ax >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -A.ndim, A.ndim),
                location="split",
            )
        )
    if sections <= 0:
        raise Error(
            NumojoError(
                category="value",
                message="Number of sections must be larger than 0.",
                location="split",
            )
        )

    var n = A.shape[ax]
    if n % sections != 0:
        raise Error(
            NumojoError(
                category="value",
                message="array split does not result in an equal division",
                location="split",
            )
        )

    var step = n // sections
    var indices = List[Int]()
    for i in range(1, sections):
        indices.append(i * step)

    return _split_at_indices(A, indices, ax)


def split[
    dtype: DType
](A: NDArray[dtype], indices: List[Int], axis: Int = 0) raises -> List[
    NDArray[dtype]
]:
    """
    (overload) Splits an array along `axis` at the given boundary indices.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        indices: The boundary indices at which to split. Need not be
            sorted; supports negative indices, and out-of-range values are
            clamped, matching Python slice semantics.
        axis: The axis along which to split. Supports negative indices.
            Defaults to 0.

    Returns:
        A list of `len(indices) + 1` arrays.

    Raises:
        NumojoError: If `axis` is out of bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 6, 1)
        var indices: List[Int] = [2, 4]
        var parts = nm.split(a, indices)
        print(parts[0])  # [0, 1]
        print(parts[1])  # [2, 3]
        print(parts[2])  # [4, 5]
        ```
    """
    var ax = axis
    if ax < 0:
        ax += A.ndim
    if (ax < 0) or (ax >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -A.ndim, A.ndim),
                location="split",
            )
        )

    return _split_at_indices(A, indices, ax)


def array_split[
    dtype: DType
](A: NDArray[dtype], sections: Int, axis: Int = 0) raises -> List[
    NDArray[dtype]
]:
    """
    Splits an array into `sections` arrays along `axis`, as equally as
    possible. Unlike `split`, `A.shape[axis]` need not be evenly divisible
    by `sections`: the first `A.shape[axis] % sections` sub-arrays get one
    extra element.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        sections: The number of sections to split the array into. Must be
            positive.
        axis: The axis along which to split. Supports negative indices.
            Defaults to 0.

    Returns:
        A list of `sections` arrays.

    Raises:
        NumojoError: If `sections` is not positive, or if `axis` is out of
            bound.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 7, 1)
        var parts = nm.array_split(a, 3)
        print(parts[0])  # [0, 1, 2]
        print(parts[1])  # [3, 4]
        print(parts[2])  # [5, 6]
        ```
    """
    var ax = axis
    if ax < 0:
        ax += A.ndim
    if (ax < 0) or (ax >= A.ndim):
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis out of range: got {}, expected {} <= axis < {}."
                ).format(axis, -A.ndim, A.ndim),
                location="array_split",
            )
        )
    if sections <= 0:
        raise Error(
            NumojoError(
                category="value",
                message="Number of sections must be larger than 0.",
                location="array_split",
            )
        )

    var n = A.shape[ax]
    var base = n // sections
    var extra = n % sections

    var indices = List[Int]()
    var pos = 0
    for i in range(sections - 1):
        pos += base + (1 if i < extra else 0)
        indices.append(pos)

    return _split_at_indices(A, indices, ax)


def array_split[
    dtype: DType
](A: NDArray[dtype], indices: List[Int], axis: Int = 0) raises -> List[
    NDArray[dtype]
]:
    """
    Splits an array into sub-arrays at the given boundary indices along
    `axis`.

    Parameters:
        dtype: The element type of the array.

    Args:
        A: A NDArray.
        indices: Boundary indices along `axis`. Each index starts a new
            sub-array. Negative values count from the end of the axis, and
            out-of-range values are clamped, as with Python slice bounds.
        axis: The axis along which to split. Defaults to 0.

    Returns:
        A list of `len(indices) + 1` sub-arrays. Some may be empty.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.arange[i64](0, 6, 1)
            var indices: List[Int] = [2, 4]
            var parts = nm.array_split(a, indices)
            for part in parts:
                print(part)
        ```
        Output:
        ```
        [     0      1]
        1D-array  Shape: (2)  Strides: (1)  DType: i64  order: C  own data: True
        [     2      3]
        1D-array  Shape: (2)  Strides: (1)  DType: i64  order: C  own data: True
        [     4      5]
        1D-array  Shape: (2)  Strides: (1)  DType: i64  order: C  own data: True
        ```
    """
    return split(A, indices, axis)


def dsplit[
    dtype: DType
](A: NDArray[dtype], sections: Int) raises -> List[NDArray[dtype]]:
    """Splits an array into equal sections along the third axis.

    Parameters:
        dtype: The data type of the array.

    Args:
        A: The array to split. It must have at least three dimensions.
        sections: The number of equal sections.

    Returns:
        A list of arrays split along axis 2.

    Raises:
        NumojoError: If `A` has fewer than three dimensions or cannot be
            divided equally.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 12).reshape(nm.Shape(2, 2, 3))
        var parts = nm.dsplit(a, 3)
        print(parts[0].shape)  # [2, 2, 1]
        ```
    """
    if A.ndim < 3:
        raise Error(
            NumojoError(
                category="value",
                message="dsplit only works on arrays of 3 or more dimensions",
                location="dsplit",
            )
        )
    return split(A, sections, axis=2)


def dsplit[
    dtype: DType
](A: NDArray[dtype], indices: List[Int]) raises -> List[NDArray[dtype]]:
    """Splits an array along the third axis at specified indices.

    Parameters:
        dtype: The data type of the array.

    Args:
        A: The array to split. It must have at least three dimensions.
        indices: The boundary indices at which to split.

    Returns:
        A list of arrays split along axis 2.

    Raises:
        NumojoError: If `A` has fewer than three dimensions.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 12).reshape(nm.Shape(2, 2, 3))
        var indices: List[Int] = [1, 2]
        var parts = nm.dsplit(a, indices)
        print(parts[0].shape)  # [2, 2, 1]
        ```
    """
    if A.ndim < 3:
        raise Error(
            NumojoError(
                category="value",
                message="dsplit only works on arrays of 3 or more dimensions",
                location="dsplit",
            )
        )
    return split(A, indices, axis=2)


def hsplit[
    dtype: DType
](A: NDArray[dtype], sections: Int) raises -> List[NDArray[dtype]]:
    """Splits an array horizontally into equal sections.

    One-dimensional arrays are split along axis 0; higher-dimensional
    arrays are split along axis 1.

    Parameters:
        dtype: The data type of the array.

    Args:
        A: The array to split. It must have at least one dimension.
        sections: The number of equal sections.

    Returns:
        A list of horizontally split arrays.

    Raises:
        NumojoError: If `A` is zero-dimensional or cannot be divided equally.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 8).reshape(nm.Shape(2, 4))
        var parts = nm.hsplit(a, 2)
        print(parts[0].shape)  # [2, 2]
        ```
    """
    if A.ndim == 0:
        raise Error(
            NumojoError(
                category="value",
                message="hsplit only works on arrays of 1 or more dimensions",
                location="hsplit",
            )
        )
    return split(A, sections, axis=0 if A.ndim == 1 else 1)


def hsplit[
    dtype: DType
](A: NDArray[dtype], indices: List[Int]) raises -> List[NDArray[dtype]]:
    """Splits an array horizontally at specified indices.

    Parameters:
        dtype: The data type of the array.

    Args:
        A: The array to split. It must have at least one dimension.
        indices: The boundary indices at which to split.

    Returns:
        A list of horizontally split arrays.

    Raises:
        NumojoError: If `A` is zero-dimensional.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 8).reshape(nm.Shape(2, 4))
        var indices: List[Int] = [1, 3]
        var parts = nm.hsplit(a, indices)
        print(parts[0].shape)  # [2, 1]
        ```
    """
    if A.ndim == 0:
        raise Error(
            NumojoError(
                category="value",
                message="hsplit only works on arrays of 1 or more dimensions",
                location="hsplit",
            )
        )
    return split(A, indices, axis=0 if A.ndim == 1 else 1)


def vsplit[
    dtype: DType
](A: NDArray[dtype], sections: Int) raises -> List[NDArray[dtype]]:
    """Splits an array vertically into equal sections along axis 0.

    Parameters:
        dtype: The data type of the array.

    Args:
        A: The array to split. It must have at least two dimensions.
        sections: The number of equal sections.

    Returns:
        A list of vertically split arrays.

    Raises:
        NumojoError: If `A` has fewer than two dimensions or cannot be
            divided equally.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 8).reshape(nm.Shape(4, 2))
        var parts = nm.vsplit(a, 2)
        print(parts[0].shape)  # [2, 2]
        ```
    """
    if A.ndim < 2:
        raise Error(
            NumojoError(
                category="value",
                message="vsplit only works on arrays of 2 or more dimensions",
                location="vsplit",
            )
        )
    return split(A, sections, axis=0)


def vsplit[
    dtype: DType
](A: NDArray[dtype], indices: List[Int]) raises -> List[NDArray[dtype]]:
    """Splits an array vertically along axis 0 at specified indices.

    Parameters:
        dtype: The data type of the array.

    Args:
        A: The array to split. It must have at least two dimensions.
        indices: The boundary indices at which to split.

    Returns:
        A list of vertically split arrays.

    Raises:
        NumojoError: If `A` has fewer than two dimensions.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 8).reshape(nm.Shape(4, 2))
        var indices: List[Int] = [1, 3]
        var parts = nm.vsplit(a, indices)
        print(parts[0].shape)  # [1, 2]
        ```
    """
    if A.ndim < 2:
        raise Error(
            NumojoError(
                category="value",
                message="vsplit only works on arrays of 2 or more dimensions",
                location="vsplit",
            )
        )
    return split(A, indices, axis=0)


# ===----------------------------------------------------------------------=== #
# Joining arrays
# ===----------------------------------------------------------------------=== #


def _concatenate_list[
    dtype: DType
](arrays: List[NDArray[dtype]], axis: Int = 0) raises -> NDArray[dtype]:
    """Internal: Join a list of arrays along an existing axis."""
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to concatenate.",
                location="concatenate()",
            )
        )

    if len(arrays) == 1:
        return arrays[0].contiguous()

    ref first = arrays[0]
    var ndims = first.ndim

    var ax = axis
    if ax < 0:
        ax += ndims
    if ax < 0 or ax >= ndims:
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    "axis {} is out of bounds for array of dimension {}."
                ).format(axis, ndims),
                location="concatenate()",
            )
        )

    # Validate shapes and compute the total size along the concat axis.
    var total_along_axis: Int = first.shape[ax]
    for i in range(1, len(arrays)):
        ref arr = arrays[i]
        if arr.ndim != ndims:
            raise Error(
                NumojoError(
                    category="value",
                    message=String(
                        "All arrays must have the same number of dimensions."
                        " Array 0 has {} dims, array {} has {} dims."
                    ).format(ndims, i, arr.ndim),
                    location="concatenate()",
                )
            )
        for d in range(ndims):
            if d != ax and arr.shape[d] != first.shape[d]:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "All array dimensions except for the"
                            " concatenation axis must match. Dimension {}"
                            " of array {} has size {} but expected {}."
                        ).format(d, i, arr.shape[d], first.shape[d]),
                        location="concatenate()",
                    )
                )
        total_along_axis += arr.shape[ax]

    # Build the output shape.
    var out_shape_list = List[Int]()
    for d in range(ndims):
        if d == ax:
            out_shape_list.append(total_along_axis)
        else:
            out_shape_list.append(first.shape[d])
    var out_shape = NDArrayShape(out_shape_list)
    var result = NDArray[dtype](out_shape)

    # Copy data array by array.
    # We iterate over the output in C-order and figure out which source
    # array each element comes from.
    #
    # Strategy: walk the output linearly, convert flat index to
    # multi-dimensional index, map the concat-axis coordinate back to the
    # source array, read from the (contiguous) source.

    # Pre-compute the boundary offsets along the concat axis for each array.
    var boundaries = List[Int]()
    var running: Int = 0
    for i in range(len(arrays)):
        boundaries.append(running)
        running += arrays[i].shape[ax]

    # For each element in the result, determine the source array and index.
    for flat_idx in range(result.size):
        # Convert flat_idx to nd-index (C-order).
        var remainder = flat_idx
        var nd_index = List[Int]()
        for _ in range(ndims):
            nd_index.append(0)
        for d in range(ndims):
            nd_index[d] = remainder // result.strides[d]
            remainder = remainder % result.strides[d]

        # Determine which source array this element comes from.
        var coord_along_axis = nd_index[ax]
        var src_idx: Int = len(arrays) - 1
        for i in range(len(arrays) - 1, -1, -1):
            if coord_along_axis >= boundaries[i]:
                src_idx = i
                break

        # Adjust the coordinate along the concat axis to be local.
        nd_index[ax] = coord_along_axis - boundaries[src_idx]

        result.unsafe_set(flat_idx, arrays[src_idx]._getitem(nd_index))

    return result^


def concatenate[
    dtype: DType
](*arrays: NDArray[dtype], axis: Int = 0) raises -> NDArray[dtype]:
    """Join a sequence of arrays along an existing axis.

    Parameters:
        dtype: The data type of the arrays.

    Args:
        arrays: The arrays to concatenate. All arrays must have the same
            shape except in the dimension corresponding to `axis`.
        axis: The axis along which the arrays will be joined. Default is 0.

    Returns:
        The concatenated array.

    Raises:
        NumojoError: If the list of arrays is empty.
        NumojoError: If the arrays do not have the same number of dimensions.
        NumojoError: If the array shapes are incompatible along non-concatenation axes.

    Examples:
        ```mojo
        import numojo as nm
        var a = nm.arange[nm.f64](0, 6, 1)
        var a2d = nm.reshape(a, nm.Shape(2, 3))
        var b = nm.arange[nm.f64](6, 12, 1)
        var b2d = nm.reshape(b, nm.Shape(2, 3))
        var c = nm.concatenate(a2d, b2d, axis=0)  # Shape (4, 3)
        var d = nm.concatenate(a2d, b2d, axis=1)  # Shape (2, 6)
        ```
    """
    var arr_list = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        arr_list.append(arrays[i].copy())
    return _concatenate_list(arr_list, axis)


def stack[
    dtype: DType
](*arrays: NDArray[dtype], axis: Int = 0) raises -> NDArray[dtype]:
    """Joins arrays along a new axis.

    Parameters:
        dtype: The shared data type of the arrays.

    Args:
        arrays: Arrays with identical shapes.
        axis: The position of the new axis. Defaults to 0.

    Returns:
        The stacked array with one additional dimension.

    Raises:
        NumojoError: If no arrays are provided, their shapes differ, or
            `axis` is out of range.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3)
        var b = nm.arange[nm.i32](3, 6)
        var result = nm.stack(a, b, axis=0)
        print(result.shape)  # [2, 3]
        ```
    """
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to stack.",
                location="stack",
            )
        )

    var expanded = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        expanded.append(expand_dims(arrays[i], axis))
    return _concatenate_list(expanded, axis)


def dstack[dtype: DType](*arrays: NDArray[dtype]) raises -> NDArray[dtype]:
    """Stacks arrays in sequence depth-wise along the third axis.

    Inputs are promoted to at least three dimensions before joining, as in
    `numpy.dstack`.

    Parameters:
        dtype: The shared data type of the arrays.

    Args:
        arrays: The arrays to stack depth-wise.

    Returns:
        The arrays joined along axis 2.

    Raises:
        NumojoError: If no arrays are provided or the promoted shapes are
            incompatible.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3)
        var b = nm.arange[nm.i32](3, 6)
        var result = nm.dstack(a, b)
        print(result.shape)  # [1, 3, 2]
        ```
    """
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to dstack.",
                location="dstack",
            )
        )

    var transformed = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        transformed.append(atleast_3d(arrays[i]))
    return _concatenate_list(transformed, axis=2)


def column_stack[
    dtype: DType
](*arrays: NDArray[dtype]) raises -> NDArray[dtype]:
    """Stack 1-D arrays as columns into a 2-D array, or concatenate
    2-D+ arrays along the second axis (like `numpy.column_stack`).

    Parameters:
        dtype: The data type of the arrays.

    Args:
        arrays: The arrays to stack. 1-D arrays are treated as column
            vectors. All arrays must have the same number of rows
            (first dimension).

    Returns:
        The 2-D (or higher) array formed by stacking the inputs as columns.

    Raises:
        NumojoError: If the list of arrays is empty.

    Examples:
        ```mojo
        import numojo as nm
        var a = nm.arange[nm.f64](0, 3, 1)   # Shape (3,)
        var b = nm.arange[nm.f64](3, 6, 1)   # Shape (3,)
        var c = nm.column_stack(a, b)         # Shape (3, 2)
        ```
    """
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to column_stack.",
                location="column_stack()",
            )
        )

    # Transform 1-D arrays into 2-D column vectors.
    var transformed = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        if arrays[i].ndim == 1:
            # Reshape (N,) -> (N, 1)
            transformed.append(
                reshape(
                    arrays[i].copy(),
                    NDArrayShape(arrays[i].shape[0], 1),
                )
            )
        else:
            transformed.append(arrays[i].copy())

    return _concatenate_list(transformed, axis=1)


def row_stack[dtype: DType](*arrays: NDArray[dtype]) raises -> NDArray[dtype]:
    """Stack arrays vertically (row-wise), equivalent to
    `numpy.row_stack` / `numpy.vstack`.

    Parameters:
        dtype: The data type of the arrays.

    Args:
        arrays: The arrays to stack. 1-D arrays of shape `(N,)` are
            reshaped to `(1, N)` before concatenation.

    Returns:
        The array formed by stacking the inputs vertically.

    Raises:
        NumojoError: If the list of arrays is empty.

    Examples:
        ```mojo
        import numojo as nm
        var a = nm.arange[nm.f64](0, 3, 1)  # Shape (3,)
        var b = nm.arange[nm.f64](3, 6, 1)  # Shape (3,)
        var c = nm.row_stack(a, b)           # Shape (2, 3)
        ```
    """
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to row_stack.",
                location="row_stack()",
            )
        )

    var transformed = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        if arrays[i].ndim == 1:
            # Reshape (N,) -> (1, N)
            transformed.append(
                reshape(
                    arrays[i].copy(),
                    NDArrayShape(1, arrays[i].shape[0]),
                )
            )
        else:
            transformed.append(arrays[i].copy())

    return _concatenate_list(transformed, axis=0)


def hstack[dtype: DType](*arrays: NDArray[dtype]) raises -> NDArray[dtype]:
    """Stack arrays in sequence horizontally (column-wise),
    equivalent to `numpy.hstack`.

    For 1-D arrays, this concatenates along axis 0.
    For 2-D+ arrays, this concatenates along axis 1.

    Parameters:
        dtype: The data type of the arrays.

    Args:
        arrays: The arrays to stack.

    Returns:
        The array formed by stacking the inputs horizontally.

    Raises:
        NumojoError: If the list of arrays is empty.

    Examples:
        ```mojo
        import numojo as nm
        var a = nm.arange[nm.f64](0, 3, 1)  # Shape (3,)
        var b = nm.arange[nm.f64](3, 6, 1)  # Shape (3,)
        var c = nm.hstack(a, b)              # Shape (6,)
        ```
    """
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to hstack.",
                location="hstack()",
            )
        )

    var arr_list = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        arr_list.append(arrays[i].copy())

    # For 1-D arrays, concatenate along axis 0.
    if arr_list[0].ndim == 1:
        return _concatenate_list(arr_list, axis=0)

    return _concatenate_list(arr_list, axis=1)


def vstack[dtype: DType](*arrays: NDArray[dtype]) raises -> NDArray[dtype]:
    """Stack arrays in sequence vertically (row-wise),
    equivalent to `numpy.vstack`.

    For 1-D arrays of shape `(N,)`, they are reshaped to `(1, N)` first.
    Then concatenated along axis 0.

    Parameters:
        dtype: The data type of the arrays.

    Args:
        arrays: The arrays to stack.

    Returns:
        The array formed by stacking the inputs vertically.

    Raises:
        NumojoError: If the list of arrays is empty.

    Examples:
        ```mojo
        import numojo as nm
        var a = nm.arange[nm.f64](0, 3, 1)  # Shape (3,)
        var b = nm.arange[nm.f64](3, 6, 1)  # Shape (3,)
        var c = nm.vstack(a, b)              # Shape (2, 3)
        ```
    """
    if len(arrays) == 0:
        raise Error(
            NumojoError(
                category="value",
                message="Need at least one array to vstack.",
                location="vstack()",
            )
        )

    var transformed = List[NDArray[dtype]]()
    for i in range(len(arrays)):
        if arrays[i].ndim == 1:
            transformed.append(
                reshape(
                    arrays[i].copy(),
                    NDArrayShape(1, arrays[i].shape[0]),
                )
            )
        else:
            transformed.append(arrays[i].copy())

    return _concatenate_list(transformed, axis=0)


# ===----------------------------------------------------------------------=== #
# Removing and adding elements
# ===----------------------------------------------------------------------=== #


def delete[
    dtype: DType
](
    A: NDArray[dtype], obj: List[Int], axis: Optional[Int] = None
) raises -> NDArray[dtype]:
    """
    Returns a copy of an array with the sub-arrays at `obj` removed along
    `axis`.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        obj: Indices of the slices to remove along `axis`. Supports
            negative indices; repeated indices are only removed once.
        axis: The axis along which to remove slices. Supports negative
            indices. If not given, `A` is flattened before removing
            elements.

    Returns:
        A copy of `A` with the given slices removed.

    Raises:
        NumojoError: If `axis` is out of bound, or if any index in `obj`
            is out of bound for the corresponding axis.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 5, 1)
        print(nm.delete(a, [1, 2]))  # [0, 3, 4]
        ```
    """
    var source: NDArray[dtype]
    var ax: Int
    if axis:
        source = A.contiguous()
        ax = axis.value()
        if ax < 0:
            ax += source.ndim
        if (ax < 0) or (ax >= source.ndim):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Axis out of range: got {}, expected {} <= axis < {}."
                    ).format(axis.value(), -source.ndim, source.ndim),
                    location="delete",
                )
            )
    else:
        source = ravel(A, order="C")
        ax = 0

    var n = source.shape[ax]
    var keep = List[Bool]()
    for _ in range(n):
        keep.append(True)

    for i in range(len(obj)):
        var idx = obj[i]
        if idx < 0:
            idx += n
        if (idx < 0) or (idx >= n):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index {} out of bound for axis of size {}."
                    ).format(obj[i], n),
                    location="delete",
                )
            )
        keep[idx] = False

    var src_of = List[Int]()
    for i in range(n):
        if keep[i]:
            src_of.append(i)

    var new_shape_list = List[Int]()
    for d in range(source.ndim):
        if d == ax:
            new_shape_list.append(len(src_of))
        else:
            new_shape_list.append(source.shape[d])
    var result = NDArray[dtype](NDArrayShape(new_shape_list))

    for flat_idx in range(result.size):
        var remainder = flat_idx
        var src_flat = 0
        for d in range(source.ndim):
            var coord = remainder // result.strides[d]
            remainder = remainder % result.strides[d]
            if d == ax:
                coord = src_of[coord]
            src_flat += coord * source.strides[d]
        result.unsafe_set(flat_idx, source.unsafe_get(src_flat))

    return result^


def delete[
    dtype: DType
](A: NDArray[dtype], obj: Int, axis: Optional[Int] = None) raises -> NDArray[
    dtype
]:
    """
    (overload) Removes a single slice at index `obj` along `axis`. See
    docstring of `delete`.

    Parameters:
        dtype: The element type of the array.

    Args:
        A: A NDArray.
        obj: The index of the slice to remove along `axis`. Supports negative
            indices.
        axis: The axis along which to remove the slice. Supports negative
            indices. If not given, `A` is flattened before removing the
            element.

    Returns:
        A copy of `A` with the slice at `obj` removed.

    Examples:
        ```mojo
        import numojo as nm
        from numojo.prelude import *

        def main() raises:
            var a = nm.array[i64]("[1, 2, 3, 4]")
            print(nm.delete(a, 1))
        ```
        Output:
        ```
        [     1      3      4]
        1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
        ```
    """
    var indices: List[Int] = [obj]
    return delete(A, indices, axis)


def append[
    dtype: DType
](
    A: NDArray[dtype], values: NDArray[dtype], axis: Optional[Int] = None
) raises -> NDArray[dtype]:
    """
    Appends `values` to the end of `A`.

    Parameters:
        dtype: DType.

    Args:
        A: A NDArray.
        values: The values to append. If `axis` is given, `values` must
            have the same number of dimensions as `A`, and the same shape
            except along `axis`.
        axis: The axis along which to append. Supports negative indices.
            If not given, both `A` and `values` are flattened before
            appending.

    Returns:
        A new array with `values` appended to `A`.

    Raises:
        NumojoError: If `axis` is out of bound, or if the shapes of `A`
            and `values` are incompatible.

    Examples:
        ```mojo
        import numojo as nm

        var a = nm.arange[nm.i32](0, 3, 1)
        var b = nm.arange[nm.i32](3, 6, 1)
        print(nm.append(a, b))  # [0, 1, 2, 3, 4, 5]
        ```
    """
    if axis:
        var result = concatenate(A, values, axis=axis.value())
        return result^

    var flat_a = ravel(A, order="C")
    var flat_v = ravel(values, order="C")
    var result = concatenate(flat_a, flat_v, axis=0)
    return result^

# ===----------------------------------------------------------------------=== #
# NuMojo: Traversal
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Traversal (numojo.core.indexing.traversal).
===========================================
Functions to traverse a multi-dimensional array.

Provides both recursive and iterative traversal methods, used for various
indexing and slicing operations in NuMojo.

Exports
-------
- `TraverseMethods`: Traversal utilities.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.layout import (
    NDArrayShape,
    NDArrayStrides,
)
from numojo.core.ndarray import NDArray


struct TraverseMethods:
    @staticmethod
    def traverse_buffer_according_to_shape_and_strides[
        origin: MutOrigin
    ](
        mut ptr: Pointer[Scalar[DType.int], origin=origin],
        shape: NDArrayShape,
        strides: NDArrayStrides,
        current_dim: Int = 0,
        previous_sum: Int = 0,
    ) raises:
        """Write every flat buffer offset for `shape`/`strides` into `ptr`.

        Recurses one axis per call, accumulating `current_sum` as it
        goes, and writes one `Int` per array element once it reaches the
        innermost axis -- so `ptr` must point at an uninitialized buffer
        with room for `shape.size()` elements. Used by `manipulation.mojo`
        and the reduction routines to precompute index/offset tables.

        UNSAFE: writes through a raw pointer with no bounds checking;
        the caller is responsible for sizing the buffer correctly.

        Parameters:
            origin: The mutability origin of the pointer.

        Args:
            ptr: Pointer to a buffer of at least `shape.size()`
                uninitialized `Int`s; advanced past the elements written.
            shape: The shape of the array.
            strides: The strides of the array.
            current_dim: The axis currently being recursed over; starts
                at `0` and should not be passed by callers.
            previous_sum: The accumulated offset from outer axes; starts
                at `0` and should not be passed by callers.

        Examples:
            Called internally, e.g. from `numojo.routines.manipulation`
            and the `sum`/`prod` axis-reduction helpers, to build an
            index table ahead of a traversal loop.
        """
        for index_of_axis in range(Int(shape[current_dim])):
            var current_sum = previous_sum + index_of_axis * Int(
                strides[current_dim]
            )
            if current_dim >= shape.ndim - 1:
                ptr.unsafe_write(Scalar[DType.int](current_sum))
                ptr = ptr.unsafe_offset(1)
            else:
                Self.traverse_buffer_according_to_shape_and_strides(
                    ptr,
                    shape,
                    strides,
                    current_dim + 1,
                    current_sum,
                )

    @staticmethod
    def traverse_iterative[
        dtype: DType
    ](
        orig: NDArray[dtype],
        mut narr: NDArray[dtype],
        ndim: List[Int],
        coefficients: List[Int],
        strides: List[Int],
        offset: Int,
        mut index: List[Int],
        depth: Int,
    ) raises:
        """Copy a sliced view of `orig` into `narr`, one element at a time.

        Walks `narr` in order, using `index` as an odometer-style
        multi-axis counter: `coefficients` map that counter into `orig`'s
        flat offsets (so it can follow a slice/step pattern) while
        `strides` map it into `narr`'s own flat offsets. Used by
        `NDArray`'s and `ComplexNDArray`'s indexing getters once the
        slicing has been reduced to these flat coefficient/stride lists.

        Parameters:
            dtype: The data type of the NDArray elements.

        Args:
            orig: The source array being sliced from.
            narr: The destination array to fill in-place.
            ndim: The shape of `narr`, as a `List[Int]`; bounds the
                odometer counter in `index`.
            coefficients: Per-axis step in `orig`'s flat buffer for the
                slice being read (its strides scaled by any slice step).
            strides: Per-axis step in `narr`'s flat buffer (usually its
                plain C-order strides).
            offset: The flat offset of `orig`'s first sliced element.
            index: A `len(ndim)`-element counter, mutated in place;
                callers typically pass a zeroed list.
            depth: Unused by the current implementation; reserved for a
                future recursive variant.

        Raises:
            NumojoError: If the computed destination index would fall
                outside `narr`'s buffer.

        Examples:
            Called internally by `NDArray.__getitem__` and
            `ComplexNDArray.__getitem__` once a slice has been resolved
            to flat coefficients and strides.
        """
        var total_elements = narr.size

        for _ in range(total_elements):
            var orig_idx = offset
            for i in range(len(index)):
                orig_idx += index[i] * coefficients[i]

            var narr_idx = narr.offset
            for i in range(len(index)):
                narr_idx += index[i] * strides[i]

            if narr_idx - narr.offset >= total_elements:
                raise Error(
                    NumojoError(
                        category="index",
                        message="Invalid index: index out of bound",
                        location="TraverseMethods.traverse_iterative",
                    )
                )

            narr.unsafe_store[width=1](
                narr_idx - narr.offset,
                orig.unsafe_load[width=1](orig_idx - orig.offset),
            )

            for d in range(ndim.__len__() - 1, -1, -1):
                index[d] += 1
                if index[d] < ndim[d]:
                    break
                index[d] = 0

    @staticmethod
    def traverse_iterative_setter[
        dtype: DType
    ](
        orig: NDArray[dtype],
        mut narr: NDArray[dtype],
        ndim: List[Int],
        coefficients: List[Int],
        strides: List[Int],
        offset: Int,
        mut index: List[Int],
    ) raises:
        """Copy `orig` into a sliced view of `narr`, one element at a time.

        The setter counterpart to `traverse_iterative`: here `orig` is
        the plain source array being copied *from* (contiguous, so
        `strides` are just its ordinary C-order strides) and `narr` is
        the destination whose slice is being assigned *into* (so
        `coefficients`, despite the name, map the counter into `narr`'s
        strides/step pattern, not `orig`'s).

        Parameters:
            dtype: The data type of the NDArray elements.

        Args:
            orig: The source array (source).
            narr: The destination array whose sliced view is assigned
                (destination).
            ndim: The shape of `orig`, as a `List[Int]`; bounds the
                odometer counter in `index`.
            coefficients: The coefficients to traverse the sliced part of
                the destination array (narr), scaled by narr's strides
                and step.
            strides: The strides to walk through orig (the source value
                array). Since orig is always made contiguous before this
                call, these are C-order strides of orig's shape.
            offset: The buffer offset of the first destination element in
                narr.
            index: A `len(ndim)`-element counter, mutated in place;
                callers typically pass a zeroed list.

        Examples:
            Called internally by `NDArray.__setitem__` and
            `ComplexNDArray.__setitem__` once a slice assignment has been
            resolved to flat coefficients and strides.
        """
        var total_elements = orig.size

        for _ in range(total_elements):
            var orig_idx = orig.offset
            for i in range(len(index)):
                orig_idx += index[i] * strides[i]

            var narr_idx = offset
            for i in range(len(index)):
                narr_idx += index[i] * coefficients[i]

            narr.unsafe_store[width=1](
                narr_idx - narr.offset,
                orig.unsafe_load[width=1](orig_idx - orig.offset),
            )

            for d in range(ndim.__len__() - 1, -1, -1):
                index[d] += 1
                if index[d] < ndim[d]:
                    break
                index[d] = 0

# ===----------------------------------------------------------------------=== #
# NuMojo: NDArray
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
NDArray (numojo.core.ndarray).
==============================
Multi-dimensional array implementation for NuMojo.

Core data structure for N-dimensional arrays with efficient storage, indexing,
slicing, and operations. Supports various memory layouts and data types.

Exports
-------
- `NDArray`: Multi-dimensional array type.
- `_NDArrayIter`: Iterator for NDArray traversal.
- `_NDAxisIter`: Iterator along specific axis.
- `_NDIter`: Generic NDArray iterator.
- `IndexTypes`: Variant of the index kinds accepted by `NDArray.__getitem__`.
"""

# TODO: Special checks for 0d array (numojo scalar).

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.os import abort
from std.algorithm import vectorize
from max.algorithm import parallelize
from std.sys.info import num_performance_cores, size_of
import std.builtin.bool as builtin_bool
import std.math as builtin_math
from std.collections.optional import Optional
from std.math import log10
from std.memory import unsafe_memset_zero, unsafe_memcpy
from std.python import PythonObject
from std.sys import simd_width_of
from std.utils import Variant
from std.builtin.type_aliases import EllipsisType

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.dtype.default_dtype import _concise_dtype_str
from numojo.core.layout.flags import Flags
from numojo.core.layout.ndshape import NDArrayShape
from numojo.core.layout.ndstrides import NDArrayStrides
from numojo.core.memory.data_container import DataContainer
from numojo.core.indexing import (
    Item,
    InternalSlice,
    IndexMethods,
    TraverseMethods,
    Validator,
    to_numpy,
    bool_to_numeric,
)
from numojo.core.error import NumojoError, terminate
from numojo.core.layout.array_methods import NewAxis
from numojo.core.indexing.slicing import IndexTypeInfo

# ===----------------------------------------------------------------------=== #
# NuMojo Routines (Creation / IO / Logic)
# ===----------------------------------------------------------------------=== #
import numojo.routines.creation as creation
from numojo.routines.io.formatting import (
    format_value,
    PrintOptions,
)
import numojo.routines.logic.comparison as comparison

# ===----------------------------------------------------------------------=== #
# NuMojo Routines (Math / Bitwise / Searching)
# ===----------------------------------------------------------------------=== #
import numojo.routines.bitwise as bitwise
import numojo.routines.math.arithmetic as arithmetic
import numojo.routines.math.rounding as rounding
import numojo.routines.searching as searching
import numojo.routines.linalg as linalg
import numojo.routines.sorting as sorting
import numojo.routines.manipulation as manipulation
import numojo.routines.statistics as statistics
from numojo.routines.indexing import (
    `where` as _where,
    compress,
    take as _take,
    take_along_axis as _take_along_axis,
    nonzero as _nonzero,
    flatnonzero as _flatnonzero,
    put as _put,
    searchsorted as _searchsorted,
    fancy_index as _fancy_index,
)
from numojo.routines.math.misc import clip
from numojo.routines.manipulation import reshape
import numojo.routines.math as numojo_math
from numojo.routines import math
from numojo.routines.manipulation import ravel
from numojo.routines.statistics import stddev
from numojo.core.type_aliases import Shape

comptime IndexTypes = Variant[Int, NewAxis, EllipsisType, Slice]
"""IndexTypes is used to represent the different kinds of indices that can be used for indexing and slicing operations on the NDArray.
"""

# TODO: Make internal fields (shape, strides, print_opts) private and add getters/setters as needed.


struct NDArray[dtype: DType = DType.float64](
    Absable,
    Copyable,
    FloatableRaising,
    IntableRaising,
    Movable,
    Sized,
    Writable,
):
    """The N-dimensional array (NDArray).

    Parameters:
        dtype: Type of item in NDArray. Default type is DType.float64.

    The array can be uniquely defined by the following:
        1. The data buffer of all items.
        2. The shape of the array.
        3. The strides (Length of item to travel to next dimension).
        4. The datatype of the elements.

    The following attributes are also helpful:
        - The number of dimensions
        - Size of the array (number of items)
        - The order of the array: Row vs Columns major
    """

    comptime _NDAxisIteratorType[
        forward: Bool,
    ] = _NDAxisIter[Self.dtype, forward]

    comptime origin = MutUntrackedOrigin
    """Origin of the data buffer."""
    comptime width: Int = simd_width_of[Self.dtype]()
    """Vector size of the data type."""

    var _buf: DataContainer[Self.dtype]
    """Data buffer of the items in the NDArray."""
    var ndim: Int
    """Number of Dimensions."""
    var shape: NDArrayShape
    """Size and shape of NDArray."""
    var size: Int
    """Size of NDArray."""
    var strides: NDArrayStrides
    """Contains offset, strides."""
    var offset: Int
    """Offset of the first element in the data buffer."""
    var flags: Flags
    """Information about the memory layout of the array."""
    var print_options: PrintOptions
    """Per-instance print options (formerly global)."""

    # ===----------------------------------------------------------------------=== #
    # Life cycle methods
    # ===----------------------------------------------------------------------=== #

    # default constructor
    @always_inline("nodebug")
    def __init__(
        out self,
        shape: NDArrayShape,
        order: String = "C",
    ) raises:
        """Initializes an NDArray with the given shape.

        The memory is not filled with values.

        Args:
            shape: The shape of the array.
            order: Memory order "C" or "F".

        Notes:
            This constructor should not be used by users directly. Use factory
            functions in `numojo.routines.creation` module instead.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.NDArray[nm.f32](nm.Shape(2, 3), order="F")
                print(a.shape.__str__())
                print(a.strides.__str__())
                print(a.size)
            ```
            Output:
            ```
            (2, 3)
            (1, 2)
            6
            ```
        """
        self.ndim = shape.ndim
        self.shape = shape
        self.size = self.shape.size()
        self.strides = NDArrayStrides(shape, order=order)
        self.offset = 0
        self._buf = DataContainer[Self.dtype](self.size)
        self.flags = Flags(
            self.shape, self.strides, owndata=True, writeable=True
        )
        self.print_options = PrintOptions()

    def __init__(
        out self,
        shape: List[Int],
        strides: List[Int],
        offset: Int,
    ) raises:
        """Initializes an NDArray with a specific shape, offset, and strides.

        Args:
            shape: A list of integers specifying the shape of the array.
            strides: A list of integers specifying the stride for each
                dimension.
            offset: The integer offset into the underlying buffer.

        Notes:
            - This constructor is intended for advanced use cases requiring
              precise control over memory layout.
            - The resulting array is zero-filled.

        Examples:
            ```mojo
            from numojo.prelude import *

            def main() raises:
                var shape: List[Int] = [2, 3]
                var strides: List[Int] = [3, 1]
                var arr = NDArray[f32](shape, strides, 0)
                print(arr.shape.__str__())
                print(arr.strides.__str__())
                print(arr.sum())
            ```
            Output:
            ```
            (2, 3)
            (3, 1)
            0.0
            ```
        """
        self.shape = NDArrayShape(shape)
        self.ndim = self.shape.ndim
        self.size = self.shape.size()
        self.strides = NDArrayStrides(strides=strides)
        self.offset = offset
        self._buf = DataContainer[Self.dtype](self.size)
        unsafe_memset_zero(self._buf.ptr, self.size)
        self.flags = Flags(
            self.shape, self.strides, owndata=True, writeable=True
        )
        self.print_options = PrintOptions()

    def __init__(
        out self,
        shape: NDArrayShape,
        strides: NDArrayStrides,
        ndim: Int,
        size: Int,
        offset: Int,
        flags: Flags,
    ):
        """Initializes an NDArray with explicit shape, strides, number of
        dimensions, size, offset, and flags.

        Creates an uninitialized NDArray with the provided properties. No
        compatibility checks are performed between shape, strides, ndim, size,
        offset, or flags. This allows construction of arrays with arbitrary
        metadata, including 0-D arrays (scalars).

        Args:
            shape: The shape of the array.
            strides: The strides for each dimension.
            ndim: The number of dimensions.
            size: The total number of elements.
            offset: The offset of the first element in the data buffer.
            flags: The memory layout flags.

        Notes:
            - This constructor is intended for advanced or internal use cases
              requiring manual control.
            - The resulting array is uninitialized; values must be set before
              use.
            - No validation is performed on the consistency of the provided
              arguments.

        Examples:
            ```mojo
            import numojo as nm
            from numojo.core.layout.flags import Flags

            def main() raises:
                var shape = nm.Shape(2, 3)
                var strides = nm.NDArrayStrides(shape)
                var flags = Flags(shape, strides, owndata=True, writeable=True)
                var a = nm.NDArray[nm.f32](shape, strides, 2, 6, 0, flags)
                print(a.ndim, a.size, a.offset)
                print(a.flags.C_CONTIGUOUS)
            ```
            Output:
            ```
            2 6 0
            True
            ```
        """

        self.shape = shape
        self.strides = strides
        self.offset = offset
        self.ndim = ndim
        self.size = size
        self.flags = flags
        self._buf = DataContainer[Self.dtype](self.size)
        self.print_options = PrintOptions()

    # View constructor using DataContainer refcounting
    def __init__(
        out self,
        var data: DataContainer[Self.dtype],
        is_view: Bool,
        shape: NDArrayShape,
        strides: NDArrayStrides,
        offset: Int,
    ) raises:
        """
        Initializes an NDArray as either an owning array or a non-owning view based on the provided
        DataContainer and the `is_view` flag.

        Args:
            data: Reference-counted DataContainer holding array data.
            is_view: If True, creates a non-owning view; if False, owns the data i.e equivalent to deep copy.
            shape: Shape of the view.
            strides: Strides for the view.
            offset: Offset of the first element in the data buffer.

        Notes:
            Ownership is determined by `is_view` and the DataContainer's reference count:
            - If `is_view` is True and ref count is 1, the created NDArray will be a view and does not own the data.
            - If `is_view` is False and ref count is 1, the NDArray owns the data. This is used to create deep copy of arrays.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6)
                var v = nm.NDArray[nm.f32](
                    data=a._buf.share(),
                    is_view=True,
                    shape=a.shape,
                    strides=a.strides,
                    offset=a.offset,
                )
                print(v.flags.OWNDATA)
                print(v.size)
            ```
            Output:
            ```
            False
            6
            ```
        """
        self.shape = shape
        self.strides = strides
        self.offset = offset
        self.ndim = shape.ndim
        self.size = shape.size()
        self._buf = data^
        # Just another check to ensure we don't assign the owndata label incorrectly.
        if not is_view and self._buf.ref_count() == 1:
            self.flags = Flags(
                self.shape,
                self.strides,
                owndata=True,
                writeable=False,  # should be true I guess?
            )
        else:
            self.flags = Flags(
                self.shape,
                self.strides,
                owndata=False,
                writeable=False,
            )
        self.print_options = PrintOptions()

    @always_inline("nodebug")
    def __init__(out self, *, copy: Self):
        """Copies `copy` into `self`.

        Performs a deep copy. The new array owns its data.

        Args:
            copy: The NDArray to copy from.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](4)
                var b = nm.NDArray[nm.f32](copy=a)
                b.itemset(0, 9.0)
                print(a.item(0), b.item(0))
                print(b.flags.OWNDATA)
            ```
            Output:
            ```
            0.0 9.0
            True
            ```
        """
        self.ndim = copy.ndim
        self.shape = copy.shape
        self.size = copy.size
        self.strides = copy.strides
        self.offset = copy.offset
        self._buf = copy._buf.copy()
        self.flags = Flags(
            c_contiguous=copy.flags.C_CONTIGUOUS,
            f_contiguous=copy.flags.F_CONTIGUOUS,
            owndata=True,
            writeable=True,
        )
        self.print_options = copy.print_options

    def view(mut self) raises -> Self:
        """
        Create a non-owning view of the current NDArray.

        Returns:
            A new NDArray instance that shares the data buffer with `self` and does not allocate new memory.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var arr = nm.arange[nm.f32](4)
                var v = arr.view()
                v.itemset(0, 7.0)
                print(arr.item(0))
                print(v.flags.OWNDATA)
            ```
            Output:
            ```
            7.0
            False
            ```
        """
        return NDArray[Self.dtype](
            data=self._buf.share(),
            is_view=True,
            shape=self.shape,
            strides=self.strides,
            offset=self.offset,
        )

    def view_with_layout(
        self,
        shape: NDArrayShape,
        strides: NDArrayStrides,
        offset: Int,
    ) raises -> Self:
        """Create a non-owning view with explicit logical layout metadata.

        Args:
            shape: The shape of the view.
            strides: The strides of the view, in elements.
            offset: The offset of the first element in the data buffer.

        Returns:
            A new NDArray that shares the data buffer with `self`.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6)
                var v = a.view_with_layout(nm.Shape(3), nm.NDArrayStrides(2), 1)
                print(v.item(0), v.item(1), v.item(2))
            ```
            Output:
            ```
            1.0 2.0 3.0
            ```
        """
        return NDArray[Self.dtype](
            data=self._buf.share(),
            is_view=True,
            shape=shape,
            strides=strides,
            offset=offset,
        )

    def _dlpack_buffer_copy(self) -> DataContainer[Self.dtype]:
        """Return a refcounted data copy retained by a DLPack export."""
        return self._buf.copy()

    @always_inline("nodebug")
    def __init__(out self, *, deinit move: Self):
        """Moves `move` into `self`.

        Args:
            move: The NDArray to move from.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](4)
                var b = a^
                print(b.size)
            ```
            Output:
            ```
            4
            ```
        """
        self.ndim = move.ndim
        self.shape = move.shape
        self.size = move.size
        self.strides = move.strides
        self.offset = move.offset
        self.flags = move.flags^
        self._buf = move._buf^
        self.print_options = move.print_options

    @always_inline("nodebug")
    def __deinit__(deinit self):
        """Destroys all elements and frees memory."""
        _ = self._buf^

    # ===----------------------------------------------------------------------=== #
    # Indexing and slicing
    # Getter and setter dunders and other methods
    # ===----------------------------------------------------------------------=== #

    # ===----------------------------------------------------------------------=== #
    # Getter dunders and other getter methods
    #
    # 1. Basic Indexing Operations
    # def _getitem(self, *indices: Int) -> Scalar[dtype]                         # Direct unsafe getter
    # def _getitem(self, indices: List[Int]) -> Scalar[dtype]                    # Direct unsafe getter
    # def __getitem__(self) raises -> SIMD[dtype, 1]                             # Get 0d array value
    # def __getitem__(self, index: Item) raises -> SIMD[dtype, 1]                # Get by coordinate list
    #
    # 2. Single Index Slicing
    # def __getitem__(self, idx: Int) raises -> Self                             # Get by single index
    #
    # 3. Multi-dimensional Slicing
    # def __getitem__(self, *slices: Slice) raises -> Self                       # Get by variable slices
    # def __getitem__(self, slice_list: List[Slice]) raises -> Self              # Get by list of slices
    # def __getitem__(self, *slices: Variant[Slice, Int]) raises -> Self         # Get by mix of slices/ints
    #
    # 4. Advanced Indexing
    # def __getitem__(self, indices: NDArray[DType.int]) raises -> Self        # Get by index array
    # def __getitem__(self, indices: List[Int]) raises -> Self                   # Get by list of indices
    # def __getitem__(self, mask: NDArray[DType.bool]) raises -> Self            # Get by boolean mask
    # def __getitem__(self, mask: List[Bool]) raises -> Self                     # Get by boolean list
    #
    # 5. Low-level Access
    # def item(self, var index: Int) raises -> Scalar[dtype]                   # Get item by linear index
    # def item(self, *index: Int) raises -> Scalar[dtype]                        # Get item by coordinates
    # def load(self, var index: Int) raises -> Scalar[dtype]                   # Load with bounds check
    # def load[width: Int](self, index: Int) raises -> SIMD[dtype, width]        # Load SIMD value
    # def load[width: Int](self, *indices: Int) raises -> SIMD[dtype, width]     # Load SIMD at coordinates
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def normalize(self, idx: Int, dim: Int) -> Int:
        """Normalizes a potentially negative index to its positive equivalent
        within the bounds of the given dimension.

        Args:
            idx: The index to normalize. Can be negative to indicate indexing
                from the end (e.g., -1 refers to the last element).
            dim: The size of the dimension to normalize against.

        Returns:
            The normalized index as a non-negative integer.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](5)
                print(a.normalize(-1, 5), a.normalize(2, 5))
            ```
            Output:
            ```
            4 2
            ```
        """
        var idx_norm = idx
        if idx_norm < 0:
            idx_norm = dim + idx_norm
        return idx_norm

    def _getitem(self, *indices: Int) -> Scalar[Self.dtype]:
        """Gets the item at indices, bypassing all boundary checks.

        ***UNSAFE!*** No boundary checks are made; for internal use only.

        Args:
            indices: The indices to get the value.

        Returns:
            The element of the array at the indices.

        Notes:
            This function is unsafe and should be used only for internal use.

        Examples:
            ```mojo
            import numojo as nm
            from numojo.prelude import *
            var A = nm.ones[f32](nm.Shape(2, 3, 4))
            print(A._getitem(1, 2, 3))
            ```
        """
        var index_of_buffer: Int = 0
        for i in range(self.ndim):
            index_of_buffer += indices[i] * Int(self.strides.unsafe_load(i))
        index_of_buffer += self.offset
        return self._buf[index_of_buffer]

    def _getitem(self, indices: List[Int]) -> Scalar[Self.dtype]:
        """Gets the item at indices, bypassing all boundary checks.

        ***UNSAFE!*** No boundary checks are made; for internal use only.

        Args:
            indices: The indices to get the value.

        Returns:
            The element of the array at the indices.

        Notes:
            This function is unsafe and should be used only for internal use.

        Examples:
            ```mojo
            import numojo as nm
            from numojo.prelude import *
            var A = nm.ones[f32](nm.Shape(2, 3, 4))
            print(A._getitem([1, 2, 3]))
            ```
        """
        var index_of_buffer: Int = 0
        for i in range(self.ndim):
            index_of_buffer += indices[i] * Int(self.strides.unsafe_load(i))
        index_of_buffer += self.offset
        return self._buf[index_of_buffer]

    def __getitem__(self) raises -> SIMD[Self.dtype, 1]:
        """Gets the value of the 0-D array.

        Returns:
            The value of the 0-D array.

        Raises:
            NumojoError: If the array is not 0-D.

        Examples:
            ```mojo
            import numojo as nm
            var a = nm.arange(3)[0]
            print(a[])  # gets value of the 0-D array.
            ```
        """
        if self.ndim != 0:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Cannot read a scalar value from a non-0D array without"
                        " indices. Use `a[]` for 0D arrays, or pass indices"
                        " (e.g., `a[i, j]`) for higher-dimensional arrays."
                    ),
                    location="NDArray.__getitem__()",
                )
            )
        return self.unsafe_get(0)

    def __getitem__(self, index: Item) raises -> SIMD[Self.dtype, 1]:
        """Gets the value at the index list.

        Args:
            index: The index list.

        Returns:
            The value at the index list.

        Raises:
            NumojoError: If the length of `index` does not match the number of
                dimensions.
            NumojoError: If any of the index elements exceeds the size of the
                dimension of the array.

        Examples:

        ```console
        >>>import numojo
        >>>var a = numojo.arange(0, 10, 1).reshape(
        ...    numojo.Shape(2, 5)
        ...)
        >>>print(a[Item(1, 2)])
        ```.
        """
        if len(index) != self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Invalid index length: expected {} but got {}. Pass"
                        " exactly {} indices (one per dimension)."
                    ).format(self.ndim, index.__len__(), self.ndim),
                    location="NDArray.__getitem__(index: Item)",
                )
            )

        for i in range(len(index)):
            if index[i] >= self.shape[i]:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Index out of range at dim {}: got {}; valid range"
                            " is [0, {}). Clamp or validate indices against the"
                            " dimension size ({})."
                        ).format(i, index[i], self.shape[i], self.shape[i]),
                        location="NDArray.__getitem__(index: Item)",
                    )
                )

        var idx: Int = IndexMethods.get_1d_index(index, self.strides)
        return self._buf.load[width=1](self.offset + idx)

    # Can be faster if we only return a view since we are not copying the data.
    def __getitem__(self, idx: Int) raises -> Self:
        """Gets a single first-axis slice (first dimension).

        Returns a slice of the array taken at the first (axis 0) position
        specified by `idx`. The resulting array's dimensionality is reduced by
        exactly one. If the source is 1-D, the result is a 0-D array (numojo
        scalar wrapper). Negative indices are supported and are normalized
        relative to the first dimension.

        Args:
            idx: The integer index along the first dimension. Accepts negative
                indices in the range `[-shape[0], shape[0])`.

        Returns:
            An NDArray of dtype `dtype` with shape `self.shape[1:]` when
            `self.ndim > 1`, or a 0-D NDArray (scalar) when `self.ndim == 1`.

        Raises:
            NumojoError: If the array is 0-D (cannot slice a scalar).
            NumojoError: If `idx` is out of bounds after normalization.

        Notes:
            Order preservation: The resulting copy preserves the source array's
            memory order (C or F). Performance fast path: For C-contiguous
            arrays the slice is a single contiguous block and is copied with one
            `memcpy`. For F-contiguous or arbitrary strided layouts a unified
            stride-based element loop is used. (Future enhancement: return a
            non-owning view instead of copying.)

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](12).reshape(nm.Shape(3, 4))
                print(a[1].shape.__str__())
                print(a[-1].shape.__str__())
                var b = nm.arange[nm.f64](6)
                print(b[2].ndim)
                print(b[2][])
            ```
            Output:
            ```
            (4)
            (4)
            0
            2.0
            ```
        """
        if self.ndim == 0:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Cannot slice a 0D array. Use `a[]` or `a.item()` to"
                        " read its value."
                    ),
                    location="NDArray.__getitem__(idx: Int)",
                )
            )

        var norm = idx
        if norm < 0:
            norm += self.shape[0]
        if (norm < 0) or (norm >= self.shape[0]):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index {} out of bounds for axis 0 (size {}). Valid"
                        " indices: 0 <= i < {} or negative -{} <= i < 0"
                        " (negative indices wrap from the end)."
                    ).format(idx, self.shape[0], self.shape[0], self.shape[0]),
                    location="NDArray.__getitem__(idx: Int)",
                )
            )

        # 1-D -> scalar (0-D array wrapper)
        if self.ndim == 1:
            return creation._0darray[Self.dtype](self._buf[self.offset + norm])

        var out_shape = self.shape[1:]
        var alloc_order: String = "C"
        if self.is_f_contiguous():
            alloc_order: String = "F"
        var result = NDArray[Self.dtype](shape=out_shape, order=alloc_order)

        # Fast path for C-contiguous arrays
        if self.is_c_contiguous():
            var block = self.size // self.shape[0]
            unsafe_memcpy(
                dest=result.unsafe_ptr(),
                src=self.unsafe_ptr().unsafe_offset(norm * block),
                count=block,
            )
            return result^
        # (F-order or arbitrary stride layout)
        # TODO: Optimize this further (multi-axis unrolling / smarter linear index without div/mod).
        else:
            self._copy_first_axis_slice(self, norm, result)
            return result^

    # perhaps move these to a utility module
    def _copy_first_axis_slice(
        self,
        src: NDArray[Self.dtype],
        norm_idx: Int,
        mut dst: NDArray[Self.dtype],
    ):
        """Copies a first-axis slice using generic stride-based iteration."""
        var out_ndim = dst.ndim
        var total = dst.size
        if total == 0:
            return
        var coords = List[Int](capacity=out_ndim)
        for _ in range(out_ndim):
            coords.append(0)
        var base = src.offset + norm_idx * Int(src.strides.unsafe_load(0))
        for lin in range(total):
            var rem = lin
            for d in range(out_ndim - 1, -1, -1):
                var dim = Int(dst.shape.unsafe_load(d))
                coords[d] = rem % dim
                rem //= dim
            var off = base
            for d in range(out_ndim):
                off += coords[d] * Int(src.strides.unsafe_load(d + 1))
            var dst_off = dst.offset
            for d in range(out_ndim):
                dst_off += coords[d] * Int(dst.strides.unsafe_load(d))
            dst._buf[dst_off] = src._buf[off]

    def __getitem__(self, var *slices: Slice) raises -> Self:
        """Retrieves a slice or sub-array from the current array using variadic
        slice arguments.

        Delegates to `__getitem__(*slices: IndexTypes)` after wrapping each
        `Slice` into the `IndexTypes` variant. This ensures a single canonical
        parsing and dispatch path.

        Args:
            slices: A variadic list of `Slice` objects, one for each dimension
                to be sliced.

        Returns:
            A new array instance representing the sliced view of the original
            array.

        Raises:
            NumojoError: If any slice is out of bounds for its corresponding
                dimension.
            NumojoError: If the number of slices is greater than `ndim`.

        Constraints:
            - The number of slices provided must not exceed the number of array
              dimensions.
            - Each slice must be valid for its corresponding dimension.

        Notes:
            - Negative indices and step sizes are supported.
            - Missing trailing dimensions are implicitly treated as full slices.

        Examples:
            ```mojo
            import numojo as nm
            var a = nm.arange[nm.f32](10).reshape(nm.Shape(2, 5))
            var b = a[:, 2:4]
            print(b)  # 2x2 sliced array
            ```
        """
        var index_list = List[IndexTypes](capacity=slices.__len__())
        for i in range(slices.__len__()):
            index_list.append(IndexTypes(slices[i]))
        return self._getitem_from_index_list(index_list)

    def _calculate_strides(self, shape: List[Int]) -> List[Int]:
        """Calculates strides for a given shape based on the array's memory
        layout (C or F contiguous).

        Computes the strides for each dimension of the array, which determine
        how many elements in the underlying buffer to skip to move to the next
        element along a given axis. For C-contiguous (row-major) arrays, strides
        are computed from the last dimension to the first. For F-contiguous
        (column-major) arrays, strides are computed from the first dimension to
        the last.

        Args:
            shape: A list of integers representing the shape of the array.

        Returns:
            A list of strides for each dimension.

        Notes:
            - This implementation assumes a contiguous buffer and unit element
              size.
            - For non-contiguous or custom layouts, strides may need to be
              computed differently.
            - This method does not handle broadcasting or advanced memory
              layouts.

        Examples:
            For shape `[2, 3, 4]`, C-contiguous strides are `[12, 4, 1]` and F-contiguous strides are `[1, 2, 6]`.
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](24).reshape(nm.Shape(2, 3, 4))
                var s = a._calculate_strides([2, 3, 4])
                print(s[0], s[1], s[2])
                var f = nm.arange[nm.f32](24).reshape(nm.Shape(2, 3, 4), order="F")
                var t = f._calculate_strides([2, 3, 4])
                print(t[0], t[1], t[2])
            ```
            Output:
            ```
            12 4 1
            1 2 6
            ```
        """
        var ndim = len(shape)
        var strides = List[Int](capacity=ndim)
        if ndim == 0:
            return strides^  # Scalar (0-D array) has no strides

        if self.is_c_contiguous():
            # C-order
            var stride: Int = 1
            for i in range(ndim - 1, -1, -1):
                strides.insert(0, stride)
                stride *= shape[i]
        else:
            # F-order
            var stride: Int = 1
            for i in range(ndim):
                strides.append(stride)
                stride *= shape[i]

        return strides^

    def _getitem_with_index_info(
        self,
        var slice_list: List[Slice],
        var index_type_list: List[IndexTypeInfo],
    ) raises -> Self:
        """Internal backend for all slice-based getitem operations.

        Accepts a pre-processed flat list of `Slice` objects (one per actual
        array dimension, with integer indices represented as unit-length slices)
        and a parallel `IndexTypeInfo` list that records the original index kind
        (slice, integer, newaxis, ellipsis). Computes the output shape, copies
        the selected elements into a new contiguous array, then reconstructs the
        final shape by applying dimension-reduction (integers), insertion
        (newaxis), and expansion (ellipsis) rules.

        This method is the single authoritative implementation. All public
        overloads (`__getitem__(*Slice)`, `__getitem__(*IndexTypes)`) parse
        their arguments into these two lists and call here.

        Args:
            slice_list: One `Slice` per array dimension after ellipsis
                expansion. Integer indices are encoded as `Slice(n, n+1, 1)`.
            index_type_list: Parallel metadata list marking each entry as
                slice, integer, newaxis, or ellipsis.

        Returns:
            A new owning NDArray with the selected data and the correct output
            shape.

        Raises:
            NumojoError: If `slice_list` is empty or contains invalid slices.
        """
        var n_slices: Int = len(slice_list)
        var slices: List[InternalSlice] = InternalSlice.adjust_list(
            self.shape, slice_list
        )
        if n_slices < self.ndim:
            for i in range(n_slices, self.ndim):
                slices.append(InternalSlice(0, self.shape[i], 1))

        var ndims: Int = 0
        var nshape: List[Int] = List[Int]()
        var ncoefficients: List[Int] = List[Int]()
        var noffset: Int = self.offset

        for i in range(self.ndim):
            var start: Int = slices[i].start
            var end: Int = slices[i].end
            var step: Int = slices[i].step

            var slice_len: Int
            if step > 0:
                slice_len: Int = max((end - start + (step - 1)) // step, 0)
            else:
                slice_len: Int = max((start - end - step - 1) // (-step), 0)
            nshape.append(slice_len)
            ncoefficients.append(self.strides[i] * step)
            ndims += 1
            noffset += start * self.strides[i]

        if len(nshape) == 0:
            nshape.append(1)
            ncoefficients.append(1)

        # only C & F order are supported
        var nstrides: List[Int] = self._calculate_strides(
            nshape,
        )
        var narr: Self = Self(offset=0, shape=nshape, strides=nstrides)
        var index: List[Int] = List[Int](length=ndims, fill=0)

        TraverseMethods.traverse_iterative[Self.dtype](
            self,
            narr,
            nshape,
            ncoefficients,
            nstrides,
            noffset,
            index,
            0,
        )

        # Reconstruct the output shape based on `index_type_list`.
        # - is_slice: keep this dimension (maps to a `narr` dimension)
        # - is_integer: drop this dimension (maps to a `narr` dimension of size 1)
        # - is_newaxis: insert a new dimension of size 1 (no `narr` dimension)
        # - is_ellipsis: keep all unaccounted-for `narr` dimensions
        # After the loop, any remaining `narr` dimensions are kept as-is.
        var new_shape: List[Int] = List[Int]()
        var new_ndim: Int = 0
        var narr_dim: Int = 0  # tracks position in `narr`'s dimensions
        for i in range(len(index_type_list)):
            if index_type_list[i].is_ellipsis:
                # Count how many dimensions are explicitly consumed by
                # slice/integer entries across the whole index_type_list.
                var consuming: Int = 0
                for j in range(len(index_type_list)):
                    if (
                        index_type_list[j].is_slice
                        or index_type_list[j].is_integer
                    ):
                        consuming += 1
                var ellipsis_dims: Int = ndims - consuming
                for _ in range(ellipsis_dims):
                    new_ndim += 1
                    new_shape.append(narr.shape[narr_dim])
                    narr_dim += 1
                # Do NOT break - continue to process entries after the ellipsis.
            elif index_type_list[i].is_newaxis:
                new_ndim += 1
                new_shape.append(1)
            elif index_type_list[i].is_slice:
                new_ndim += 1
                new_shape.append(narr.shape[narr_dim])
                narr_dim += 1
            elif index_type_list[i].is_integer:
                # Integer indexing reduces dimensionality:
                # So we skip this dimension
                narr_dim += 1

        # Handle remaining `narr` dimensions not covered by `index_type_list`
        while narr_dim < ndims:
            new_ndim += 1
            new_shape.append(narr.shape[narr_dim])
            narr_dim += 1

        var new_strides: List[Int] = self._calculate_strides(new_shape)
        narr.shape = NDArrayShape(shape=new_shape)
        narr.strides = NDArrayStrides(strides=new_strides)
        narr.ndim = new_ndim
        return narr^

    def _getitem_list_slices(self, var slice_list: List[Slice]) raises -> Self:
        """Gets a sub-array by a list of slices with dimension reduction.

        Unlike `__getitem__(slice_list: List[Slice])`, this method reduces
        dimensions.

        Args:
            slice_list: A list of `Slice` objects, where each `Slice` defines
                the start, stop, and step for the corresponding dimension.

        Returns:
            A new array instance representing the sliced view of the original
            array.

        Raises:
            NumojoError: If `slice_list` is empty or contains invalid slices.
            NumojoError: The length of `slice_list` must not exceed the number of
                dimensions.
            NumojoError: Each `Slice` in `slice_list` must be valid for its respective
                dimension.

        Notes:
            This function is only for internal use.
        """
        var n_slices: Int = len(slice_list)
        if n_slices == 0:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Empty slice list provided to NDArray.__getitem__."
                        " Provide a List with at least one slice to index the"
                        " array."
                    ),
                    location="NDArray.__getitem__(slice_list: List[Slice])",
                )
            )

        # adjust slice values for user provided slices
        var slices: List[InternalSlice] = InternalSlice.adjust_list(
            self.shape, slice_list
        )
        if n_slices < self.ndim:
            for i in range(n_slices, self.ndim):
                slices.append(InternalSlice(0, self.shape[i], 1))

        var ndims: Int = 0
        var nshape: List[Int] = List[Int]()
        var ncoefficients: List[Int] = List[Int]()
        var noffset: Int = self.offset

        for i in range(self.ndim):
            var start: Int = slices[i].start
            var end: Int = slices[i].end
            var step: Int = slices[i].step

            var slice_len: Int
            if step > 0:
                slice_len: Int = max((end - start + (step - 1)) // step, 0)
            else:
                slice_len: Int = max((start - end - step - 1) // (-step), 0)
            if slice_len > 1:
                nshape.append(slice_len)
                ncoefficients.append(self.strides[i] * step)
                ndims += 1
            noffset += start * self.strides[i]

        if len(nshape) == 0:
            nshape.append(1)
            ncoefficients.append(1)

        # only C & F order are supported
        var nstrides: List[Int] = self._calculate_strides(
            nshape,
        )
        var narr: Self = Self(offset=0, shape=nshape, strides=nstrides)
        var index: List[Int] = List[Int](length=ndims, fill=0)

        TraverseMethods.traverse_iterative[Self.dtype](
            self,
            narr,
            nshape,
            ncoefficients,
            nstrides,
            noffset,
            index,
            0,
        )

        return narr^

    def _getitem_from_index_list(
        self, index_list: List[IndexTypes]
    ) raises -> Self:
        """Shared parser for all slice-based getitem overloads.

        Accepts a `List[IndexTypes]` (the canonical variadic index
        representation), validates and normalises each entry, then calls
        `_getitem_with_index_info` with the resulting `(slice_list,
        index_type_list)` pair.

        This is the single point where `Slice`, `Int`, `NewAxis`, and
        `EllipsisType` entries are interpreted, so `__getitem__(*Slice)` and
        `__getitem__(*IndexTypes)` both parse through here.

        Args:
            index_list: Ordered index entries for each explicitly specified
                position. May be shorter than `self.ndim`; trailing dimensions
                are implicitly treated as full-range slices.

        Returns:
            A new NDArray with the selected data and correctly reduced/expanded
            shape.

        Raises:
            NumojoError: If more entries are given than the array has dimensions
                (after excluding `NewAxis` entries).
            NumojoError: If an integer index is out of bounds for its dimension.
        """
        var n = len(index_list)

        # Count how many entries consume an actual array dimension
        # (NewAxis does not consume one).
        var n_consuming: Int = 0
        for i in range(n):
            if not index_list[i].isa[NewAxis]():
                n_consuming += 1

        if n_consuming > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Too many indices: {} consume array dimensions but"
                        " array only has {}."
                    ).format(n_consuming, self.ndim),
                    location="NDArray._getitem_from_index_list",
                )
            )

        var slice_list = List[Slice](capacity=self.ndim)
        var index_type_list = List[IndexTypeInfo](capacity=n + self.ndim)
        var count_int: Int = 0
        var all_int_coords = List[Int]()

        # Track which real dimension each consuming entry maps to.
        var array_dim: Int = 0

        for i in range(n):
            if index_list[i].isa[EllipsisType]():
                index_type_list.append(IndexTypeInfo(is_ellipsis=True))
                # Expand ellipsis: fill all remaining un-consumed dims.
                var remaining_consuming: Int = 0
                for j in range(i + 1, n):
                    if not index_list[j].isa[NewAxis]():
                        remaining_consuming += 1
                var ellipsis_dims = self.ndim - array_dim - remaining_consuming
                for k in range(ellipsis_dims):
                    slice_list.append(Slice(0, self.shape[array_dim + k], 1))
                    index_type_list.append(IndexTypeInfo(is_slice=True))
                array_dim += ellipsis_dims

            elif index_list[i].isa[NewAxis]():
                index_type_list.append(IndexTypeInfo(is_newaxis=True))

            elif index_list[i].isa[Slice]():
                slice_list.append(index_list[i][Slice])
                index_type_list.append(IndexTypeInfo(is_slice=True))
                array_dim += 1

            elif index_list[i].isa[Int]():
                var norm = index_list[i][Int]
                var dim_size = self.shape[array_dim]
                if norm >= dim_size or norm < -dim_size:
                    raise Error(
                        NumojoError(
                            category="index",
                            message=String(
                                "Integer index {} out of bounds for axis {}"
                                " (size {}). Valid range: [-{}, {})."
                            ).format(
                                norm, array_dim, dim_size, dim_size, dim_size
                            ),
                            location="NDArray._getitem_from_index_list",
                        )
                    )
                if norm < 0:
                    norm += dim_size
                count_int += 1
                all_int_coords.append(norm)
                slice_list.append(Slice(norm, norm + 1, 1))
                index_type_list.append(IndexTypeInfo(is_integer=True))
                array_dim += 1

        # Fast path: all explicit indices are integers covering every dim → 0-D.
        if count_int == self.ndim:
            return creation._0darray[Self.dtype](self._getitem(all_int_coords))

        # Pad trailing dimensions with full-range slices.
        while array_dim < self.ndim:
            slice_list.append(Slice(0, self.shape[array_dim], 1))
            array_dim += 1

        return self._getitem_with_index_info(slice_list^, index_type_list^)

    def __getitem__(self, *slices: IndexTypes) raises -> Self:
        """Gets items of an NDArray with a series of either slices or integers.

        Args:
            slices: A series of either `Slice` or `Int`.

        Returns:
            A slice of the array with a smaller or equal dimension of the
            original one.

        Raises:
            NumojoError: If the number of slices is greater than the number of
                dimensions of the array.

        Notes:
            A decrease of dimensions may or may not happen when `__getitem__` is
            called on an ndarray. An ndarray of X-D array can become Y-D array
            after `__getitem__` where `Y <= X`.

            Whether the dimension decreases or not depends on:
            1. What types of arguments are passed into `__getitem__`.
            2. The number of arguments that are passed in `__getitem__`.

            PRINCIPAL: The number of dimensions to be decreased is determined by
            the number of `Int` passed in `__getitem__`.

            For example, `A` is a 10x10x10 ndarray (3-D). Then,

            - `A[1, 2, 3]` leads to a 0-D array (scalar), since there are 3
              integers.
            - `A[1, 2]` leads to a 1-D array (vector), since there are 2
              integers,
            so the dimension decreases by 2.
            - `A[1]` leads to a 2-D array (matrix), since there is 1 integer, so
              the
            dimension decreases by 1.

            The number of dimensions will not decrease when Slice is passed in
            `__getitem__` or no argument is passed in for a certain dimension
            (it is an implicit slide and a slide of all items will be used).

            Take the same example `A` with 10x10x10 in shape. Then,

            - `A[1:4, 2:5, 3:6]`, leads to a 3-D array (no decrease in
              dimension),
            since there are 3 slices.
            - `A[2:8]`, leads to a 3-D array (no decrease in dimension), since
            there are 1 explicit slice and 2 implicit slices.

            When there is a mixture of int and slices passed into `__getitem__`,
            the number of integers will be the number of dimensions to be
            decreased. Example,

            - `A[1:4, 2, 2]`, leads to a 1-D array (vector), since there are 2
            integers, so the dimension decreases by 2.

            Note that, even though a slice contains one row, it does not reduce
            the dimensions. Example,

            - `A[1:2, 2:3, 3:4]`, leads to a 3-D array (no decrease in
            dimension), since there are 3 slices.

            Note that, when the number of integers equals to the number of
            dimensions, the final outcome is an 0-D array instead of a number.
            The user has to unpack the 0-D array with the method `A.item(0)` to
            get the corresponding number.

            More examples for 1-D, 2-D, and 3-D arrays.

        Examples:

        ```console
        A is a matrix
        [[      -128    -95     65      -11     ]
         [      8       -72     -116    45      ]
         [      45      111     -30     4       ]
         [      84      -120    -115    7       ]]
        2-D array  Shape: [4, 4]  DType: int8

        A[0]
        [       -128    -95     65      -11     ]
        1-D array  Shape: [4]  DType: int8

        A[0, 1]
        -95
        0-D array  Shape: [0]  DType: int8

        A[Slice(1,3)]
        [[      8       -72     -116    45      ]
         [      45      111     -30     4       ]]
        2-D array  Shape: [2, 4]  DType: int8

        A[1, Slice(2,4)]
        [       -116    45      ]
        1-D array  Shape: [2]  DType: int8

        A[Slice(1,3), Slice(1,3)]
        [[      -72     -116    ]
         [      111     -30     ]]
        2-D array  Shape: [2, 2]  DType: int8

        A.item(0,1) as Scalar
        -95

        ==============================
        A is a vector
        [       43      -127    -30     -111    ]
        1-D array  Shape: [4]  DType: int8

        A[0]
        43
        0-D array  Shape: [0]  DType: int8

        A[Slice(1,3)]
        [       -127    -30     ]
        1-D array  Shape: [2]  DType: int8

        A.item(0) as Scalar
        43

        ==============================
        A is a 3darray
        [[[     -22     47      22      110     ]
          [     88      6       -105    39      ]
          [     -22     51      105     67      ]
          [     -61     -116    60      -44     ]]
         [[     33      65      125     -35     ]
          [     -65     123     57      64      ]
          [     38      -110    33      98      ]
          [     -59     -17     68      -6      ]]
         [[     -68     -58     -37     -86     ]
          [     -4      101     104     -113    ]
          [     103     1       4       -47     ]
          [     124     -2      -60     -105    ]]
        [[     114     -110    0       -30     ]
          [     -58     105     7       -10     ]
          [     112     -116    66      69      ]
          [     83      -96     -124    48      ]]]
        3-D array  Shape: [4, 4, 4]  DType: int8

        A[0]
        [[      -22     47      22      110     ]
         [      88      6       -105    39      ]
         [      -22     51      105     67      ]
         [      -61     -116    60      -44     ]]
        2-D array  Shape: [4, 4]  DType: int8

        A[0, 1]
        [       88      6       -105    39      ]
        1-D array  Shape: [4]  DType: int8

        A[0, 1, 2]
        -105
        0-D array  Shape: [0]  DType: int8

        A[Slice(1,3)]
        [[[     33      65      125     -35     ]
          [     -65     123     57      64      ]
          [     38      -110    33      98      ]
          [     -59     -17     68      -6      ]]
         [[     -68     -58     -37     -86     ]
          [     -4      101     104     -113    ]
          [     103     1       4       -47     ]
          [     124     -2      -60     -105    ]]]
        3-D array  Shape: [2, 4, 4]  DType: int8

        A[1, Slice(2,4)]
        [[      38      -110    33      98      ]
         [      -59     -17     68      -6      ]]
        2-D array  Shape: [2, 4]  DType: int8

        A[Slice(1,3), Slice(1,3), 2]
        [[      57      33      ]
         [      104     4       ]]
        2-D array  Shape: [2, 2]  DType: int8

        A.item(0,1,2) as Scalar
        -105
        ```.
        """
        var index_list = List[IndexTypes](capacity=len(slices))
        for i in range(len(slices)):
            index_list.append(slices[i])
        return self._getitem_from_index_list(index_list)

    def __getitem__(self, indices: NDArray[DType.int]) raises -> Self:
        """Gets items from the 0-th dimension of an array by an array of
        indices.

        If the original array is of shape `(i, j, k)` and the indices array is
        of shape `(l, m, n)`, then the output array will be of shape `(l, m, n,
        j, k)`.

        Args:
            indices: The array of indices.

        Returns:
            An NDArray with items from the array of indices.

        Raises:
            NumojoError: If the elements of indices are greater than the size of the
                corresponding dimension of the array.

        Examples:

        ```console
        >>>var a = nm.arange[i8](6)
        >>>print(a)
        [       0       1       2       3       4       5       ]
        1-D array  Shape: [6]  DType: int8  C-cont: True  F-cont: True  own data: True
        >>>print(a[nm.array[isize]("[4, 2, 5, 1, 0, 2]")])
        [       4       2       5       1       0       2       ]
        1-D array  Shape: [6]  DType: int8  C-cont: True  F-cont: True  own data: True

        var b = nm.arange[i8](12).reshape(Shape(2, 2, 3))
        print(b)
        [[[     0       1       2       ]
          [     3       4       5       ]]
         [[     6       7       8       ]
          [     9       10      11      ]]]
        3-D array  Shape: [2, 2, 3]  DType: int8  C-cont: True  F-cont: False  own data: True
        print(b[nm.array[isize]("[1, 0, 1]")])
        [[[     6       7       8       ]
          [     9       10      11      ]]
         [[     0       1       2       ]
          [     3       4       5       ]]
         [[     6       7       8       ]
          [     9       10      11      ]]]
        3-D array  Shape: [3, 2, 3]  DType: int8  C-cont: True  F-cont: False  own data: True
        ```.
        """

        var shape = indices.shape.join(self.shape.pop(0))
        var result: NDArray[Self.dtype] = NDArray[Self.dtype](shape)
        var size_per_item: Int = self.size // self.shape[0]
        var indices_c = indices.contiguous()

        # Fill in the values (advanced indexing on axis 0).
        for i in range(indices_c.size):
            var raw_idx = Int(indices_c._buf[i])
            if raw_idx < -self.shape[0] or raw_idx >= self.shape[0]:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index out of range at position {}: got {}; valid"
                            " range for axis 0 is [{}, {})."
                        ).format(i, raw_idx, -self.shape[0], self.shape[0]),
                        location="NDArray.__getitem__(indices: NDArray[dtype])",
                    )
                )

            var normalized_idx = raw_idx
            if normalized_idx < 0:
                normalized_idx += self.shape[0]

            if self.is_c_contiguous():
                unsafe_memcpy(
                    dest=result.unsafe_ptr().unsafe_offset(i * size_per_item),
                    src=self.unsafe_ptr().unsafe_offset(
                        normalized_idx * size_per_item
                    ),
                    count=size_per_item,
                )
            else:
                var selected = self[normalized_idx].contiguous()
                unsafe_memcpy(
                    dest=result.unsafe_ptr().unsafe_offset(i * size_per_item),
                    src=selected.unsafe_ptr(),
                    count=size_per_item,
                )

        return result^

    def __getitem__(self, indices: List[Int]) raises -> Self:
        # TODO: Use trait IntLike when it is supported by Mojo.
        """Gets items from the 0-th dimension of an array by a list of integer
        indices.

        Overloads `__getitem__(indices: NDArray[DType.int])`.

        Args:
            indices: A list of `Int`.

        Returns:
            An NDArray with items from the list of indices.

        Raises:
            NumojoError: If the elements of indices are greater than the size of the
                corresponding dimension of the array.

        Examples:

        ```console
        >>>var a = nm.arange[i8](6)
        >>>print(a)
        [       0       1       2       3       4       5       ]
        1-D array  Shape: [6]  DType: int8  C-cont: True  F-cont: True  own data: True
        >>>print(a[List[Int](4, 2, 5, 1, 0, 2)])
        [       4       2       5       1       0       2       ]
        1-D array  Shape: [6]  DType: int8  C-cont: True  F-cont: True  own data: True

        var b = nm.arange[i8](12).reshape(Shape(2, 2, 3))
        print(b)
        [[[     0       1       2       ]
        [     3       4       5       ]]
        [[     6       7       8       ]
        [     9       10      11      ]]]
        3-D array  Shape: [2, 2, 3]  DType: int8  C-cont: True  F-cont: False  own data: True
        print(b[List[Int](2, 0, 1)])
        [[[     0       0       0       ]
        [     0       67      95      ]]
        [[     0       1       2       ]
        [     3       4       5       ]]
        [[     6       7       8       ]
        [     9       10      11      ]]]
        3-D array  Shape: [3, 2, 3]  DType: int8  C-cont: True  F-cont: False  own data: True
        ```.
        """

        var indices_array = NDArray[DType.int](shape=Shape(len(indices)))
        for i in range(len(indices)):
            indices_array.unsafe_set(i, Scalar[DType.int](indices[i]))

        return self[indices_array]

    def __getitem__(
        self, index_arrays: List[NDArray[DType.int]]
    ) raises -> Self:
        """Element-wise multi-axis fancy (advanced) indexing via a list of
        index arrays.

        Each element of `index_arrays` is an integer array indexing one axis.
        All arrays are broadcast against each other; the output shape equals
        that broadcast shape. The outer ``[]`` is the list literal.

        The number of index arrays must equal `self.ndim`.

        Args:
            index_arrays: A list of integer NDArrays, one per axis.

        Returns:
            Array of shape ``broadcast(index_arrays)`` whose element ``i``
            equals ``self[index_arrays[0][i], index_arrays[1][i], ...]``.

        Raises:
            NumojoError: If the number of index arrays does not equal `self.ndim`.
            NumojoError: If the index arrays are not mutually broadcast-compatible.
            NumojoError: If any index value is out of bounds for its axis.

        Examples:

        ```console
        >>> var a = nm.arange[nm.i32](12).reshape(nm.Shape(3, 4))
        >>> var rows = nm.array[nm.int]("[0, 1, 2]")
        >>> var cols = nm.array[nm.int]("[2, 3, 0]")
        >>> print(a[[rows, cols]])
        [       2       7       8       ]
        1-D array  Shape: [3]  DType: int32
        ```.
        """
        return _fancy_index(self, index_arrays)

    def __getitem__(self, mask: NDArray[DType.bool]) raises -> Self:
        # TODO: Extend the mask into multiple dimensions.
        """Gets items from an array according to a boolean mask array.

        If array shape equals mask shape, returns a flattened array of the
        values where mask is `True`. If array shape does not equal mask shape,
        returns items from the 0-th dimension of the array where mask is `True`.

        Args:
            mask: An NDArray with `DType.bool`.

        Returns:
            An NDArray with items from the mask.

        Raises:
            NumojoError: If the mask is not a 1-D array. Currently only 1-D mask
                arrays are supported.

        Examples:

        ```console
        >>>var a = nm.arange[i8](6)
        >>>print(a)
        [       0       1       2       3       4       5       ]
        1-D array  Shape: [6]  DType: int8  C-cont: True  F-cont: True  own data: True
        >>>print(a[nm.array[boolean]("[1,0,1,1,0,1]")])
        [       0       2       3       5       ]
        1-D array  Shape: [4]  DType: int8  C-cont: True  F-cont: True  own data: True

        var b = nm.arange[i8](12).reshape(Shape(2, 2, 3))
        print(b)
        [[[     0       1       2       ]
        [     3       4       5       ]]
        [[     6       7       8       ]
        [     9       10      11      ]]]
        3-D array  Shape: [2, 2, 3]  DType: int8  C-cont: True  F-cont: False  own data: True
        >>>print(b[nm.array[boolean]("[0,1]")])
        [[[     6       7       8       ]
        [     9       10      11      ]]]
        3-D array  Shape: [1, 2, 3]  DType: int8  C-cont: True  F-cont: True  own data: True
        ```.
        """

        # CASE 1:
        # if array shape is equal to mask shape,
        # return a flattened array of the values where mask is True
        if mask.shape == self.shape:
            var self_c = self.contiguous()
            var len_of_result = 0

            for i in range(mask.size):
                if mask.item(i):
                    len_of_result += 1

            var result = NDArray[Self.dtype](shape=NDArrayShape(len_of_result))

            var offset = 0
            for i in range(mask.size):
                if mask.item(i):
                    result.unsafe_set(offset, self_c.unsafe_get(i))
                    offset += 1

            return result^

        # CASE 2:
        # 1-D mask whose length matches self.shape[0]:
        # return axis-0 slices where mask is True → shape (true_count, *self.shape[1:])
        elif mask.ndim == 1 and mask.shape[0] == self.shape[0]:
            var self_c = self.contiguous()
            var len_of_result = 0

            for i in range(mask.size):
                if mask.item(i):
                    len_of_result += 1

            # Change the first number of the ndshape
            var shape = self.shape
            shape._buf[0] = len_of_result

            var result = NDArray[Self.dtype](shape)
            var size_per_item = self.size // self.shape[0]

            var offset = 0
            for i in range(mask.size):
                if mask.item(i):
                    unsafe_memcpy(
                        dest=result.unsafe_ptr().unsafe_offset(
                            offset * size_per_item
                        ),
                        src=self_c.unsafe_ptr().unsafe_offset(
                            i * size_per_item
                        ),
                        count=size_per_item,
                    )
                    offset += 1

            return result^

        # CASE 3:
        # k-D mask (1 < k < self.ndim) whose shape matches self.shape[:k]:
        # each True position selects one sub-array of shape self.shape[k:]
        # → result shape is (true_count, *self.shape[k:])
        elif mask.ndim > 1 and mask.ndim < self.ndim:
            # Verify mask shape matches leading dims of self.
            var shape_match = True
            for i in range(mask.ndim):
                if mask.shape[i] != self.shape[i]:
                    shape_match = False
                    break
            if not shape_match:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Boolean mask shape {} does not match the leading"
                            " dimensions of array shape {}. Mask shape must"
                            " equal self.shape[:{}]."
                        ).format(mask.shape, self.shape, mask.ndim),
                        location=(
                            "NDArray.__getitem__(mask: NDArray[DType.bool])"
                        ),
                    )
                )

            var k = mask.ndim
            var mask_c = mask.contiguous()

            # Count True entries in the mask.
            var true_count = 0
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    true_count += 1

            # Build result shape: (true_count, *self.shape[k:])
            var result_shape_list = List[Int](capacity=1 + self.ndim - k)
            result_shape_list.append(true_count)
            for i in range(k, self.ndim):
                result_shape_list.append(self.shape[i])
            var result = NDArray[Self.dtype](NDArrayShape(result_shape_list))
            var size_per_item = self._trailing_size(k)

            # Walk the mask linearly; decode flat index → leading coords using
            # mask shape (= self.shape[:k]); compute the strided offset into
            # self via self.strides[:k]; gather the trailing block respecting
            # self.strides[k:]. No `self.contiguous()` copy required.
            var coords = List[Int](length=k, fill=0)
            var out_offset = 0
            for flat in range(mask_c.size):
                if mask_c._buf.load[width=1](flat):
                    var rem = flat
                    for d in range(k - 1, -1, -1):
                        var dim = Int(self.shape.unsafe_load(d))
                        coords[d] = rem % dim
                        rem //= dim
                    var src_base = self.offset
                    for d in range(k):
                        src_base += coords[d] * Int(self.strides.unsafe_load(d))
                    self._read_block_from_self(
                        base=src_base,
                        axis_start=k,
                        dst_ptr=result.unsafe_ptr().unsafe_offset(
                            out_offset * size_per_item
                        ),
                    )
                    out_offset += 1

            return result^

        else:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Boolean mask shape {} is not compatible with array"
                        " shape {}. Supported: (1) exact shape match for"
                        " element-wise masking, (2) 1-D mask matching first"
                        " dimension, (3) k-D mask matching first k dimensions"
                        " (1 < k < ndim)."
                    ).format(mask.shape, self.shape),
                    location="NDArray.__getitem__(mask: NDArray[DType.bool])",
                )
            )

    def __getitem__(self, mask: List[Bool]) raises -> Self:
        """Gets items from the 0-th dimension of an array according to a boolean
        list mask.

        Overloads `__getitem__(mask: NDArray[DType.bool])`.

        Args:
            mask: A list of boolean values.

        Returns:
            An NDArray with items from the mask.

        Raises:
            NumojoError: If the mask is not a 1-D array. Currently only 1-D mask
                arrays are supported.

        Examples:

        ```console
        >>>var a = nm.arange[i8](6)
        >>>print(a)
        [       0       1       2       3       4       5       ]
        1-D array  Shape: [6]  DType: int8  C-cont: True  F-cont: True  own data: True
        >>>print(a[List[Bool](True, False, True, True, False, True)])
        [       0       2       3       5       ]
        1-D array  Shape: [4]  DType: int8  C-cont: True  F-cont: True  own data: True

        var b = nm.arange[i8](12).reshape(Shape(2, 2, 3))
        print(b)
        [[[     0       1       2       ]
        [     3       4       5       ]]
        [[     6       7       8       ]
        [     9       10      11      ]]]
        3-D array  Shape: [2, 2, 3]  DType: int8  C-cont: True  F-cont: False  own data: True
        >>>print(b[List[Bool](False, True)])
        [[[     6       7       8       ]
        [     9       10      11      ]]]
        3-D array  Shape: [1, 2, 3]  DType: int8  C-cont: True  F-cont: True  own data: True
        ```.
        """

        var mask_array = NDArray[DType.bool](shape=Shape(len(mask)))
        for i in range(len(mask)):
            mask_array.unsafe_set(i, mask[i])

        return self[mask_array]

    def item(self, var index: Int) raises -> Scalar[Self.dtype]:
        """Returns the scalar at the given linear index.

        If one index is given, gets the i-th item of the array (not buffer). It
        first scans over the first row, even if it is a column-major array. If
        more than one index is given, the length of the indices must match the
        number of dimensions of the array. If the ndim is 0 (0-D array), gets
        the value as a Mojo scalar.

        Args:
            index: The index of the item, counted in row-major order.

        Returns:
            A scalar matching the dtype of the array.

        Raises:
            NumojoError: If the array is a 0-D array.
            NumojoError: If index is equal to or larger than the array size.

        Examples:

        ```console
        >>> var A = nm.random.randn[nm.f16](2, 2, 2)
        >>> A = A.reshape(A.shape, order="F")
        >>> print(A)
        [[[     0.2446289       0.5419922       ]
        [     0.09643555      -0.90722656     ]]
        [[     1.1806641       0.24389648      ]
        [     0.5234375       1.0390625       ]]]
        3-D array  Shape: [2, 2, 2]  DType: float16  order: F
        >>> for i in range(A.size):
        ...     print(A.item(i))
        0.2446289
        0.5419922
        0.09643555
        -0.90722656
        1.1806641
        0.24389648
        0.5234375
        1.0390625
        >>> print(A.item(0, 1, 1))
        -0.90722656
        ```.
        """
        # For 0-D array, raise error
        if self.ndim == 0:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Cannot index a 0-D array (numojo scalar) with an"
                        " integer index. Call `a.item()` with no arguments to"
                        " get its scalar value."
                    ),
                    location="NDArray.item(index: Int)",
                )
            )

        index = self.normalize(index, self.size)

        if (index < 0) or (index >= self.size):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index out of range: got {}; valid range is [0, {})."
                        " Clamp or validate the index against the array size"
                        " ({})."
                    ).format(index, self.size, self.size),
                    location="NDArray.item(index: Int)",
                )
            )

        if self.is_c_contiguous() or self.ndim == 1:
            return self.unsafe_get(index)

        var remainder = index
        var item = Item(ndim=self.ndim)

        for i in range(self.ndim - 1, -1, -1):
            item.unsafe_set(i, Scalar[DType.int](remainder % self.shape[i]))
            remainder = remainder // self.shape[i]

        return self._buf[
            self.offset + IndexMethods.get_1d_index(item, self.strides)
        ]

    def item(self, *index: Int) raises -> Scalar[Self.dtype]:
        """Returns the scalar at the given coordinates.

        If one index is given, gets the i-th item of the array (not buffer). It
        first scans over the first row, even if it is a column-major array. If
        more than one index is given, the length of the indices must match the
        number of dimensions of the array. For 0-D array (numojo scalar),
        returns the scalar value.

        Args:
            index: The coordinates of the item.

        Returns:
            A scalar matching the dtype of the array.

        Raises:
            NumojoError: If the number of indices is not equal to the number of
                dimensions of the array.
            NumojoError: If the index is equal to or larger than the size of the
                dimension.

        Examples:

        ```console
        >>> var A = nm.random.randn[nm.f16](2, 2, 2)
        >>> A = A.reshape(A.shape, order="F")
        >>> print(A)
        [[[     0.2446289       0.5419922       ]
        [     0.09643555      -0.90722656     ]]
        [[     1.1806641       0.24389648      ]
        [     0.5234375       1.0390625       ]]]
        3-D array  Shape: [2, 2, 2]  DType: float16  order: F
        >>> print(A.item(0, 1, 1))
        -0.90722656
        ```.
        """

        if len(index) != self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Invalid number of indices: expected {} but got {}."
                        " Pass exactly {} indices (one per dimension)."
                    ).format(self.ndim, len(index), self.ndim),
                    location="NDArray.item(*index: Int)",
                )
            )

        # For 0-D array, return the scalar value.
        if self.ndim == 0:
            return self.unsafe_get(0)

        var list_index = List[Int]()
        for i in range(len(index)):
            if index[i] < 0:
                list_index.append(index[i] + self.shape[i])
            else:
                list_index.append(index[i])
            if (list_index[i] < 0) or (list_index[i] >= self.shape[i]):
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index out of range at dim {}: got {}; valid range"
                            " is [0, {}). Clamp or validate indices against the"
                            " dimension size ({})."
                        ).format(
                            i, list_index[i], self.shape[i], self.shape[i]
                        ),
                        location="NDArray.item(*index: Int)",
                    )
                )
        return self.unsafe_get(IndexMethods.get_1d_index(index, self.strides))

    @always_inline
    def unsafe_get(self, index: Int) -> Scalar[Self.dtype]:
        """Return the scalar at a logical flat index without bounds checks.

        Args:
            index: The flat position relative to the array offset.

        Returns:
            The scalar at the position.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](5)
                print(a.unsafe_get(3))
            ```
            Output:
            ```
            3.0
            ```
        """
        return self._buf[self.offset + index]

    @always_inline
    def unsafe_set(mut self, index: Int, value: Scalar[Self.dtype]):
        """Store a scalar at a logical flat index without bounds checks.

        Args:
            index: The flat position relative to the array offset.
            value: The scalar to store.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](5)
                a.unsafe_set(3, 9.0)
                print(a.item(3))
            ```
            Output:
            ```
            9.0
            ```
        """
        self._buf[self.offset + index] = value

    def unsafe_load[
        width: Int = 1
    ](self, index: Int) -> SIMD[Self.dtype, width]:
        """Unsafely retrieves the i-th item from the underlying buffer as a SIMD
        element of size `width`.

        This method does not perform boundary checks. Use the `load` method for
        safe retrieval.

        Parameters:
            width: The SIMD width of the loaded element.

        Args:
            index: The index of the item.

        Returns:
            The SIMD element at the index.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](8)
                print(a.unsafe_load[width=4](2))
            ```
            Output:
            ```
            [2.0, 3.0, 4.0, 5.0]
            ```
        """
        return self._buf.load[width=width](self.offset + index)

    def load(self, var index: Int) raises -> Scalar[Self.dtype]:
        """Safely retrieves the i-th item from the underlying buffer.

        `A.load(i)` differs from `A._buf.ptr[i]` due to boundary check.

        Args:
            index: The index of the item.

        Returns:
            The value at the index.

        Raises:
            NumojoError: If the index is out of bounds.

        Examples:
            `load` reads the data buffer directly and does not account for C-order or F-order, unlike `item`.
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](9).reshape(nm.Shape(3, 3), order="F")
                print(a.load(3))
                print(a.item(3))
            ```
            Output:
            ```
            3.0
            1.0
            ```
        """

        index = self.normalize(index, self.size)

        if index >= self.size:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index out of range: got {}; valid range is [0, {})."
                        " Clamp or validate the index against the array size"
                        " ({})."
                    ).format(index, self.size, self.size),
                    location="NDArray.load(index: Int) -> Scalar[dtype]",
                )
            )

        return self._buf[self.offset + index]

    def load[
        width: Int = 1
    ](self, var index: Int) raises -> SIMD[Self.dtype, width]:
        """Safely loads a SIMD element of size `width` at `index` from the
        underlying buffer.

        To bypass boundary checks, use `self._buf.ptr.load` directly.

        Parameters:
            width: The SIMD width of the loaded element.

        Args:
            index: The index of the item.

        Returns:
            The SIMD element at the index.

        Raises:
            NumojoError: If the index is out of boundary.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](8)
                print(a.load[width=4](2))
            ```
            Output:
            ```
            [2.0, 3.0, 4.0, 5.0]
            ```
        """
        if index < 0:
            index += self.size

        if index >= self.size:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index out of range: got {}; valid range is [0, {})."
                        " Clamp or validate the index against the array size"
                        " ({})."
                    ).format(index, self.size, self.size),
                    location=(
                        "NDArray.load[width: Int = 1](index: Int) ->"
                        " SIMD[dtype, width]"
                    ),
                )
            )

        return self._buf.load[width=width](self.offset + index)

    def load[
        width: Int = 1
    ](self, *indices: Int) raises -> SIMD[Self.dtype, width]:
        """Safely loads a SIMD element of size `width` at given variadic indices
        from the underlying buffer.

        To bypass boundary checks, use `self._buf.ptr.load` directly.

        Parameters:
            width: The SIMD width of the loaded element.

        Args:
            indices: The variadic indices.

        Returns:
            The SIMD element at the indices.

        Raises:
            NumojoError: If the length of indices does not match the number of
                dimensions.
            NumojoError: If any of the indices is out of bound.

        Examples:

        ```console
        >>> import numojo
        >>> var A = numojo.random.randn[numojo.f16](2, 2, 2)
        >>> print(A.load(0, 1, 1))
        ```.
        """

        if len(indices) != self.ndim:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Invalid number of indices: expected {} but got {}."
                        " Pass exactly {} indices (one per dimension)."
                    ).format(self.ndim, len(indices), self.ndim),
                    location=(
                        "NDArray.load[width: Int = 1](*indices: Int) ->"
                        " SIMD[dtype, width]"
                    ),
                )
            )

        var indices_list: List[Int] = List[Int](capacity=self.ndim)
        for i in range(self.ndim):
            var idx_i = indices[i]
            if idx_i < 0 or idx_i >= self.shape[i]:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index out of range at dim {}: got {}; valid range"
                            " is [0, {}). Clamp or validate indices against the"
                            " dimension size ({})."
                        ).format(i, idx_i, self.shape[i], self.shape[i]),
                        location=(
                            "NDArray.load[width: Int = 1](*indices: Int) ->"
                            " SIMD[dtype, width]"
                        ),
                    )
                )
            idx_i = self.normalize(idx_i, self.shape[i])
            indices_list.append(idx_i)

        # indices_list already built above

        var idx: Int = IndexMethods.get_1d_index(indices_list, self.strides)
        return self._buf.load[width=width](self.offset + idx)

    # ===----------------------------------------------------------------------=== #
    # Setter dunders and other setter methods
    #
    # NOTE: Mojo cannot resolve __setitem__ overloads where the RHS type
    # (Scalar vs NDArray) differs but the index type is the same variadic.
    # Those setters are exposed as `set()` instead, with `val` as a
    # keyword-only argument (after `*`), so callers use `arr.set(..., val=v)`.
    #
    # Unsafe/internal setter
    # def _setitem(self, *indices: Int, val: Scalar[dtype])
    #
    # __setitem__ overloads  (a[...] = val syntax works)
    # __setitem__ overloads  (a[...] = v syntax — requires symmetric __getitem__)
    # def __setitem__(mut self, idx: Int, val: Self)
    # def __setitem__(mut self, index: Item, val: Scalar[dtype])
    # def __setitem__(mut self, *slices: Slice, val: Self)
    # def __setitem__(mut self, indices: NDArray[DType.int], val: NDArray)
    #
    # set() overloads  (use arr.set(..., val=v) when __setitem__ can't resolve)
    # def set(mut self, *slices: Variant[Slice, Int], val: Self)
    # def set(mut self, *slices: Slice, val: Scalar[dtype])
    # def set(mut self, *slices: Variant[Slice, Int], val: Scalar[dtype])
    # def set(mut self, mask: NDArray[DType.bool], *, val: Scalar[dtype])
    # def set(mut self, mask: NDArray[DType.bool], *, val: NDArray[dtype])
    #
    # Internal backends
    # def _setitem_list_slices(mut self, slices: List[Slice], val: Self)
    # def _setitem_list_slices_scalar(mut self, slices: List[Slice], val: Scalar)
    #
    # Item helpers
    # def itemset(mut self, index: Int, item: Scalar[dtype])
    # def itemset(mut self, indices: List[Int], item: Scalar[dtype])
    # def store(mut self, index: Int, val: Scalar[dtype])
    # def store[width](mut self, index: Int, val: SIMD[dtype, width])
    # def store[width=1](mut self, *indices: Int, val: SIMD[dtype, width])
    # ===----------------------------------------------------------------------=== #

    def _setitem(mut self, *indices: Int, val: Scalar[Self.dtype]):
        """Sets item at indices, bypassing all boundary checks.

        (UNSAFE! For internal use only.)

        Args:
            indices: The indices to set the value.
            val: The value to set.

        Notes:
            This function is unsafe and for internal use only.

        Examples:

        ```mojo
        import numojo as nm
        from numojo.prelude import *
        var A = nm.ones[f32](nm.Shape(2,3,4))
        A._setitem(1,2,3, val=10)
        ```
        """
        var index_of_buffer: Int = 0
        for i in range(self.ndim):
            index_of_buffer += indices[i] * Int(self.strides.unsafe_load(i))
        self.unsafe_set(index_of_buffer, val)

    def __setitem__(mut self, idx: Int, val: Self) raises:
        """Assigns a single first-axis slice.

        Replaces the sub-array at axis-0 position `idx` with `val`. The shape of
        `val` must exactly match `self.shape[1:]` and its dimensionality must be
        `self.ndim - 1`. Negative indices are supported. A fast contiguous
        `memcpy` path is used for C-order source and destination; otherwise a
        stride-based loop writes each element (works for F-order and arbitrary
        layouts).

        Args:
            idx: The index along the first dimension (supports negative values
                in `[-shape[0], shape[0])`).
            val: The NDArray providing replacement data; shape must equal
                `self.shape[1:]`.

        Raises:
            NumojoError: Target array is 0-D or index out of bounds.
            NumojoError: `val.ndim != self.ndim - 1`.
            NumojoError: `val.shape != self.shape[1:]`.

        Notes:
            Future work: broadcasting, zero-copy view assignment, and detection
            of additional block-copy patterns in non-C-order layouts.

        Examples:
            ```console
            >>> import numojo as nm
            >>> var A = nm.arange[nm.f32](
            ...     0, 12, 1
            ... ).reshape(nm.Shape(3, 4))
            >>> var row = nm.full[nm.f32](
            ...     nm.Shape(4), fill_value=99.0
            ... )
            >>> A[1] = row  # Replaces second row.
            ```
        """
        if self.ndim == 0:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Cannot assign into a 0D array. Use itemset() on a 0D"
                        " scalar or reshape before assigning."
                    ),
                    location="NDArray.__setitem__(idx: Int, val: NDArray)",
                )
            )

        var norm = idx
        norm = self.normalize(norm, self.shape[0])
        if (norm < 0) or (norm >= self.shape[0]):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index {} out of bounds for axis 0 (size {}). Use an"
                        " index in [-{}..{})."
                    ).format(idx, self.shape[0], self.shape[0], self.shape[0]),
                    location="NDArray.__setitem__(idx: Int, val: NDArray)",
                )
            )

        if self.shape[1:] != val.shape:
            var expected_shape: NDArrayShape = self.shape[1:]
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Shape mismatch for slice assignment at axis 0 index"
                        " {}: expected value with shape {} but got {}. Reshape"
                        " value to {} or adjust the source index."
                    ).format(norm, expected_shape, val.shape, expected_shape),
                    location="NDArray.__setitem__(idx: Int, val: NDArray)",
                )
            )

        # Fast path for C-contiguous arrays (single block)
        if self.is_c_contiguous() and val.is_c_contiguous():
            var block = self.size // self.shape[0]
            unsafe_memcpy(
                dest=self.unsafe_ptr().unsafe_offset(norm * block),
                src=val.unsafe_ptr(),
                count=block,
            )
            return

        # Generic stride path (F-order or irregular)
        Self._write_first_axis_slice(self, norm, val)

    # perhaps move these to a utility module
    @staticmethod
    def _write_first_axis_slice(
        mut dst: NDArray[Self.dtype], norm_idx: Int, src: NDArray[Self.dtype]
    ):
        var out_ndim = src.ndim
        var total = src.size
        if total == 0:
            return
        var coords = List[Int](capacity=out_ndim)
        for _ in range(out_ndim):
            coords.append(0)
        var base = dst.offset + norm_idx * Int(dst.strides.unsafe_load(0))
        for lin in range(total):
            var rem = lin
            for d in range(out_ndim - 1, -1, -1):
                var dim = Int(src.shape.unsafe_load(d))
                coords[d] = rem % dim
                rem //= dim
            var dst_off = base
            var src_off = src.offset
            for d in range(out_ndim):
                var stride_src = Int(src.strides.unsafe_load(d))
                var stride_dst = Int(dst.strides.unsafe_load(d + 1))
                var c = coords[d]
                dst_off += c * stride_dst
                src_off += c * stride_src
            dst.unsafe_set(
                dst_off - dst.offset, src.unsafe_get(src_off - src.offset)
            )

    def __setitem__(mut self, var index: Item, val: Scalar[Self.dtype]) raises:
        """Sets the value at the index list.

        Args:
            index: The index list.
            val: The value to set.

        Raises:
            NumojoError: If the length of index does not match the number of
                dimensions.
            NumojoError: If any of the indices is out of bound.

        Examples:
            ```mojo
            import numojo as nm
            from numojo.prelude import *
            var A = nm.random.rand[nm.i16](2, 2, 2)
            A[Item(0, 1, 1)] = 10
            ```
        """
        if index.__len__() != self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Invalid index length: expected {} but got {}. Pass"
                        " exactly {} indices (one per dimension)."
                    ).format(self.ndim, index.__len__(), self.ndim),
                    location=(
                        "NDArray.__setitem__(index: Item, val: Scalar[dtype])"
                    ),
                )
            )
        for i in range(index.__len__()):
            if index[i] >= self.shape[i]:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index out of range at dim {}: got {}; valid range"
                            " is [0, {}). Clamp or validate indices against the"
                            " dimension size ({})."
                        ).format(i, index[i], self.shape[i], self.shape[i]),
                        location=(
                            "NDArray.__setitem__(index: Item, val:"
                            " Scalar[dtype])"
                        ),
                    )
                )
            index[i] = self.normalize(index[i], self.shape[i])

        var idx: Int = IndexMethods.get_1d_index(index, self.strides)
        self._buf.store[width=1](self.offset + idx, val)

    def set(
        mut self, mask: NDArray[DType.bool], *, val: Scalar[Self.dtype]
    ) raises:
        """Sets elements where `mask` is `True` to a scalar value.

        Supports three mask shapes:
        - Exact shape match: writes to every True element.
        - 1-D mask of length `shape[0]`: fills each selected axis-0 slice.
        - k-D mask matching `shape[:k]`: fills each selected k-dimensional block.

        Args:
            mask: Boolean mask array.
            val: The scalar value to write at every True position.

        Raises:
            NumojoError: If the mask shape does not match the leading
                dimensions of the array shape, or is not one of the supported
                mask shapes.

        Notes:
            Use `arr.set(mask, val=scalar)` rather than `arr[mask] = scalar`
            — Mojo cannot distinguish the scalar from the NDArray overload at
            the `__setitem__` level.

        Examples:
            ```mojo
            import numojo as nm

            var A = nm.arange[nm.f32](6)
            var mask = A > Float32(2.0)
            A.set(mask, val=Float32(0.0))
            ```
        """
        var value = val
        var mask_c = mask.contiguous()

        # CASE 1: exact shape match — write scalar at every True position.
        if mask.shape == self.shape:
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    self.itemset(i, value)
            return

        # CASE 2: 1-D mask matching first dimension — write scalar to every
        # element of each selected axis-0 slice (sub-array of shape
        # self.shape[1:]). Uses self.strides[0] / self.strides[1:], so this
        # works for any layout.
        if mask.ndim == 1 and mask.shape[0] == self.shape[0]:
            var stride0 = Int(self.strides.unsafe_load(0))
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    self._fill_block_in_self(
                        base=self.offset + i * stride0,
                        axis_start=1,
                        value=value,
                    )
            return

        # CASE 3: k-D mask (1 < k < self.ndim) matching self.shape[:k].
        if mask.ndim > 1 and mask.ndim < self.ndim:
            var shape_match = True
            for i in range(mask.ndim):
                if mask.shape[i] != self.shape[i]:
                    shape_match = False
                    break
            if not shape_match:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Boolean mask shape {} does not match the leading"
                            " dimensions of array shape {}."
                        ).format(mask.shape, self.shape),
                        location="NDArray.set(mask, value: Scalar)",
                    )
                )
            var k = mask.ndim
            var coords = List[Int](length=k, fill=0)
            for flat in range(mask_c.size):
                if mask_c._buf.load[width=1](flat):
                    var rem = flat
                    for d in range(k - 1, -1, -1):
                        var dim = Int(self.shape.unsafe_load(d))
                        coords[d] = rem % dim
                        rem //= dim
                    var lead = self.offset
                    for d in range(k):
                        lead += coords[d] * Int(self.strides.unsafe_load(d))
                    self._fill_block_in_self(
                        base=lead, axis_start=k, value=value
                    )
            return

        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "Boolean mask shape {} is not compatible with array shape"
                    " {}. Supported: (1) exact shape match, (2) 1-D mask"
                    " matching first dimension, (3) k-D mask matching first k"
                    " dimensions (1 < k < ndim)."
                ).format(mask.shape, self.shape),
                location="NDArray.set(mask, value: Scalar)",
            )
        )

    def __setitem__(mut self, *slices: Slice, val: Self) raises:
        """Sets the elements of the array at the slices with the given array.

        Args:
            slices: The variadic slices.
            val: The NDArray to set.

        Raises:
            NumojoError: If the length of slices does not match the number of
                dimensions.
            NumojoError: If any of the slices is out of bound.

        Examples:
            ```mojo
            import numojo

            var A = numojo.random.rand[numojo.i16](2, 2, 2)
            A[1:3, 2:4] = numojo.random.rand[numojo.i16](2, 2)
            ```.
        """
        var slice_list: List[Slice] = List[Slice]()
        for i in range(slices.__len__()):
            slice_list.append(slices[i])
        self._setitem_list_slices(slice_list, val)

    def _setitem_list_slices(mut self, slices: List[Slice], val: Self) raises:
        """Internal backend: write an NDArray into a slice region.

        Called by `__setitem__(*Slice, val: Self)` and
        `set(*Variant[Slice,Int], val: Self)` after they normalise their
        arguments into a `List[Slice]`.

        Args:
            slices: One `Slice` per array dimension (trailing dims already
                padded to full range by the caller).
            val: The NDArray to write into the selected region.

        Raises:
            NumojoError: If any slice is out of bounds.
            NumojoError: If the value shape does not match the destination slice shape.
        """
        var n_slices: Int = len(slices)
        var ndims: Int = 0
        var count: Int = 0
        var spec: List[Int] = List[Int]()
        var slice_list: List[InternalSlice] = InternalSlice.adjust_list(
            self.shape, slices
        )
        for i in range(n_slices):
            if (
                slice_list[i].start >= self.shape[i]
                or slice_list[i].end > self.shape[i]
            ):
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Slice out of range at dim {}: start={}, end={},"
                            " valid bounds are [0, {}]. Clamp slice start/end"
                            " to [0, {}]."
                        ).format(
                            i,
                            slice_list[i].start,
                            slice_list[i].end,
                            self.shape[i],
                            self.shape[i],
                        ),
                        location=(
                            "NDArray._setitem_list_slices(slice_list:"
                            " List[Slice], val: NDArray)"
                        ),
                    )
                )
            var slice_len: Int = (
                (slice_list[i].end - slice_list[i].start) / slice_list[i].step
            ).__int__()
            spec.append(slice_len)
            if slice_len != 1:
                ndims += 1
            else:
                count += 1
        if count == slice_list.__len__():
            ndims = 1

        var nshape: List[Int] = List[Int]()
        var ncoefficients: List[Int] = List[Int]()
        var nstrides: List[Int] = List[Int]()
        var nnum_elements: Int = 1

        var j: Int = 0
        count = 0
        for _ in range(ndims):
            while spec[j] == 1:
                count += 1
                j += 1
            if j >= self.ndim:
                break
            var slice_len: Int = (
                (slice_list[j].end - slice_list[j].start) / slice_list[j].step
            ).__int__()
            nshape.append(slice_len)
            nnum_elements *= slice_len
            ncoefficients.append(self.strides[j] * slice_list[j].step)
            j += 1

        # TODO: We can remove this check after we have support for broadcasting.
        for i in range(ndims):
            if nshape[i] != val.shape[i]:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Shape mismatch at dim {}: destination has {},"
                            " value has {}. Make the value shape match the"
                            " destination slice shape."
                        ).format(i, nshape[i], val.shape[i]),
                        location=(
                            "NDArray._setitem_list_slices(slice_list:"
                            " List[Slice], val: NDArray)"
                        ),
                    )
                )

        var noffset: Int = self.offset
        for i in range(slice_list.__len__()):
            noffset += slice_list[i].start * self.strides[i]

        # val_c is always C-contiguous (produced by val.contiguous()), so
        # C-order strides are always correct here regardless of self's layout.
        for i in range(ndims):
            var temp_stride: Int = 1
            for j in range(i + 1, ndims):
                temp_stride *= nshape[j]
            nstrides.append(temp_stride)

        var index = List[Int]()
        for _ in range(ndims):
            index.append(0)

        var val_c = val.contiguous()
        TraverseMethods.traverse_iterative_setter[Self.dtype](
            val_c,
            self,
            nshape,
            ncoefficients,
            nstrides,
            noffset,
            index,
        )

    def set(mut self, *slices: Variant[Slice, Int], val: Self) raises:
        """Sets elements selected by mixed integer/slice indices from an NDArray.

        Integer entries select a single position in the corresponding dimension
        (unit-length slice). Slice entries select a range. Trailing dimensions
        not covered by `slices` are treated as full-range.

        Args:
            slices: Variadic mix of `Slice` and `Int` index entries.
            val: The NDArray value to write into the selected region.

        Raises:
            NumojoError: If more indices or slices are given than the array has
                dimensions.
            NumojoError: If an integer index is out of bounds for its axis.

        Notes:
            Use `arr.set(i, s, val=patch)` rather than `arr[i, s] = patch`
            — Mojo cannot construct `Variant[Slice, Int]` from a mixed
            `Int`+`Slice` literal pair at the `__setitem__` subscript site.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](16).reshape(nm.Shape(4, 4))
            var patch = nm.full[nm.i32](nm.Shape(2), fill_value=7)
            a.set(1, Slice(1, 3), val=patch)  # row 1, cols 1-2
            ```
        """
        var n_slices: Int = slices.__len__()
        if n_slices > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Too many indices or slices: received {} but array has"
                        " only {} dimensions."
                    ).format(n_slices, self.ndim),
                    location=(
                        "NDArray.set(*slices: Variant[Slice, Int], val:"
                        " NDArray)"
                    ),
                )
            )
        var slice_list = List[Slice]()

        for i in range(len(slices)):
            if slices[i].isa[Slice]():
                slice_list.append(slices[i][Slice])
            elif slices[i].isa[Int]():
                var idx: Int = slices[i][Int]
                if idx >= self.shape[i] or idx < -self.shape[i]:
                    raise Error(
                        NumojoError(
                            category="index",
                            message=String(
                                "Integer index {} out of bounds for axis {}"
                                " (size {}). Valid range: [-{}, {})."
                            ).format(
                                idx,
                                i,
                                self.shape[i],
                                self.shape[i],
                                self.shape[i],
                            ),
                            location=(
                                "NDArray.set(*slices: Variant[Slice, Int], val:"
                                " NDArray)"
                            ),
                        )
                    )
                if idx < 0:
                    idx += self.shape[i]
                slice_list.append(Slice(idx, idx + 1, 1))

        for i in range(n_slices, self.ndim):
            slice_list.append(Slice(0, self.shape[i], 1))

        self._setitem_list_slices(slice_list, val)

    def _setitem_list_slices_scalar(
        mut self, slices: List[Slice], val: Scalar[Self.dtype]
    ) raises:
        """Internal backend: fill every element in a slice region with a scalar.

        Called by `set(*Slice, val=)` and `set(*Variant[Slice,Int], val=)`
        after they normalise their arguments into a `List[Slice]`.

        Args:
            slices: One `Slice` per array dimension (trailing dims already
                padded to full range by the caller).
            val: The scalar value to write to every selected position.
        """
        var n_slices: Int = len(slices)
        var slice_list: List[InternalSlice] = InternalSlice.adjust_list(
            self.shape, slices
        )

        for i in range(n_slices, self.ndim):
            slice_list.append(InternalSlice(0, self.shape[i], 1))

        # Use a single flat counter + coordinate reconstruction to stay
        # allocation-free and layout-agnostic (works for C, F, strided).
        var total: Int = 1
        var region_shape = List[Int](capacity=self.ndim)
        for i in range(self.ndim):
            var slen: Int
            var s = slice_list[i]
            if s.step > 0:
                slen = max((s.end - s.start + s.step - 1) // s.step, 0)
            else:
                slen = max((s.start - s.end - s.step - 1) // (-s.step), 0)
            region_shape.append(slen)
            total *= slen

        var coords = List[Int](capacity=self.ndim)
        for _ in range(self.ndim):
            coords.append(0)

        for _ in range(total):
            var buf_idx: Int = self.offset
            for d in range(self.ndim):
                buf_idx += (
                    slice_list[d].start + coords[d] * slice_list[d].step
                ) * self.strides[d]
            self._buf.store[width=1](buf_idx, val)

            for d in range(self.ndim - 1, -1, -1):
                coords[d] += 1
                if coords[d] < region_shape[d]:
                    break
                coords[d] = 0

    def set(mut self, *slices: Slice, val: Scalar[Self.dtype]) raises:
        """Sets all elements in the slice region to a scalar value.

        Args:
            slices: Variadic slices, one per dimension. Trailing dimensions
                default to the full range.
            val: The scalar value to broadcast into every selected position.

        Notes:
            Use `arr.set(s1, s2, val=scalar)` rather than `arr[s1, s2] = scalar`
            — Mojo cannot distinguish the scalar from the NDArray overload at
            the `__setitem__` level.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](16).reshape(nm.Shape(4, 4))
            a.set(Slice(1, 3), Slice(1, 3), val=99)
            ```
        """
        var slice_list = List[Slice](capacity=slices.__len__())
        for i in range(slices.__len__()):
            slice_list.append(slices[i])
        self._setitem_list_slices_scalar(slice_list, val)

    def set(
        mut self, *slices: Variant[Slice, Int], val: Scalar[Self.dtype]
    ) raises:
        """Sets elements selected by mixed integer/slice indices to a scalar.

        Integer entries select a single position in the corresponding dimension;
        slice entries select a range. All-integer arguments write one element
        directly. Mixed or slice-only arguments fill every selected position.

        Args:
            slices: Variadic mix of `Slice` and `Int` index entries.
            val: The scalar value to write.

        Raises:
            NumojoError: If more indices are given than the array has
                dimensions.
            NumojoError: If an integer index is out of bounds for its axis.

        Notes:
            Use `arr.set(..., val=scalar)` rather than `arr[...] = scalar`
            — Mojo cannot distinguish the scalar from the NDArray overload at
            the `__setitem__` level.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](16).reshape(nm.Shape(4, 4))
            a.set(1, 2, val=99)                     # single element
            a.set(1, Slice(2, 4), val=0)            # row 1, cols 2-3
            a.set(Slice(1, 3), Slice(2, 4), val=7)  # sub-matrix
            ```
        """
        var n = slices.__len__()
        if n > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Too many indices: received {} but array has only {}"
                        " dimensions."
                    ).format(n, self.ndim),
                    location=(
                        "NDArray.set(*slices: Variant[Slice, Int], val: Scalar)"
                    ),
                )
            )

        var slice_list = List[Slice](capacity=self.ndim)
        var count_int: Int = 0
        var coords = List[Int]()

        for i in range(n):
            if slices[i].isa[Int]():
                var idx = slices[i][Int]
                if idx >= self.shape[i] or idx < -self.shape[i]:
                    raise Error(
                        NumojoError(
                            category="index",
                            message=String(
                                "Integer index {} out of bounds for axis {}"
                                " (size {}). Valid range: [-{}, {})."
                            ).format(
                                idx,
                                i,
                                self.shape[i],
                                self.shape[i],
                                self.shape[i],
                            ),
                            location=(
                                "NDArray.set(*slices: Variant[Slice, Int], val:"
                                " Scalar)"
                            ),
                        )
                    )
                if idx < 0:
                    idx += self.shape[i]
                count_int += 1
                coords.append(idx)
                slice_list.append(Slice(idx, idx + 1, 1))
            else:
                slice_list.append(slices[i][Slice])

        if count_int == self.ndim:
            self.itemset(coords.copy(), val)
            return

        for i in range(n, self.ndim):
            slice_list.append(Slice(0, self.shape[i], 1))

        self._setitem_list_slices_scalar(slice_list, val)

    def __setitem__(
        mut self, index: NDArray[DType.int], val: NDArray[Self.dtype]
    ) raises:
        """Sets the items of the array from an array of indices.

        Args:
            index: The array of indices.
            val: The value to set.

        Examples:

        ```console
        > var X = nm.NDArray[nm.i8](3,random=True)
        > print(X)
        [       32      21      53      ]
        1-D array  Shape: [3]  DType: int8
        > print(X.argsort())
        [       1       0       2       ]
        1-D array  Shape: [3]  DType: index
        > print(X[X.argsort()])
        [       21      32      53      ]
        1-D array  Shape: [3]  DType: int8
        ```.
        """
        if index.ndim != 1:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Advanced index array must be 1D, got {}D. Use a 1D"
                        " index array. For multi-axis indexing, index each axis"
                        " separately."
                    ).format(index.ndim),
                    location=(
                        "NDArray.__setitem__(index: NDArray, val: NDArray)"
                    ),
                )
            )

        var index_c = index.contiguous()

        if self.ndim == 1:
            if val.size == 1:
                var scalar_val = val.item(0)
                for i in range(index_c.size):
                    var raw_idx = Int(index_c._buf[i])
                    if raw_idx < -self.shape[0] or raw_idx >= self.shape[0]:
                        raise Error(
                            NumojoError(
                                category="index",
                                message=String(
                                    "Index out of range at position {}: got"
                                    " {}; valid range is [{}, {})."
                                ).format(
                                    i,
                                    raw_idx,
                                    -self.shape[0],
                                    self.shape[0],
                                ),
                                location=(
                                    "NDArray.__setitem__(index: NDArray, val:"
                                    " NDArray)"
                                ),
                            )
                        )
                    var idx = raw_idx
                    if idx < 0:
                        idx += self.shape[0]
                    self.itemset(idx, scalar_val)
                return

            if val.ndim != 1 or val.size != index_c.size:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "For 1-D indexed assignment, value must have size"
                            " 1 or exactly {} elements; got shape {}."
                        ).format(index_c.size, val.shape),
                        location=(
                            "NDArray.__setitem__(index: NDArray, val: NDArray)"
                        ),
                    )
                )

            var val_c = val.contiguous()
            for i in range(index_c.size):
                var raw_idx = Int(index_c._buf[i])
                if raw_idx < -self.shape[0] or raw_idx >= self.shape[0]:
                    raise Error(
                        NumojoError(
                            category="index",
                            message=String(
                                "Index out of range at position {}: got {};"
                                " valid range is [{}, {})."
                            ).format(i, raw_idx, -self.shape[0], self.shape[0]),
                            location=(
                                "NDArray.__setitem__(index: NDArray, val:"
                                " NDArray)"
                            ),
                        )
                    )
                var idx = raw_idx
                if idx < 0:
                    idx += self.shape[0]
                self.itemset(idx, val_c._buf[i])
            return

        var tail_shape = self.shape.pop(0)
        var per_slice_size = self.size // self.shape[0]
        var val_is_single_slice = val.shape == tail_shape
        var val_is_per_index = (
            val.ndim == self.ndim
            and val.shape[0] == index_c.size
            and val.shape.pop(0) == tail_shape
        )

        if not val_is_single_slice and not val_is_per_index:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Invalid value shape {} for indexed assignment."
                        " Expected either {} (single slice broadcast) or [{},"
                        " ...] with tail shape {}."
                    ).format(val.shape, tail_shape, index_c.size, tail_shape),
                    location=(
                        "NDArray.__setitem__(index: NDArray, val: NDArray)"
                    ),
                )
            )

        # Only materialize a contiguous copy of `val` when we need to slice
        # per-index rows out of it.
        var val_c_for_slices = (
            val.contiguous() if val_is_per_index else val.copy()
        )

        for i in range(index_c.size):
            var idx = Int(index_c._buf[i])
            if idx < -self.shape[0] or idx >= self.shape[0]:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index out of range at position {}: got {}; valid"
                            " range is [{}, {})."
                        ).format(i, idx, -self.shape[0], self.shape[0]),
                        location=(
                            "NDArray.__setitem__(index: NDArray, val: NDArray)"
                        ),
                    )
                )
            if idx < 0:
                idx += self.shape[0]

            if val_is_single_slice:
                self.__setitem__(idx=idx, val=val)
            else:
                var src_offset = val_c_for_slices.offset + i * per_slice_size
                var slice = NDArray[Self.dtype](tail_shape)
                unsafe_memcpy(
                    dest=slice.unsafe_ptr(),
                    src=val_c_for_slices.unsafe_ptr().unsafe_offset(
                        src_offset - val_c_for_slices.offset
                    ),
                    count=per_slice_size,
                )
                self.__setitem__(idx=idx, val=slice)

    def set(
        mut self, mask: NDArray[DType.bool], *, val: NDArray[Self.dtype]
    ) raises:
        """Sets elements where `mask` is `True` from an NDArray value.

        Supported `val` shapes (same three mask cases as the scalar overload):
        - Exact-shape mask: elementwise, size-1 broadcast, or compact 1-D.
        - 1-D mask of length `shape[0]`: single sub-array or per-index array.
        - k-D mask matching `shape[:k]`: single sub-array or per-index array.

        Args:
            mask: Boolean mask array.
            val: The NDArray value(s) to write.

        Raises:
            NumojoError: If the mask shape does not match the leading
                dimensions of the array shape, or is not one of the supported
                mask shapes.
            NumojoError: If the shape of `val` is incompatible with the number
                of selected elements or sub-arrays.

        Notes:
            Use `arr.set(mask, val=values)` rather than `arr[mask] = values`
            — Mojo cannot distinguish the scalar from the NDArray overload at
            the `__setitem__` level.

        Examples:
            ```mojo
            from numojo.prelude import *
            var A = nm.arange[nm.f32](6).reshape(nm.Shape(2, 3))
            var mask = A > Float32(2.0)
            var vals = nm.array[nm.f32]("[10.0, 20.0, 30.0]")
            A.set(mask, val=vals)
            ```
        """
        var mask_c = mask.contiguous()
        var val_c = val.contiguous()

        # CASE 1: exact shape match — elementwise assignment or scalar broadcast.
        if mask.shape == self.shape:
            if val_c.shape == self.shape:
                for i in range(mask_c.size):
                    if mask_c._buf.load[width=1](i):
                        self.itemset(i, val_c._buf.load[width=1](i))
                return

            if val_c.size == 1:
                var scalar_val = val_c._buf.load[width=1](val_c.offset)
                for i in range(mask_c.size):
                    if mask_c._buf.load[width=1](i):
                        self.itemset(i, scalar_val)
                return

            var true_count = 0
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    true_count += 1

            if val_c.ndim == 1 and val_c.size == true_count:
                var j = 0
                for i in range(mask_c.size):
                    if mask_c._buf.load[width=1](i):
                        self.itemset(i, val_c._buf.load[width=1](j))
                        j += 1
                return

            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Invalid value shape {} for boolean mask assignment"
                        " with {} selected elements. Expected value shape {}"
                        " (elementwise), a scalar/size-1 array, or 1-D shape"
                        " [{}]."
                    ).format(val.shape, true_count, self.shape, true_count),
                    location="NDArray.set(mask, val: NDArray)",
                )
            )

        # CASE 2: 1-D mask matching first dimension.
        if mask.ndim == 1 and mask.shape[0] == self.shape[0]:
            var size_per_item = self._trailing_size(1)
            var true_count = 0
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    true_count += 1

            # val must be either a single sub-array (shape self.shape[1:])
            # or (true_count, *self.shape[1:]).
            var tail_shape = self.shape.pop(0)
            var val_is_single = val_c.shape == tail_shape
            var val_is_per_index = (
                val_c.ndim == self.ndim
                and val_c.shape[0] == true_count
                and val_c.shape.pop(0) == tail_shape
            )

            if not val_is_single and not val_is_per_index:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Invalid value shape {} for 1-D mask assignment."
                            " Expected {} (single sub-array) or [{}, ...{}]."
                        ).format(val.shape, tail_shape, true_count, tail_shape),
                        location="NDArray.set(mask, val: NDArray)",
                    )
                )

            var stride0 = Int(self.strides.unsafe_load(0))
            var out_row = 0
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    var src_ptr = val_c.unsafe_ptr().unsafe_offset(
                        out_row * size_per_item if val_is_per_index else 0
                    )
                    self._write_block_into_self(
                        base=self.offset + i * stride0,
                        axis_start=1,
                        src_ptr=src_ptr,
                    )
                    out_row += 1
            return

        # CASE 3: k-D mask (1 < k < self.ndim) matching self.shape[:k].
        if mask.ndim > 1 and mask.ndim < self.ndim:
            var shape_match = True
            for i in range(mask.ndim):
                if mask.shape[i] != self.shape[i]:
                    shape_match = False
                    break
            if not shape_match:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Boolean mask shape {} does not match the leading"
                            " dimensions of array shape {}."
                        ).format(mask.shape, self.shape),
                        location="NDArray.set(mask, val: NDArray)",
                    )
                )

            var k = mask.ndim
            var size_per_item = self._trailing_size(k)

            var true_count = 0
            for i in range(mask_c.size):
                if mask_c._buf.load[width=1](i):
                    true_count += 1

            var tail_shape = NDArrayShape(self.shape[k:])
            var val_is_single = val_c.shape == tail_shape
            var val_is_per_index = (
                val_c.ndim == self.ndim - k + 1
                and val_c.shape[0] == true_count
                and NDArrayShape(val_c.shape[1:]) == tail_shape
            )

            if not val_is_single and not val_is_per_index:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Invalid value shape {} for k-D mask assignment"
                            " ({} selected sub-arrays of shape {})."
                        ).format(val.shape, true_count, tail_shape),
                        location="NDArray.set(mask, val: NDArray)",
                    )
                )

            # Layout-safe write: decode each True flat index into k-D coords
            # via mask shape, compute the leading byte offset using
            # self.strides[:k], then dispatch the trailing block write through
            # `_write_block_into_self`, which respects self.strides[k:] (so it
            # works for C-contig, F-contig, and arbitrary strided views).
            var coords = List[Int](length=k, fill=0)
            var out_row = 0
            for flat in range(mask_c.size):
                if mask_c._buf.load[width=1](flat):
                    var rem = flat
                    for d in range(k - 1, -1, -1):
                        var dim = Int(self.shape.unsafe_load(d))
                        coords[d] = rem % dim
                        rem //= dim
                    var lead = self.offset
                    for d in range(k):
                        lead += coords[d] * Int(self.strides.unsafe_load(d))
                    var src_ptr = val_c.unsafe_ptr().unsafe_offset(
                        out_row * size_per_item if val_is_per_index else 0
                    )
                    self._write_block_into_self(
                        base=lead, axis_start=k, src_ptr=src_ptr
                    )
                    out_row += 1
            return

        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "Boolean mask shape {} is not compatible with array shape"
                    " {}. Supported: (1) exact shape match, (2) 1-D mask"
                    " matching first dimension, (3) k-D mask matching first k"
                    " dimensions (1 < k < ndim)."
                ).format(mask.shape, self.shape),
                location="NDArray.set(mask, val: NDArray)",
            )
        )

    def itemset(mut self, index: Int, item: Scalar[Self.dtype]) raises:
        """Sets the scalar at the given coordinate.

        Args:
            index: The coordinates of the item. It is the index of the
                i-th item of the whole array.
            item: The scalar to be set.

        Raises:
            NumojoError: If the index is out of bound.
            NumojoError: If the length of index does not match the number of
                dimensions.

        Examples:

        ```
        import numojo as nm
        def main() raises:
            var A = nm.zeros[nm.i16](3, 3)
            print(A)
            A.itemset(5, 256)
            print(A)
        ```
        ```console
        [[      0       0       0       ]
        [      0       0       0       ]
        [      0       0       0       ]]
        2-D array  Shape: [3, 3]  DType: int16
        [[      0       0       0       ]
        [      0       0       256     ]
        [      0       0       0       ]]
        2-D array  Shape: [3, 3]  DType: int16
        ```.
        """
        var norm_idx = self.normalize(index, self.size)
        if norm_idx < self.size:
            if self.is_f_contiguous():
                # column-major should be converted to row-major
                # The following code can be taken out as a function that
                # convert any index to coordinates according to the order
                var c_stride = NDArrayStrides(shape=self.shape)
                var c_coordinates = List[Int]()
                for i in range(c_stride.ndim):
                    var coordinate = norm_idx // c_stride[i]
                    norm_idx = norm_idx - c_stride[i] * coordinate
                    c_coordinates.append(coordinate)
                self._buf.store[width=1](
                    self.offset
                    + IndexMethods.get_1d_index(c_coordinates, self.strides),
                    item,
                )
            else:
                self._buf.store[width=1](self.offset + norm_idx, item)
        else:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index {} is out of bounds for array of size {}. Use an"
                        " index in [0, {})."
                    ).format(index, self.size, self.size),
                    location="NDArray.itemset(index: Int, item: Scalar[dtype])",
                )
            )

    def itemset(
        mut self, var indices: List[Int], item: Scalar[Self.dtype]
    ) raises:
        """Sets the scalar at the given coordinates.

        Args:
            indices: The coordinates of the item.
            item: The scalar to be set.

        Raises:
            NumojoError: If the index is out of bound.
            NumojoError: If the length of index does not match the number of
                dimensions.

        Notes:
            This overload accepts a `List[Int]` of coordinates.

        Examples:

        ```
        import numojo as nm
        def main() raises:
            var A = nm.zeros[nm.i16](3, 3)
            print(A)
            A.itemset(List(1,1), 1024)
            print(A)
        ```
        ```console
        [[      0       0       0       ]
        [      0       0       0       ]
        [      0       0       0       ]]
        2-D array  Shape: [3, 3]  DType: int16
        [[      0       0       0       ]
        [      0       1024    0       ]
        [      0       0       0       ]]
        2-D array  Shape: [3, 3]  DType: int16
        ```.
        """
        if len(indices) != self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Invalid index length: expected {} but got {}. Pass"
                        " exactly {} indices (one per dimension)."
                    ).format(self.ndim, indices.__len__(), self.ndim),
                    location=(
                        "NDArray.itemset(index: List[Int], item: Scalar[dtype])"
                    ),
                )
            )
        for i in range(len(indices)):
            var norm_idx = self.normalize(indices[i], self.shape[i])
            if norm_idx >= self.shape[i]:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index out of range at dim {}: got {}; valid"
                            " range is (-{}..{})."
                        ).format(i, indices[i], self.shape[i], self.shape[i]),
                        location=(
                            "NDArray.itemset(index: List[Int], item:"
                            " Scalar[dtype])"
                        ),
                    )
                )
            indices[i] = norm_idx
        self._buf.store[width=1](
            self.offset + IndexMethods.get_1d_index(indices, self.strides),
            item,
        )

    def unsafe_store[
        width: Int = 1
    ](mut self, index: Int, val: SIMD[Self.dtype, width]):
        """Unsafely stores a SIMD element to the i-th item of the underlying
        buffer.

        `A.unsafe_store(i, a)` is equivalent to `A._buf.ptr.store(i, a)`. It
        does not perform boundary check and is faster than `store`.

        Parameters:
            width: The SIMD width of the stored element.

        Args:
            index: The index of the item.
            val: The value to store.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](8)
                a.unsafe_store[width=4](2, SIMD[nm.f32, 4](10, 11, 12, 13))
                print(a)
            ```
            Output:
            ```
            [0.0000 1.0000 10.0000 11.0000 12.0000 13.0000 6.0000 7.0000]
            1D-array  Shape: (8)  Strides: (1)  DType: f32  order: C  own data: True
            ```
        """

        self._buf.store[width=width](self.offset + index, val)

    def store(mut self, var index: Int, val: Scalar[Self.dtype]) raises:
        """Safely stores a scalar to the i-th item of the underlying buffer.

        `A.store(i, a)` differs from `A._buf.ptr[i] = a` due to boundary check.

        Args:
            index: The index of the item.
            val: The value to store.

        Raises:
            NumojoError: If the index is out of boundary.

        Examples:
            Sets the item of index 4 of the array's data buffer to 100. It does not check against C-order or F-order.
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6)
                a.store(4, Float32(100.0))
                print(a.item(4))
            ```
            Output:
            ```
            100.0
            ```
        """

        if index < 0:
            index += self.size

        if (index >= self.size) or (index < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index out of range: got {}; valid range is [0, {})."
                        " Clamp or validate the index against the array size"
                        " ({})."
                    ).format(index, self.size, self.size),
                    location="NDArray.store(index: Int, val: Scalar[dtype])",
                )
            )

        self.unsafe_set(index, val)

    def store[
        width: Int = 1
    ](mut self, index: Int, val: SIMD[Self.dtype, width]) raises:
        """Safely stores a SIMD element of size `width` at `index` of the
        underlying buffer.

        To bypass boundary checks, use `self._buf.ptr.store` directly.

        Parameters:
            width: The SIMD width of the stored element.

        Args:
            index: The index of the item.
            val: The value to store.

        Raises:
            NumojoError: If the index is out of boundary.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](8)
                a.store[width=4](2, SIMD[nm.f32, 4](10, 11, 12, 13))
                print(a)
            ```
            Output:
            ```
            [0.0000 1.0000 10.0000 11.0000 12.0000 13.0000 6.0000 7.0000]
            1D-array  Shape: (8)  Strides: (1)  DType: f32  order: C  own data: True
            ```
        """

        if (index < 0) or (index >= self.size):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Index out of range: got {}; valid range is [0, {})."
                        " Clamp or validate the index against the array size"
                        " ({})."
                    ).format(index, self.size, self.size),
                    location=(
                        "NDArray.store[width: Int](index: Int, val: SIMD[dtype,"
                        " width])"
                    ),
                )
            )

        self._buf.store[width=width](self.offset + index, val)

    def store[
        width: Int = 1
    ](mut self, *indices: Int, val: SIMD[Self.dtype, width]) raises:
        """Safely stores a SIMD element of size `width` at given variadic
        indices of the underlying buffer.

        To bypass boundary checks, use `self._buf.ptr.store` directly.

        Parameters:
            width: The SIMD width of the stored element.

        Args:
            indices: The variadic indices.
            val: The value to store.

        Raises:
            NumojoError: If the index is out of boundary.

        Examples:

        ```console
        >>> import numojo
        >>> var A = numojo.random.rand[numojo.i16](2, 2, 2)
        >>> A.store(0, 1, 1, val=100)
        ```.
        """

        if len(indices) != self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Invalid number of indices: expected {} but got {}."
                        " Pass exactly {} indices (one per dimension)."
                    ).format(self.ndim, len(indices), self.ndim),
                    location=(
                        "NDArray.store[width: Int](*indices: Int, val:"
                        " SIMD[dtype, width])"
                    ),
                )
            )

        for i in range(self.ndim):
            if (indices[i] < 0) or (indices[i] >= self.shape[i]):
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Invalid index at dimension {}: index {} is out of"
                            " bounds [0, {}). Clamp or validate indices against"
                            " the dimension size ({})."
                        ).format(i, indices[i], self.shape[i], self.shape[i]),
                        location=(
                            "NDArray.store[width: Int](*indices: Int, val:"
                            " SIMD[dtype, width])"
                        ),
                    )
                )

        var idx: Int = IndexMethods.get_1d_index(indices, self.strides)
        self._buf.store[width=width](self.offset + idx, val)

    # ===----------------------------------------------------------------------=== #
    # Operator dunders
    # ===----------------------------------------------------------------------=== #

    # TODO: We should make a version that checks nonzero/not_nan.
    def __bool__(self) raises -> Bool:
        """Returns `True` if all elements are truthy.

        Raises:
            NumojoError: If the array is not 0-D or length-1.

        Examples:

        ```console
        >>> import numojo
        >>> var A = numojo.random.rand[numojo.i16](2, 2, 2)
        >>> print(bool(A))
        ```.
        """
        if (self.size == 1) or (self.ndim == 0):
            return Bool(self.unsafe_get(0))

        else:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "\nError in `numojo.NDArray.__bool__(self)`: Only 0-D"
                        " arrays (numojo scalar) or length-1 arrays can be"
                        " converted to Bool.The truth value of an array with"
                        " more than one element is ambiguous. Use a.any() or"
                        " a.all()."
                    ),
                    location="NDArray.__bool__",
                )
            )

    def __int__(self) raises -> Int:
        """
        Gets `Int` representation of the array.

        Only 0-D arrays or length-1 arrays can be converted to scalars.

        Returns:
            Int representation of the array.

        Raises:
            NumojoError: If the array is not 0-D or length-1.

        Examples:

        ```console
        > var A = NDArray[dtype](6, random=True)
        > print(Int(A))

        Unhandled exception caught during execution: Only 0-D arrays or length-1 arrays can be converted to scalars
        mojo: error: execution exited with a non-zero result: 1

        > var B = NDArray[dtype](1, 1, random=True)
        > print(Int(B))
        14
        ```.
        """
        if (self.size == 1) or (self.ndim == 0):
            return Int(self.unsafe_get(0))
        else:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "\nError in `numojo.NDArray.__int__(self)`: "
                        "Only 0-D arrays (numojo scalar) or length-1 arrays "
                        "can be converted to scalars."
                    ),
                    location="NDArray.__int__",
                )
            )

    def __float__(self) raises -> Float64:
        """
        Gets `Float64` representation of the array.

        Only 0-D arrays or length-1 arrays can be converted to scalars.

        Returns:
            Float representation of the array.

        Raises:
            NumojoError: If the array is not 0-D or length-1.
        """
        if (self.size == 1) or (self.ndim == 0):
            return Float64(self.unsafe_get(0))
        else:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "\nError in `numojo.NDArray.__float__(self)`: "
                        "Only 0-D arrays (numojo scalar) or length-1 arrays "
                        "can be converted to scalars."
                    ),
                    location="NDArray.__float__",
                )
            )

    def __pos__(self) raises -> Self:
        """Returns a positive copy of the array.

        Does not accept boolean type arrays.
        """
        if self.dtype == DType.bool:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "ndarray:NDArrray:__pos__: pos does not accept bool"
                        " type arrays."
                    ),
                    location="NDArray.__pos__",
                )
            )
        return self.copy()

    def __neg__(self) raises -> Self:
        """Returns a negated copy of the array.

        For boolean arrays, use `__invert__` (`~`).
        """
        if self.dtype == DType.bool:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "ndarray:NDArrray:__pos__: pos does not accept bool"
                        " type arrays."
                    ),
                    location="NDArray.__neg__",
                )
            )
        return self * Scalar[Self.dtype](-1.0)

    @always_inline("nodebug")
    def __eq__(self, other: Self) raises -> NDArray[DType.bool]:
        """Computes itemwise equality.

        Args:
            other: The other array to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __eq__(self, other: SIMD[Self.dtype, 1]) raises -> NDArray[DType.bool]:
        """Computes itemwise equality with a scalar.

        Args:
            other: The other SIMD value to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __ne__(self, other: SIMD[Self.dtype, 1]) raises -> NDArray[DType.bool]:
        """Computes itemwise inequality with a scalar.

        Args:
            other: The other SIMD value to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.not_equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __ne__(self, other: NDArray[Self.dtype]) raises -> NDArray[DType.bool]:
        """Computes itemwise inequality with an array.

        Args:
            other: The other array to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.not_equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __lt__(self, other: SIMD[Self.dtype, 1]) raises -> NDArray[DType.bool]:
        """Computes itemwise less-than with a scalar.

        Args:
            other: The other SIMD value to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.less[Self.dtype](self, other)

    @always_inline("nodebug")
    def __lt__(self, other: NDArray[Self.dtype]) raises -> NDArray[DType.bool]:
        """Computes itemwise less-than with an array.

        Args:
            other: The other array to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.less[Self.dtype](self, other)

    @always_inline("nodebug")
    def __le__(self, other: SIMD[Self.dtype, 1]) raises -> NDArray[DType.bool]:
        """Computes itemwise less-than-or-equal-to with a scalar.

        Args:
            other: The other SIMD value to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.less_equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __le__(self, other: NDArray[Self.dtype]) raises -> NDArray[DType.bool]:
        """Computes itemwise less-than-or-equal-to with an array.

        Args:
            other: The other array to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.less_equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __gt__(self, other: SIMD[Self.dtype, 1]) raises -> NDArray[DType.bool]:
        """Computes itemwise greater-than with a scalar.

        Args:
            other: The other SIMD value to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.greater[Self.dtype](self, other)

    @always_inline("nodebug")
    def __gt__(self, other: NDArray[Self.dtype]) raises -> NDArray[DType.bool]:
        """Computes itemwise greater-than with an array.

        Args:
            other: The other array to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.greater[Self.dtype](self, other)

    @always_inline("nodebug")
    def __ge__(self, other: SIMD[Self.dtype, 1]) raises -> NDArray[DType.bool]:
        """Computes itemwise greater-than-or-equal-to with a scalar.

        Args:
            other: The other SIMD value to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.greater_equal[Self.dtype](self, other)

    @always_inline("nodebug")
    def __ge__(self, other: NDArray[Self.dtype]) raises -> NDArray[DType.bool]:
        """Computes itemwise greater-than-or-equal-to with an array.

        Args:
            other: The other array to compare with.

        Returns:
            An array of boolean values.
        """
        return comparison.greater_equal[Self.dtype](self, other)

    # ===----------------------------------------------------------------------=== #
    # ARITHMETIC OPERATORS
    # ===----------------------------------------------------------------------=== #
    def __add__(self, other: Scalar[Self.dtype]) raises -> Self:
        """
        Enables `array + scalar`.
        """
        return math.add[Self.dtype](self, other)

    def __add__(self, other: Self) raises -> Self:
        """
        Enables `array + array`.
        """
        return math.add[Self.dtype](self, other)

    def __radd__(mut self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `scalar + array`.
        """
        return math.add[Self.dtype](self, other)

    # ===----------------------------------------------------------------------=== #
    # In-place helper methods (view-safe)
    # ===----------------------------------------------------------------------=== #

    def _inplace_scalar_op[
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](mut self, other: SIMD[Self.dtype, 1]):
        """Apply a binary SIMD operation in-place: self[i] = func(self[i], s).

        This method is view-safe: it writes directly into the underlying
        buffer at the correct offset and strides, so views of a parent
        array are modified in-place.

        Parameters:
            func: The SIMD-compatible binary function to apply element-wise.

        Args:
            other: The scalar operand.
        """

        if self.is_c_contiguous():

            def vec_op[w: Int](i: Int) {mut self, imm other}:
                self._buf.store[width=w](
                    self.offset + i,
                    func[Self.dtype, w](
                        self._buf.load[width=w](self.offset + i),
                        SIMD[Self.dtype, w](other),
                    ),
                )

            vectorize[self.width](self.size, vec_op)
        else:
            for i in range(self.size):
                var remainder = i
                var idx = self.offset
                for dim in range(self.ndim - 1, -1, -1):
                    var dim_size = Int(self.shape.unsafe_load(dim))
                    var coord = remainder % dim_size
                    remainder //= dim_size
                    idx += coord * Int(self.strides.unsafe_load(dim))
                self._buf[idx] = func[Self.dtype, 1](self._buf[idx], other)

    def _inplace_array_op[
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](mut self, other: Self) raises:
        """Apply a binary SIMD operation in-place: self[i] = func(self[i], o[i]).

        This method is view-safe: it writes directly into the underlying
        buffer at the correct offset and strides, so views of a parent
        array are modified in-place.

        Parameters:
            func: The SIMD-compatible binary function to apply element-wise.

        Args:
            other: The array operand. Must have the same size as self.

        Raises:
            NumojoError: If the arrays do not have the same size.
        """

        if self.size != other.size:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Size mismatch in in-place operation: self has {}"
                        " elements, other has {} elements."
                    ).format(self.size, other.size),
                    location="NDArray._apply_inplace_binop",
                )
            )

        var other_c = other.contiguous()

        if self.is_c_contiguous():

            def vec_op[w: Int](i: Int) {mut self, imm other_c}:
                self._buf.store[width=w](
                    self.offset + i,
                    func[Self.dtype, w](
                        self._buf.load[width=w](self.offset + i),
                        other_c._buf.load[width=w](i),
                    ),
                )

            vectorize[self.width](self.size, vec_op)
        else:
            for i in range(self.size):
                var remainder = i
                var idx = self.offset
                for dim in range(self.ndim - 1, -1, -1):
                    var dim_size = Int(self.shape.unsafe_load(dim))
                    var coord = remainder % dim_size
                    remainder //= dim_size
                    idx += coord * Int(self.strides.unsafe_load(dim))
                self._buf[idx] = func[Self.dtype, 1](
                    self._buf[idx],
                    other_c._buf[i],
                )

    # ===----------------------------------------------------------------------=== #
    # In-place arithmetic operators
    # ===----------------------------------------------------------------------=== #

    def __iadd__(mut self, other: SIMD[Self.dtype, 1]) raises:
        """Enables `array += scalar`. View-safe: modifies buffer in-place."""

        def add_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a + b

        self._inplace_scalar_op[add_kernel](other)

    def __iadd__(mut self, other: Self) raises:
        """Enables `array += array`. View-safe: modifies buffer in-place."""

        def add_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a + b

        self._inplace_array_op[add_kernel](other)

    def __sub__(self, other: Scalar[Self.dtype]) raises -> Self:
        """
        Enables `array - scalar`.
        """
        return math.sub[Self.dtype](self, other)

    def __sub__(self, other: Self) raises -> Self:
        """
        Enables `array - array`.
        """
        return math.sub[Self.dtype](self, other)

    def __rsub__(mut self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `scalar - array`.
        """
        return math.sub[Self.dtype](other, self)

    def __isub__(mut self, other: SIMD[Self.dtype, 1]) raises:
        """Enables `array -= scalar`. View-safe: modifies buffer in-place."""

        def sub_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a - b

        self._inplace_scalar_op[sub_kernel](other)

    def __isub__(mut self, other: Self) raises:
        """Enables `array -= array`. View-safe: modifies buffer in-place."""

        def sub_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a - b

        self._inplace_array_op[sub_kernel](other)

    def __matmul__(self, other: Self) raises -> Self:
        return linalg.matmul(self, other)

    def __mul__(self, other: Scalar[Self.dtype]) raises -> Self:
        """
        Enables `array * scalar`.
        """
        return math.mul[Self.dtype](self, other)

    def __mul__(self, other: Self) raises -> Self:
        """
        Enables `array * array`.
        """
        return math.mul[Self.dtype](self, other)

    def __rmul__(self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `scalar * array`.
        """
        return math.mul[Self.dtype](self, other)

    def __imul__(mut self, other: SIMD[Self.dtype, 1]) raises:
        """Enables `array *= scalar`. View-safe: modifies buffer in-place."""

        def mul_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a * b

        self._inplace_scalar_op[mul_kernel](other)

    def __imul__(mut self, other: Self) raises:
        """Enables `array *= array`. View-safe: modifies buffer in-place."""

        def mul_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a * b

        self._inplace_array_op[mul_kernel](other)

    def __abs__(self) -> Self:
        return abs(self)

    def __invert__(
        self,
    ) raises -> Self where Self.dtype.is_integral() or Self.dtype == DType.bool:
        """Computes element-wise bitwise inversion.

        Only works for boolean and integral types.
        """
        return bitwise.invert[Self.dtype](self)

    def __pow__(self, p: Int) raises -> Self:
        return self._elementwise_pow(p)

    # Shouldn't this be inplace?
    def __pow__(self, rhs: Scalar[Self.dtype]) raises -> Self:
        """Computes element-wise power of items."""
        var src = self.contiguous()
        var result: Self = Self(shape=self.shape, order="C")
        for i in range(src.size):
            result._buf[i] = src._buf[i].__pow__(rhs)
        return result^

    def __pow__(self, p: Self) raises -> Self:
        if self.size != p.size:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "\nError in `numojo.NDArray.__pow__(self, p)`: "
                        "Both arrays must have same number of elements! "
                        "Self array has {} elements. "
                        "Other array has {} elements."
                    ).format(self.size, p.size),
                    location="NDArray.__pow__",
                )
            )

        var src = self.contiguous()
        var p_c = p.contiguous()
        var result = NDArray[Self.dtype](self.shape)

        def vectorized_pow[
            simd_width: Int
        ](index: Int) {mut result, imm src, imm p_c}:
            result._buf.store[width=simd_width](
                index,
                src._buf.load[width=simd_width](index)
                ** p_c._buf.load[width=simd_width](index),
            )

        vectorize[self.width](self.size, vectorized_pow)
        return result^

    def __ipow__(mut self, p: Int) raises:
        """Enables `array **= int`. View-safe: modifies buffer in-place."""
        if self.is_c_contiguous():

            def vec_pow[w: Int](i: Int) {mut self, imm p}:
                self._buf.store[width=w](
                    self.offset + i,
                    builtin_math.pow(
                        self._buf.load[width=w](self.offset + i), p
                    ),
                )

            vectorize[self.width](self.size, vec_pow)
        else:
            for i in range(self.size):
                var remainder = i
                var idx = self.offset
                for dim in range(self.ndim - 1, -1, -1):
                    var dim_size = Int(self.shape.unsafe_load(dim))
                    var coord = remainder % dim_size
                    remainder //= dim_size
                    idx += coord * Int(self.strides.unsafe_load(dim))
                self._buf[idx] = builtin_math.pow(self._buf[idx], p)

    def _elementwise_pow(self, p: Int) raises -> Self:
        var src = self.contiguous()

        def array_scalar_vectorize[
            simd_width: Int
        ](index: Int) {mut src, imm p} -> None:
            src._buf.store[width=simd_width](
                index,
                builtin_math.pow(src._buf.load[width=simd_width](index), p),
            )

        vectorize[self.width](self.size, array_scalar_vectorize)
        return src^

    def __truediv__(self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `array / scalar`.
        """
        return math.div[Self.dtype](self, other)

    def __truediv__(self, other: Self) raises -> Self:
        """
        Enables `array / array`.
        """
        return math.div[Self.dtype](self, other)

    def __itruediv__(mut self, s: SIMD[Self.dtype, 1]) raises:
        """Enables `array /= scalar`. View-safe: modifies buffer in-place."""

        def div_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a / b

        self._inplace_scalar_op[div_kernel](s)

    def __itruediv__(mut self, other: Self) raises:
        """Enables `array /= array`. View-safe: modifies buffer in-place."""

        def div_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a / b

        self._inplace_array_op[div_kernel](other)

    def __rtruediv__(self, s: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `scalar / array`.
        """
        return math.div[Self.dtype](s, self)

    def __floordiv__(self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `array // scalar`.
        """
        return math.floor_div[Self.dtype](self, other)

    def __floordiv__(self, other: Self) raises -> Self:
        """
        Enables `array // array`.
        """
        return math.floor_div[Self.dtype](self, other)

    def __ifloordiv__(mut self, s: SIMD[Self.dtype, 1]) raises:
        """Enables `array //= scalar`. View-safe: modifies buffer in-place."""

        def floor_div_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a.__floordiv__(b)

        self._inplace_scalar_op[floor_div_kernel](s)

    def __ifloordiv__(mut self, other: Self) raises:
        """Enables `array //= array`. View-safe: modifies buffer in-place."""

        def floor_div_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a.__floordiv__(b)

        self._inplace_array_op[floor_div_kernel](other)

    def __rfloordiv__(self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `scalar // array`.
        """
        return math.floor_div[Self.dtype](other, self)

    def __mod__(mut self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `array % scalar`.
        """
        return math.mod[Self.dtype](self, other)

    def __mod__(mut self, other: NDArray[Self.dtype]) raises -> Self:
        """
        Enables `array % array`.
        """
        return math.mod[Self.dtype](self, other)

    def __imod__(mut self, other: SIMD[Self.dtype, 1]) raises:
        """Enables `array %= scalar`. View-safe: modifies buffer in-place."""

        def mod_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a % b

        self._inplace_scalar_op[mod_kernel](other)

    def __imod__(mut self, other: NDArray[Self.dtype]) raises:
        """Enables `array %= array`. View-safe: modifies buffer in-place."""

        def mod_kernel[
            type: DType, simd_w: Int
        ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w]:
            return a % b

        self._inplace_array_op[mod_kernel](other)

    def __rmod__(mut self, other: SIMD[Self.dtype, 1]) raises -> Self:
        """
        Enables `scalar % array`.
        """
        return math.mod[Self.dtype](other, self)

    # ===----------------------------------------------------------------------=== #
    # IO dunders and relevant methods
    # Trait implementations
    # ===----------------------------------------------------------------------=== #
    def __str__(self) -> String:
        """Returns the string representation of the array.

        Enables `String(array)`.

        Returns:
            A string representation of the array.
        """
        var res: String
        try:
            res = self._array_to_string(0, 0)
        except e:
            res = String("Cannot convert array to string.\n") + String(e)

        return res

    def write_to[W: Writer](self, mut writer: W):
        """Writes the array to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the array to.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](4).reshape(nm.Shape(2, 2))
                var s = String()
                a.write_to(s)
                print(s)
            ```
            Output:
            ```
            [[0.0000 1.0000]
            [2.0000 3.0000]]
            2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: f32  order: C  own data: True
            ```
        """
        if self.ndim == 0:
            # For 0-D array (numojo scalar), we can directly write the value
            writer.write(
                String(self.unsafe_get(0))
                + String(
                    "  (0darray["
                    + _concise_dtype_str(self.dtype)
                    + "], use `[]` or `.item()` to unpack)"
                )
            )
        else:
            try:
                var order: String
                if self.is_c_contiguous():
                    order = "C"
                elif self.is_f_contiguous():
                    order = "F"
                else:
                    order = "non-contiguous"
                writer.write(
                    self._array_to_string(0, 0)
                    + "\n"
                    + String(self.ndim)
                    + "D-array  Shape: "
                    + self.shape.__str__()
                    + "  Strides: "
                    + self.strides.__str__()
                    + "  DType: "
                    + _concise_dtype_str(self.dtype)
                    + "  order: "
                    + order
                    + "  own data: "
                    + String(self.flags.OWNDATA)
                )
            except e:
                writer.write("Cannot convert array to string.\n" + String(e))

    def __repr__(self) -> String:
        """Computes the "official" string representation of the NDArray.

        You can construct the array using this representation.

        Returns:
            A string representation of the array.

        Examples:

        ```console
        >>>import numojo as nm
        >>>var b = nm.arange[nm.f32](20).reshape(Shape(4, 5))
        >>>print(repr(b))
        numojo.array[f32](
        '''
        [[0.0, 1.0, 2.0, 3.0, 4.0]
        [5.0, 6.0, 7.0, 8.0, 9.0]
        [10.0, 11.0, 12.0, 13.0, 14.0]
        [15.0, 16.0, 17.0, 18.0, 19.0]]
        '''
        )
        ```.
        """
        var result: String

        try:
            result = (
                String("numojo.array[")
                + _concise_dtype_str(self.dtype)
                + String('](\n"""\n')
                + self._array_to_string(0, 0)
                + '\n"""\n)'
            )
        except e:
            result = "Cannot convert array to string.\n" + String(e)

        return result

    def write_repr_to[W: Writer](self, mut writer: W):
        """Write the string representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer that receives the representation.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](4).reshape(nm.Shape(2, 2))
                var s = String()
                a.write_repr_to(s)
                print(s.split("\n")[0])
            ```
            Output:
            ```
            numojo.array[f32](
            ```
        """
        # TODO: Deprecate `__repr__` and move its body and docs directly into
        # this method.
        writer.write(self.__repr__())

    # ===----------------------------------------------------------------------=== #
    # Trait dunders and iterator dunders
    # ===----------------------------------------------------------------------=== #

    def __len__(self) -> Int:
        """Returns the length of the 0-th dimension."""
        return Int(self.shape.unsafe_load(0))

    def __iter__(
        self,
    ) raises -> _NDArrayIter[origin_of(self), Self.dtype]:
        """Iterates over elements of the NDArray and returns sub-arrays as
        views.

        Returns:
            An iterator of NDArray elements.

        Examples:

        ```
        >>> var a = nm.random.arange[nm.i8](2, 3, 4).reshape(nm.Shape(2, 3, 4))
        >>> for i in a:
        ...     print(i)
        [[      0       1       2       3       ]
        [      4       5       6       7       ]
        [      8       9       10      11      ]]
        2-D array  Shape: [3, 4]  DType: int8  C-cont: True  F-cont: False  own data: False
        [[      12      13      14      15      ]
        [      16      17      18      19      ]
        [      20      21      22      23      ]]
        2-D array  Shape: [3, 4]  DType: int8  C-cont: True  F-cont: False  own data: False
        ```.
        """

        return _NDArrayIter[origin_of(self), Self.dtype](
            Pointer(to=self),
            dimension=0,
        )

    def __reversed__(
        self,
    ) raises -> _NDArrayIter[origin_of(self), Self.dtype, forward=False]:
        """Iterates backwards over elements of the NDArray, returning copied
        values.

        Returns:
            A reversed iterator of NDArray elements.
        """

        return _NDArrayIter[origin_of(self), Self.dtype, forward=False](
            Pointer(to=self),
            dimension=0,
        )

    # ===----------------------------------------------------------------------=== #
    # Internal layout-aware block I/O helpers used by boolean-mask getter/setter
    # paths. These respect `self.strides` so they work for C-contig, F-contig,
    # and arbitrary strided views.
    # ===----------------------------------------------------------------------=== #

    def _trailing_is_contig(self, axis_start: Int) -> Bool:
        """Returns True iff dims [axis_start, ndim) form a contiguous block in
        self._buf (i.e. the trailing strides match a dense C-order layout)."""
        var expected = 1
        for d in range(self.ndim - 1, axis_start - 1, -1):
            var s = Int(self.shape.unsafe_load(d))
            if s > 1:
                if Int(self.strides.unsafe_load(d)) != expected:
                    return False
                expected *= s
        return True

    def _trailing_size(self, axis_start: Int) -> Int:
        var n = 1
        for d in range(axis_start, self.ndim):
            n *= Int(self.shape.unsafe_load(d))
        return n

    def _write_block_into_self[
        src_mutable: Bool,
        //,
        src_origin: Origin[mut=src_mutable],
    ](
        mut self,
        base: Int,
        axis_start: Int,
        src_ptr: Pointer[Scalar[Self.dtype], src_origin],
    ) raises:
        """Writes a C-contiguous source block of `prod(shape[axis_start:])`
        elements into self at offset `base`, following `self.strides[axis_start:]`.
        """
        var n_trail = self.ndim - axis_start
        if n_trail <= 0:
            self._buf.store[width=1](base, src_ptr.unsafe_load[width=1](0))
            return
        var size_per_item = self._trailing_size(axis_start)
        if self._trailing_is_contig(axis_start):
            unsafe_memcpy(
                dest=self.unsafe_ptr().unsafe_offset(base - self.offset),
                src=src_ptr,
                count=size_per_item,
            )
            return
        var tcoords = List[Int](length=n_trail, fill=0)
        var j = 0
        while True:
            var off = base
            for d in range(n_trail):
                off += tcoords[d] * Int(
                    self.strides.unsafe_load(axis_start + d)
                )
            self._buf.store[width=1](off, src_ptr.unsafe_load[width=1](j))
            j += 1
            var d = n_trail - 1
            while d >= 0:
                tcoords[d] += 1
                if tcoords[d] < Int(self.shape.unsafe_load(axis_start + d)):
                    break
                tcoords[d] = 0
                d -= 1
            if d < 0:
                break

    def _fill_block_in_self(
        mut self,
        base: Int,
        axis_start: Int,
        value: Scalar[Self.dtype],
    ) raises:
        """Fills `prod(shape[axis_start:])` elements of self starting at offset
        `base` with `value`, following `self.strides[axis_start:]`."""
        var n_trail = self.ndim - axis_start
        if n_trail <= 0:
            self._buf.store[width=1](base, value)
            return
        var tcoords = List[Int](length=n_trail, fill=0)
        while True:
            var off = base
            for d in range(n_trail):
                off += tcoords[d] * Int(
                    self.strides.unsafe_load(axis_start + d)
                )
            self._buf.store[width=1](off, value)
            var d = n_trail - 1
            while d >= 0:
                tcoords[d] += 1
                if tcoords[d] < Int(self.shape.unsafe_load(axis_start + d)):
                    break
                tcoords[d] = 0
                d -= 1
            if d < 0:
                break

    def _read_block_from_self[
        dst_origin: Origin[mut=True],
        //,
    ](
        self,
        base: Int,
        axis_start: Int,
        dst_ptr: Pointer[Scalar[Self.dtype], dst_origin],
    ) raises:
        """Reads `prod(shape[axis_start:])` elements from self starting at
        offset `base` (following `self.strides[axis_start:]`) into the
        C-contiguous destination block `dst_ptr`."""
        var n_trail = self.ndim - axis_start
        if n_trail <= 0:
            dst_ptr.unsafe_store(0, self._buf.load[width=1](base))
            return
        var size_per_item = self._trailing_size(axis_start)
        if self._trailing_is_contig(axis_start):
            unsafe_memcpy(
                dest=dst_ptr,
                src=self.unsafe_ptr().unsafe_offset(base - self.offset),
                count=size_per_item,
            )
            return
        var tcoords = List[Int](length=n_trail, fill=0)
        var j = 0
        while True:
            var off = base
            for d in range(n_trail):
                off += tcoords[d] * Int(
                    self.strides.unsafe_load(axis_start + d)
                )
            dst_ptr.unsafe_store(j, self._buf.load[width=1](off))
            j += 1
            var d = n_trail - 1
            while d >= 0:
                tcoords[d] += 1
                if tcoords[d] < Int(self.shape.unsafe_load(axis_start + d)):
                    break
                tcoords[d] = 0
                d -= 1
            if d < 0:
                break

    def _array_to_string(
        self,
        dimension: Int,
        offset: Int,
        var summarize: Bool = False,
    ) raises -> String:
        """Converts the array to a string.

        Args:
            dimension: The current dimension.
            offset: The data offset for this view.
            summarize: An internal flag indicating summarization already chosen.
        """
        var options: PrintOptions = self.print_options
        var separator = options.separator
        var padding = options.padding
        var edge_items = options.edge_items

        if dimension == 0 and (not summarize) and self.size > options.threshold:
            summarize = True

        # Last dimension: print actual values
        if dimension == self.ndim - 1:
            var n_items = self.shape[dimension]
            var edge = edge_items
            if edge * 2 >= n_items:
                edge = n_items

            var out: String = String("[") + padding
            if (not summarize) or (n_items == edge):
                for i in range(n_items):
                    var value = self.unsafe_load[width=1](
                        offset + i * self.strides[dimension]
                    )
                    out += format_value(value, options)
                    if i < n_items - 1:
                        out += separator
                out += padding + "]"
            else:
                for i in range(edge):
                    var value = self.unsafe_load[width=1](
                        offset + i * self.strides[dimension]
                    )
                    out += format_value(value, options)
                    if i < edge - 1:
                        out += separator
                out += separator + String("...") + separator
                for i in range(n_items - edge, n_items):
                    var value = self.unsafe_load[width=1](
                        offset + i * self.strides[dimension]
                    )
                    out += format_value(value, options)
                    if i < n_items - 1:
                        out += separator
                out += padding + "]"

            if out.byte_length() > options.line_width:
                var wrapped: String = String("")
                var line_len: Int = 0
                for c in out.codepoint_slices():
                    if c == String("\n"):
                        wrapped += c
                        line_len = 0
                    else:
                        if line_len >= options.line_width and c != String(" "):
                            wrapped += "\n"
                            line_len = 0
                        wrapped += c
                        line_len += 1
                out = wrapped
            return out

        # Higher dimensions: recursive brackets
        var n_items_outer = self.shape[dimension]
        var edge_outer = edge_items
        if edge_outer * 2 >= n_items_outer:
            edge_outer = n_items_outer

        var result: String = String("[")
        if (not summarize) or (n_items_outer == edge_outer):
            for i in range(n_items_outer):
                if i > 0:
                    result += "\n" + String(" ") * (dimension)
                result += self._array_to_string(
                    dimension + 1,
                    offset + i * self.strides[dimension].__int__(),
                    summarize=summarize,
                )
        else:
            # head
            for i in range(edge_outer):
                if i > 0:
                    result += "\n" + String(" ") * (dimension)
                result += self._array_to_string(
                    dimension + 1,
                    offset + i * self.strides[dimension].__int__(),
                    summarize=summarize,
                )
            # ellipsis line
            result += "\n" + String(" ") * (dimension) + "..."
            # tail
            for i in range(n_items_outer - edge_outer, n_items_outer):
                result += "\n" + String(" ") * (dimension)
                result += self._array_to_string(
                    dimension + 1,
                    offset + i * self.strides[dimension].__int__(),
                    summarize=summarize,
                )
        result += "]"
        return result

    def _find_max_and_min_in_printable_region(
        self,
        shape: NDArrayShape,
        strides: NDArrayStrides,
        edge_items: Int,
        mut indices: Item,
        mut negative_sign: Bool,  # whether there should be a negative sign
        mut max_value: Scalar[
            Self.dtype
        ],  # maximum absolute value of the items
        mut min_value: Scalar[
            Self.dtype
        ],  # minimum absolute value of the items
        current_axis: Int = 0,
    ) raises:
        """Traverses the printable region of the array to find maximum and
        minimum values.
        """
        var offsets = List[Int]()
        if shape[current_axis] > edge_items * 2:
            for i in range(0, edge_items):
                offsets.append(i)
                offsets.append(shape[current_axis] - 1 - i)
        else:
            for i in range(0, shape[current_axis]):
                offsets.append(i)

        for index_at_axis in offsets:
            indices._buf[current_axis] = index_at_axis
            if current_axis == shape.ndim - 1:
                var val = self.unsafe_get(
                    IndexMethods.get_1d_index(indices, strides)
                )
                if val < 0:
                    negative_sign = True
                max_value = max(max_value, abs(val))
                min_value = min(min_value, abs(val))
            else:
                self._find_max_and_min_in_printable_region(
                    shape,
                    strides,
                    edge_items,
                    indices,
                    negative_sign,
                    max_value,
                    min_value,
                    current_axis + 1,
                )

    # ===----------------------------------------------------------------------=== #
    # OTHER METHODS
    # (Sorted alphabetically)
    #
    # TODO: Implement axis parameter for all operations that are along an axis.
    #
    # # not urgent: argpartition, byteswap, choose, conj, dump, getfield
    # # partition, put, repeat, searchsorted, setfield, squeeze, swapaxes, take,
    # # tobyets, tofile, view
    # ===----------------------------------------------------------------------=== #

    def all(
        self,
    ) raises -> Bool where Self.dtype == DType.bool or Self.dtype.is_integral():
        """Returns `True` if all elements are truthy.

        This method is offset and stride-aware via `contiguous()`.

        Returns:
            `True` if all elements are true, otherwise `False`.

        Raises:
            NumojoError: If the array elements are not Boolean or Integer.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[1, 2, 3]")
                var b = nm.array[nm.i32]("[1, 0, 3]")
                print(a.all(), b.all())
            ```
            Output:
            ```
            True False
            ```
        """
        var a = self.contiguous()
        var result: Bool = True

        def vectorized_all[
            simd_width: Int
        ](idx: Int) {mut result, imm a} -> None:
            result = result and builtin_bool.all(
                a.unsafe_load[width=simd_width](idx)
            )

        vectorize[a.width](a.size, vectorized_all)
        return result

    def any(
        self,
    ) raises -> Bool where Self.dtype == DType.bool or Self.dtype.is_integral():
        """Returns `True` if any element is truthy.

        This method is offset- and stride-aware via `contiguous()`.

        Returns:
            `True` if any element is true, otherwise `False`.

        Raises:
            NumojoError: If the array elements are not Boolean or Integer.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[0, 0, 3]")
                var b = nm.array[nm.i32]("[0, 0, 0]")
                print(a.any(), b.any())
            ```
            Output:
            ```
            True False
            ```
        """
        var a = self.contiguous()
        var result: Bool = False

        def vectorized_any[
            simd_width: Int
        ](idx: Int) {mut result, imm a} -> None:
            result = result or builtin_bool.any(
                a.unsafe_load[width=simd_width](idx)
            )

        vectorize[a.width](a.size, vectorized_any)
        return result

    def argmax(self) raises -> Scalar[DType.int]:
        """Returns the indices of the maximum values along an axis. When no axis
        is specified, the array is flattened. See `numojo.argmax()` for more
        details.

        Returns:
            The index of the maximum value in the flattened array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[[1, 9], [7, 3]]")
                print(a.argmax())
            ```
            Output:
            ```
            1
            ```
        """
        return searching.argmax(self)

    def argmax(self, axis: Int) raises -> NDArray[DType.int]:
        """Returns the indices of the maximum values along an axis. See
        `numojo.argmax()` for more details.

        Args:
            axis: The axis along which to search.

        Returns:
            An array of indices of the maximum values along the axis.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[[1, 9], [7, 3]]")
                print(a.argmax(axis=0))
                print(a.argmax(axis=1))
            ```
            Output:
            ```
            [     1      0]
            1D-array  Shape: (2)  Strides: (1)  DType: int  order: C  own data: True
            [     1      0]
            1D-array  Shape: (2)  Strides: (1)  DType: int  order: C  own data: True
            ```
        """
        return searching.argmax(self, axis=axis)

    def argmin(self) raises -> Scalar[DType.int]:
        """Returns the indices of the minimum values along an axis. When no axis
        is specified, the array is flattened. See `numojo.argmin()` for more
        details.

        Returns:
            The index of the minimum value in the flattened array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[[1, 9], [7, 3]]")
                print(a.argmin())
            ```
            Output:
            ```
            0
            ```
        """
        return searching.argmin(self)

    def argmin(self, axis: Int) raises -> NDArray[DType.int]:
        """Returns the indices of the minimum values along an axis. See
        `numojo.argmin()` for more details.

        Args:
            axis: The axis along which to search.

        Returns:
            An array of indices of the minimum values along the axis.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[[1, 9], [7, 3]]")
                print(a.argmin(axis=0))
                print(a.argmin(axis=1))
            ```
            Output:
            ```
            [     0      1]
            1D-array  Shape: (2)  Strides: (1)  DType: int  order: C  own data: True
            [     0      1]
            1D-array  Shape: (2)  Strides: (1)  DType: int  order: C  own data: True
            ```
        """
        return searching.argmin(self, axis=axis)

    def argsort(mut self) raises -> NDArray[DType.int]:
        """Sorts the NDArray and returns the sorted indices. See
        `numojo.argsort()` for more details.

        Returns:
            The indices of the sorted NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[30, 10, 20]")
                print(a.argsort())
            ```
            Output:
            ```
            [     1      2      0]
            1D-array  Shape: (3)  Strides: (1)  DType: int  order: C  own data: True
            ```
        """

        return sorting.argsort(self)

    def argsort(mut self, axis: Int) raises -> NDArray[DType.int]:
        """Sorts the NDArray and returns the sorted indices. See
        `numojo.argsort()` for more details.

        Args:
            axis: The axis along which to sort.

        Returns:
            The indices of the sorted NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i32]("[[3, 1, 2], [9, 8, 7]]")
                print(a.argsort(axis=1))
            ```
            Output:
            ```
            [[     1      2      0]
            [     2      1      0]]
            2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: int  order: C  own data: True
            ```
        """

        return sorting.argsort(self, axis=axis)

    def astype[target: DType](self) raises -> NDArray[target]:
        """Converts the type of the array.

        Parameters:
            target: The target data type.

        Returns:
            An NDArray with the target data type.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f32]("[1.5, 2.5, 3.5]")
                print(a.astype[nm.i64]())
            ```
            Output:
            ```
            [     1      2      3]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """
        return creation.astype[target](self)

    def clip(
        self, a_min: Scalar[Self.dtype], a_max: Scalar[Self.dtype]
    ) raises -> Self:
        """Limits the values in an array between `[a_min, a_max]`.

        If `a_min` is greater than `a_max`, the value is equal to `a_max`. See
        `clip()` for more details.

        Args:
            a_min: The minimum value.
            a_max: The maximum value.

        Returns:
            An array with the clipped values.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6)
                print(a.clip(1.0, 4.0))
            ```
            Output:
            ```
            [1.0000 1.0000 2.0000 3.0000 4.0000 4.0000]
            1D-array  Shape: (6)  Strides: (1)  DType: f32  order: C  own data: True
            ```
        """

        return clip(self, a_min, a_max)

    def compress(
        self, condition: NDArray[DType.bool], axis: Int
    ) raises -> Self:
        """Returns selected slices of an array along a given axis.

        If no axis is provided, the array is flattened before use.

        Args:
            condition: A 1-D array of booleans that selects which entries to
                return. If length of condition is less than the size of the
                array along the given axis, then output is filled to the length
                of the condition with `False`.
            axis: The axis along which to take slices.

        Returns:
            An array.

        Raises:
            NumojoError: If the axis is out of bound for the given array.
            NumojoError: If the condition is not a 1-D array.
            NumojoError: If the condition length is out of bound for the given axis.
            NumojoError: If the condition contains no `True` values.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i64]("[[1, 2], [3, 4], [5, 6]]")
                var cond = nm.array[nm.i64]("[1, 0, 1]") > 0
                print(a.compress(cond, axis=0))
            ```
            Output:
            ```
            [[     1      2]
            [     5      6]]
            2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: i64  order: C  own data: True
            ```
        """
        # TODO: @forFudan try using parallelization for this function.

        return compress(condition=condition, a=self, axis=axis)

    def compress(self, condition: NDArray[DType.bool]) raises -> Self:
        """Returns selected slices of an array along a given axis.

        If no axis is provided, the array is flattened before use. This is a
        function ***OVERLOAD***.

        Args:
            condition: A 1-D array of booleans that selects which entries to
                return. If length of condition is less than the size of the
                array along the given axis, then output is filled to the length
                of the condition with `False`.

        Returns:
            An array.

        Raises:
            NumojoError: If the condition is not a 1-D array.
            NumojoError: If the condition length is out of bound for the given axis.
            NumojoError: If the condition contains no `True` values.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i64]("[[1, 2], [3, 4], [5, 6]]")
                var cond = nm.array[nm.i64]("[1, 0, 0, 1, 0, 1]") > 0
                print(a.compress(cond))
            ```
            Output:
            ```
            [     1      4      6]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """

        return compress(condition=condition, a=self)

    def nonzero(self) raises -> List[NDArray[DType.int]]:
        """Returns the indices of non-zero elements, one array per dimension.
        Each array in the returned list contains the coordinates of non-zero
        elements along that dimension, in C-order.

        Returns:
            A `List` of `ndim` 1-D integer arrays. The i-th array contains the
            indices along dimension `i` of all non-zero elements.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.array[nm.i32]("[3, 0, 5, 0, 2]")
            var idx = a.nonzero()
            print(idx[0])  # [0, 2, 4]

            var b = nm.array[nm.i32]("[[1, 0], [0, 4]]")
            var idx2 = b.nonzero()
            print(idx2[0])  # [0, 1]
            print(idx2[1])  # [0, 1]
            ```
        """
        return _nonzero(self)

    def flatnonzero(self) raises -> NDArray[DType.int]:
        """Returns flat indices of non-zero elements.

        Returns:
            A 1-D integer array of the flat indices of non-zero elements.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.i64]("[[3, 0], [0, 4]]")
                print(a.flatnonzero())
            ```
            Output:
            ```
            [     0      3]
            1D-array  Shape: (2)  Strides: (1)  DType: int  order: C  own data: True
            ```
        """
        return _flatnonzero(self)

    def count_nonzero(self) raises -> Int:
        """Counts the number of non-zero elements in the array.

        Returns:
            The number of elements in the array that are non-zero.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.array[nm.i32]("[3, 0, 5, 0, 2]")
            print(a.count_nonzero())  # 3
            ```
        """
        return searching.count_nonzero(self)

    def count_nonzero(self, axis: Int) raises -> NDArray[DType.int]:
        """Counts non-zero elements along a given axis.

        Args:
            axis: The axis along which to count non-zero elements.

        Returns:
            An integer `NDArray` with the array's shape minus the reduced
            axis, containing the count of non-zero elements along that axis.

        Raises:
            NumojoError: If the axis is out of bound.
            NumojoError: If the array is 1-D (use `count_nonzero()` instead).

        Examples:
            ```mojo
            import numojo as nm
            from numojo.prelude import *

            var a = nm.array[nm.i32]("[[1, 0, 3], [0, 0, 4]]")
            print(a.count_nonzero(axis=0))  # [1, 0, 2]
            ```
        """
        return searching.count_nonzero(self, axis)

    def contiguous(self) raises -> Self:
        """Returns a new C-contiguous array owning a copy of the data.

        Always creates a new owned array, even if the source is already
        C-contiguous. This ensures consistent behavior: the caller can
        always assume the result is independent of the source.

        For the already-contiguous fast path, data is copied with a single
        `memcpy`. For non-contiguous views, a stride-aware element-by-element
        copy is performed.

        Returns:
            A new owned, C-contiguous NDArray with the same data.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](24).reshape(nm.Shape(2, 3, 4))
                var v = a[0:2:1, 0:3:2]
                var c = v.contiguous()
                print(c.shape.__str__())
                print(c.is_c_contiguous(), c.flags.OWNDATA)
            ```
            Output:
            ```
            (2, 2, 4)
            True True
            ```
        """
        var result = Self(shape=self.shape, order="C")

        if self.size == 0:
            return result^

        if self.is_c_contiguous():
            # Fast path: single memcpy from (possibly offset) contiguous data
            unsafe_memcpy(
                dest=result.unsafe_ptr(),
                src=self.unsafe_ptr(),
                count=self.size,
            )
        elif self.ndim == 0:
            result._buf[0] = self._buf[self.offset]
        else:
            # Stride-aware copy for non-contiguous views.
            var last_dim = self.ndim - 1
            var last_extent = Int(self.shape[last_dim])
            var last_stride = Int(self.strides[last_dim])
            var num_rows = self.size // last_extent
            comptime width = simd_width_of[Self.dtype]()

            for row in range(num_rows):
                var remainder = row
                var base_offset = self.offset
                for dim in range(last_dim - 1, -1, -1):
                    var idx = remainder % Int(self.shape[dim])
                    remainder = remainder // Int(self.shape[dim])
                    base_offset += idx * Int(self.strides[dim])

                var dest_base = row * last_extent

                def closure[
                    simd_w: Int
                ](i: Int) {
                    mut result, imm self, base_offset, dest_base, last_stride
                }:
                    var simd_data = (
                        self.unsafe_ptr().unsafe_offset(
                            base_offset - self.offset + i * last_stride
                        )
                    ).unsafe_strided_load[width=simd_w](last_stride)
                    result._buf.store[width=simd_w](dest_base + i, simd_data)

                vectorize[width](last_extent, closure)

        return result^

    # TODO: Remove this function, use slicing instead.
    def col(self, id: Int) raises -> Self:
        """Gets the i-th column of the matrix.

        Args:
            id: The column index.

        Returns:
            The i-th column of the matrix.

        Raises:
            NumojoError: If the array has more than 2 dimensions.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6).reshape(nm.Shape(2, 3))
                print(a.col(1))
            ```
            Output:
            ```
            [1.0000 4.0000]
            1D-array  Shape: (2)  Strides: (1)  DType: f32  order: C  own data: True
            ```
        """

        if self.ndim > 2:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "\nError in `numojo.NDArray.col(self, id)`: "
                        "The number of dimension is {}. It should be 2."
                    ).format(self.ndim),
                    location="NDArray.col",
                )
            )

        var height: Int = self.shape[0]
        var buffer: Self = Self(Shape(height))
        for i in range(height):
            var src_idx = (
                self.offset
                + i * Int(self.strides[0])
                + id * Int(self.strides[1])
            )
            buffer._buf[i] = self._buf[src_idx]
        return buffer^

    def cumprod(self) raises -> NDArray[Self.dtype]:
        """Returns the cumulative product of all items of an array. The array is
        flattened before computation.

        Returns:
            The cumulative product of all items.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[1.0, 2.0, 3.0, 4.0]")
                print(a.cumprod())
            ```
            Output:
            ```
            [1.0000 2.0000 6.0000 24.0000]
            1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return numojo_math.cumprod[Self.dtype](self)

    def cumprod(self, axis: Int) raises -> NDArray[Self.dtype]:
        """Returns the cumulative product of the array along the given axis.

        Args:
            axis: The axis.

        Returns:
            The cumulative product along the axis.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 2.0], [3.0, 4.0]]")
                print(a.cumprod(axis=0))
            ```
            Output:
            ```
            [[1.0000 2.0000]
            [3.0000 8.0000]]
            2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
            ```
        """
        return numojo_math.cumprod[Self.dtype](self.copy(), axis=axis)

    def cumsum(self) raises -> NDArray[Self.dtype]:
        """Returns the cumulative sum of all items of an array. The array is
        flattened before computation.

        Returns:
            The cumulative sum of all items.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[1.0, 2.0, 3.0, 4.0]")
                print(a.cumsum())
            ```
            Output:
            ```
            [1.0000 3.0000 6.0000 10.0000]
            1D-array  Shape: (4)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return numojo_math.cumsum[Self.dtype](self)

    def cumsum(self, axis: Int) raises -> NDArray[Self.dtype]:
        """Returns the cumulative sum of the array along the given axis.

        Args:
            axis: The axis.

        Returns:
            The cumulative sum along the axis.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 2.0], [3.0, 4.0]]")
                print(a.cumsum(axis=1))
            ```
            Output:
            ```
            [[1.0000 3.0000]
            [3.0000 7.0000]]
            2D-array  Shape: (2, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
            ```
        """
        return numojo_math.cumsum[Self.dtype](self.copy(), axis=axis)

    def diagonal(
        self, offset: Int = 0, axis1: Int = 0, axis2: Int = 1
    ) raises -> Self:
        """Returns specific diagonals.

        For 2-D arrays (the default `axis1=0, axis2=1`), returns the 1-D
        diagonal at the given `offset`. For N-D arrays, `axis1`/`axis2`
        select the two axes whose 2-D sub-array diagonals are extracted; the
        result has those two axes removed and replaced by a trailing
        diagonal axis.

        Args:
            offset: The offset of the diagonal from the main diagonal.
            axis1: First axis of the 2-D sub-arrays from which the
                diagonals should be taken. Defaults to 0.
            axis2: Second axis of the 2-D sub-arrays from which the
                diagonals should be taken. Defaults to 1.

        Returns:
            The diagonal(s) of the NDArray.

        Raises:
            NumojoError: If the array has fewer than 2 dimensions.
            NumojoError: If `axis1` or `axis2` is out of bounds, or equal.
            NumojoError: If the offset is beyond the shape of the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](9).reshape(nm.Shape(3, 3))
                print(a.diagonal())
                print(a.diagonal(offset=1))
            ```
            Output:
            ```
            [0.0000 4.0000 8.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            [1.0000 5.0000]
            1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return linalg.diagonal(self, offset=offset, axis1=axis1, axis2=axis2)

    def take(self, indices: NDArray[DType.int], axis: Int) raises -> Self:
        """Takes elements from the array along an axis.

        Output shape is `self.shape[:axis] + indices.shape + self.shape[axis+1:]`.

        Args:
            indices: Indices to select along the axis. May be any shape.
                Negative indices are normalised.
            axis: Axis along which to select. Negative values count from the
                end.

        Returns:
            Array of shape `self.shape[:axis] + indices.shape +
            self.shape[axis+1:]`.

        Raises:
            NumojoError: If `axis` is out of bounds.
            NumojoError: If any index is out of bounds for the given axis.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](12).reshape(nm.Shape(3, 4))
            print(a.take(nm.array[nm.int]("[2, 0, 1]"), axis=0))
            # [[8, 9, 10, 11], [0, 1, 2, 3], [4, 5, 6, 7]]

            print(a.take(nm.array[nm.int]("[1, 3]"), axis=1))
            # [[1, 3], [5, 7], [9, 11]]
            ```
        """
        return _take(self, indices, axis)

    def take(self, indices: NDArray[DType.int]) raises -> Self:
        """Takes elements from the flattened array by linear indices.

        Equivalent to `self.flatten().take(indices, axis=0)`. Output shape
        matches `indices.shape`.

        Args:
            indices: Linear indices into the flattened array. May be any shape.

        Returns:
            Array with the same shape as `indices`.

        Raises:
            NumojoError: If any index is out of bounds for the flattened array.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](12).reshape(nm.Shape(3, 4))
            print(a.take(nm.array[nm.int]("[0, 5, 11]")))
            # [0, 5, 11]
            ```
        """
        return _take(self, indices)

    def take_along_axis(
        self, indices: NDArray[DType.int], axis: Int = 0
    ) raises -> Self:
        """Takes values from the array along the given axis based on indices.

        Args:
            indices: The indices array.
            axis: The axis along which to take values. Default is 0.

        Returns:
            An array with the same shape as indices with values taken from
            the array along the given axis.

        Raises:
            NumojoError: If the axis is out of bounds for the array.
            NumojoError: If the ndim of self and indices are not the same.
            NumojoError: If the shape of indices does not match the shape of self
                except along the given axis.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i8](12).reshape(nm.Shape(3, 4))
            var ind = nm.array[nm.int]("[[0, 1, 2, 0], [1, 0, 2, 1]]")
            print(a.take_along_axis(ind, axis=0))
            ```
        """
        return _take_along_axis(self, indices, axis)

    def fancy_index(self, *index_arrays: NDArray[DType.int]) raises -> Self:
        """Element-wise multi-axis fancy (advanced) indexing.

        Selects elements from the array by supplying one integer-array index
        per axis.  All index arrays are broadcast against each other; the
        output shape equals that broadcast shape.

        Args:
            index_arrays: Exactly `self.ndim` integer index arrays, one per
                axis.  Each is broadcast to the common shape before indexing.

        Returns:
            Array of shape ``broadcast(index_arrays)`` whose element ``i``
            equals ``self[index_arrays[0][i], index_arrays[1][i], ...]``.

        Raises:
            NumojoError: If the number of index arrays does not equal `self.ndim`.
            NumojoError: If the index arrays are not mutually broadcast-compatible.
            NumojoError: If any index value is out of bounds for its axis.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](12).reshape(nm.Shape(3, 4))
            var rows = nm.array[nm.int]("[0, 1]")
            var cols = nm.array[nm.int]("[2, 3]")
            print(a.fancy_index(rows, cols))
            # [2  7]
            ```
        """
        return _fancy_index(self, *index_arrays)

    def where(
        self, x: Self, y: Self
    ) raises -> Self where Self.dtype == DType.bool:
        """Returns elements chosen from `x` or `y` depending on this mask.

        Args:
            x: Array providing values where the mask is `True`.
            y: Array providing values where the mask is `False`.

        Returns:
            An array holding the chosen values.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var m = nm.arange[nm.f32](4) > 1
                var x = nm.ones[nm.boolean](nm.Shape(4))
                var y = nm.zeros[nm.boolean](nm.Shape(4))
                print(m.where(x, y))
            ```
            Output:
            ```
            [ False  False   True   True]
            1D-array  Shape: (4)  Strides: (1)  DType: boolean  order: C  own data: True
            ```
        """
        var condition = self.astype[DType.bool]()
        return _where(condition, x, y)

    def where(
        self, x: Self, y: Scalar[Self.dtype]
    ) raises -> Self where Self.dtype == DType.bool:
        """Returns elements from `x` or scalar `y` depending on this mask.

        Args:
            x: Array providing values where the mask is `True`.
            y: Scalar used where the mask is `False`.

        Returns:
            An array holding the chosen values.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var m = nm.arange[nm.f32](4) > 1
                var x = nm.ones[nm.boolean](nm.Shape(4))
                var y = nm.zeros[nm.boolean](nm.Shape(4))
                print(m.where(x, Scalar[DType.bool](False)))
            ```
            Output:
            ```
            [ False  False   True   True]
            1D-array  Shape: (4)  Strides: (1)  DType: boolean  order: C  own data: True
            ```
        """
        var condition = self.astype[DType.bool]()
        return _where(condition, x, y)

    def where(
        self, x: Scalar[Self.dtype], y: Self
    ) raises -> Self where Self.dtype == DType.bool:
        """Returns scalar `x` or elements from `y` depending on this mask.

        Args:
            x: Scalar used where the mask is `True`.
            y: Array providing values where the mask is `False`.

        Returns:
            An array holding the chosen values.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var m = nm.arange[nm.f32](4) > 1
                var x = nm.ones[nm.boolean](nm.Shape(4))
                var y = nm.zeros[nm.boolean](nm.Shape(4))
                print(m.where(Scalar[DType.bool](False), y))
            ```
            Output:
            ```
            [ False  False  False  False]
            1D-array  Shape: (4)  Strides: (1)  DType: boolean  order: C  own data: True
            ```
        """
        var condition = self.astype[DType.bool]()
        return _where(condition, x, y)

    def put(mut self, indices: NDArray[DType.int], values: Self) raises:
        """Replaces values at flat (linear) index positions in-place.

        Equivalent to `self.flatten()[indices] = values`, but writes
        directly into `self`. If `values` has fewer elements than
        `indices`, it is repeated (broadcast) cyclically over `indices`.

        Args:
            indices: Linear (flat) indices into `self`. May be any shape.
                Negative indices are normalised (counted from the end).
            values: Values to write. Broadcast cyclically if shorter than
                `indices`.

        Raises:
            NumojoError: If any index is out of bounds for the flattened array.
            NumojoError: If `values` is empty while `indices` is not.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](6)
            a.put(nm.array[nm.int]("[0, 2]"), nm.array[nm.i32]("[10, 20]"))
            print(a)
            # [10, 1, 20, 3, 4, 5]
            ```
        """
        _put(self, indices, values)

    def put(
        mut self, indices: NDArray[DType.int], value: Scalar[Self.dtype]
    ) raises:
        """Replaces values at flat (linear) index positions in-place with a
        single broadcast scalar.

        This is a method ***OVERLOAD*** of `put` for the scalar-`value` case.

        Args:
            indices: Linear (flat) indices into `self`. May be any shape.
                Negative indices are normalised (counted from the end).
            value: Scalar value written to every selected position.

        Raises:
            NumojoError: If any index is out of bounds for the flattened array.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.arange[nm.i32](6)
            a.put(nm.array[nm.int]("[0, 2]"), Scalar[nm.i32](99))
            print(a)
            # [99, 1, 99, 3, 4, 5]
            ```
        """
        _put(self, indices, value)

    def searchsorted(
        self, v: Self, side: String = "left"
    ) raises -> NDArray[DType.int]:
        """Finds indices where elements of `v` should be inserted into
        `self` (assumed sorted, 1-D) to keep it sorted. Uses binary search.

        Args:
            v: Array of values to find insertion indices for.
            side: `"left"` (default) returns the leftmost valid insertion
                index; `"right"` returns the rightmost.

        Returns:
            Array of insertion indices, same shape as `v`.

        Raises:
            NumojoError: If `self` is not 1-D.
            NumojoError: If `side` is not `"left"` or `"right"`.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.array[nm.i32]("[1, 3, 5, 7]")
            print(a.searchsorted(nm.array[nm.i32]("[2, 6]")))
            # [1, 3]
            ```
        """
        return _searchsorted(self, v, side)

    def searchsorted(
        self, v: Scalar[Self.dtype], side: String = "left"
    ) raises -> Int:
        """Finds the index where scalar `v` should be inserted into `self`
        (assumed sorted, 1-D) to keep it sorted.

        This is a method ***OVERLOAD*** of `searchsorted` for a scalar `v`.

        Args:
            v: Scalar value to find the insertion index for.
            side: `"left"` (default) returns the leftmost valid insertion
                index; `"right"` returns the rightmost.

        Returns:
            Insertion index.

        Raises:
            NumojoError: If `self` is not 1-D.
            NumojoError: If `side` is not `"left"` or `"right"`.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.array[nm.i32]("[1, 3, 5, 7]")
            print(a.searchsorted(Scalar[nm.i32](4)))
            # 2
            ```
        """
        return _searchsorted(self, v, side)

    def fill(mut self, val: Scalar[Self.dtype]):
        """Fills all items of the array with the given value.

        This method is offset- and stride-aware, so it correctly fills
        both owned arrays and non-contiguous views.

        Args:
            val: The value to fill.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6).reshape(nm.Shape(2, 3))
                a.fill(2.5)
                print(a)
            ```
            Output:
            ```
            [[2.5000 2.5000 2.5000]
            [2.5000 2.5000 2.5000]]
            2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f32  order: C  own data: True
            ```
        """

        if self.is_c_contiguous():
            for i in range(self.size):
                self.unsafe_set(i, val)
        else:
            for i in range(self.size):
                var remainder = i
                var index_of_buffer = self.offset
                for dim in range(self.ndim - 1, -1, -1):
                    var dim_size = Int(self.shape.unsafe_load(dim))
                    var coord = remainder % dim_size
                    remainder = remainder // dim_size
                    index_of_buffer += coord * Int(
                        self.strides.unsafe_load(dim)
                    )
                self._buf[index_of_buffer] = val

    def flatten(self, order: String = "C") raises -> Self:
        """Returns a copy of the array collapsed into one dimension.

        Args:
            order: The order of the array.

        Returns:
            The 1-dimensional flattened NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6).reshape(nm.Shape(2, 3))
                print(a.flatten())
            ```
            Output:
            ```
            [0.0000 1.0000 2.0000 3.0000 4.0000 5.0000]
            1D-array  Shape: (6)  Strides: (1)  DType: f32  order: C  own data: True
            ```
        """
        return ravel(self, order=order)

    @always_inline
    def is_c_contiguous(self) -> Bool:
        """Checks if the array is strictly C-contiguous (dense row-major).

        A C-contiguous array has strides that exactly match a dense row-major
        layout with no padding: `stride[-1] == 1` and each preceding stride
        equals the product of the subsequent dimension sizes.

        Computed from the current strides and shape (not cached flags),
        so the result is always up-to-date.

        Returns:
            True if the array is C-contiguous.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](12).reshape(nm.Shape(3, 4))
                print(a.is_c_contiguous())
                var f = nm.arange[nm.f32](12).reshape(nm.Shape(3, 4), order="F")
                print(f.is_c_contiguous())
            ```
            Output:
            ```
            True
            False
            ```
        """
        if self.size == 0 or self.ndim == 0:
            return True
        if self.ndim == 1:
            return Int(self.strides.unsafe_load(0)) == 1

        var expected = 1
        for i in range(self.ndim - 1, -1, -1):
            var s = Int(self.shape.unsafe_load(i))
            if s > 1:
                if Int(self.strides.unsafe_load(i)) != expected:
                    return False
                expected *= s
        return True

    @always_inline
    def is_f_contiguous(self) -> Bool:
        """Checks if the array is strictly F-contiguous (dense column-major).

        An F-contiguous array has strides that exactly match a dense
        Fortran-style layout with no padding: `stride[0] == 1` and each
        subsequent stride equals the product of the preceding dimension sizes.

        Computed from the current strides and shape (not cached flags).

        Returns:
            True if the array is F-contiguous.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](12).reshape(nm.Shape(3, 4), order="F")
                print(a.is_f_contiguous())
                var c = nm.arange[nm.f32](12).reshape(nm.Shape(3, 4))
                print(c.is_f_contiguous())
            ```
            Output:
            ```
            True
            False
            ```
        """
        if self.size == 0 or self.ndim == 0:
            return True
        if self.ndim == 1:
            return Int(self.strides.unsafe_load(0)) == 1

        var expected = 1
        for i in range(self.ndim):
            var s = Int(self.shape.unsafe_load(i))
            if s > 1:
                if Int(self.strides.unsafe_load(i)) != expected:
                    return False
                expected *= s
        return True

    @always_inline
    def is_row_contiguous(self) -> Bool:
        """Checks if elements within each row (last axis) are contiguous.

        This is a relaxation of C-contiguous: only the innermost (last)
        stride must be 1. Higher dimensions may have gaps (padding
        between rows).

        Hierarchy: `is_c_contiguous() → is_row_contiguous()` (but not
        vice versa).

        Returns:
            True if `stride[-1] == 1` (or the array is 0-D).

        Examples:
            A C-contiguous array is also row-contiguous.
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](20).reshape(nm.Shape(4, 5))
                print(a.is_row_contiguous())
            ```
            Output:
            ```
            True
            ```
        """
        if self.ndim == 0:
            return True
        return Int(self.strides.unsafe_load(self.ndim - 1)) == 1

    @always_inline
    def is_col_contiguous(self) -> Bool:
        """Checks if elements within each column (first axis) are contiguous.

        This is a relaxation of F-contiguous: only the outermost (first)
        stride must be 1. Higher dimensions may have gaps (padding
        between columns).

        Hierarchy: `is_f_contiguous() → is_col_contiguous()` (but not
        vice versa).

        Returns:
            True if `stride[0] == 1` (or the array is 0-D).

        Examples:
            An F-contiguous array is also column-contiguous.
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](12).reshape(nm.Shape(3, 4), order="F")
                print(a.is_col_contiguous())
            ```
            Output:
            ```
            True
            ```
        """
        if self.ndim == 0:
            return True
        return Int(self.strides.unsafe_load(0)) == 1

    def iter_along_axis[
        forward: Bool = True
    ](self, axis: Int, order: String = "C") raises -> Self._NDAxisIteratorType[
        forward,
    ]:
        """Returns an iterator yielding 1-D array slices along the given axis.

        Parameters:
            forward: If `True`, iterates from the beginning to the end. If
                `False`, iterates from the end to the beginning.

        Args:
            axis: The axis by which the iteration is performed.
            order: The order to traverse the array.

        Returns:
            An iterator yielding 1-D array slices along the given axis.

        Raises:
            NumojoError: If the axis is out of bound for the given array.

        Examples:

        ```mojo
        from numojo.prelude import *
        var a = nm.arange[i8](24).reshape(Shape(2, 3, 4))
        print(a)
        for i in a.iter_along_axis(axis=0):
            print(String(i))
        ```

        This prints:

        ```console
        [[[ 0  1  2  3]
        [ 4  5  6  7]
        [ 8  9 10 11]]
        [[12 13 14 15]
        [16 17 18 19]
        [20 21 22 23]]]
        3D-array  Shape(2,3,4)  Strides(12,4,1)  DType: i8  C-cont: True  F-cont: False  own data: True
        [ 0 12]
        [ 1 13]
        [ 2 14]
        [ 3 15]
        [ 4 16]
        [ 5 17]
        [ 6 18]
        [ 7 19]
        [ 8 20]
        [ 9 21]
        [10 22]
        [11 23]
        ```

        Another example:

        ```mojo
        from numojo.prelude import *
        var a = nm.arange[i8](24).reshape(Shape(2, 3, 4))
        print(a)
        for i in a.iter_along_axis(axis=2):
            print(String(i))
        ```

        This prints:

        ```console
        [[[ 0  1  2  3]
        [ 4  5  6  7]
        [ 8  9 10 11]]
        [[12 13 14 15]
        [16 17 18 19]
        [20 21 22 23]]]
        3D-array  Shape(2,3,4)  Strides(12,4,1)  DType: i8  C-cont: True  F-cont: False  own data: True
        [0 1 2 3]
        [4 5 6 7]
        [ 8  9 10 11]
        [12 13 14 15]
        [16 17 18 19]
        [20 21 22 23]
        ```.
        """

        var normalized_axis: Int = axis
        if normalized_axis < 0:
            normalized_axis += self.ndim
        if (normalized_axis >= self.ndim) or (normalized_axis < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "\nError in `numojo.NDArray.iter_along_axis()`: "
                        "Axis ({}) is not in valid range [{}, {})."
                    ).format(axis, -self.ndim, self.ndim),
                    location="NDArray.iter_along_axis",
                )
            )

        return Self._NDAxisIteratorType[forward,](
            data=self._buf,
            offset=self.offset,
            axis=normalized_axis,
            order=order,
            shape=self.shape,
            strides=self.strides,
            ndim=self.ndim,
            size=self.size,
        )

    def iter_over_dimension[
        forward: Bool = True
    ](imm self, dimension: Int) raises -> _NDArrayIter[
        origin_of(self), Self.dtype, forward
    ]:
        """Returns an iterator yielding `ndim-1` arrays over the given
        dimension.

        Parameters:
            forward: If `True`, iterates from the beginning to the end. If
                `False`, iterates from the end to the beginning.

        Args:
            dimension: The dimension by which the iteration is performed.

        Returns:
            An iterator yielding `ndim-1` arrays over the given dimension.

        Raises:
            NumojoError: If the axis is out of bound for the given array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f32](6).reshape(nm.Shape(2, 3))
                var it = a.iter_over_dimension(0)
                print(it.ith(1))
            ```
            Output:
            ```
            [3.0000 4.0000 5.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f32  order: C  own data: True
            ```
        """

        var normalized_dim: Int = dimension
        if normalized_dim < 0:
            normalized_dim += self.ndim
        if (normalized_dim >= self.ndim) or (normalized_dim < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "\nError in `numojo.NDArray.iter_over_dimension()`: "
                        "Axis ({}) is not in valid range [{}, {})."
                    ).format(dimension, -self.ndim, self.ndim),
                    location="NDArray.iter_over_dimension",
                )
            )

        return _NDArrayIter[origin_of(self), Self.dtype, forward](
            a=Pointer(to=self),
            dimension=normalized_dim,
        )

    def max(self) raises -> Scalar[Self.dtype]:
        """Finds the max value of an array.

        When no axis is given, the array is flattened before sorting.

        Returns:
            The max value.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.max())
            ```
            Output:
            ```
            6.0
            ```
        """

        return numojo_math.max(self)

    def max(self, axis: Int) raises -> Self:
        """Finds the max value of an array along the axis. The number of
        dimensions will be reduced by 1.

        When no axis is given, the array is flattened before sorting.

        Args:
            axis: The axis along which the max is performed.

        Returns:
            An array with reduced number of dimensions.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.max(axis=0))
            ```
            Output:
            ```
            [4.0000 5.0000 6.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        return numojo_math.max(self, axis=axis)

    def mean[
        returned_dtype: DType = DType.float64
    ](self) raises -> Scalar[returned_dtype]:
        """Computes the mean of the array.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Returns:
            The mean of the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.mean())
            ```
            Output:
            ```
            3.5
            ```
        """
        return statistics.mean[returned_dtype](self)

    def mean[
        returned_dtype: DType = DType.float64
    ](self, axis: Int) raises -> NDArray[returned_dtype]:
        """Computes the mean of array elements over a given axis.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Args:
            axis: The axis along which the mean is performed.

        Returns:
            An NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.mean(axis=0))
            ```
            Output:
            ```
            [2.5000 3.5000 4.5000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return statistics.mean[returned_dtype](self, axis)

    def median[
        returned_dtype: DType = DType.float64
    ](self) raises -> Scalar[returned_dtype]:
        """Computes the median of the array.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Returns:
            The median of the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.median())
            ```
            Output:
            ```
            3.5
            ```
        """
        return statistics.median[returned_dtype](self)

    def median[
        returned_dtype: DType = DType.float64
    ](self, axis: Int) raises -> NDArray[returned_dtype]:
        """Computes the median of array elements over a given axis.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Args:
            axis: The axis along which the median is performed.

        Returns:
            An NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.median(axis=1))
            ```
            Output:
            ```
            [3.0000 4.0000]
            1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return statistics.median[returned_dtype](self, axis)

    def min(self) raises -> Scalar[Self.dtype]:
        """Finds the min value of an array.

        When no axis is given, the array is flattened before sorting.

        Returns:
            The min value.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.min())
            ```
            Output:
            ```
            1.0
            ```
        """

        return numojo_math.min(self)

    def min(self, axis: Int) raises -> Self:
        """Finds the min value of an array along the axis. The number of
        dimensions will be reduced by 1.

        When no axis is given, the array is flattened before sorting.

        Args:
            axis: The axis along which the min is performed.

        Returns:
            An array with reduced number of dimensions.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.min(axis=1))
            ```
            Output:
            ```
            [1.0000 2.0000]
            1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        return numojo_math.min(self, axis=axis)

    def ptp(self) raises -> Scalar[Self.dtype]:
        """Finds the range (max - min) of an array.

        When no axis is given, the array is flattened before computing.

        Returns:
            The difference between the max and min values.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.array[nm.i32]("[3, 7, 1, 9, 4]")
            print(a.ptp())  # 8
            ```
        """

        return numojo_math.ptp(self)

    def ptp(self, axis: Int) raises -> Self:
        """Finds the range (max - min) of an array along the axis. The
        number of dimensions will be reduced by 1.

        Args:
            axis: The axis along which the range is computed.

        Returns:
            An array with reduced number of dimensions.

        Raises:
            NumojoError: If the axis is out of bound.

        Examples:
            ```mojo
            import numojo as nm
            from numojo.prelude import *

            var a = nm.array[nm.i32]("[[1, 5, 3], [4, 2, 9]]")
            print(a.ptp(axis=0))  # [3, 3, 6]
            ```
        """

        return numojo_math.ptp(self, axis=axis)

    def nditer(self) raises -> _NDIter[origin_of(self._buf.origin), Self.dtype]:
        """Returns an iterator yielding the array elements according to the
        memory layout of the array.

        ***Overload*** of the `nditer(order)` method.

        Returns:
            An iterator yielding the array elements.

        Examples:

        ```console
        >>>var a = nm.random.rand[i8](2, 3, min=0, max=100)
        >>>print(a)
        [[      37      8       25      ]
        [      25      2       57      ]]
        2-D array  (2,3)  DType: int8  C-cont: True  F-cont: False  own data: True
        >>>for i in a.nditer():
        ...    print(i, end=" ")
        37 8 25 25 2 57
        ```.
        """

        var order: String

        if self.is_f_contiguous():
            order = "F"
        else:
            order = "C"

        return self.nditer(order=order)

    def nditer(
        self, order: String
    ) raises -> _NDIter[origin_of(self._buf.origin), Self.dtype]:
        """Returns an iterator yielding the array elements according to the
        specified order.

        Args:
            order: The order of the array.

        Returns:
            An iterator yielding the array elements.

        Raises:
            NumojoError: If `order` is not 'C' or 'F'.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.nditer(order="F")
                print(it.ith(1))
            ```
            Output:
            ```
            3.0
            ```
        """

        if order not in [String("C"), "F"]:
            raise Error(
                NumojoError(
                    category="value",
                    message=String(
                        "\nError in `nditer()`: Invalid order: '{}'. "
                        "The order should be 'C' or 'F'."
                    ).format(order),
                    location="NDArray.nditer",
                )
            )

        var axis: Int

        if order == "C":
            axis = self.ndim - 1
        else:
            axis = 0

        return _NDIter[origin_of(self._buf.origin), Self.dtype](
            a=self, order=order, axis=axis
        )

    def prod(self) raises -> Scalar[Self.dtype]:
        """Computes the product of all array elements.

        Returns:
            A scalar.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.prod())
            ```
            Output:
            ```
            720.0
            ```
        """
        return numojo_math.prod(self)

    def prod(self, axis: Int) raises -> Self:
        """Computes the product of array elements over a given axis.

        Args:
            axis: The axis along which the product is performed.

        Returns:
            An NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.prod(axis=0))
            ```
            Output:
            ```
            [4.0000 10.0000 18.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        return numojo_math.prod(self, axis=axis)

    # TODO: Make it inplace?
    def reshape(
        self, shape: NDArrayShape, order: String = "C"
    ) raises -> NDArray[Self.dtype]:
        """Returns an array of the same data with a new shape.

        Args:
            shape: The shape of the returned array.
            order: The order of the array -- row major `C` or column major `F`.

        Returns:
            An array of the same data with a new shape.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6)
                print(a.reshape(nm.Shape(2, 3)))
            ```
            Output:
            ```
            [[0.0000 1.0000 2.0000]
            [3.0000 4.0000 5.0000]]
            2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
            ```
        """
        var result = reshape(self, shape=shape, order=order)
        return result^

    def resize(mut self, shape: NDArrayShape) raises:
        """Changes the shape and size of the array in-place.

        Args:
            shape: The shape after resize.

        Notes:
            To return a new array, use `reshape`.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6)
                a.resize(nm.Shape(2, 3))
                print(a)
            ```
            Output:
            ```
            [[0.0000 1.0000 2.0000]
            [3.0000 4.0000 5.0000]]
            2D-array  Shape: (2, 3)  Strides: (3, 1)  DType: f64  order: C  own data: True
            ```
        """

        var order = "C" if self.is_c_contiguous() else "F"

        if shape.size() > self.size:
            var other = Self(shape=shape, order=order)
            unsafe_memcpy(
                dest=other.unsafe_ptr(),
                src=self.unsafe_ptr(),
                count=self.size,
            )
            for i in range(self.size, other.size):
                other.unsafe_set(i, 0)
            self = other^
        else:
            self.shape = shape
            self.ndim = shape.ndim
            self.size = shape.size()
            self.strides = NDArrayStrides(shape, order=order)

    def round(self) raises -> Self:
        """Rounds the elements of the array to a whole number.

        Returns:
            An NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[1.4, 2.6, 3.5]")
                print(a.round())
            ```
            Output:
            ```
            [1.0000 3.0000 4.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return rounding.tround[Self.dtype](self)

    def row(self, id: Int) raises -> Self:
        """Gets the i-th row of the matrix.

        Args:
            id: The row index.

        Returns:
            The i-th row of the matrix.

        Raises:
            NumojoError: If the ndim is greater than 2.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.row(1))
            ```
            Output:
            ```
            [4.0000 2.0000 6.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        if self.ndim > 2:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Cannot extract row from array with {} dimensions. The"
                        " row() method only works with 1D or 2D arrays."
                        " Consider using slice operations for higher"
                        " dimensional arrays."
                    ).format(self.ndim),
                    location="NDArray.row(id: Int)",
                )
            )

        var width: Int = self.shape[1]
        var buffer: Self = Self(Shape(width))
        for i in range(width):
            var src_idx = (
                self.offset
                + id * Int(self.strides[0])
                + i * Int(self.strides[1])
            )
            buffer._buf[i] = self._buf[src_idx]
        return buffer^

    def sort(mut self, axis: Int = -1, stable: Bool = False) raises:
        """Sorts the array in-place along the given axis using quick sort. The
        default axis is -1. See `sorting.sort` for more information.

        Args:
            axis: The axis along which the array is sorted. Defaults to -1.
            stable: If `True`, the sort is stable. Defaults to `False`.

        Raises:
            NumojoError: If the axis is out of bound for the given array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[3.0, 1.0, 2.0]")
                a.sort()
                print(a)
            ```
            Output:
            ```
            [1.0000 2.0000 3.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        var normalized_axis: Int = axis
        if normalized_axis < 0:
            normalized_axis += self.ndim
        if (normalized_axis >= self.ndim) or (normalized_axis < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Invalid axis {}: must be in range [-{}, {}). Use an"
                        " axis value between -{} and {} (exclusive). Negative"
                        " indices count from the last axis."
                    ).format(axis, self.ndim, self.ndim, self.ndim, self.ndim),
                    location="NDArray.sort(axis: Int)",
                )
            )
        sorting.sort_inplace(self, axis=normalized_axis, stable=stable)

    def std[
        returned_dtype: DType = DType.float64
    ](self, ddof: Int = 0) raises -> Scalar[returned_dtype]:
        """Computes the standard deviation. See `numojo.std`.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Args:
            ddof: The delta degree of freedom.

        Returns:
            The standard deviation of the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.std())
            ```
            Output:
            ```
            1.707825127659933
            ```
        """

        return stddev[returned_dtype](self, ddof=ddof)

    def std[
        returned_dtype: DType = DType.float64
    ](self, axis: Int, ddof: Int = 0) raises -> NDArray[returned_dtype]:
        """Computes the standard deviation along the axis. See `numojo.std`.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Args:
            axis: The axis along which the mean is performed.
            ddof: The delta degree of freedom.

        Returns:
            The standard deviation of the array along the axis.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.std(axis=0))
            ```
            Output:
            ```
            [1.5000 1.5000 1.5000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        return stddev[returned_dtype](self, axis=axis, ddof=ddof)

    def sum(self) raises -> Scalar[Self.dtype]:
        """Returns the sum of all array elements.

        Returns:
            A scalar.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.sum())
            ```
            Output:
            ```
            21.0
            ```
        """
        return numojo_math.sum(self)

    def sum(self, axis: Int) raises -> Self:
        """Computes the sum of array elements over a given axis.

        Args:
            axis: The axis along which the sum is performed.

        Returns:
            An NDArray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.sum(axis=1))
            ```
            Output:
            ```
            [9.0000 12.0000]
            1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return numojo_math.sum(self, axis=axis)

    def T(self, axes: List[Int]) raises -> Self:
        """Transposes the array of any number of dimensions according to an
        arbitrary permutation of the axes.

        If `axes` is not given, it is equal to flipping the axes.

        Args:
            axes: The list of axes.

        Returns:
            The transposed array.

        Defined in `manipulation.transpose`.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.T([1, 0]))
            ```
            Output:
            ```
            [[1.0000 4.0000]
            [5.0000 2.0000]
            [3.0000 6.0000]]
            2D-array  Shape: (3, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
            ```
        """
        return manipulation.transpose(self, axes)

    def T(self) raises -> Self:
        """Transposes the array when `axes` is not given.

        ***Overload*** If `axes` is not given, it is equal to flipping the axes.
        See docstring of `transpose`.

        Returns:
            The transposed array.

        Defined in `manipulation.transpose`.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.T())
            ```
            Output:
            ```
            [[1.0000 4.0000]
            [5.0000 2.0000]
            [3.0000 6.0000]]
            2D-array  Shape: (3, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
            ```
        """
        return manipulation.transpose(self.copy())

    def tolist(self) -> List[Scalar[Self.dtype]]:
        """Converts the NDArray to a 1-D list in row-major (C) order.

        This method is offset- and stride-aware, so it correctly
        handles both owned arrays and non-contiguous views.

        Returns:
            A 1-D list of all elements in row-major order.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                var values = a.tolist()
                print(len(values), values[0], values[5])
            ```
            Output:
            ```
            6 1.0 6.0
            ```
        """
        var result = List[Scalar[Self.dtype]](capacity=self.size)
        if self.is_c_contiguous():
            for i in range(self.size):
                result.append(self.unsafe_get(i))
        else:
            for i in range(self.size):
                var remainder = i
                var index_of_buffer = self.offset
                for dim in range(self.ndim - 1, -1, -1):
                    var dim_size = Int(self.shape.unsafe_load(dim))
                    var coord = remainder % dim_size
                    remainder = remainder // dim_size
                    index_of_buffer += coord * Int(
                        self.strides.unsafe_load(dim)
                    )
                result.append(self._buf[index_of_buffer])
        return result^

    def to_numpy(self) raises -> PythonObject:
        """Converts the array to a NumPy array.

        Returns:
            A NumPy array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](4).reshape(nm.Shape(2, 2))
                print(a.to_numpy())
            ```
            Output:
            ```
            [[0. 1.]
             [2. 3.]]
            ```
        """
        return to_numpy(self)

    # def to_tensor(self) raises -> Tensor[dtype]:
    #     """
    #     Convert array to tensor of the same dtype.

    #     Returns:
    #         A tensor of the same dtype.

    #     Examples:

    #     ```mojo
    #     import numojo as nm
    #     from numojo.prelude import *

    #     def main() raises:
    #         var a = nm.random.randn[f16](2, 3, 4)
    #         print(a)
    #         print(a.to_tensor())

    #         var b = nm.array[i8]("[[1, 2, 3], [4, 5, 6]]")
    #         print(b)
    #         print(b.to_tensor())

    #         var c = nm.array[boolean]("[[1,0], [0,1]]")
    #         print(c)
    #         print(c.to_tensor())
    #     ```
    #     .
    #     """

    #     return to_tensor(self)

    # TODO: Add axis parameter.
    def trace(
        self, offset: Int = 0, axis1: Int = 0, axis2: Int = 1
    ) raises -> NDArray[Self.dtype]:
        """Computes the trace of the ndarray.

        Args:
            offset: The offset of the diagonal from the main diagonal.
            axis1: The first axis.
            axis2: The second axis.

        Returns:
            The trace of the ndarray.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 2.0], [3.0, 4.0]]")
                print(a.trace()[])
            ```
            Output:
            ```
            5.0
            ```
        """
        return linalg.trace[Self.dtype](self, offset, axis1, axis2)

    # TODO: Remove the underscore in the method name when view is supported.
    # def _transpose(self) raises -> Self:
    #     """
    #     Returns a view of transposed array.

    #     It is unsafe!

    #     Returns:
    #         A view of transposed array.
    #     """
    #     return Self(
    #         shape=self.shape._flip(),
    #         buffer=self._buf.ptr,
    #         offset=0,
    #         strides=self.strides._flip(),
    #     )

    def unsafe_ptr[
        mutable: Bool,
        //,
        org: Origin[mut=mutable],
    ](ref[org] self) -> Pointer[Scalar[Self.dtype], org]:
        """Retrieves the pointer to the logical start of the array data.

        For views with a non-zero offset, this returns a pointer to
        the first element of the view, not the start of the underlying
        buffer.

        Parameters:
            mutable: Whether the returned pointer is mutable.
            org: The origin of the returned pointer.

        Returns:
            A pointer whose origin is tied to this array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](4)
                print(a.unsafe_ptr()[2])
            ```
            Output:
            ```
            2.0
            ```
        """
        return (
            self._buf.ptr.unsafe_offset(self.offset)
            .unsafe_mut_cast[mutable]()
            .unsafe_origin_cast[org]()
        )

    def variance[
        returned_dtype: DType = DType.float64
    ](self, ddof: Int = 0) raises -> Scalar[returned_dtype]:
        """Returns the variance of the array.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Args:
            ddof: The delta degree of freedom.

        Returns:
            The variance of the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.variance())
            ```
            Output:
            ```
            2.9166666666666665
            ```
        """
        return statistics.variance[returned_dtype](self, ddof=ddof)

    def variance[
        returned_dtype: DType = DType.float64
    ](self, axis: Int, ddof: Int = 0) raises -> NDArray[returned_dtype]:
        """Returns the variance of the array along the axis. See
        `numojo.variance`.

        Parameters:
            returned_dtype: The returned data type, defaulting to `float64`.

        Args:
            axis: The axis along which the mean is performed.
            ddof: The delta degree of freedom.

        Returns:
            The variance of the array along the axis.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]")
                print(a.variance(axis=1))
            ```
            Output:
            ```
            [2.6667 2.6667]
            1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return statistics.variance[returned_dtype](self, axis=axis, ddof=ddof)

    def swapaxes(self, axis1: Int, axis2: Int) raises -> Self:
        """Interchanges two axes of the array. See `numojo.swapaxes()` for
        more details.

        Args:
            axis1: First axis. Supports negative indices.
            axis2: Second axis. Supports negative indices.

        Returns:
            An array with `axis1` and `axis2` interchanged.

        Raises:
            NumojoError: If either axis is out of bound.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                print(a.swapaxes(0, 1))
            ```
            Output:
            ```
            [[0.0000 3.0000]
            [1.0000 4.0000]
            [2.0000 5.0000]]
            2D-array  Shape: (3, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
            ```
        """
        return manipulation.swapaxes(self, axis1, axis2)

    def repeat(self, repeats: Int) raises -> NDArray[Self.dtype]:
        """Repeats each element of the flattened array `repeats` times.
        See `numojo.repeat()` for more details.

        Args:
            repeats: The number of repetitions for each element. Must be
                non-negative.

        Returns:
            A 1-d array with each element of the flattened array repeated
            `repeats` times.

        Raises:
            NumojoError: If `repeats` is negative.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](3)
                print(a.repeat(2))
            ```
            Output:
            ```
            [0.0000 0.0000 1.0000 1.0000 2.0000 2.0000]
            1D-array  Shape: (6)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return manipulation.repeat(self, repeats)

    def repeat(self, repeats: Int, axis: Int) raises -> NDArray[Self.dtype]:
        """Repeats each slice of the array along `axis` `repeats` times.
        See `numojo.repeat()` for more details.

        Args:
            repeats: The number of repetitions for each slice. Must be
                non-negative.
            axis: The axis along which to repeat. Supports negative
                indices.

        Returns:
            An array with each slice along `axis` repeated `repeats`
            times.

        Raises:
            NumojoError: If `repeats` is negative or `axis` is out of
                bound.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](4).reshape(nm.Shape(2, 2))
                print(a.repeat(2, axis=0))
            ```
            Output:
            ```
            [[0.0000 1.0000]
            [0.0000 1.0000]
            [2.0000 3.0000]
            [2.0000 3.0000]]
            2D-array  Shape: (4, 2)  Strides: (2, 1)  DType: f64  order: C  own data: True
            ```
        """
        return manipulation.repeat(self, repeats, axis=axis)

    def partition(mut self, kth: Int) raises -> NDArray[Self.dtype]:
        """Returns a partially sorted copy of the flattened array. See
        `numojo.partition()` for more details.

        Args:
            kth: The index (into the flattened, sorted array) to
                partition around. Supports negative indices.

        Returns:
            A partially sorted, flattened copy of the array.

        Raises:
            NumojoError: If `kth` is out of bound.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[3.0, 1.0, 2.0, 5.0, 4.0]")
                print(a.partition(2))
            ```
            Output:
            ```
            [1.0000 2.0000 3.0000 4.0000 5.0000]
            1D-array  Shape: (5)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        return sorting.partition(self, kth)

    def argpartition(mut self, kth: Int) raises -> NDArray[DType.int]:
        """Returns the indices that would partition the flattened array.
        See `numojo.argpartition()` for more details.

        Args:
            kth: The index (into the flattened, sorted array) to
                partition around. Supports negative indices.

        Returns:
            Indices that would partition the array.

        Raises:
            NumojoError: If `kth` is out of bound.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.f64]("[3.0, 1.0, 2.0, 5.0, 4.0]")
                print(a.argpartition(2))
            ```
            Output:
            ```
            [     1      2      0      4      3]
            1D-array  Shape: (5)  Strides: (1)  DType: int  order: C  own data: True
            ```
        """
        return sorting.argpartition(self, kth)

    def choose[
        cdtype: DType, //
    ](self, choices: List[NDArray[cdtype]]) raises -> NDArray[cdtype]:
        """Constructs an array by picking, for each element of the array,
        the corresponding element of `choices[self[i]]`.

        The array on which this method is called acts as an index array
        (its values are used as indices into `choices`); regardless of
        its shape, it is treated as a flattened array.

        Parameters:
            cdtype: The element type of the entries of `choices`.

        Args:
            choices: A non-empty list of arrays to choose from, each
                with the same number of elements as this array.

        Returns:
            An array with the same shape as this array (flattened),
            where element `i` is `choices[self[i]][i]`.

        Raises:
            NumojoError: If `choices` is empty, if any entry of
                `choices` does not have the same number of elements as
                this array, or if a value of this array is out of bound
                for indexing into `choices`.

        Examples:
            ```mojo
            import numojo as nm

            var index = nm.fromstring[nm.i32]("[0, 1, 0, 1]")
            var c0 = nm.fromstring[nm.i32]("[10, 20, 30, 40]")
            var c1 = nm.fromstring[nm.i32]("[1, 2, 3, 4]")
            var choices = List(c0, c1)
            print(index.choose(choices))  # [10, 2, 30, 4]
            ```
        """
        var n_choices = len(choices)
        if n_choices == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Error in `choose`: `choices` must be a non-empty list."
                    ),
                    location="choose",
                )
            )

        var idx = self.contiguous()
        var choices_c = List[NDArray[cdtype]]()
        for c in range(n_choices):
            if choices[c].size != idx.size:
                raise Error(
                    NumojoError(
                        category="shape",
                        message=String(
                            "Error in `choose`: `choices[{}]` has {}"
                            " elements, expected {}."
                        ).format(c, choices[c].size, idx.size),
                        location="choose",
                    )
                )
            choices_c.append(choices[c].contiguous())

        var result = NDArray[cdtype](idx.shape)
        for i in range(idx.size):
            var k = Int(idx.unsafe_get(i))
            if (k < 0) or (k >= n_choices):
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Error in `choose`: index {} not in bound [0, {})"
                        ).format(k, n_choices),
                        location="choose",
                    )
                )
            result.unsafe_set(i, choices_c[k].unsafe_get(i))
        return result^

    def byteswap(mut self, inplace: Bool = False) raises -> Self:
        """Swaps the byte order of each element of the array.

        Args:
            inplace: If True, the byte order is swapped in-place (`self`
                is mutated) and `self` is returned; otherwise `self` is
                left unchanged and a swapped copy is returned. Default
                is False.

        Returns:
            The array with the byte order of every element reversed.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.fromstring[nm.i32]("[1, 256, 65536]")
            print(a.byteswap())
            ```
        """
        if not inplace:
            var result = self.copy()
            _ = result.byteswap(inplace=True)
            return result^

        comptime itemsize = size_of[Self.dtype]()

        comptime if itemsize > 1:
            var byte_ptr = self.unsafe_ptr().unsafe_bitcast[UInt8]()
            for elem in range(self.size):
                var base = elem * itemsize
                var lo = 0
                var hi = itemsize - 1
                while lo < hi:
                    var tmp = byte_ptr.unsafe_offset(base + lo)[]
                    byte_ptr.unsafe_offset(
                        base + lo
                    )[] = byte_ptr.unsafe_offset(base + hi)[]
                    byte_ptr.unsafe_offset(base + hi)[] = tmp
                    lo += 1
                    hi -= 1

        return self.copy()

    def getfield[
        target: DType
    ](self, offset: Int = 0) raises -> NDArray[target]:
        """Returns a view-like copy of the array, reinterpreting the bytes
        of each element starting at byte `offset` as `target`.

        Parameters:
            target: The dtype through which the bytes of each element are
                reinterpreted.

        Args:
            offset: The byte offset, within each element, at which the
                `target` field starts. Default is 0.

        Returns:
            An array of dtype `target` with the same shape as this array,
            where each element is composed of the bytes of the
            corresponding element of this array, starting at `offset`.

        Raises:
            NumojoError: If `offset` is negative, or if
                `offset + size_of[target]()` exceeds the size (in bytes)
                of each element of this array.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0]")
            print(a.getfield[nm.i64]())  # bit pattern of each float64
            ```
        """
        comptime src_itemsize = size_of[Self.dtype]()
        comptime tgt_itemsize = size_of[target]()
        if (offset < 0) or (offset + tgt_itemsize > src_itemsize):
            raise Error(
                NumojoError(
                    category="value",
                    message=String(
                        "Error in `getfield`: offset {} with field size {}"
                        " does not fit within the element size {}."
                    ).format(offset, tgt_itemsize, src_itemsize),
                    location="getfield",
                )
            )

        var src = self.contiguous()
        var result = NDArray[target](src.shape)
        var src_ptr = src.unsafe_ptr().unsafe_bitcast[UInt8]()
        var dst_ptr = result.unsafe_ptr().unsafe_bitcast[UInt8]()
        for i in range(src.size):
            var src_base = i * src_itemsize + offset
            var dst_base = i * tgt_itemsize
            for b in range(tgt_itemsize):
                dst_ptr.unsafe_offset(dst_base + b)[] = src_ptr.unsafe_offset(
                    src_base + b
                )[]
        return result^

    def setfield[
        source: DType, //
    ](mut self, val: NDArray[source], offset: Int = 0) raises:
        """Writes the bytes of `val`'s elements into this array in-place,
        starting at byte `offset` within each element.

        Parameters:
            source: The dtype of `val`.

        Args:
            val: An array, of the same number of elements as this array,
                whose per-element bytes are written into this array.
            offset: The byte offset, within each element of this array,
                at which to start writing. Default is 0.

        Raises:
            NumojoError: If `offset` is negative, if
                `offset + size_of[source]()` exceeds the size (in bytes)
                of each element of this array, or if `val` does not have
                the same number of elements as this array.

        Examples:
            ```mojo
            import numojo as nm

            var a = nm.fromstring[nm.f64]("[1.0, 2.0, 3.0]")
            var bits = nm.fromstring[nm.i64]("[0, 0, 0]")
            a.setfield(bits)  # zero out the bit pattern of each float64
            ```
        """
        comptime dst_itemsize = size_of[Self.dtype]()
        comptime src_itemsize = size_of[source]()
        if (offset < 0) or (offset + src_itemsize > dst_itemsize):
            raise Error(
                NumojoError(
                    category="value",
                    message=String(
                        "Error in `setfield`: offset {} with field size {}"
                        " does not fit within the element size {}."
                    ).format(offset, src_itemsize, dst_itemsize),
                    location="setfield",
                )
            )
        if val.size != self.size:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Error in `setfield`: `val` has {} elements,"
                        " expected {}."
                    ).format(val.size, self.size),
                    location="setfield",
                )
            )

        var src = val.contiguous()
        if not self.is_c_contiguous():
            self = self.contiguous()
        var src_ptr = src.unsafe_ptr().unsafe_bitcast[UInt8]()
        var dst_ptr = self.unsafe_ptr().unsafe_bitcast[UInt8]()
        for i in range(self.size):
            var src_base = i * src_itemsize
            var dst_base = i * dst_itemsize + offset
            for b in range(src_itemsize):
                dst_ptr.unsafe_offset(dst_base + b)[] = src_ptr.unsafe_offset(
                    src_base + b
                )[]

    def tobytes(self, order: String = "C") raises -> PythonObject:
        """Returns the raw data of the array as a Python `bytes` object.

        Args:
            order: The memory layout to use when serializing the array:
                `"C"` for row-major, `"F"` for column-major, or `"A"` to
                use `"F"` if the array is Fortran-contiguous and `"C"`
                otherwise. Default is `"C"`.

        Returns:
            A Python `bytes` object holding the raw data of the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.array[nm.u8]("[1, 2, 3]")
                print(a.tobytes())
            ```
            Output:
            ```
            b'\x01\x02\x03'
            ```
        """
        return self.to_numpy().tobytes(order=PythonObject(order))

    def tofile(
        self, fid: String, sep: String = "", format: String = "%s"
    ) raises:
        """Writes the array to a file as text or binary (default).
        See `numpy.ndarray.tofile()` for more details.

        Args:
            fid: The file (by name) to write the array to.
            sep: The separator between array elements if the file is in
                text mode. An empty string (the default) writes the file
                in binary mode.
            format: The format string used when writing in text mode
                (ignored in binary mode).

        Raises:
            NumojoError: If the array is not contiguous.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](3)
                a.tofile("/private/tmp/claude-501/s/940607851250/scratchpad/a.txt", sep=",")
                print(open("/private/tmp/claude-501/s/940607851250/scratchpad/a.txt", "r").read())
            ```
            Output:
            ```
            0.0,1.0,2.0
            ```
        """
        self.to_numpy().tofile(
            file=PythonObject(fid),
            sep=PythonObject(sep),
            format=PythonObject(format),
        )

    def dump(self, file: String) raises:
        """Pickles (serializes) the array to a file.
        See `numpy.ndarray.dump()` for more details.

        Args:
            file: The file (by name) to pickle the array to.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](3)
                a.dump("/private/tmp/claude-501/s/940607851250/scratchpad/a.pkl")
                print("done")
            ```
            Output:
            ```
            done
            ```
        """
        self.to_numpy().dump(PythonObject(file))

    def squeeze(mut self, axis: Int) raises:
        """Removes (squeezes) a single dimension of size 1 from the array shape.

        Args:
            axis: The axis to squeeze. Supports negative indices.

        Raises:
            NumojoError: If the axis is out of range.
            NumojoError: If the dimension at the given axis is not of size 1.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(1, 6))
                a.squeeze(0)
                print(a.shape.__str__())
            ```
            Output:
            ```
            (6)
            ```
        """
        var normalized_axis: Int = axis
        if normalized_axis < 0:
            normalized_axis += self.ndim
        if (normalized_axis < 0) or (normalized_axis >= self.ndim):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Axis {} is out of range for array with {} dimensions."
                        " Use an axis value in the range [-{}, {})."
                    ).format(axis, self.ndim, self.ndim, self.ndim),
                    location="NDArray.squeeze(axis: Int)",
                )
            )

        if self.shape[normalized_axis] != 1:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "Cannot squeeze axis {} with size {}. Only axes with"
                        " length 1 can be removed."
                    ).format(normalized_axis, self.shape[normalized_axis]),
                    location="NDArray.squeeze(axis: Int)",
                )
            )
        self.shape = self.shape.pop(normalized_axis)
        self.strides = self.strides.pop(normalized_axis)
        self.ndim -= 1


# ===----------------------------------------------------------------------=== #
# NDArrayIterator
# ===----------------------------------------------------------------------=== #


struct _NDArrayIter[
    is_mutable: Bool,
    //,
    origin: Origin[mut=is_mutable],
    dtype: DType,
    forward: Bool = True,
](Copyable, Movable):
    # TODO: Return a view instead of copy where possible (when Bufferable is
    # supported).
    """An iterator yielding `ndim-1` array slices over the given dimension.

    It is the default iterator of the `NDArray.__iter__()` method and for loops.
    It can also be constructed using the `NDArray.iter_over_dimension()` method.
    It tries to create a view where possible.

    Parameters:
        is_mutable: Whether the iterator yields mutable references.
        origin: The origin of the pointer to the array.
        dtype: The data type of the item.
        forward: The iteration direction. `False` is backwards.
    """

    var index: Int
    var _buf: DataContainer[Self.dtype]
    var offset: Int
    """Offset of the first element in the data buffer."""
    var dimension: Int
    var length: Int
    var shape: NDArrayShape
    var strides: NDArrayStrides
    """Strides of array or view. It is not necessarily compatible with shape."""
    var ndim: Int
    var size_of_item: Int

    def __init__(
        out self, a: Pointer[NDArray[Self.dtype], Self.origin], dimension: Int
    ) raises:
        """Initializes the iterator.

        Args:
            a: The pointer to the NDArray to iterate over.
            dimension: The dimension to iterate over.

        Raises:
            NumojoError: If `dimension` is out of range for the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.iter_over_dimension(1)
                print(it.ith(2))
            ```
            Output:
            ```
            [2.0000 5.0000]
            1D-array  Shape: (2)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        if dimension < 0 or dimension >= a[].ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Axis {} is out of range for array with {} dimensions."
                        " Choose an axis in the range [0, {})."
                    ).format(dimension, a[].ndim, a[].ndim),
                    location="NDArrayIterator.__init__ (axis check)",
                )
            )

        self._buf = a[]._buf.copy()
        self.offset = a[].offset
        self.dimension = dimension
        self.shape = a[].shape
        self.strides = a[].strides
        self.ndim = a[].ndim
        self.length = a[].shape[dimension]
        self.size_of_item = a[].size // a[].shape[dimension]
        # Status of the iterator
        self.index = 0 if Self.forward else a[].shape[dimension] - 1

    # * Do we return a mutable ref as iter or copy?
    def __iter__(self) -> Self:
        return self.copy()

    def __next__(mut self) raises StopIteration -> NDArray[Self.dtype]:
        if not self.__has_next__():
            raise StopIteration()
        try:
            return self._next_in_bounds()
        except e:
            abort(String(e))

    def _next_in_bounds(mut self) raises -> NDArray[Self.dtype]:
        var result = NDArray[Self.dtype](self.shape.pop(self.dimension))
        var current_index = self.index

        comptime if Self.forward:
            self.index += 1
        else:
            self.index -= 1

        for offset in range(self.size_of_item):
            var remainder = offset
            var item = Item(ndim=self.ndim)
            for i in range(self.ndim - 1, -1, -1):
                if i != self.dimension:
                    # (item._buf.ptr + i).init_pointee_copy(
                    #     Scalar[DType.int](remainder % self.shape[i])
                    # )
                    item.unsafe_set(
                        i, Scalar[DType.int](remainder % self.shape[i])
                    )
                    remainder = remainder // self.shape[i]
                else:
                    # (item._buf.ptr + self.dimension).init_pointee_copy(
                    #     Scalar[DType.int](current_index)
                    # )
                    item.unsafe_set(
                        self.dimension, Scalar[DType.int](current_index)
                    )

            # (result._buf.ptr + offset).init_pointee_copy(
            #     self._buf[IndexMethods.get_1d_index(item, self.strides)]
            # )
            result._buf[offset] = self._buf[
                self.offset + IndexMethods.get_1d_index(item, self.strides)
            ]
        return result^

    @always_inline
    def __has_next__(self) -> Bool:
        comptime if Self.forward:
            return self.index < self.length
        else:
            return self.index >= 0

    def __len__(self) -> Int:
        comptime if Self.forward:
            return self.length - self.index
        else:
            return self.index

    def ith(self, index: Int) raises -> NDArray[Self.dtype]:
        """Gets the i-th array of the iterator.

        Args:
            index: The index of the item. It must be non-negative.

        Returns:
            The i-th `ndim-1`-D array of the iterator.

        Raises:
            NumojoError: If the index is out of range.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.iter_over_dimension(0)
                print(it.ith(1))
            ```
            Output:
            ```
            [3.0000 4.0000 5.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        if (index >= self.length) or (index < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "\nError in `NDArrayIter.ith()`: "
                        "Index ({}) must be in the range of [0, {})"
                    ).format(index, self.length),
                    location="NDArrayIter.ith",
                )
            )

        if self.ndim > 1:
            var result = NDArray[Self.dtype](self.shape.pop(self.dimension))

            for offset in range(self.size_of_item):
                var remainder = offset
                var item: Item = Item(ndim=self.ndim)

                for i in range(self.ndim - 1, -1, -1):
                    if i != self.dimension:
                        item.unsafe_set(
                            i, Scalar[DType.int](remainder % self.shape[i])
                        )
                        remainder = remainder // self.shape[i]
                    else:
                        item.unsafe_set(
                            self.dimension, Scalar[DType.int](index)
                        )

                (result._buf.ptr.unsafe_offset(offset)).unsafe_write(
                    self._buf[
                        self.offset
                        + IndexMethods.get_1d_index(item, self.strides)
                    ]
                )
            return result^

        else:  # 0-D array
            var result: NDArray[Self.dtype] = creation._0darray[Self.dtype](
                self._buf[self.offset + index]
            )
            return result^


struct _NDAxisIter[
    dtype: DType,
    forward: Bool = True,
](Copyable, Movable):
    # TODO: Return a view instead of copy where possible (when Bufferable is
    # supported).
    """An iterator yielding 1-D array slices along the given axis.

    The yielded array slices are guaranteed to be contiguous in memory. It tries
    to create a view where possible. It can be constructed by the
    `NDArray.iter_along_axis()` method. The iterator is useful when applying
    functions along a certain axis.

    Parameters:
        dtype: The data type of the item.
        forward: The iteration direction. `False` is backwards.

    Examples:

    ```
    [[[ 0,  1,  2,  3],
    [ 4,  5,  6,  7],
    [ 8,  9, 10, 11]],
    [[12, 13, 14, 15],
    [16, 17, 18, 19],
    [20, 21, 22, 23]]]
    ```
    The above array is of shape (2,3,3). Itering by `axis=0` returns:
    ```
    [0, 12], [1, 13], [2, 14], [3, 15],
    [4, 16], [5, 17], [6, 18], [7, 19],
    [8, 20], [9, 21], [10, 22], [11, 23]
    ```
    Itering by `axis=1` returns:
    ```
    [0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11],
    [12, 16, 20], [13, 17, 21], [14, 18, 22], [15, 19, 23]
    ```
    """

    var data: DataContainer[Self.dtype]
    var offset: Int
    """Offset of the first element in the data buffer."""
    var axis: Int
    var order: String
    var length: Int
    var size: Int
    var ndim: Int
    var shape: NDArrayShape
    var strides: NDArrayStrides
    """Strides of array or view. It is not necessarily compatible with shape."""
    var strides_compatible: NDArrayStrides
    """Strides according to shape of view and along the axis."""
    var index: Int
    """Status counter."""
    var size_of_item: Int
    """Size of the result 1-d array."""

    def __init__(
        out self,
        data: DataContainer[Self.dtype],
        offset: Int,
        axis: Int,
        order: String,
        shape: NDArrayShape,
        strides: NDArrayStrides,
        ndim: Int,
        size: Int,
    ) raises:
        """Initializes the iterator.

        Args:
            data: The data container of the array.
            offset: The offset of the first element in the data buffer.
            axis: The axis.
            order: The order to traverse the array.
            shape: The shape of the array.
            strides: The strides of the array.
            ndim: The number of dimensions of the array.
            size: The size of the array.

        Raises:
            NumojoError: If `axis` is out of range for the array.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.iter_along_axis(axis=1)
                print(it.ith(0))
            ```
            Output:
            ```
            [0.0000 1.0000 2.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        if axis < 0 or axis >= ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Axis {} is out of range for array with {} dimensions."
                        " Choose an axis in the range [0, {})."
                    ).format(axis, ndim, ndim),
                    location="NDAxisIter.__init__ (axis check)",
                )
            )

        self.data = data.copy()
        self.offset = offset
        self.size = size
        self.size_of_item = shape[axis]
        self.axis = axis
        self.order = order
        self.length = self.size // self.size_of_item
        self.ndim = ndim
        self.shape = shape
        self.strides = strides
        # Construct the compatible strides
        self.strides_compatible = NDArrayStrides(
            ndim=self.ndim, initialized=True
        )
        (self.strides_compatible._buf.ptr.unsafe_offset(axis)).unsafe_write(1)
        var temp = self.shape[axis]
        if order == "C":
            for i in range(self.ndim - 1, -1, -1):
                if i != axis:
                    (
                        self.strides_compatible._buf.ptr.unsafe_offset(i)
                    ).unsafe_write(Scalar[DType.int](temp))
                    temp *= self.shape[i]
        else:
            for i in range(self.ndim):
                if i != axis:
                    (
                        self.strides_compatible._buf.ptr.unsafe_offset(i)
                    ).unsafe_write(Scalar[DType.int](temp))
                    temp *= self.shape[i]

        # Status of the iterator
        self.index = 0 if Self.forward else self.length - 1

    def __has_next__(self) -> Bool:
        comptime if Self.forward:
            return self.index < self.length
        else:
            return self.index >= 0

    def __iter__(self) -> Self:
        return self.copy()

    def __len__(self) -> Int:
        comptime if Self.forward:
            return self.length - self.index
        else:
            return self.index

    def __next__(mut self) raises StopIteration -> NDArray[Self.dtype]:
        if not self.__has_next__():
            raise StopIteration()
        try:
            return self._next_in_bounds()
        except e:
            abort(String(e))

    def _next_in_bounds(mut self) raises -> NDArray[Self.dtype]:
        var res = NDArray[Self.dtype](Shape(self.size_of_item))
        var current_index = self.index

        comptime if Self.forward:
            self.index += 1
        else:
            self.index -= 1

        var remainder = current_index * self.size_of_item
        var item: Item = Item(ndim=self.ndim)

        if self.order == "C":
            for i in range(self.ndim):
                if i != self.axis:
                    item.unsafe_set(
                        i,
                        Scalar[DType.int](
                            remainder // self.strides_compatible[i]
                        ),
                    )
                    remainder %= self.strides_compatible[i]
                else:
                    item.unsafe_set(i, 0)
        else:
            for i in range(self.ndim - 1, -1, -1):
                if i != self.axis:
                    item.unsafe_set(
                        i,
                        Scalar[DType.int](
                            remainder // self.strides_compatible[i]
                        ),
                    )
                    remainder %= self.strides_compatible[i]
                else:
                    item.unsafe_set(i, 0)

        if ((self.axis == self.ndim - 1) or (self.axis == 0)) & (
            (self.shape[self.axis] == 1) or (self.strides[self.axis] == 1)
        ):
            # The memory layout is C-contiguous or F-contiguous
            unsafe_memcpy(
                dest=res._buf.ptr,
                src=(self.data.ptr.unsafe_offset(self.offset)).unsafe_offset(
                    IndexMethods.get_1d_index(item, self.strides)
                ),
                count=self.size_of_item,
            )

        else:
            for j in range(self.size_of_item):
                (res._buf.ptr.unsafe_offset(j)).unsafe_write(
                    self.data.ptr[
                        unsafe_offset=self.offset
                        + IndexMethods.get_1d_index(item, self.strides)
                    ]
                )
                item.unsafe_set(self.axis, item.unsafe_get(self.axis) + 1)

        return res^

    def ith(self, index: Int) raises -> NDArray[Self.dtype]:
        """Gets the i-th 1-d array of the iterator.

        Args:
            index: The index of the item. It must be non-negative.

        Returns:
            The i-th 1-d array of the iterator.

        Raises:
            NumojoError: If the index is out of range.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.iter_along_axis(axis=1)
                print(it.ith(1))
            ```
            Output:
            ```
            [3.0000 4.0000 5.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        if (index >= self.length) or (index < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "\nError in `NDAxisIter.ith()`: "
                        "Index ({}) must be in the range of [0, {})"
                    ).format(index, self.length),
                    location="NDAxisIter.ith",
                )
            )

        var elements: NDArray[Self.dtype] = NDArray[Self.dtype](
            Shape(self.size_of_item)
        )  # initialized doesn't do anything right now.

        var remainder: Int = index * self.size_of_item
        var item: Item = Item(ndim=self.ndim)

        if self.order == "C":
            for i in range(self.ndim):
                if i != self.axis:
                    item.unsafe_set(
                        i,
                        Scalar[DType.int](
                            remainder // self.strides_compatible[i]
                        ),
                    )
                    remainder %= self.strides_compatible[i]
                else:
                    item.unsafe_set(i, 0)
        else:
            for i in range(self.ndim - 1, -1, -1):
                if i != self.axis:
                    item.unsafe_set(
                        i,
                        Scalar[DType.int](
                            remainder // self.strides_compatible[i]
                        ),
                    )
                    remainder %= self.strides_compatible[i]
                else:
                    item.unsafe_set(i, 0)

        if ((self.axis == self.ndim - 1) or (self.axis == 0)) & (
            (self.shape[self.axis] == 1) or (self.strides[self.axis] == 1)
        ):
            # The memory layout is C-contiguous or F-contiguous
            unsafe_memcpy(
                dest=elements._buf.ptr,
                src=(self.data.ptr.unsafe_offset(self.offset)).unsafe_offset(
                    IndexMethods.get_1d_index(item, self.strides)
                ),
                count=self.size_of_item,
            )
        else:
            for j in range(self.size_of_item):
                (elements._buf.ptr.unsafe_offset(j)).unsafe_write(
                    self.data.ptr[
                        unsafe_offset=self.offset
                        + IndexMethods.get_1d_index(item, self.strides)
                    ]
                )
                item.unsafe_set(self.axis, item.unsafe_get(self.axis) + 1)

        return elements^

    def ith_with_offsets(
        self, index: Int
    ) raises -> Tuple[NDArray[DType.int], NDArray[Self.dtype]]:
        """Gets the i-th 1-d array of the iterator and the offsets (in C-order) of
        its elements.

        Args:
            index: The index of the item. It must be non-negative.

        Returns:
            Offsets (in C-order) and elements of the i-th 1-d array of the
            iterator.

        Raises:
            NumojoError: If the index is out of range.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.iter_along_axis(axis=1)
                var pair = it.ith_with_offsets(1)
                print(pair[0])
                print(pair[1])
            ```
            Output:
            ```
            [     3      4      5]
            1D-array  Shape: (3)  Strides: (1)  DType: int  order: C  own data: True
            [3.0000 4.0000 5.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        var offsets: NDArray[DType.int] = NDArray[DType.int](
            Shape(self.size_of_item)
        )
        var elements: NDArray[Self.dtype] = NDArray[Self.dtype](
            Shape(self.size_of_item)
        )

        if (index >= self.length) or (index < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "\nError in `NDAxisIter.ith_with_offsets()`: "
                        "Index ({}) must be in the range of [0, {})"
                    ).format(index, self.length),
                    location="NDAxisIter.ith_with_offsets",
                )
            )

        var remainder: Int = index * self.size_of_item
        var item: Item = Item(ndim=self.ndim)
        for i in range(self.axis):
            item.unsafe_set(i, remainder // self.strides_compatible[i])
            remainder %= self.strides_compatible[i]
        for i in range(self.axis + 1, self.ndim):
            item.unsafe_set(i, remainder // self.strides_compatible[i])
            remainder %= self.strides_compatible[i]

        var new_strides: NDArrayStrides = NDArrayStrides(self.shape, order="C")

        if (self.axis == self.ndim - 1) & (
            (self.shape[self.axis] == 1) or (self.strides[self.axis] == 1)
        ):
            # The memory layout is C-contiguous
            unsafe_memcpy(
                dest=elements._buf.ptr,
                src=(self.data.ptr.unsafe_offset(self.offset)).unsafe_offset(
                    IndexMethods.get_1d_index(item, self.strides)
                ),
                count=self.size_of_item,
            )
            var begin_offset = IndexMethods.get_1d_index(item, new_strides)
            for j in range(self.size_of_item):
                (offsets._buf.ptr.unsafe_offset(j)).unsafe_write(
                    Scalar[DType.int](begin_offset + j)
                )

        elif (self.axis == 0) & (
            (self.shape[self.axis] == 1) or (self.strides[self.axis] == 1)
        ):
            # The memory layout is F-contiguous
            unsafe_memcpy(
                dest=elements._buf.ptr,
                src=(self.data.ptr.unsafe_offset(self.offset)).unsafe_offset(
                    IndexMethods.get_1d_index(item, self.strides)
                ),
                count=self.size_of_item,
            )
            for j in range(self.size_of_item):
                (offsets._buf.ptr.unsafe_offset(j)).unsafe_write(
                    Scalar[DType.int](
                        IndexMethods.get_1d_index(item, new_strides)
                    )
                )
                item.unsafe_set(self.axis, item.unsafe_get(self.axis) + 1)

        else:
            for j in range(self.size_of_item):
                (offsets._buf.ptr.unsafe_offset(j)).unsafe_write(
                    Scalar[DType.int](
                        IndexMethods.get_1d_index(item, new_strides)
                    )
                )
                (elements._buf.ptr.unsafe_offset(j)).unsafe_write(
                    self.data.ptr[
                        unsafe_offset=self.offset
                        + IndexMethods.get_1d_index(item, self.strides)
                    ]
                )
                item.unsafe_set(self.axis, item.unsafe_get(self.axis) + 1)

        return Tuple(offsets^, elements^)


struct _NDIter[
    is_mutable: Bool, //, origin: Origin[mut=is_mutable], dtype: DType
](Copyable, Movable):
    """An iterator yielding the array elements according to the order.

    It can be constructed by the `NDArray.nditer()` method.
    """

    var data: DataContainer[Self.dtype]
    var offset: Int
    """Offset of the first element in the data buffer."""
    var length: Int
    var ndim: Int
    var shape: NDArrayShape
    var strides: NDArrayStrides
    var strides_compatible: NDArrayStrides
    var index: Int
    var axis: Int
    """Axis along which the iterator travels."""
    var order: String
    """Order to traverse the array."""

    def __init__(
        out self, a: NDArray[Self.dtype], order: String, axis: Int
    ) raises:
        """Initializes the iterator.

        Args:
            a: The array to iterate over.
            order: The order to traverse the array, "C" or "F".
            axis: The axis along which the iterator travels.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.nditer()
                print(it.ith(0))
            ```
            Output:
            ```
            0.0
            ```
        """
        self.length = a.size
        self.order = order
        self.axis = axis
        self.data = a._buf.copy()
        self.offset = a.offset
        self.ndim = a.ndim
        self.shape = a.shape
        self.strides = a.strides
        # Construct the compatible strides
        self.strides_compatible = NDArrayStrides(
            ndim=self.ndim, initialized=False
        )
        (self.strides_compatible._buf.ptr.unsafe_offset(axis)).unsafe_write(1)
        var temp = a.shape[axis]
        if order == "C":
            for i in range(self.ndim - 1, -1, -1):
                if i != axis:
                    (
                        self.strides_compatible._buf.ptr.unsafe_offset(i)
                    ).unsafe_write(Scalar[DType.int](temp))
                    temp *= a.shape[i]
        else:
            for i in range(self.ndim):
                if i != axis:
                    (
                        self.strides_compatible._buf.ptr.unsafe_offset(i)
                    ).unsafe_write(Scalar[DType.int](temp))
                    temp *= a.shape[i]

        self.index = 0

    def __iter__(self) -> Self:
        return self.copy()

    def __has_next__(self) -> Bool:
        if self.index < self.length:
            return True
        else:
            return False

    def __next__(mut self) raises StopIteration -> Scalar[Self.dtype]:
        if not self.__has_next__():
            raise StopIteration()
        try:
            return self._next_in_bounds()
        except e:
            abort(String(e))

    def _next_in_bounds(mut self) raises -> Scalar[Self.dtype]:
        var current_index = self.index
        self.index += 1

        var remainder = current_index
        var indices = Item(ndim=self.ndim)

        if self.order == "C":
            for i in range(self.ndim):
                if i != self.axis:
                    (indices._buf.ptr.unsafe_offset(i)).unsafe_write(
                        Scalar[DType.int](
                            remainder // self.strides_compatible._buf[i]
                        )
                    )
                    remainder %= Int(self.strides_compatible._buf[i])
            (indices._buf.ptr.unsafe_offset(self.axis)).unsafe_write(
                Scalar[DType.int](remainder)
            )

        else:
            for i in range(self.ndim - 1, -1, -1):
                if i != self.axis:
                    (indices._buf.ptr.unsafe_offset(i)).unsafe_write(
                        Scalar[DType.int](
                            remainder // self.strides_compatible._buf[i]
                        )
                    )
                    remainder %= Int(self.strides_compatible._buf[i])
            (indices._buf.ptr.unsafe_offset(self.axis)).unsafe_write(
                Scalar[DType.int](remainder)
            )

        return self.data.ptr[
            unsafe_offset=self.offset
            + IndexMethods.get_1d_index(indices, self.strides)
        ]

    def ith(self, index: Int) raises -> Scalar[Self.dtype]:
        """Gets the i-th element of the iterator.

        Args:
            index: The index of the item. It must be non-negative.

        Returns:
            The i-th element of the iterator.

        Raises:
            NumojoError: If the index is out of range.

        Examples:
            ```mojo
            import numojo as nm

            def main() raises:
                var a = nm.arange[nm.f64](6).reshape(nm.Shape(2, 3))
                var it = a.nditer()
                print(it.ith(4))
            ```
            Output:
            ```
            4.0
            ```
        """

        if (index >= self.length) or (index < 0):
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "\nError in `NDIter.ith()`: "
                        "Index ({}) must be in the range of [0, {})"
                    ).format(index, self.length),
                    location="NDIter.ith",
                )
            )

        var remainder = index
        var indices = Item(ndim=self.ndim)

        if self.order == "C":
            for i in range(self.ndim):
                if i != self.axis:
                    (indices._buf.ptr.unsafe_offset(i)).unsafe_write(
                        Scalar[DType.int](
                            remainder // self.strides_compatible._buf[i]
                        )
                    )
                    remainder %= Int(self.strides_compatible._buf[i])
            (indices._buf.ptr.unsafe_offset(self.axis)).unsafe_write(
                Scalar[DType.int](remainder)
            )
        else:
            for i in range(self.ndim - 1, -1, -1):
                if i != self.axis:
                    (indices._buf.ptr.unsafe_offset(i)).unsafe_write(
                        Scalar[DType.int](
                            remainder // self.strides_compatible._buf[i]
                        )
                    )
                    remainder %= Int(self.strides_compatible._buf[i])
            (indices._buf.ptr.unsafe_offset(self.axis)).unsafe_write(
                Scalar[DType.int](remainder)
            )

        return self.data.ptr[
            unsafe_offset=self.offset
            + IndexMethods.get_1d_index(indices, self.strides)
        ]

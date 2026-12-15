# ===----------------------------------------------------------------------=== #
# NuMojo: IndexBuffer
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
IndexBuffer (numojo.core.indexing.index_buffer).
================================================
Shared integer buffer backend for shape/strides/item.

Owns a contiguous heap buffer of Ints and provides small helpers for pointer
access and SIMD load/store.

Exports
-------
- `IndexBuffer`: Index storage.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys import simd_width_of
from std.algorithm.functional import vectorize
from std.os import abort

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.indexing.slicing import InternalSlice


# TODO: Decide how constructors should handle negative sizes, either by raising, aborting, or leaving it to the caller.
struct IndexBuffer(
    Equatable,
    ImplicitlyCopyable,
    Movable,
    RegisterPassable,
    Sized,
    Writable,
):
    """
    Shared integer buffer backend for shape/strides/item.
    """

    comptime element_type: DType = DType.int
    """Element type of the buffer."""
    comptime simd_width: Int = simd_width_of[DType.int]()
    """SIMD width for the element type."""
    comptime _origin = MutUntrackedOrigin
    """Mutability origin of the buffer."""

    var ptr: Pointer[Scalar[Self.element_type], Self._origin]
    """Pointer to the buffer."""
    var ndim: Int
    """Number of elements in the buffer."""

    # ===----------------------------------------------------------------------=== #
    # Lifecycle Methods
    # ===----------------------------------------------------------------------=== #
    # TODO: Add an abort() for negative ndim, since it is invalid.
    def __init__(out self, *, size: Int):
        """
        Initialize an IndexBuffer of given size.

        Args:
            size: Number of elements in the buffer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(size=3)
                print(buf.tolist())
            ```
            Output:
            ```
            [0, 0, 0]
            ```

        """

        self.ndim = size
        if size == 0:
            self.ptr = Pointer[
                Scalar[Self.element_type], Self._origin
            ].unsafe_dangling()
        else:
            self.ptr = unsafe_alloc[Scalar[Self.element_type]](size)
            unsafe_memset_zero(self.ptr, size)

    def __init__(
        out self,
        ptr: Pointer[Scalar[Self.element_type], Self._origin],
        size: Int,
    ):
        """
        Initialize an IndexBuffer with an existing pointer and size.

        Args:
            ptr: UnsafePointer to the buffer.
            size: Number of elements in the buffer.
        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var ptr = unsafe_alloc[Scalar[DType.int]](2)
                ptr.unsafe_offset(0).unsafe_write(4)
                ptr.unsafe_offset(1).unsafe_write(5)
                var buf = IndexBuffer(ptr, 2)
                print(buf.tolist())
            ```
            Output:
            ```
            [4, 5]
            ```

        """
        self.ptr = ptr
        self.ndim = size

    def __init__(out self):
        """
        Initialize an empty IndexBuffer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer()
                print(buf.rank(), buf.is_empty())
            ```
            Output:
            ```
            0 True
            ```

        """
        self.ndim = 0
        self.ptr = Pointer[
            Scalar[Self.element_type], Self._origin
        ].unsafe_dangling()

    # NOTE: In future this will be equivalent to Int.
    def __init__(out self, *values: Scalar[Self.element_type]):
        """
        Initialize an IndexBuffer with given values.

        Args:
            values: Variadic list of integer values.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(1, 2, 3)
                print(buf.tolist())
            ```
            Output:
            ```
            [1, 2, 3]
            ```

        """
        self.ndim = len(values)
        if self.ndim <= 0:
            self.ptr = Pointer[
                Scalar[Self.element_type], Self._origin
            ].unsafe_dangling()
            return
        self.ptr = unsafe_alloc[Scalar[Self.element_type]](self.ndim)
        for i in range(self.ndim):
            (self.ptr.unsafe_offset(i)).unsafe_write(values[i])

    def __init__(out self, values: List[Scalar[Self.element_type]]):
        """
        Initialize an IndexBuffer with a list of values.

        Args:
            values: List of integer values.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var values: List[Int] = [4, 5, 6]
                var buf = IndexBuffer(values)
                print(buf.tolist())
            ```
            Output:
            ```
            [4, 5, 6]
            ```

        """
        self.ndim = len(values)
        if self.ndim <= 0:
            self.ptr = Pointer[
                Scalar[Self.element_type], Self._origin
            ].unsafe_dangling()
            return
        self.ptr = unsafe_alloc[Scalar[Self.element_type]](self.ndim)
        for i in range(self.ndim):
            (self.ptr.unsafe_offset(i)).unsafe_write(values[i])

    def __init__(out self, values: VariadicList[Scalar[Self.element_type], _]):
        """
        Initialize an IndexBuffer with a range of values.

        Args:
            values: Range of integer values.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def make_buffer(*values: Int) -> IndexBuffer:
                return IndexBuffer(values)

            def main():
                var buf = make_buffer(3, 1, 4)
                print(buf.tolist())
            ```
            Output:
            ```
            [3, 1, 4]
            ```

        """
        self.ndim = len(values)
        if self.ndim <= 0:
            self.ptr = Pointer[
                Scalar[Self.element_type], Self._origin
            ].unsafe_dangling()
            return
        self.ptr = unsafe_alloc[Scalar[Self.element_type]](self.ndim)
        for i in range(self.ndim):
            (self.ptr.unsafe_offset(i)).unsafe_write(values[i])

    def __init__(out self, *, copy: Self):
        """
        Copy-initialize an IndexBuffer from another IndexBuffer.

        Args:
            copy: The copy IndexBuffer to copy from.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main() raises:
                var a = IndexBuffer(1, 2, 3)
                var b = IndexBuffer(copy=a)
                b[0] = 9
                print(a.tolist())
                print(b.tolist())
            ```
            Output:
            ```
            [1, 2, 3]
            [9, 2, 3]
            ```

        """
        self.ndim = copy.ndim
        if copy.ndim <= 0:
            self.ptr = Pointer[
                Scalar[Self.element_type], Self._origin
            ].unsafe_dangling()
            return
        self.ptr = unsafe_alloc[Scalar[Self.element_type]](copy.ndim)
        unsafe_memcpy(dest=self.ptr, src=copy.ptr, count=copy.ndim)

    def __deinit__(deinit self):
        """
        Deinitialize the IndexBuffer and free resources.
        """
        if self.ndim > 0:
            self.ptr.unsafe_free()

    # ===----------------------------------------------------------------------=== #
    # Element Access Methods
    # ===----------------------------------------------------------------------=== #
    def get_ptr(
        ref self,
    ) -> ref[self.ptr] Pointer[Scalar[Self.element_type], Self._origin]:
        """
        Get the underlying pointer of the buffer.

        Returns:
            UnsafePointer to the buffer.

        Notes:
            The returned pointer is a reference to the internal pointer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(1, 2, 3)
                print(buf.get_ptr()[1])
            ```
            Output:
            ```
            2
            ```

        """
        return self.ptr

    def offset(
        ref self, offset: Int
    ) -> Pointer[Scalar[Self.element_type], Self._origin]:
        """
        Get a pointer offset by the given amount.

        Args:
            offset: Offset amount.

        Returns:
            UnsafePointer offset by the given amount.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(1, 2, 3)
                print(buf.offset(2)[0])
            ```
            Output:
            ```
            3
            ```

        """
        return self.ptr.unsafe_offset(offset)

    def __getitem__(
        self, idx: Scalar[Self.element_type]
    ) raises -> Scalar[Self.element_type]:
        """
        Get the element at the given index.

        Args:
            idx: Index of the element.

        Returns:
            Element at the given index.
        """
        var index: Int = Int(idx) if idx >= 0 else self.ndim + Int(idx)
        if index < 0 or index >= self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message="index out of bounds",
                    location="IndexBuffer.__getitem__(idx: Int)",
                )
            )
        return self.ptr[unsafe_offset=index]

    def __getitem__(self, slice: Slice) raises -> Self:
        """
        Get a sub-buffer using a slice.

        Args:
            slice: Slice object defining the sub-buffer.

        Returns:
            Sub-buffer defined by the slice.
        """
        var step = slice.step.or_else(1)
        if step == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="slice step cannot be zero",
                    location="IndexBuffer.__getitem__(slice: Slice)",
                )
            )

        var start, end, step_value, length = InternalSlice.get_slice_info(
            slice, self.ndim
        )
        var new_buffer = Self(size=length)
        var idx = 0
        for i in range(start, end, step_value):
            new_buffer.ptr[unsafe_offset=idx] = self.ptr[unsafe_offset=i]
            idx += 1

        return new_buffer^

    def __setitem__(
        mut self,
        idx: Scalar[Self.element_type],
        value: Scalar[Self.element_type],
    ) raises:
        """
        Set the element at the given index.

        Args:
            idx: Index of the element.
            value: Value to set.
        """
        var index: Int = Int(idx) if idx >= 0 else self.ndim + Int(idx)
        if index < 0 or index >= self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message="index out of bounds",
                    location="IndexBuffer.__setitem__(idx: Int)",
                )
            )
        self.ptr[unsafe_offset=index] = value

    def __setitem__(mut self, slice: Slice, value: Self) raises:
        """
        Set a sub-buffer using a slice.

        Args:
            slice: Slice object defining the sub-buffer.
            value: Buffer to set.
        """
        var step = slice.step.or_else(1)
        if step == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="slice step cannot be zero",
                    location="IndexBuffer.__setitem__(slice: Slice)",
                )
            )

        var start, end, step_value, length = InternalSlice.get_slice_info(
            slice, self.ndim
        )
        if length != len(value):
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "attempt to assign sequence of size {} to slice of"
                        " size {}".format(len(value), length)
                    ),
                    location="IndexBuffer.__setitem__(slice: Slice)",
                )
            )

        var idx = 0
        for i in range(start, end, step_value):
            self.ptr[unsafe_offset=i] = value.ptr[unsafe_offset=idx]
            idx += 1

    def unsafe_load[
        width: Int = 1
    ](self, idx: Scalar[Self.element_type]) -> SIMD[Self.element_type, width]:
        """
        Unsafely load a SIMD vector from the buffer at the given index.

        Parameters:
            width: Width of the SIMD vector.

        Args:
            idx: Index to load from.

        Returns:
            SIMD vector loaded from the buffer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(1, 2, 3)
                print(buf.unsafe_load[width=2](1))
            ```
            Output:
            ```
            [2, 3]
            ```

        """
        return self.ptr.unsafe_load[width=width](idx)

    def unsafe_store[
        width: Int = 1
    ](
        self,
        idx: Scalar[Self.element_type],
        value: SIMD[Self.element_type, width],
    ):
        """
        Unsafely store a SIMD vector to the buffer at the given index.

        Parameters:
            width: Width of the SIMD vector.

        Args:
            idx: Index to store to.
            value: SIMD vector to store.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(1, 2, 3)
                buf.unsafe_store[width=2](1, SIMD[DType.int, 2](7, 8))
                print(buf.tolist())
            ```
            Output:
            ```
            [1, 7, 8]
            ```

        """
        self.ptr.unsafe_store[width=width](idx, value)

    # ===----------------------------------------------------------------------=== #
    # Transformation Methods
    # ===----------------------------------------------------------------------=== #

    def extend(self, *values: Int) -> Self:
        """
        Extend the buffer by appending additional integer values.

        Args:
            values: Variadic list of sizes of extended dimensions.

        Returns:
            A new IndexBuffer with the additional values appended.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2).extend(3, 4).tolist())
            ```
            Output:
            ```
            [1, 2, 3, 4]
            ```

        """
        var total_dims = self.ndim + len(values)
        var new_buf = Self(size=total_dims)
        for i in range(self.ndim):
            new_buf.ptr[unsafe_offset=i] = self.ptr[unsafe_offset=i]
        for j in range(len(values)):
            new_buf.ptr[unsafe_offset=self.ndim + j] = Scalar[
                Self.element_type
            ](values[j])
        return new_buf^

    def extend(self, values: List[Int]) -> Self:
        """
        Extend the buffer by appending additional integer values from a List.

        Args:
            values: List of sizes of extended dimensions.

        Returns:
            A new IndexBuffer with the additional values appended.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var more: List[Int] = [3, 4]
                print(IndexBuffer(1, 2).extend(more).tolist())
            ```
            Output:
            ```
            [1, 2, 3, 4]
            ```

        """
        var total_dims = self.ndim + len(values)
        var new_buf = Self(size=total_dims)
        for i in range(self.ndim):
            new_buf.ptr[unsafe_offset=i] = self.ptr[unsafe_offset=i]
        for j in range(len(values)):
            new_buf.ptr[unsafe_offset=self.ndim + j] = Scalar[
                Self.element_type
            ](values[j])
        return new_buf^

    def flip(mut self):
        """
        Flip the items in-place.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(1, 2, 3)
                buf.flip()
                print(buf.tolist())
            ```
            Output:
            ```
            [3, 2, 1]
            ```

        """
        for i in range(self.ndim // 2):
            var temp = self.ptr[unsafe_offset=i]
            self.ptr[unsafe_offset=i] = self.ptr[
                unsafe_offset=self.ndim - 1 - i
            ]
            self.ptr[unsafe_offset=self.ndim - 1 - i] = temp

    def flipped(self) -> Self:
        """
        Returns a new IndexBuffer by reversing the items.

        Returns:
            A new IndexBuffer with the items reversed.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2, 3).flipped().tolist())
            ```
            Output:
            ```
            [3, 2, 1]
            ```

        """
        var res = Self(size=self.ndim)
        for i in range(self.ndim):
            res.ptr[unsafe_offset=i] = self.ptr[unsafe_offset=self.ndim - 1 - i]
        return res^

    def move_axis_to_end(self, axis: Int) -> Self:
        """
        Returns a new IndexBuffer by moving the value at axis to the end.

        Args:
            axis: The axis (index) to move. It should be in [-ndim, ndim).

        Returns:
            A new IndexBuffer with the axis moved to the end.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(5, 6, 7)
                print(buf.move_axis_to_end(0).tolist())
                print(buf.move_axis_to_end(-1).tolist())
            ```
            Output:
            ```
            [6, 7, 5]
            [5, 6, 7]
            ```

        """
        var ax = axis
        if ax < 0:
            ax += self.ndim
        var res = Self(size=self.ndim)
        var idx = 0
        for i in range(self.ndim):
            if i != ax:
                res.ptr[unsafe_offset=idx] = self.ptr[unsafe_offset=i]
                idx += 1
        res.ptr[unsafe_offset=self.ndim - 1] = self.ptr[unsafe_offset=ax]
        return res^

    def pop(self, axis: Int) raises -> Self:
        """
        Drops the item at the given axis (index).

        Args:
            axis: The axis (index) to drop. It should be in [0, ndim).

        Returns:
            A new IndexBuffer with the item at the given axis dropped.
        Raises:
            NumojoError: If the IndexBuffer is empty or the axis is out of bounds.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main() raises:
                print(IndexBuffer(5, 6, 7).pop(1).tolist())
            ```
            Output:
            ```
            [5, 7]
            ```

        """
        if self.ndim < 1:
            raise Error(
                NumojoError(
                    category="value",
                    message="cannot pop from an empty IndexBuffer",
                    location="IndexBuffer.pop()",
                )
            )
        var ax = axis
        if ax < 0:
            ax += self.ndim
        if ax < 0 or ax >= self.ndim:
            raise Error(
                NumojoError(
                    category="value",
                    message="axis out of bounds in IndexBuffer.pop()",
                    location="IndexBuffer.pop",
                )
            )
        var res = Self(size=self.ndim - 1)
        var idx = 0
        for i in range(self.ndim):
            if i == ax:
                continue
            res.ptr[unsafe_offset=idx] = self.ptr[unsafe_offset=i]
            idx += 1
        return res^

    def insert(self, axis: Int, value: Int) raises -> Self:
        """
        Inserts a value at the given axis (index).

        Args:
            axis: The axis (index) to insert at. It should be in [0, ndim].
            value: The value to insert.

        Returns:
            A new IndexBuffer with the value inserted at the given axis.
        Raises:
            NumojoError: If the axis is outside the range [0, ndim].

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main() raises:
                print(IndexBuffer(1, 2, 3).insert(1, 9).tolist())
            ```
            Output:
            ```
            [1, 9, 2, 3]
            ```

        """
        if axis < 0 or axis > self.ndim:
            raise Error(
                NumojoError(
                    category="value",
                    message="axis out of bounds in IndexBuffer.insert()",
                    location="IndexBuffer.insert",
                )
            )
        var res = Self(size=self.ndim + 1)
        for i in range(axis):
            res.ptr[unsafe_offset=i] = self.ptr[unsafe_offset=i]
        res.ptr[unsafe_offset=axis] = Scalar[Self.element_type](value)
        for i in range(axis, self.ndim):
            res.ptr[unsafe_offset=i + 1] = self.ptr[unsafe_offset=i]
        return res^

    def join(self, *others: Self) -> Self:
        """
        Join multiple IndexBuffers into a single IndexBuffer.

        Args:
            others: Variable number of IndexBuffer objects.

        Returns:
            A new IndexBuffer with all values concatenated.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2).join(IndexBuffer(3), IndexBuffer(4, 5)).tolist())
            ```
            Output:
            ```
            [1, 2, 3, 4, 5]
            ```

        """
        var total_dims = self.ndim
        for i in range(len(others)):
            total_dims += others[i].ndim

        var res = Self(size=total_dims)
        var offset = 0
        unsafe_memcpy(dest=res.ptr, src=self.ptr, count=self.ndim)
        offset += self.ndim
        for i in range(len(others)):
            unsafe_memcpy(
                dest=res.ptr.unsafe_offset(offset),
                src=others[i].ptr,
                count=others[i].ndim,
            )
            offset += others[i].ndim
        return res^

    def join(self, others: List[Self]) -> Self:
        """
        Join multiple IndexBuffers into a single IndexBuffer from a List.

        Args:
            others: List of IndexBuffer objects.

        Returns:
            A new IndexBuffer with all values concatenated.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var others = List[IndexBuffer]()
                others.append(IndexBuffer(3))
                others.append(IndexBuffer(4, 5))
                print(IndexBuffer(1, 2).join(others).tolist())
            ```
            Output:
            ```
            [1, 2, 3, 4, 5]
            ```

        """
        var total_dims = self.ndim
        for i in range(len(others)):
            total_dims += others[i].ndim

        var res = Self(size=total_dims)
        var offset = 0
        unsafe_memcpy(dest=res.ptr, src=self.ptr, count=self.ndim)
        offset += self.ndim
        for i in range(len(others)):
            unsafe_memcpy(
                dest=res.ptr.unsafe_offset(offset),
                src=others[i].ptr,
                count=others[i].ndim,
            )
            offset += others[i].ndim
        return res^

    def sort(mut self, order: Bool):
        """
        Sort the IndexBuffer in-place.

        Args:
            order: If True, sort in ascending order; if False, sort in descending order.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(3, 1, 2)
                buf.sort(True)
                print(buf.tolist())
            ```
            Output:
            ```
            [1, 2, 3]
            ```

        """
        for i in range(self.ndim):
            for j in range(0, self.ndim - i - 1):
                if (
                    order
                    and self.ptr[unsafe_offset=j]
                    > self.ptr[unsafe_offset=j + 1]
                ) or (
                    not order
                    and self.ptr[unsafe_offset=j]
                    < self.ptr[unsafe_offset=j + 1]
                ):
                    var temp = self.ptr[unsafe_offset=j]
                    self.ptr[unsafe_offset=j] = self.ptr[unsafe_offset=j + 1]
                    self.ptr[unsafe_offset=j + 1] = temp

    def sorted(self, order: Bool) -> Self:
        """
        Returns a new IndexBuffer that is sorted.

        Args:
            order: If True, sort in ascending order; if False, sort in descending order.

        Returns:
            A new IndexBuffer that is sorted.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(3, 1, 2).sorted(False).tolist())
            ```
            Output:
            ```
            [3, 2, 1]
            ```

        """
        var res = Self(size=self.ndim)
        unsafe_memcpy(dest=res.ptr, src=self.ptr, count=self.ndim)
        res.sort(order)
        return res^

    # ===----------------------------------------------------------------------=== #
    # Static Constructors
    # ===----------------------------------------------------------------------=== #
    @staticmethod
    def arange(start: Int, end: Int, step: Int = 1) raises -> Self:
        """
        Create a IndexBuffer with a range of values.

        Args:
            start: Start of the range.
            end: End of the range.
            step: Step size of the range.

        Returns:
            IndexBuffer with the range of values.
        Raises:
            NumojoError: If the step is zero.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main() raises:
                print(IndexBuffer.arange(0, 10, 3).tolist())
            ```
            Output:
            ```
            [0, 3, 6, 9]
            ```

        """
        if step == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="step must be non-zero in range()",
                    location="IndexBuffer.range",
                )
            )

        var size: Int
        if step > 0:
            size = max(0, (end - start + step - 1) // step)
        else:
            size = max(0, (start - end - step - 1) // (-step))

        var result = Self(size=size)
        var val = start
        for i in range(size):
            result.ptr[unsafe_offset=i] = Scalar[Self.element_type](val)
            val += step

        return result^

    @staticmethod
    def fill(size: Int, value: Int) -> Self:
        """
        Create a IndexBuffer filled with the given value.

        Args:
            size: Number of elements in the buffer.
            value: Value to fill the buffer with.

        Returns:
            IndexBuffer filled with the given value.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer.fill(3, 7).tolist())
            ```
            Output:
            ```
            [7, 7, 7]
            ```

        """
        var res = Self(size=size)
        for i in range(size):
            res.ptr[unsafe_offset=i] = Scalar[Self.element_type](value)
        return res^

    @staticmethod
    def zeros(size: Int) -> Self:
        """
        Create a IndexBuffer filled with zeros.

        Args:
            size: Number of elements in the buffer.

        Returns:
            IndexBuffer filled with zeros.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer.zeros(3).tolist())
            ```
            Output:
            ```
            [0, 0, 0]
            ```

        """
        var res = Self(size=size)
        unsafe_memset_zero(res.ptr, size)
        return res^

    @staticmethod
    def ones(size: Int) -> Self:
        """
        Create a IndexBuffer filled with ones.

        Args:
            size: Number of elements in the buffer.

        Returns:
            IndexBuffer filled with ones.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer.ones(3).tolist())
            ```
            Output:
            ```
            [1, 1, 1]
            ```

        """
        var res = Self(size=size)
        for i in range(size):
            res.ptr[unsafe_offset=i] = 1
        return res^

    @staticmethod
    def linspace(start: Int, end: Int, num: Int) raises -> Self:
        """
        Create a IndexBuffer with linearly spaced values.

        Args:
            start: Start of the range.
            end: End of the range.
            num: Number of elements in the buffer.

        Returns:
            IndexBuffer with linearly spaced values.
        Raises:
            NumojoError: If num is not positive.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main() raises:
                print(IndexBuffer.linspace(0, 8, 5).tolist())
            ```
            Output:
            ```
            [0, 2, 4, 6, 8]
            ```

        """
        if num <= 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="num must be positive in linspace()",
                    location="IndexBuffer.linspace",
                )
            )

        var res = Self(size=num)
        if num == 1:
            res.ptr[unsafe_offset=0] = Scalar[Self.element_type](start)
            return res^

        var step = (end - start) / (num - 1)
        for i in range(num):
            res.ptr[unsafe_offset=i] = Scalar[Self.element_type](
                start + i * step
            )

        return res^

    @staticmethod
    def invert_permutation(perm: Self) -> Self:
        """
        Invert a permutation.

        Args:
            perm: IndexBuffer representing a permutation.

        Returns:
            IndexBuffer representing the inverse permutation.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer.invert_permutation(IndexBuffer(2, 0, 1)).tolist())
            ```
            Output:
            ```
            [1, 2, 0]
            ```

        """
        var n = len(perm)
        var inverted = Self(size=n)
        for i in range(n):
            inverted.ptr[unsafe_offset=perm.ptr[unsafe_offset=i]] = Scalar[
                DType.int
            ](i)
        return inverted^

    # ===----------------------------------------------------------------------=== #
    # Properties
    # ===----------------------------------------------------------------------=== #
    def rank(self) -> Int:
        """
        Get the number of elements in the IndexBuffer.

        Returns:
            Number of elements in the IndexBuffer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(4, 5, 6).rank())
            ```
            Output:
            ```
            3
            ```

        """
        return self.ndim

    def is_empty(self) -> Bool:
        """
        Check if the IndexBuffer is empty.

        Returns:
            True if the IndexBuffer is empty, False otherwise.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer().is_empty())
                print(IndexBuffer(size=2).is_empty())
            ```
            Output:
            ```
            True
            False
            ```

        """
        return self.ndim == 0

    def sum(self) -> Scalar[Self.element_type]:
        """
        Compute the sum of all elements in the IndexBuffer.

        Returns:
            Sum of all elements in the IndexBuffer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2, 3, 4).sum())
            ```
            Output:
            ```
            10
            ```

        """
        var total: Scalar[Self.element_type] = 0
        # def closure[width: Int](i: Int) unified {mut total, read self}:
        #     total += self.load[width](i).reduce_add()
        # vectorize[Self.simd_width](self.ndim, closure)
        for i in range(self.ndim):
            total += self.ptr[unsafe_offset=i]
        return total

    def product(self) -> Scalar[Self.element_type]:
        """
        Compute the product of all elements in the IndexBuffer.

        Returns:
            Product of all elements in the IndexBuffer.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2, 3, 4).product())
            ```
            Output:
            ```
            24
            ```

        """
        var total: Scalar[Self.element_type] = 1
        # def closure[width: Int](i: Int) unified {mut total, read self}:
        #     total += self.load[width](i).reduce_mul()
        # vectorize[Self.simd_width](self.ndim, closure)
        for i in range(self.ndim):
            total *= self.ptr[unsafe_offset=i]
        return total

    # ===----------------------------------------------------------------------=== #
    # Traits
    # ===----------------------------------------------------------------------=== #
    def __len__(self) -> Int:
        """
        Get the number of elements in the IndexBuffer.

        Returns:
            Number of elements in the IndexBuffer.
        """
        return self.ndim

    def __repr__(self) -> String:
        """
        Get the official string representation of the IndexBuffer.

        Returns:
            Official string representation of the IndexBuffer.
        """
        return self.__str__()

    def __str__(self) -> String:
        """
        Get the string representation of the IndexBuffer.

        Returns:
            String representation of the IndexBuffer.
        """
        var res = String("IndexBuffer([")
        for i in range(self.ndim):
            res += String(self.ptr[unsafe_offset=i])
            if i < self.ndim - 1:
                res += String(", ")
        res += String("])")
        return res^

    def write_to[W: Writer](self, mut writer: W):
        """
        Write the IndexBuffer to a writer.
        Parameters:
            W: The type of the writer.

        Args:
            writer: The writer to write the IndexBuffer to.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2, 3))
            ```
            Output:
            ```
            IndexBuffer([1, 2, 3])
            ```

        """
        writer.write("IndexBuffer([")
        for i in range(self.ndim):
            writer.write(String(self.ptr[unsafe_offset=i]))
            if i < self.ndim - 1:
                writer.write(", ")
        writer.write("])")

    def __contains__(self, value: Scalar[Self.element_type]) -> Bool:
        """
        Check if the IndexBuffer contains the given value.

        Args:
            value: Value to check for.

        Returns:
            True if the value is in the IndexBuffer, False otherwise.
        """
        for i in range(self.ndim):
            if self.ptr[unsafe_offset=i] == value:
                return True
        return False

    def __eq__(self, other: IndexBuffer) -> Bool:
        """
        Check if two IndexBuffers are equal.

        Args:
            other: The other IndexBuffer to compare with.

        Returns:
            True if the IndexBuffers are equal, False otherwise.
        """
        if self.ndim != other.ndim:
            return False
        for i in range(self.ndim):
            if self.ptr[unsafe_offset=i] != other.ptr[unsafe_offset=i]:
                return False
        return True

    def __ne__(self, other: IndexBuffer) -> Bool:
        """
        Check if two IndexBuffers are not equal.

        Args:
            other: The other IndexBuffer to compare with.

        Returns:
            True if the IndexBuffers are not equal, False otherwise.
        """
        return not self.__eq__(other)

    # ===----------------------------------------------------------------------=== #
    # Utility Methods
    # ===----------------------------------------------------------------------=== #
    def init_value(mut self, idx: Int, value: Scalar[Self.element_type]):
        """
        Initialize the element at the given index.
        No bounds checking.

        Args:
            idx: Index of the element.
            value: Value to set.
        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                var buf = IndexBuffer(size=3)
                buf.init_value(0, 4)
                buf.init_value(1, 5)
                buf.init_value(2, 6)
                print(buf.tolist())
            ```
            Output:
            ```
            [4, 5, 6]
            ```

        """
        # self.ptr[idx] = value
        (self.ptr.unsafe_offset(idx)).unsafe_write(value)

    def tolist(self) -> List[Scalar[Self.element_type]]:
        """
        Convert the buffer to a list.
        Returns:
            A list containing the elements of the buffer.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main():
                print(IndexBuffer(1, 2, 3).tolist())
            ```
            Output:
            ```
            [1, 2, 3]
            ```

        """
        var result: List[Scalar[Self.element_type]] = List[
            Scalar[Self.element_type]
        ]()
        for i in range(self.ndim):
            result.append(self.ptr[unsafe_offset=i])
        return result^

    # ===----------------------------------------------------------------------=== #
    # Iterators
    # ===----------------------------------------------------------------------=== #
    def __iter__(
        ref self,
    ) -> _IndexBufferIter[Self.element_type, origin_of(self), True]:
        """
        Get a forward iterator for the IndexBuffer.

        Returns:
            Forward iterator for the IndexBuffer.
        """
        return _IndexBufferIter[Self.element_type, origin_of(self), True](
            Pointer(to=self), self.ndim
        )

    def __reversed__(
        ref self,
    ) -> _IndexBufferIter[Self.element_type, origin_of(self), False]:
        """
        Get a backward iterator for the IndexBuffer.

        Returns:
            Backward iterator for the IndexBuffer.
        """
        return _IndexBufferIter[Self.element_type, origin_of(self), False](
            Pointer(to=self), self.ndim
        )


# ===----------------------------------------------------------------------=== #
# IndexBuffer Iterator
# ===----------------------------------------------------------------------=== #
struct _IndexBufferIter[
    dtype: DType,
    origin: ImmOrigin = ImmUntrackedOrigin,
    forward: Bool = True,
](ImplicitlyCopyable, Movable):
    """Iterator for Item.

    Parameters:
        dtype: The data type of the elements in the buffer. It should be an integer type, and defaults to `DType.int`.
        origin: The mutability origin of the iterator.
        forward: The iteration direction. `False` is backwards.
    """

    var index: Int
    var item: Pointer[IndexBuffer, Self.origin]
    var length: Int

    def __init__(
        out self,
        item: Pointer[IndexBuffer, Self.origin],
        length: Int,
    ):
        """
        Initialize the iterator.

        Args:
            item: Pointer to the IndexBuffer to iterate over.
            length: Number of elements to iterate over.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer

            def main() raises:
                var buf = IndexBuffer(1, 2, 3)
                for v in buf:
                    print(v)
            ```
            Output:
            ```
            1
            2
            3
            ```
        """
        self.index = 0 if Self.forward else length - 1
        self.length = length
        self.item = item

    def __iter__(self) -> Self:
        return self

    def __has_next__(self) -> Bool:
        comptime if Self.forward:
            return self.index < self.length
        else:
            return self.index >= 0

    def __next__(mut self) raises StopIteration -> Scalar[Self.dtype]:
        if not self.__has_next__():
            raise StopIteration()
        try:
            return self._next_in_bounds()
        except e:
            abort(String(e))

    def _next_in_bounds(mut self) raises -> Scalar[Self.dtype]:
        comptime if Self.forward:
            var current_index = self.index
            self.index += 1
            return Scalar[Self.dtype](self.item[].__getitem__(current_index))
        else:
            var current_index = self.index
            self.index -= 1
            return Scalar[Self.dtype](self.item[].__getitem__(current_index))

    def __len__(self) -> Int:
        comptime if Self.forward:
            return self.length - self.index
        else:
            return self.index

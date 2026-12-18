# ===----------------------------------------------------------------------=== #
# NuMojo: Item
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Item (numojo.core.indexing.item).
=================================
Multi-dimensional index representation for N-dimensional array access.

The `Item` struct holds a sequence of integer indices (one per dimension) used to specify
coordinates within an N-dimensional array. For example, `arr[Item(1, 2, 3)]` accesses
element at position (1, 2, 3) in a 3D array.

Notes:
    - Each Item instance is backed by a heap-allocated IndexBuffer.
    - Indices are stored as a series of Int values.
    - Item can be used for arbitrary-dimensional array indexing.

Exports
-------
- `Item`: Array item indexing.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.os import abort
from std.builtin.int import index as convert_to_int
from std.memory import (
    unsafe_memcpy,
    unsafe_memset_zero,
)

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.indexing.index_buffer import IndexBuffer
from numojo.core.traits.indexer_collection_element import (
    IndexerCollectionElement,
)


struct Item(
    Equatable,
    ImplicitlyCopyable,
    Movable,
    RegisterPassable,
    Sized,
    Writable,
):
    """
    Represents a multi-dimensional index for array access.

    The `Item` struct is used to specify the coordinates of an element within an N-dimensional array.
    For example, `arr[Item(1, 2, 3)]` retrieves the element at position (1, 2, 3) in a 3D array.

    Each `Item` instance holds a sequence of integer indices, one for each dimension of the array.
    This allows for precise and flexible indexing into arrays of arbitrary dimensionality.

    Example:
        ```mojo
        from numojo.prelude import *
        import numojo as nm
        var arr = nm.arange[f32](0, 27).reshape(Shape(3, 3, 3))
        var value = arr[Item(1, 2, 3)]  # Accesses arr[1, 2, 3]
        ```
    """

    # ===----------------------------------------------------------------------=== #
    # Aliases
    # ===----------------------------------------------------------------------=== #

    comptime element_type: DType = DType.int
    """The data type of the Item elements."""

    # ===----------------------------------------------------------------------=== #
    # Fields
    # ===----------------------------------------------------------------------=== #

    var _buf: IndexBuffer
    """Data buffer."""
    var ndim: Int
    """Number of dimensions (length of the index tuple)."""

    # ===----------------------------------------------------------------------=== #
    # Lifecycle Methods
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __init__(out self):
        """
        Initializes an empty Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var empty = Item()
                print(empty.rank(), len(empty))
                print(empty.tolist())
            ```
            Output:
            ```
            0 0
            []
            ```
        """
        self.ndim = 0
        self._buf = IndexBuffer()

    @always_inline("nodebug")
    def __init__(out self, buf: IndexBuffer):
        """
        Initializes the Item from an IndexBuffer.

        Args:
            buf: The IndexBuffer to initialize from.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer
            from numojo.core.indexing.item import Item

            def main():
                var buf = IndexBuffer(size=2)
                buf.init_value(0, 4)
                buf.init_value(1, 5)
                var item = Item(buf)
                print(item.tolist())
            ```
            Output:
            ```
            [4, 5]
            ```
        """
        self.ndim = buf.ndim
        self._buf = buf

    @always_inline("nodebug")
    def __init__[T: Indexer](out self, *args: T):
        """Construct the Item with variable arguments.

        Parameters:
            T: Type of values. It can be converted to `Int` with `Int()`.

        Args:
            args: Initial values.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                var small = Item(UInt8(4), UInt8(5))
                print(item.tolist())
                print(small.tolist())
            ```
            Output:
            ```
            [1, 2, 3]
            [4, 5]
            ```
        """
        self.ndim = len(args)
        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(
                i, Scalar[Self.element_type](convert_to_int(args[i]))
            )

    @always_inline("nodebug")
    def __init__[T: IndexerCollectionElement](out self, args: List[T]):
        """Construct the Item from a list.

        Parameters:
            T: Type of values. It can be converted to `Int` with `Int()`.

        Args:
            args: Initial values.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var values = List[Int32]()
                values.append(7)
                values.append(8)
                var item = Item(values)
                print(item.tolist())
            ```
            Output:
            ```
            [7, 8]
            ```
        """
        self.ndim = len(args)
        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(
                i, Scalar[Self.element_type](convert_to_int(args[i]))
            )

    @always_inline("nodebug")
    def __init__(out self, args: List[Int]):
        """Construct the Item from a list.

        Args:
            args: Initial values.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var values: List[Int] = [4, 5, 6]
                var item = Item(values)
                print(item.tolist())
            ```
            Output:
            ```
            [4, 5, 6]
            ```
        """
        self.ndim = len(args)
        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(i, Scalar[Self.element_type](args[i]))

    @always_inline("nodebug")
    def __init__(out self, args: VariadicList[Int, _]):
        """Construct the Item from a variadic list.

        Args:
            args: Initial values.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def make_item(*values: Int) -> Item:
                return Item(values)

            def main():
                var item = make_item(3, 1, 4)
                print(item.tolist())
            ```
            Output:
            ```
            [3, 1, 4]
            ```
        """
        self.ndim = len(args)
        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(i, Scalar[Self.element_type](args[i]))

    @always_inline("nodebug")
    def __init__(out self, *, ndim: Int):
        """Construct the Item with given length and initialize to zero.

        Args:
            ndim: The length of the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var zeros = Item(ndim=3)
                print(zeros.tolist())
            ```
            Output:
            ```
            [0, 0, 0]
            ```
        """
        self.ndim = ndim
        self._buf = IndexBuffer(size=ndim)
        unsafe_memset_zero(self._buf.ptr, ndim)

    @always_inline("nodebug")
    def __init__(out self, *, copy: Self):
        """Copy construct the Item.

        Args:
            copy: The Item to copy.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main() raises:
                var a = Item(1, 2, 3)
                var b = Item(copy=a)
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
        self._buf = IndexBuffer(size=self.ndim)
        unsafe_memcpy(dest=self._buf.ptr, src=copy._buf.ptr, count=copy.ndim)

    # ===----------------------------------------------------------------------=== #
    # Element Access Methods
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __getitem__(self, idx: Int) raises -> Int:
        """Gets the value at the specified index.

        Args:
            idx: The index of the value to get.

        Returns:
            The value at the specified index.

        Raises:
            NumojoError: If index is out of range.
        """
        return Int(self._buf[idx])

    @always_inline("nodebug")
    def __getitem__(self, slice_index: Slice) raises -> Self:
        """
        Return a sliced view of the item as a new Item.

        Args:
            slice_index: Slice object defining the sub-buffer.

        Returns:
            A new Item representing the sliced values.
        """
        return Self(self._buf[slice_index])

    @always_inline("nodebug")
    def __setitem__(mut self, idx: Int, val: Int) raises:
        """Set the value at the specified index.

        Args:
            idx: The index of the value to set.
            val: The value to set.

        Raises:
            NumojoError: If index is out of range.
        """
        self._buf[idx] = val

    def load[
        width: Int = 1
    ](self, idx: Int) raises -> SIMD[Self.element_type, width]:
        """
        Load a SIMD vector from the Item at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to load from.

        Returns:
            A SIMD vector containing the loaded values.

        Raises:
            NumojoError: If the load exceeds the bounds of the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main() raises:
                var item = Item(1, 2, 3, 4)
                print(item.load[width=2](1))
            ```
            Output:
            ```
            [2, 3]
            ```
        """
        if idx < 0 or idx + width > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Load operation out of bounds: idx={} width={} ndim={}."
                        " Ensure that idx and width are within valid range."
                    ).format(idx, width, self.ndim),
                    location="Item.load",
                )
            )
        return self._buf.unsafe_load[width=width](idx)

    def store[
        width: Int = 1
    ](self, idx: Int, value: SIMD[Self.element_type, width]) raises:
        """
        Store a SIMD vector into the Item at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to store to.
            value: The SIMD vector to store.

        Raises:
            NumojoError: If the store exceeds the bounds of the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main() raises:
                var item = Item(0, 0, 0)
                item.store[width=2](1, SIMD[DType.int, 2](7, 8))
                print(item.tolist())
            ```
            Output:
            ```
            [0, 7, 8]
            ```
        """
        if idx < 0 or idx + width > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Store operation out of bounds: idx={} width={}"
                        " ndim={}. Ensure that idx and width are within valid"
                        " range."
                    ).format(idx, width, self.ndim),
                    location="Item.store",
                )
            )
        self._buf.unsafe_store[width=width](idx, value)

    def unsafe_load[
        width: Int = 1
    ](self, idx: Int) -> SIMD[Self.element_type, width]:
        """
        Unsafely load a SIMD vector from the Item at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to load from.

        Returns:
            A SIMD vector containing the loaded values.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                print(item.unsafe_load[width=2](0))
            ```
            Output:
            ```
            [1, 2]
            ```
        """
        return self._buf.unsafe_load[width=width](idx)

    def unsafe_store[
        width: Int = 1
    ](self, idx: Int, value: SIMD[Self.element_type, width]):
        """
        Unsafely store a SIMD vector into the Item at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to store to.
            value: The SIMD vector to store.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                item.unsafe_store[width=2](1, SIMD[DType.int, 2](8, 9))
                print(item.tolist())
            ```
            Output:
            ```
            [1, 8, 9]
            ```
        """
        self._buf.unsafe_store[width=width](idx, value)

    @always_inline
    def unsafe_get(self, idx: Int) -> Scalar[Self.element_type]:
        """
        Get the element at the specified index without bounds checking.

        Args:
            idx: The index of the element to get.

        Returns:
            The element at the specified index.

        Notes:
            No bounds checking is performed. Caller must ensure `idx` is in [0, ndim).

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(5, 6, 7)
                print(item.unsafe_get(2))
            ```
            Output:
            ```
            7
            ```
        """
        return self.unsafe_load[width=1](idx)

    @always_inline
    def unsafe_set(mut self, idx: Int, value: Scalar[Self.element_type]):
        """
        Set the element at the specified index without bounds checking.

        Args:
            idx: The index of the element to set.
            value: The value to store at the specified index.

        Notes:
            No bounds checking is performed. Caller must ensure `idx` is in [0, ndim).

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(5, 6, 7)
                item.unsafe_set(0, 9)
                print(item.tolist())
            ```
            Output:
            ```
            [9, 6, 7]
            ```
        """
        self.unsafe_store[width=1](idx, value)

    # ===----------------------------------------------------------------------=== #
    # Transformation Methods
    # ===----------------------------------------------------------------------=== #

    def swapaxes(self, axis1: Int, axis2: Int) raises -> Self:
        """
        Returns a new item with the given axes swapped.

        Args:
            axis1: The first axis to swap.
            axis2: The second axis to swap.

        Returns:
            A new item with the given axes swapped.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main() raises:
                print(Item(1, 2, 3).swapaxes(0, 2).tolist())
            ```
            Output:
            ```
            [3, 2, 1]
            ```
        """
        var res = self
        var val1 = res[axis1]
        var val2 = res[axis2]
        res[axis1] = val2
        res[axis2] = val1
        return res

    def join(self, *others: Self) -> Self:
        """
        Join multiple items into a single item.

        Args:
            others: Variable number of Item objects.

        Returns:
            A new Item object with all values concatenated.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(1, 2).join(Item(3), Item(4, 5)).tolist())
            ```
            Output:
            ```
            [1, 2, 3, 4, 5]
            ```
        """
        var bufs = List[IndexBuffer]()
        for i in range(len(others)):
            bufs.append(others[i]._buf)
        return Self(self._buf.join(bufs))

    def extend(self, *values: Int) -> Self:
        """
        Extend the Item by appending the given values.

        Args:
            values: Values to append to the Item.

        Returns:
            A new Item with the given values appended.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(1, 2).extend(3, 4).tolist())
            ```
            Output:
            ```
            [1, 2, 3, 4]
            ```
        """
        var new_vals = List[Int]()
        for i in range(self.ndim):
            new_vals.append(values[i])
        return Self(self._buf.extend(new_vals))

    def flip(mut self):
        """
        Flip the items in-place.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                item.flip()
                print(item.tolist())
            ```
            Output:
            ```
            [3, 2, 1]
            ```
        """
        self._buf.flip()

    def flipped(self) -> Self:
        """
        Returns a new item by flipping the items.

        Returns:
            A new item with the items flipped.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(1, 2, 3).flipped().tolist())
            ```
            Output:
            ```
            [3, 2, 1]
            ```
        """
        return Self(self._buf.flipped())

    def move_axis_to_end(self, axis: Int) -> Self:
        """
        Returns a new item by moving the value of axis to the end.

        Args:
            axis: The axis (index) to move.

        Returns:
            A new item with the specified axis moved to the end.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(1, 2, 3).move_axis_to_end(0).tolist())
            ```
            Output:
            ```
            [2, 3, 1]
            ```
        """
        return Self(self._buf.move_axis_to_end(axis))

    def pop(self, axis: Int) raises -> Self:
        """
        Drops information of certain axis.

        Args:
            axis: The axis (index) to drop.

        Returns:
            A new item with the item at the given axis (index) dropped.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main() raises:
                print(Item(1, 2, 3).pop(1).tolist())
            ```
            Output:
            ```
            [1, 3]
            ```
        """
        return Self(self._buf.pop(axis))

    # ===----------------------------------------------------------------------=== #
    # Properties
    # ===----------------------------------------------------------------------=== #
    @always_inline("nodebug")
    def rank(self) -> Int:
        """
        Returns the number of dimensions of the Item.

        Returns:
            The rank (ndim) of the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(1, 2, 3).rank())
            ```
            Output:
            ```
            3
            ```
        """
        return self.ndim

    def sum(self) -> Scalar[Self.element_type]:
        """
        Compute the sum of all elements in Item.

        Returns:
            Sum of all elements in the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(1, 2, 3).sum())
            ```
            Output:
            ```
            6
            ```
        """
        return self._buf.sum()

    def product(self) -> Scalar[Self.element_type]:
        """
        Compute the product of all elements in the Item.

        Returns:
            Product of all elements in the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(2, 3, 4).product())
            ```
            Output:
            ```
            24
            ```
        """
        return self._buf.product()

    # ===----------------------------------------------------------------------=== #
    # Traits
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __len__(self) -> Int:
        """Get the length of the Item.

        Returns:
            The length of the Item.
        """
        return self.ndim

    @always_inline("nodebug")
    def __repr__(self) -> String:
        """
        Returns a string representation of the Item.

        Returns:
            String representation of the Item.
        """
        return "numojo.Item" + self.__str__()

    def write_repr_to[W: Writer](self, mut writer: W):
        """Write the string representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer that receives the string representation.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                var s = String()
                item.write_repr_to(s)
                print(s)
            ```
            Output:
            ```
            numojo.Item(1, 2, 3)
            ```
        """
        # TODO: Deprecate `__repr__` and move its body directly into this method.
        writer.write(self.__repr__())

    @always_inline("nodebug")
    def __str__(self) -> String:
        """
        Returns a string representation of the Item.

        Returns:
            String representation of the Item.
        """
        var result: String = "("
        for i in range(self.ndim):
            result += String(self._buf.unsafe_load(i))
            if i < self.ndim - 1:
                result += ", "
        result += ")"
        return result

    def write_to[W: Writer](self, mut writer: W):
        """
        Writes the Item representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer that receives the Item representation.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                var s = String()
                item.write_to(s)
                print(s.strip())
            ```
            Output:
            ```
            Coordinates: (1, 2, 3)
            ```
        """
        writer.write("Coordinates: " + self.__str__() + "  ")

    @always_inline("nodebug")
    def __eq__(self, other: Self) -> Bool:
        """
        Checks if two items have identical dimensions and values.

        Args:
            other: The item to compare with.

        Returns:
            True if both items have identical dimensions and values.
        """
        return self._buf == other._buf

    @always_inline("nodebug")
    def __ne__(self, other: Self) -> Bool:
        """
        Checks if two items have different dimensions or values.

        Args:
            other: The item to compare with.

        Returns:
            True if both items do not have identical dimensions or values.
        """
        return not self.__eq__(other)

    def __contains__(self, val: Scalar[Self.element_type]) -> Bool:
        """
        Check if the Item contains the given value.

        Args:
            val: Value to check for.

        Returns:
            True if the value is in the Item, False otherwise.
        """
        return val in self._buf

    # ===----------------------------------------------------------------------=== #
    # Utility Methods
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def tolist(self) -> List[Int]:
        """
        Convert the Item to a list of integers.

        Returns:
            A list containing the Item values.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                print(Item(3, 1, 4).tolist())
            ```
            Output:
            ```
            [3, 1, 4]
            ```
        """
        var res = List[Int]()
        for i in range(self.ndim):
            res.append(Int(self._buf.unsafe_load(i)))
        return res^

    @always_inline("nodebug")
    def normalize_index(self, index: Int) -> Int:
        """
        Normalizes the given index to be within the valid range [0, ndim).

        Args:
            index: The index to normalize.

        Returns:
            The normalized index.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main():
                var item = Item(1, 2, 3)
                print(item.normalize_index(-1))
                print(item.normalize_index(0))
            ```
            Output:
            ```
            2
            0
            ```
        """
        var norm_idx: Int = index
        if norm_idx < 0:
            norm_idx += self.ndim
        return norm_idx

    # ===----------------------------------------------------------------------=== #
    # Iterators
    # ===----------------------------------------------------------------------=== #
    def __iter__(ref self) -> _ItemIter[origin_of(self), True]:
        """Iterate over elements of the Item.

        Returns:
            An iterator of Item elements.
        """
        return _ItemIter[origin_of(self), True](
            item=Pointer(to=self),
            length=self.ndim,
        )

    def __reversed__(ref self) -> _ItemIter[origin_of(self), False]:
        """Iterate over elements of the Item in reverse.

        Returns:
            An iterator of Item elements in reverse.
        """
        return _ItemIter[origin_of(self), False](
            item=Pointer(to=self),
            length=self.ndim,
        )


struct _ItemIter[
    origin: ImmOrigin = ImmUntrackedOrigin,
    forward: Bool = True,
](ImplicitlyCopyable, Movable):
    """Iterator for Item.

    Parameters:
        origin: The origin of the Item being iterated.
        forward: The iteration direction. `False` is backwards.
    """

    var index: Int
    var item: Pointer[Item, Self.origin]
    var length: Int

    def __init__(
        out self,
        item: Pointer[Item, Self.origin],
        length: Int,
    ):
        """
        Initialize the iterator over an Item.

        Args:
            item: Pointer to the Item being iterated over.
            length: Number of elements in the Item.

        Examples:
            ```mojo
            from numojo.core.indexing.item import Item

            def main() raises:
                var item = Item(1, 2, 3)
                for value in item:
                    print(value)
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

    def __next__(mut self) raises StopIteration -> Scalar[DType.int]:
        if not self.__has_next__():
            raise StopIteration()
        try:
            return self._next_in_bounds()
        except e:
            abort(String(e))

    def _next_in_bounds(mut self) raises -> Scalar[DType.int]:
        comptime if Self.forward:
            var current_index = self.index
            self.index += 1
            return Scalar[DType.int](self.item[].__getitem__(current_index))
        else:
            var current_index = self.index
            self.index -= 1
            return Scalar[DType.int](self.item[].__getitem__(current_index))

    def __len__(self) -> Int:
        comptime if Self.forward:
            return self.length - self.index
        else:
            return self.index + 1

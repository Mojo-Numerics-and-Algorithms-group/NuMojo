# ===----------------------------------------------------------------------=== #
# NuMojo: Offset computation
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Offset computation (numojo.core.indexing.offset).
=================================================
Indexing offset calculation functions.

Computes the flat index (offset) in memory for a given set of
multi-dimensional indices and strides, translating multi-dimensional
indexing into flat memory access.

Exports
-------
- `IndexMethods`: Offset calculation utilities.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.layout import NDArrayStrides
from numojo.core.indexing.item import Item


# TODO: Define a IndexContainerLike trait and use that to replace many of these get_1d_index overloads.
struct IndexMethods:
    @staticmethod
    def get_1d_index(indices: List[Int], strides: NDArrayStrides) -> Int:
        """Dot `indices` with `strides` to get a flat memory offset.

        This is the core of multi-dimensional indexing: given an index
        per axis and the array's per-axis strides, the flat position of
        that element is `sum(indices[i] * strides[i] for i in axes)`.

        Args:
            indices: One index per axis.
            strides: The array's strides.

        Returns:
            The flat (1-D) index into the array's underlying buffer.

        Examples:
        ```mojo
        from numojo.core.indexing.offset import IndexMethods
        from numojo.core.layout import NDArrayStrides
        def main() raises:
            var strides = NDArrayStrides(strides=[3, 1])
            print(IndexMethods.get_1d_index([1, 2], strides))  # 5
        ```
        """
        var idx: Int = 0
        for i in range(strides.ndim):
            idx += indices[i] * Int(strides.unsafe_load(i))
        return idx

    @staticmethod
    def get_1d_index(indices: Item, strides: NDArrayStrides) -> Int:
        """Same as the `List[Int]` overload, but for indices held in an `Item`.

        Args:
            indices: One index per axis, as an `Item`.
            strides: The array's strides.

        Returns:
            The flat (1-D) index into the array's underlying buffer.

        Examples:
        ```mojo
        from numojo.core.indexing.item import Item
        from numojo.core.indexing.offset import IndexMethods
        from numojo.core.layout import NDArrayStrides
        def main() raises:
            var strides = NDArrayStrides(strides=[3, 1])
            print(IndexMethods.get_1d_index(Item(1, 2), strides))  # 5
        ```
        """
        var idx: Int = 0
        for i in range(strides.ndim):
            idx += Int(indices.unsafe_load(i) * strides.unsafe_load(i))
        return idx

    @staticmethod
    def get_1d_index(
        indices: VariadicList[Int, _], strides: NDArrayStrides
    ) -> Int:
        """Same as the `List[Int]` overload, but for variadic indices.

        Lets call sites pass indices as `a[0, 1]`-style variadic
        arguments instead of building a `List[Int]` first.

        Args:
            indices: One index per axis, as a `VariadicList`.
            strides: The array's strides.

        Returns:
            The flat (1-D) index into the array's underlying buffer.

        Examples:
            A `VariadicList` only arises from a variadic (`*args`)
            parameter, so this overload is used internally where indices
            already come in that form; see the `List[Int]` overload
            above for the same computation in a directly runnable form.
        """
        var idx: Int = 0
        for i in range(strides.ndim):
            idx += indices[i] * Int(strides.unsafe_load(i))
        return idx

    @staticmethod
    def get_1d_index(indices: List[Int], strides: List[Int]) -> Int:
        """Same as the `NDArrayStrides` overload, but for plain `List[Int]` strides.

        Args:
            indices: One index per axis.
            strides: One stride per axis, as a plain list.

        Returns:
            The flat (1-D) index into the array's underlying buffer.

        Examples:
        ```mojo
        from numojo.core.indexing.offset import IndexMethods
        def main():
            print(IndexMethods.get_1d_index([1, 2], [3, 1]))  # 5
        ```
        """
        var idx: Int = 0
        for i in range(len(strides)):
            idx += indices[i] * strides[i]
        return idx

    @staticmethod
    def get_1d_index(
        indices: VariadicList[Int, _], strides: VariadicList[Int, _]
    ) -> Int:
        """Same as the `List[Int]` overload, but for variadic indices and strides.

        Args:
            indices: One index per axis, as a `VariadicList`.
            strides: One stride per axis, as a `VariadicList`.

        Returns:
            The flat (1-D) index into the array's underlying buffer.

        Examples:
            Used internally where both indices and strides already come
            in as variadic arguments; see the `List[Int]` overload above
            for the same computation in a directly runnable form.
        """
        var idx: Int = 0
        for i in range(len(strides)):
            idx += indices[i] * strides[i]
        return idx

    @staticmethod
    def get_1d_index(indices: Tuple[Int, Int], strides: Tuple[Int, Int]) -> Int:
        """Same as the `List[Int]` overload, specialized to 2-D (row, col).

        Args:
            indices: The `(row, col)` index.
            strides: The `(row_stride, col_stride)` strides.

        Returns:
            The flat (1-D) index into the array's underlying buffer.

        Examples:
        ```mojo
        from numojo.core.indexing.offset import IndexMethods
        def main():
            print(IndexMethods.get_1d_index((1, 2), (3, 1)))  # 5
        ```
        """
        return indices[0] * strides[0] + indices[1] * strides[1]

    @staticmethod
    def transfer_offset(offset: Int, strides: NDArrayStrides) raises -> Int:
        """Re-express a flat offset under the opposite memory order.

        Decomposes `offset` back into per-axis indices using `strides`,
        then recombines those same indices with `strides.flipped()` to
        get the offset the same element would have under the opposite
        (C- vs F-contiguous) layout.

        Args:
            offset: The flat offset of an element under `strides`'s
                layout.
            strides: The strides that `offset` was computed with.

        Returns:
            The flat offset of the same element under the flipped
            (opposite C/F order) strides.

        Examples:
        ```mojo
        from numojo.core.indexing.offset import IndexMethods
        from numojo.core.layout import NDArrayStrides
        def main() raises:
            var c_strides = NDArrayStrides(strides=[3, 1])
            print(IndexMethods.transfer_offset(5, c_strides))
        ```
        """
        var remainder: Int = offset
        var indices: Item = Item(ndim=len(strides))
        for i in range(len(strides)):
            indices[i] = remainder // strides[i]
            remainder %= strides[i]

        return Self.get_1d_index(indices, strides.flipped())

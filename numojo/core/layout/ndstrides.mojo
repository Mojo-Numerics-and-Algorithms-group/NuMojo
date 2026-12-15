# ===----------------------------------------------------------------------=== #
# NuMojo: NDArrayStrides type
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
NDArrayStrides (numojo.core.layout.ndstrides).
==============================================
Memory layout and indexing strides.

Represents memory strides for calculating offsets when indexing into arrays.
For example, strides [12, 4] mean each element in dimension 1 is 12 bytes apart,
and each element in dimension 2 is 4 bytes apart.

Exports
-------
- `NDArrayStrides`: Stride container for memory layout.

Notes:
    - The number of elements in the strides must match the number of dimensions.
    - Strides are validated upon creation to ensure correctness.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.os import abort
from std.memory import unsafe_memcpy

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.indexing.index_buffer import IndexBuffer
from numojo.core.layout.ndshape import NDArrayShape


struct NDArrayStrides(
    Equatable,
    ImplicitlyCopyable,
    Movable,
    RegisterPassable,
    Sized,
    Writable,
):
    """
    Represents the strides (memory layout) of an NDArray.

    Strides are stored as a series of `Int` values in memory and define how to traverse
    array elements in memory for efficient indexing and iteration.
    """

    # ===----------------------------------------------------------------------=== #
    # Aliases
    # ===----------------------------------------------------------------------=== #

    comptime element_type: DType = DType.int
    """The data type of the NDArrayStrides elements."""

    # ===----------------------------------------------------------------------=== #
    # Fields
    # ===----------------------------------------------------------------------=== #

    var _buf: IndexBuffer
    """Data buffer."""
    var ndim: Int
    """Number of dimensions of array. It must be larger than 0."""

    # ===----------------------------------------------------------------------=== #
    # Lifecycle Methods
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __init__(out self):
        """
        Initializes an empty NDArrayStrides.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main():
                var empty = NDArrayStrides()
                print(len(empty))
                print(empty.tolist())
            ```
            Output:
            ```
            0
            []
            ```
        """
        self.ndim = 0
        self._buf = IndexBuffer()

    @always_inline("nodebug")
    def __init__(out self, buf: IndexBuffer):
        """
        Initializes the NDArrayStrides from an IndexBuffer.

        Args:
            buf: The IndexBuffer to initialize from.

        Examples:
            ```mojo
            from numojo.core.indexing.index_buffer import IndexBuffer
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main():
                var buf = IndexBuffer(size=2)
                buf.init_value(0, 4)
                buf.init_value(1, 2)
                var strides = NDArrayStrides(buf)
                print(strides.tolist())
            ```
            Output:
            ```
            [4, 2]
            ```
        """
        self.ndim = buf.ndim
        self._buf = buf

    @always_inline("nodebug")
    def __init__(out self, *strides: Int) raises:
        """
        Initializes the NDArrayStrides from strides.

        Args:
            strides: Strides of the array.

        Raises:
           NumojoError: If the number of dimensions is not positive.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                print(strides.tolist())
            ```
            Output:
            ```
            [4, 2, 1]
            ```
        """
        self.ndim = len(strides)
        if self.ndim <= 0:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Number of dimensions must be positive, got {}. Provide"
                        " at least one stride value.".format(self.ndim)
                    ),
                    location="NDArrayStrides.__init__(*strides: Int)",
                )
            )

        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(i, Scalar[DType.int](strides[i]))

    @always_inline("nodebug")
    def __init__(out self, strides: List[Int]) raises:
        """
        Initializes the NDArrayStrides from a list of strides.

        Args:
            strides: Strides of the array.

        Raises:
           NumojoError: If the number of dimensions is not positive.

        Notes:
            A call with a single `List[Int]` argument is ambiguous with
            `__init__(shape: List[Int], order: String = "C")` and does not
            compile at present.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var values: List[Int] = [6, 3, 1]
                var strides = NDArrayStrides(values)
                print(strides.tolist())
            ```
            Output:
            ```
            [6, 3, 1]
            ```
        """
        self.ndim = len(strides)
        if self.ndim <= 0:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Number of dimensions must be positive, got {}. Provide"
                        " a non-empty list of strides.".format(self.ndim)
                    ),
                    location="NDArrayStrides.__init__(strides: List[Int])",
                )
            )

        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(i, Scalar[DType.int](strides[i]))

    @always_inline("nodebug")
    def __init__(out self, strides: VariadicList[Int, _]) raises:
        """
        Initializes the NDArrayStrides from a variadic list of strides.

        Args:
            strides: Strides of the array.

        Raises:
           NumojoError: If the number of dimensions is not positive.

        Notes:
            A call with a single variadic `List` argument is ambiguous with
            `__init__(shape: VariadicList[Int, _], order: String = "C")` and
            does not compile at present.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def make_strides(*vals: Int) raises -> NDArrayStrides:
                return NDArrayStrides(vals)

            def main() raises:
                var strides = make_strides(8, 4, 2)
                print(strides.tolist())
            ```
            Output:
            ```
            [8, 4, 2]
            ```
        """
        self.ndim = len(strides)
        if self.ndim <= 0:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Number of dimensions must be positive, got {}. Provide"
                        " a non-empty variadic list of strides.".format(
                            self.ndim
                        )
                    ),
                    location=(
                        "NDArrayStrides.__init__(strides: VariadicList[Int])"
                    ),
                )
            )

        self._buf = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            self._buf.init_value(i, Scalar[DType.int](strides[i]))

    @always_inline("nodebug")
    def __init__(out self, strides: NDArrayStrides):
        """
        Initializes the NDArrayStrides from another strides.
        A deep-copy of the elements is conducted.

        Args:
            strides: Strides of the array.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var a = NDArrayStrides(4, 2, 1)
                var b = NDArrayStrides(a)
                b[0] = 9
                print(a.tolist())
                print(b.tolist())
            ```
            Output:
            ```
            [4, 2, 1]
            [9, 2, 1]
            ```
        """
        self.ndim = strides.ndim
        self._buf = IndexBuffer(size=self.ndim)
        unsafe_memcpy(
            dest=self._buf.ptr,
            src=strides._buf.ptr,
            count=strides.ndim,
        )

    @always_inline("nodebug")
    def __init__(
        out self,
        shape: NDArrayShape,
        order: String = "C",
    ) raises:
        """
        Initializes the NDArrayStrides from a shape and an order.

        Args:
            shape: Shape of the array.
            order: Order of the memory layout
                (row-major "C" or column-major "F").
                Default is "C".

        Raises:
            NumojoError: If the order argument is not `C` or `F`.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides
            from numojo.core.layout.ndshape import NDArrayShape

            def main() raises:
                var shape = NDArrayShape(2, 3, 4)
                var c_strides = NDArrayStrides(shape)
                var f_strides = NDArrayStrides(shape, order="F")
                print(c_strides.tolist())
                print(f_strides.tolist())
            ```
            Output:
            ```
            [12, 4, 1]
            [1, 2, 6]
            ```
        """
        self.ndim = shape.ndim
        self._buf = IndexBuffer(size=shape.ndim)

        if order == "C":
            var temp: Scalar[DType.int] = 1
            for i in range(self.ndim - 1, -1, -1):
                self._buf.unsafe_store(i, temp)
                temp *= Scalar[DType.int](shape[i])
        elif order == "F":
            var temp: Scalar[DType.int] = 1
            for i in range(0, self.ndim):
                self._buf.unsafe_store(i, temp)
                temp *= Scalar[DType.int](shape[i])
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Invalid order '{}'; expected 'C' or 'F'. Use 'C' for"
                        " row-major or 'F' for column-major layout.".format(
                            order
                        )
                    ),
                    location="NDArrayStrides.__init__(shape, order)",
                )
            )

    @always_inline("nodebug")
    def __init__(out self, *shape: Int, order: String) raises:
        """
        Overloads the function `__init__(shape: NDArrayStrides, order: String)`.
        Initializes the NDArrayStrides from a given shapes and an order.

        Args:
            shape: Shape of the array.
            order: Order of the memory layout
                (row-major "C" or column-major "F").

        Raises:
            NumojoError: If the order argument is not `C` or `F`.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(2, 3, 4, order="C")
                print(strides.tolist())
            ```
            Output:
            ```
            [12, 4, 1]
            ```
        """
        self = Self(shape=NDArrayShape(shape), order=order)

    @always_inline("nodebug")
    def __init__(out self, shape: List[Int], order: String = "C") raises:
        """
        Overloads the function `__init__(shape: NDArrayStrides, order: String)`.
        Initializes the NDArrayStrides from a given shapes and an order.

        Args:
            shape: Shape of the array.
            order: Order of the memory layout
                (row-major "C" or column-major "F").

        Raises:
            NumojoError: If the order argument is not `C` or `F`.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var dims: List[Int] = [2, 3, 4]
                var strides = NDArrayStrides(dims, order="F")
                print(strides.tolist())
            ```
            Output:
            ```
            [1, 2, 6]
            ```
        """
        self = Self(shape=NDArrayShape(shape), order=order)

    @always_inline("nodebug")
    def __init__(
        out self,
        shape: VariadicList[Int, _],
        order: String = "C",
    ) raises:
        """
        Overloads the function `__init__(shape: NDArrayStrides, order: String)`.
        Initializes the NDArrayStrides from a given shapes and an order.

        Args:
            shape: Shape of the array.
            order: Order of the memory layout
                (row-major "C" or column-major "F").

        Raises:
            NumojoError: If the order argument is not `C` or `F`.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def make_strides(*dims: Int) raises -> NDArrayStrides:
                return NDArrayStrides(dims, order="F")

            def main() raises:
                var strides = make_strides(2, 3, 4)
                print(strides.tolist())
            ```
            Output:
            ```
            [1, 2, 6]
            ```
        """
        self = Self(shape=NDArrayShape(shape), order=order)

    @always_inline("nodebug")
    def __init__(
        out self,
        *,
        ndim: Int,
        initialized: Bool,
    ) raises:
        """
        Construct NDArrayStrides with number of dimensions.
        This method is useful when you want to create a strides with given ndim
        without knowing the strides values.
        `ndim == 0` is allowed in this method for 0darray (numojo scalar).

        Args:
            ndim: Number of dimensions.
            initialized: Whether the strides is initialized.
                If yes, the values will be set to 0.
                If no, the values will be uninitialized.

        Raises:
           NumojoError: If the number of dimensions is negative.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(ndim=3, initialized=True)
                print(strides.tolist())
            ```
            Output:
            ```
            [0, 0, 0]
            ```
        """
        if ndim < 0:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Number of dimensions must be non-negative, got {}."
                        " Provide ndim >= 0.".format(ndim)
                    ),
                    location="NDArrayStrides.__init__(ndim, initialized)",
                )
            )

        if ndim == 0:
            # This is a 0darray (numojo scalar)
            self.ndim = ndim
            self._buf = IndexBuffer(size=1)
            self._buf.init_value(0, 0)
        else:
            self.ndim = ndim
            self._buf = IndexBuffer(size=ndim)
            if initialized:
                for i in range(ndim):
                    self._buf.init_value(i, 0)

    @always_inline("nodebug")
    def __init__(out self, *, copy: Self):
        """
        Initializes the NDArrayStrides from ancopy strides.
        A deep-copy of the elements is conducted.

        Args:
            copy: Strides of the array.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var a = NDArrayStrides(4, 2, 1)
                var b = NDArrayStrides(copy=a)
                b[0] = 9
                print(a.tolist())
                print(b.tolist())
            ```
            Output:
            ```
            [4, 2, 1]
            [9, 2, 1]
            ```
        """
        self.ndim = copy.ndim
        if copy.ndim == 0:
            self._buf = IndexBuffer(size=1)
            self._buf.init_value(0, 0)
        else:
            self._buf = IndexBuffer(size=copy.ndim)
            unsafe_memcpy(
                dest=self._buf.ptr,
                src=copy._buf.ptr,
                count=copy.ndim,
            )

    # ===----------------------------------------------------------------------=== #
    # Element Access Methods
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __getitem__(
        self, index: Scalar[Self.element_type]
    ) raises -> Scalar[Self.element_type]:
        """
        Gets stride at specified index.

        Args:
          index: Index to get the shape.

        Returns:
           Stride value at the given index.
        """
        return self._buf[index]

    @always_inline("nodebug")
    def __getitem__(self, slice_index: Slice) raises -> NDArrayStrides:
        """
        Return a sliced view of the strides as a new NDArrayStrides.

        Args:
            slice_index: Slice object defining the sub-buffer.

        Returns:
            A new NDArrayStrides representing the sliced strides.
        """
        return Self(self._buf[slice_index])

    @always_inline("nodebug")
    def __setitem__(
        mut self,
        index: Scalar[Self.element_type],
        val: Scalar[Self.element_type],
    ) raises:
        """
        Sets stride at specified index.

        Args:
          index: Index to set the stride.
          val: Value to set at the given index.

        Raises:
           NumojoError: Index out of bound.
        """
        self._buf[Int(index)] = Int(val)

    def load[
        width: Int = 1
    ](self, idx: Int) raises -> SIMD[Self.element_type, width]:
        """
        Load a SIMD vector from the Strides at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to load from.

        Returns:
            A SIMD vector containing the loaded values.

        Raises:
            NumojoError: If the load exceeds the bounds of the Strides.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                print(strides.load[width=2](1))
            ```
            Output:
            ```
            [2, 1]
            ```
        """
        if idx < 0 or idx + width > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Load operation out of bounds: idx={} width={} ndim={}."
                        " Ensure that idx and width are within valid range."
                        .format(idx, width, self.ndim)
                    ),
                    location="Strides.load",
                )
            )
        return self._buf.unsafe_load[width=width](idx)

    def store[
        width: Int = 1
    ](self, idx: Int, value: SIMD[Self.element_type, width]) raises:
        """
        Store a SIMD vector into the Strides at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to store to.
            value: The SIMD vector to store.

        Raises:
            NumojoError: If the store exceeds the bounds of the Strides.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                strides.store[width=2](1, SIMD[DType.int, 2](7, 8))
                print(strides.tolist())
            ```
            Output:
            ```
            [4, 7, 8]
            ```
        """
        if idx < 0 or idx + width > self.ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Store operation out of bounds: idx={} width={}"
                        " ndim={}. Ensure that idx and width are within valid"
                        " range.".format(idx, width, self.ndim)
                    ),
                    location="Strides.store",
                )
            )
        self._buf.unsafe_store[width=width](idx, value)

    def unsafe_load[
        width: Int = 1
    ](self, idx: Int) -> SIMD[Self.element_type, width]:
        """
        Unsafely load a SIMD vector from the Strides at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to load from.

        Returns:
            A SIMD vector containing the loaded values.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                print(strides.unsafe_load[width=2](0))
            ```
            Output:
            ```
            [4, 2]
            ```
        """
        return self._buf.unsafe_load[width=width](idx)

    def unsafe_store[
        width: Int = 1
    ](self, idx: Int, value: SIMD[Self.element_type, width]):
        """
        Unsafely store a SIMD vector into the Strides at the specified index.

        Parameters:
            width: The width of the SIMD vector.

        Args:
            idx: The starting index to store to.
            value: The SIMD vector to store.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                strides.unsafe_store[width=2](1, SIMD[DType.int, 2](8, 9))
                print(strides.tolist())
            ```
            Output:
            ```
            [4, 8, 9]
            ```
        """
        self._buf.unsafe_store[width=width](idx, value)

    @always_inline
    def unsafe_get(self, idx: Int) -> Scalar[Self.element_type]:
        """
        Get the stride at the specified index without bounds checking.

        Args:
            idx: The index of the stride to get.

        Returns:
            The stride at the specified index.

        Notes:
            No bounds checking is performed. Caller must ensure `idx` is in [0, ndim).

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                print(strides.unsafe_get(2))
            ```
            Output:
            ```
            1
            ```
        """
        return self.unsafe_load[width=1](idx)

    @always_inline
    def unsafe_set(mut self, idx: Int, value: Scalar[Self.element_type]):
        """
        Set the stride at the specified index without bounds checking.

        Args:
            idx: The index of the stride to set.
            value: The value to store at the specified index.

        Notes:
            No bounds checking is performed. Caller must ensure `idx` is in [0, ndim).

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                strides.unsafe_set(0, 9)
                print(strides.tolist())
            ```
            Output:
            ```
            [9, 2, 1]
            ```
        """
        self.unsafe_store[width=1](idx, value)

    # ===----------------------------------------------------------------------=== #
    # Transformation Methods
    # ===----------------------------------------------------------------------=== #

    def permute(self, axes: List[Int]) raises -> Self:
        """
        Return new strides with axes reordered.

        Args:
            axes: New axis order. Must contain each axis exactly once.

        Returns:
            A new NDArrayStrides with axes permuted.

        Raises:
            NumojoError: If axes length doesn't match ndim or contains invalid/duplicate axes.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(12, 4, 1)
                print(strides.permute([2, 0, 1]).tolist())
            ```
            Output:
            ```
            [1, 12, 4]
            ```
        """
        if len(axes) != self.ndim:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "axes length {} does not match ndim {}. Provide a"
                        " permutation of all axes."
                    ).format(len(axes), self.ndim),
                    location="NDArrayStrides.permute",
                )
            )

        var normalized = IndexBuffer(size=self.ndim)
        for i in range(self.ndim):
            var axis = axes[i]
            if axis < 0:
                axis += self.ndim
            if axis < 0 or axis >= self.ndim:
                raise Error(
                    NumojoError(
                        category="index",
                        message=(
                            "axis {} out of range [0, {}). Provide axes in"
                            " [-ndim, ndim)."
                        ).format(axis, self.ndim),
                        location="NDArrayStrides.permute",
                    )
                )
            normalized.init_value(i, Scalar[DType.int](axis))

        for i in range(self.ndim):
            for j in range(i + 1, self.ndim):
                if normalized[i] == normalized[j]:
                    raise Error(
                        NumojoError(
                            category="index",
                            message=(
                                "axes must be a permutation; duplicate axis"
                                " {} found."
                            ).format(normalized[i]),
                            location="NDArrayStrides.permute",
                        )
                    )

        var result = NDArrayStrides(ndim=self.ndim, initialized=False)
        for i in range(self.ndim):
            result._buf.init_value(
                i, Scalar[DType.int](self._buf[normalized[i]])
            )
        return result^

    def swapaxes(self, axis1: Int, axis2: Int) raises -> Self:
        """
        Returns a new strides with the given axes swapped.

        Args:
            axis1: The first axis to swap.
            axis2: The second axis to swap.

        Returns:
            A new strides with the given axes swapped.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(12, 4, 1)
                print(strides.swapaxes(0, 2).tolist())
            ```
            Output:
            ```
            [1, 4, 12]
            ```
        """
        var res = self
        var val1 = res[axis1]
        var val2 = res[axis2]
        res[axis1] = val2
        res[axis2] = val1
        return res

    def join(self, *strides: Self) -> Self:
        """
        Join multiple strides into a single strides.

        Args:
            strides: Variable number of NDArrayStrides objects.

        Returns:
            A new NDArrayStrides object with all values concatenated.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2)
                print(strides.join(NDArrayStrides(1), NDArrayStrides(8, 9)).tolist())
            ```
            Output:
            ```
            [4, 2, 1, 8, 9]
            ```
        """
        var bufs = List[IndexBuffer]()
        for i in range(len(strides)):
            bufs.append(strides[i]._buf)
        return Self(self._buf.join(bufs))

    def extend(self, *values: Int) -> Self:
        """
        Extend the shape by sizes of extended dimensions.

        Args:
            values: Sizes of extended dimensions.

        Returns:
            A new NDArrayShape object.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2)
                print(strides.extend(1, 5).tolist())
            ```
            Output:
            ```
            [4, 2, 1, 5]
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
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(1, 2, 4)
                strides.flip()
                print(strides.tolist())
            ```
            Output:
            ```
            [4, 2, 1]
            ```
        """
        self._buf.flip()

    def flipped(self) -> Self:
        """
        Returns a new strides by flipping the items.

        Returns:
            A new strides with the items flipped.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(12, 4, 1)
                print(strides.flipped().tolist())
            ```
            Output:
            ```
            [1, 4, 12]
            ```
        """
        return Self(self._buf.flipped())

    def move_axis_to_end(self, axis: Int) -> Self:
        """
        Returns a new strides by moving the value of axis to the end.

        Args:
            axis: The axis (index) to move.

        Returns:
            A new strides with the axis moved to the end.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(12, 4, 1)
                print(strides.move_axis_to_end(0).tolist())
            ```
            Output:
            ```
            [4, 1, 12]
            ```
        """
        return Self(self._buf.move_axis_to_end(axis))

    def pop(self, axis: Int) raises -> Self:
        """
        Drops information of certain axis.

        Args:
            axis: The axis (index) to drop.

        Returns:
            A new stride with the item at the given axis (index) dropped.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(12, 4, 1)
                print(strides.pop(1).tolist())
            ```
            Output:
            ```
            [12, 1]
            ```
        """
        return Self(self._buf.pop(axis))

    # ===----------------------------------------------------------------------=== #
    # Properties
    # ===----------------------------------------------------------------------=== #

    def is_contiguous(self, shape: NDArrayShape) raises -> Bool:
        """
        Check if strides represent a contiguous layout for the shape.

        Args:
            shape: The shape of the array.

        Returns:
            True if the strides are contiguous.

        Raises:
            NumojoError: If the rank of `shape` does not match the rank of the strides.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides
            from numojo.core.layout.ndshape import NDArrayShape

            def main() raises:
                var shape = NDArrayShape(2, 3, 4)
                var c_strides = NDArrayStrides(shape)
                var f_strides = NDArrayStrides(shape, order="F")
                print(c_strides.is_contiguous(shape))
                print(f_strides.is_contiguous(shape))
            ```
            Output:
            ```
            True
            False
            ```
        """
        if shape.ndim != self.ndim:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "shape rank {} does not match strides rank {}. Provide"
                        " matching shape and strides."
                    ).format(shape.ndim, self.ndim),
                    location="NDArrayStrides.is_contiguous",
                )
            )
        if self.ndim == 0:
            return True
        var expected = 1
        for i in range(self.ndim - 1, -1, -1):
            if shape[i] > 1 and self[i] != expected:
                return False
            expected *= Int(shape[i])
        return True

    # ===----------------------------------------------------------------------=== #
    # Traits
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __len__(self) -> Int:
        """
        Gets number of elements in the strides.
        It equals to the number of dimensions of the array.

        Returns:
          Number of elements in the strides.
        """
        return self.ndim

    @always_inline("nodebug")
    def __repr__(self) -> String:
        """
        Returns a string of the strides of the array.

        Returns:
            String representation of the strides of the array.
        """
        return "numojo.Strides" + self.__str__()

    @always_inline("nodebug")
    def __str__(self) -> String:
        """
        Returns a string of the strides of the array.

        Returns:
            String representation of the strides of the array.
        """
        var result: String = "("
        for i in range(self.ndim):
            result += String(self._buf.unsafe_load(i))
            if i < self.ndim - 1:
                result += ", "
        result = result + ")"
        return result

    def write_repr_to[W: Writer](self, mut writer: W):
        """
        Write the string representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer that receives the string representation.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                var s = String()
                strides.write_repr_to(s)
                print(s)
            ```
            Output:
            ```
            numojo.Strides(4, 2, 1)
            ```
        """
        # TODO: Deprecate `__repr__` and move its body directly into this method.
        writer.write(self.__repr__())

    def write_to[W: Writer](self, mut writer: W):
        """
        Writes the strides representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer that receives the strides representation.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                var s = String()
                strides.write_to(s)
                print(s)
            ```
            Output:
            ```
            Strides: (4, 2, 1)  ndim: 3
            ```
        """
        writer.write(
            "Strides: " + self.__str__() + "  " + "ndim: " + String(self.ndim)
        )

    @always_inline("nodebug")
    def __eq__(self, other: Self) -> Bool:
        """
        Checks if two strides have identical dimensions and values.

        Args:
            other: The strides to compare with.

        Returns:
            True if both strides have identical dimensions and values.
        """
        return self._buf == other._buf

    @always_inline("nodebug")
    def __ne__(self, other: Self) -> Bool:
        """
        Checks if two strides have identical dimensions and values.

        Args:
            other: The strides to compare with.

        Returns:
           True if both strides do not have identical dimensions or values.
        """
        return not self.__eq__(other)

    @always_inline("nodebug")
    def __contains__(self, val: Scalar[Self.element_type]) -> Bool:
        """
        Check if the NDArrayStrides contains the given value.

        Args:
            val: Value to check for.

        Returns:
            True if the value is in the Item, False otherwise.
        """
        return val in self._buf

    # ===----------------------------------------------------------------------=== #
    # Static Methods
    # ===----------------------------------------------------------------------=== #

    @staticmethod
    def row_major(shape: NDArrayShape) raises -> NDArrayStrides:
        """
        Create row-major (C-style) strides from a shape.

        Args:
            shape: The shape of the array.

        Returns:
            A new NDArrayStrides object with row-major memory layout.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides
            from numojo.core.layout.ndshape import NDArrayShape

            def main() raises:
                var shape = NDArrayShape(2, 3, 4)
                print(NDArrayStrides.row_major(shape).tolist())
            ```
            Output:
            ```
            [12, 4, 1]
            ```
        """
        return NDArrayStrides(shape=shape, order="C")

    @staticmethod
    def col_major(shape: NDArrayShape) raises -> NDArrayStrides:
        """
        Create column-major (Fortran-style) strides from a shape.

        Args:
            shape: The shape of the array.

        Returns:
            A new NDArrayStrides object with column-major memory layout.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides
            from numojo.core.layout.ndshape import NDArrayShape

            def main() raises:
                var shape = NDArrayShape(2, 3, 4)
                print(NDArrayStrides.col_major(shape).tolist())
            ```
            Output:
            ```
            [1, 2, 6]
            ```
        """
        return NDArrayStrides(shape=shape, order="F")

    @staticmethod
    def default(shape: NDArrayShape) raises -> NDArrayStrides:
        """
        Create default (row-major) strides from a shape.

        Args:
            shape: The shape of the array.

        Returns:
            A new NDArrayStrides object with default memory layout.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides
            from numojo.core.layout.ndshape import NDArrayShape

            def main() raises:
                var shape = NDArrayShape(2, 3, 4)
                print(NDArrayStrides.default(shape).tolist())
            ```
            Output:
            ```
            [12, 4, 1]
            ```
        """
        return NDArrayStrides(shape=shape, order="C")

    # ===----------------------------------------------------------------------=== #
    # Utility Methods
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def tolist(self) -> List[Int]:
        """
        Convert the strides to a list of integers.

        Returns:
            A list containing the stride values.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                print(strides.tolist())
            ```
            Output:
            ```
            [4, 2, 1]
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
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(12, 4, 1)
                print(strides.normalize_index(-1))
                print(strides.normalize_index(0))
            ```
            Output:
            ```
            2
            0
            ```
        """
        var normalized_idx: Int = index
        if normalized_idx < 0:
            normalized_idx += self.ndim
        return normalized_idx

    # ===----------------------------------------------------------------------=== #
    # Iterators
    # ===----------------------------------------------------------------------=== #
    def __iter__(ref self) -> _StrideIter[origin_of(self), True]:
        """
        Iterate over elements of the NDArrayStrides, returning copied values.

        Returns:
            An iterator of NDArrayStrides elements.
        """
        return _StrideIter[origin_of(self), True](
            strides=Pointer(to=self),
            length=self.ndim,
        )

    def __reversed__(ref self) -> _StrideIter[origin_of(self), False]:
        """
        Iterate over elements of the NDArrayStrides, returning copied values.

        Returns:
            An iterator of NDArrayStrides elements.
        """
        return _StrideIter[origin_of(self), False](
            strides=Pointer(to=self),
            length=self.ndim,
        )


struct _StrideIter[
    origin: ImmOrigin = ImmUntrackedOrigin,
    forward: Bool = True,
](ImplicitlyCopyable, Movable):
    """Iterator for NDArrayStrides.

    Parameters:
        origin: The origin of the iterator.
        forward: The iteration direction. `False` is backwards.
    """

    var index: Int
    var strides: Pointer[NDArrayStrides, Self.origin]
    var length: Int

    def __init__(
        out self,
        strides: Pointer[NDArrayStrides, Self.origin],
        length: Int,
    ):
        """
        Initialize the iterator over an NDArrayStrides.

        Args:
            strides: Pointer to the NDArrayStrides being iterated over.
            length: Number of elements in the NDArrayStrides.

        Examples:
            ```mojo
            from numojo.core.layout.ndstrides import NDArrayStrides

            def main() raises:
                var strides = NDArrayStrides(4, 2, 1)
                for value in strides:
                    print(value)
            ```
            Output:
            ```
            4
            2
            1
            ```
        """
        self.index = 0 if Self.forward else length - 1
        self.length = length
        self.strides = strides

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
            return Scalar[DType.int](self.strides[].__getitem__(current_index))
        else:
            var current_index = self.index
            self.index -= 1
            return Scalar[DType.int](self.strides[].__getitem__(current_index))

    def __len__(self) -> Int:
        comptime if Self.forward:
            return self.length - self.index
        else:
            return self.index + 1

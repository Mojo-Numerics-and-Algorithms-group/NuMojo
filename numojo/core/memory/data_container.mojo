# ===----------------------------------------------------------------------=== #
# NuMojo: DataContainer
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Data Container (numojo.core.memory.data_container).
===================================================
Reference-counted memory container for array data.

Manages memory ownership and reference counting for contiguous data buffers
used by NDArray types.

Exports
-------
- `DataContainer`: Reference-counted container for array data.
- `Ownership`: Enum for managed vs external data ownership.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.atomic import (
    Atomic,
    fence,
    Ordering,
)
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.os import abort

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError


struct Ownership(ImplicitlyCopyable):
    """
    Enum indicating whether a DataContainer owns its data or views external data.

    - Managed: Container owns its data and uses reference counting.
    - External: Container views externally managed data and does not deallocate or refcount.
    """

    var value: Bool
    """Ownership status as a boolean."""

    comptime Managed = Ownership(True)
    """Container owns and manages its data."""

    comptime External = Ownership(False)
    """Container views externally managed data."""

    def __init__(out self, value: Bool):
        """
        Initialize Ownership with the given status.

        Args:
            value: True for managed ownership, False for external ownership.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import Ownership

            def main():
                var managed = Ownership(True)
                var external = Ownership(False)
                print(managed.value, external.value)
                print(managed == Ownership.Managed, external == Ownership.External)
            ```
            Output:
            ```
            True False
            True True
            ```
        """
        self.value = value

    def __eq__(self, other: Self) -> Bool:
        """
        Return True if both Ownership instances have the same status.
        """
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        """
        Return True if Ownership instances have different statuses.
        """
        return self.value != other.value

    def __xor__(self, other: Self) -> Bool:
        """
        Return True if Ownership statuses differ.
        """
        return self.value ^ other.value

    def __str__(self) -> String:
        """
        Return "Managed" or "External" based on ownership status.
        """
        if self == Ownership.Managed:
            return "Managed"
        else:
            return "External"

    def write_to[W: Writer](self, mut writer: W):
        """
        Write the ownership status as a string to the writer.

        Parameters:
            W: The type of the writer.

        Args:
            writer: The writer that receives "Managed" or "External".

        Examples:
            ```mojo
            from numojo.core.memory.data_container import Ownership

            def main():
                var s = String()
                Ownership.Managed.write_to(s)
                s.write(" / ")
                Ownership.External.write_to(s)
                print(s)
            ```
            Output:
            ```
            Managed / External
            ```
        """
        writer.write(self.__str__())


struct DataContainer[dtype: DType](Copyable & Sized & Writable):
    """
    Reference-counted container for a contiguous buffer of elements.

    DataContainer can either own its memory (managed) or provide a view into external data (external).
    Managed containers use reference counting for shared ownership. External containers do not manage or free memory.

    Copying a DataContainer with `.copy()` creates an independent owned copy with its own allocation.
    Use `.share()` to create a shared view that increments the reference count.

    Fields:
        ptr: Pointer to the data array.
        _refcount: Pointer to the atomic reference count (null for external).
        ownership: Ownership status (Managed or External).
        size: Number of elements in the data array.
    """

    comptime origin = MutUntrackedOrigin
    """Memory origin for the allocation."""

    var ptr: Pointer[Scalar[Self.dtype], Self.origin]
    """Pointer to the data array."""

    var _refcount: Pointer[Atomic[UInt64], Self.origin]
    """Pointer to the atomic reference count."""

    var ownership: Ownership
    """Ownership status of the container."""

    var size: Int
    """Number of elements in the data array."""

    # ===----------------------------------------------------------------------=== #
    # Constructors and Destructor
    # ===----------------------------------------------------------------------=== #
    @always_inline
    def __init__(out self):
        """
        Create an empty, managed DataContainer.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32]()
                print(c)
            ```
            Output:
            ```
            DataContainer(managed, size=0, refcount=1)
            ```
        """
        self.ptr = Pointer[Scalar[Self.dtype], Self.origin].unsafe_dangling()
        self._refcount = unsafe_alloc[Atomic[UInt64]](1)
        self._refcount[] = Atomic[UInt64](1)
        self.ownership = Ownership.Managed
        self.size = 0

    @always_inline
    def __init__(out self, size: Int):
        """
        Create a managed DataContainer with a buffer of `size` elements.

        Args:
            size: Number of elements to allocate (must be non-negative).

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32](4)
                print(c)
                print(len(c))
            ```
            Output:
            ```
            DataContainer(managed, size=4, refcount=1)
            4
            ```
        """
        if size < 0:
            abort("DataContainer: __init__() size must be non-negative")

        self.size = size
        self._refcount = unsafe_alloc[Atomic[UInt64]](1)
        self._refcount[] = Atomic[UInt64](1)
        self.ownership = Ownership.Managed

        if size == 0:
            self.ptr = Pointer[
                Scalar[Self.dtype], Self.origin
            ].unsafe_dangling()
        else:
            self.ptr = unsafe_alloc[Scalar[Self.dtype]](size)

    @always_inline
    def __init__(
        out self,
        ptr: Pointer[Scalar[Self.dtype], Self.origin],
        size: Int,
        copy: Bool = False,
    ):
        """
        Create a DataContainer from an existing buffer.

        If `copy` is True, the data is deep-copied into managed storage.
        If `copy` is False, the container is external and does not manage or
        free the memory.

        Args:
            ptr: Pointer to an existing data buffer (must be non-null).
            size: Number of elements in the buffer (must be non-negative).
            copy: If True, deep-copy into owned storage.

        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.memory.data_container import DataContainer

            def main():
                var buf = unsafe_alloc[Float32](4)
                for i in range(4):
                    buf[unsafe_offset=i] = Float32(i)
                var view = DataContainer[DType.float32](buf, 4)
                var owned = DataContainer[DType.float32](buf, 4, copy=True)
                buf[unsafe_offset=2] = 99.0
                print(view)
                print(owned)
                print(view[2], owned[2])
                buf.unsafe_free()
            ```
            Output:
            ```
            DataContainer(external, size=4)
            DataContainer(managed, size=4, refcount=1)
            99.0 2.0
            ```
        """
        if size < 0:
            abort("DataContainer: __init__() size must be non-negative")
        self.size = size
        if copy:
            self._refcount = unsafe_alloc[Atomic[UInt64]](1)
            self._refcount[] = Atomic[UInt64](1)
            self.ptr = unsafe_alloc[Scalar[Self.dtype]](size)
            unsafe_memcpy(dest=self.ptr, src=ptr, count=size)
            self.ownership = Ownership.Managed
        else:
            self._refcount = Pointer[
                Atomic[UInt64], Self.origin
            ].unsafe_dangling()
            self.ptr = ptr
            self.ownership = Ownership.External

    @always_inline
    def __init__(
        out self,
        *,
        ptr: Pointer[Scalar[Self.dtype], Self.origin],
        size: Int,
        refcount: Pointer[Atomic[UInt64], Self.origin],
        ownership: Ownership,
    ):
        """Create a DataContainer that shares an existing buffer and refcount.

        This constructor is used internally by `share()` to create a shared
        handle without allocating a new refcount. No validation is performed;
        the caller must ensure all arguments are valid.

        Args:
            ptr: Pointer to the shared data buffer.
            size: Number of elements in the buffer.
            refcount: Pointer to the shared atomic reference count.
            ownership: Ownership mode (should be Managed for shared handles).

        Examples:
            The count is incremented by hand here, as `share()` does, so that
            the two handles stay balanced. This example reads the private
            `_refcount` field of `a`, which is an implementation detail; prefer
            `share()` in user code.
            ```mojo
            from std.atomic import Ordering
            from numojo.core.memory.data_container import DataContainer

            def main():
                var a = DataContainer[DType.float32](4)
                var refcount = a._refcount
                _ = refcount[].fetch_add[ordering=Ordering.RELAXED](1)
                var b = DataContainer[DType.float32](
                    ptr=a.ptr, size=a.size, refcount=refcount, ownership=a.ownership
                )
                print(a.ref_count(), b.ref_count(), a.size)
            ```
            Output:
            ```
            2 2 4
            ```
        """
        self.ptr = ptr
        self.size = size
        self._refcount = refcount
        self.ownership = ownership

    @always_inline
    def __init__(out self, *, copy: Self):
        """
        Deep copy constructor. Allocates new storage and copies all data.

        Args:
            copy: DataContainer to copy from.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var a = DataContainer[DType.float32](3)
                a[0] = 1.5
                var b = DataContainer[DType.float32](copy=a)
                a[0] = 9.0
                print(b[0], a[0], b.ref_count())
            ```
            Output:
            ```
            1.5 9.0 1
            ```
        """
        self.size = copy.size
        self.ownership = Ownership.Managed
        self._refcount = unsafe_alloc[Atomic[UInt64]](1)
        self._refcount[] = Atomic[UInt64](1)
        if copy.size == 0:
            self.ptr = Pointer[
                Scalar[Self.dtype], Self.origin
            ].unsafe_dangling()
        else:
            self.ptr = unsafe_alloc[Scalar[Self.dtype]](copy.size)
            unsafe_memcpy(dest=self.ptr, src=copy.ptr, count=copy.size)

    @always_inline
    def __init__(out self, *, deinit move: Self):
        """
        Move constructor.

        Transfers ownership without changing the reference count.

        Args:
            move: DataContainer to move from.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var a = DataContainer[DType.float32](3)
                a[1] = 4.0
                var b = DataContainer[DType.float32](move=a^)
                print(b.size, b[1], b.ref_count())
            ```
            Output:
            ```
            3 4.0 1
            ```
        """
        self.ptr = move.ptr
        self._refcount = move._refcount
        self.ownership = move.ownership
        self.size = move.size

    @always_inline
    def __deinit__(deinit self):
        """
        Destructor.

        Decrements the reference count and frees memory if this is the last reference.
        """
        if self.ownership == Ownership.External:
            return

        if not self.is_refcounted():
            return

        if self._refcount[].fetch_sub[ordering=Ordering.release](1) != 1:
            return

        fence[ordering=Ordering.acquire]()
        if self.size > 0:
            self.ptr.unsafe_free()
        self._refcount.unsafe_free()

    # ===----------------------------------------------------------------------=== #
    # Data Access Methods
    # ===----------------------------------------------------------------------=== #
    @always_inline
    def get_ptr(
        ref self,
    ) -> ref[self.ptr] Pointer[Scalar[Self.dtype], Self.origin]:
        """
        Return a reference to the data pointer.

        Returns:
            Reference to the data pointer.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32](4)
                var p = c.get_ptr()
                p[unsafe_offset=1] = 7.0
                print(c[1])
            ```
            Output:
            ```
            7.0
            ```
        """
        return self.ptr

    @always_inline
    def offset(self, offset: Int) -> Pointer[Scalar[Self.dtype], Self.origin]:
        """
        Return a pointer offset by the specified number of elements.

        Args:
            offset: Number of elements to offset from the start.

        Returns:
            Pointer to the element at the given offset.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32](4)
                c[2] = 5.5
                var p = c.offset(2)
                print(p[unsafe_offset=0])
            ```
            Output:
            ```
            5.5
            ```
        """
        return self.ptr.unsafe_offset(offset)

    @always_inline
    def __getitem__(self, idx: Int) -> Scalar[Self.dtype]:
        """
        Return the element at the specified index.

        Args:
            idx: Index of the element to retrieve.

        Returns:
            The element at the given index.

        Notes:
            No bounds checking is performed. Caller must ensure index is valid.
        """
        return self.ptr[unsafe_offset=idx]

    @always_inline
    def __setitem__(mut self, idx: Int, val: Scalar[Self.dtype]):
        """
        Set the element at the specified index to the given value.

        Args:
            idx: Index of the element to set.
            val: Value to assign.

        Notes:
            No bounds checking is performed. Caller must ensure index is valid.
        """
        self.ptr[unsafe_offset=idx] = val

    @always_inline
    def load[width: Int](self, offset: Int) -> SIMD[Self.dtype, width]:
        """
        Load a SIMD vector of the specified width from the given offset.

        Parameters:
            width: Number of elements in the SIMD vector.

        Args:
            offset: Index of the first element to load.

        Returns:
            SIMD vector of type `Self.dtype` and length `width` loaded from the specified offset.

        Notes:
            No bounds checking is performed. Caller must ensure there are enough elements from `offset`.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32](4)
                for i in range(4):
                    c[i] = Float32(i + 1)
                print(c.load[width=2](1))
            ```
            Output:
            ```
            [2.0, 3.0]
            ```
        """
        return self.ptr.unsafe_load[width=width](offset)

    @always_inline
    def store[
        width: Int = 1
    ](mut self, offset: Int, value: SIMD[Self.dtype, width]):
        """
        Store a SIMD vector of the specified width at the given offset.

        Parameters:
            width: Number of elements in the SIMD vector.

        Args:
            offset: Index at which to store the SIMD vector.
            value: SIMD vector to store.

        Notes:
            No bounds checking is performed. Caller must ensure there are enough elements from `offset`.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32](4)
                c.store[width=2](0, SIMD[DType.float32, 2](9.0, 8.0))
                print(c[0], c[1])
            ```
            Output:
            ```
            9.0 8.0
            ```
        """
        self.ptr.unsafe_store[width=width](offset, value)

    # ===----------------------------------------------------------------------=== #
    # Trait Implementations
    # ===----------------------------------------------------------------------=== #
    @always_inline
    def __len__(self) -> Int:
        """
        Return the size of the container.

        Returns:
            The number of elements in the data array.
        """
        return self.size

    @always_inline
    def __str__(self) -> String:
        if self.ownership == Ownership.External:
            return "DataContainer(external, size=" + String(self.size) + ")"
        return (
            "DataContainer(managed, size="
            + String(self.size)
            + ", refcount="
            + String(self.ref_count())
            + ")"
        )

    @always_inline
    def write_to[W: Writer](self, mut writer: W):
        """
        Write a description of the container to the writer.

        The description has the same form as `__str__`.

        Parameters:
            W: The type of the writer.

        Args:
            writer: The writer that receives the description.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main():
                var c = DataContainer[DType.float32](4)
                var s = String()
                c.write_to(s)
                print(s)
            ```
            Output:
            ```
            DataContainer(managed, size=4, refcount=1)
            ```
        """
        if self.ownership == Ownership.External:
            writer.write("DataContainer(external, size=")
            writer.write(String(self.size))
            writer.write(")")
        else:
            writer.write("DataContainer(managed, size=")
            writer.write(String(self.size))
            writer.write(", refcount=")
            writer.write(String(self.ref_count()))
            writer.write(")")

    # ===----------------------------------------------------------------------=== #
    # Reference Counting and Sharing
    # ===----------------------------------------------------------------------=== #
    @always_inline
    def is_refcounted(ref self) -> Bool:
        """
        Check if this container has refcounting enabled.

        Returns:
            True if refcounting is enabled, False otherwise.

        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.memory.data_container import DataContainer

            def main():
                var managed = DataContainer[DType.float32](4)
                var buf = unsafe_alloc[Float32](4)
                var external = DataContainer[DType.float32](buf, 4)
                print(managed.is_refcounted(), external.is_refcounted())
                buf.unsafe_free()
            ```
            Output:
            ```
            True False
            ```
        """
        return self.ownership == Ownership.Managed

    @always_inline
    def ref_count(ref self) -> UInt64:
        """
        Get the current reference count.

        Returns:
            The current reference count if refcounting is enabled, or 0 if not.

        Examples:
            ```mojo
            from numojo.core.memory.data_container import DataContainer

            def main() raises:
                var a = DataContainer[DType.float32](4)
                print(a.ref_count())
                var b = a.share()
                print(a.ref_count(), b.ref_count(), a.size)
            ```
            Output:
            ```
            1
            2 2 4
            ```
        """
        if not self.is_refcounted():
            return 0
        return self._refcount[].load[ordering=Ordering.relaxed]()

    def share(self) raises -> DataContainer[Self.dtype]:
        """
        Create a shared view into this container.
        Increments the existing refcount for managed containers.

        Returns:
            A new DataContainer sharing the same data buffer, with refcount incremented if applicable.

        Raises:
            NumojoError: If the container is externally managed.

        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.memory.data_container import DataContainer

            def main() raises:
                var a = DataContainer[DType.float32](4)
                var b = a.share()
                print(a.ref_count(), b.ref_count(), a.size)
                var buf = unsafe_alloc[Float32](4)
                var ext = DataContainer[DType.float32](buf, 4)
                try:
                    var _c = ext.share()
                except:
                    print("share() raised for external data")
                buf.unsafe_free()
            ```
            Output:
            ```
            2 2 4
            share() raised for external data
            ```
        """
        if self.ownership == Ownership.External or not self.is_refcounted():
            raise Error(
                NumojoError(
                    category="memory",
                    message="Cannot share externally managed data",
                    location="DataContainer.share()",
                )
            )

        _ = self._refcount[].fetch_add[ordering=Ordering.relaxed](1)

        var result = DataContainer[Self.dtype](
            ptr=self.ptr,
            size=self.size,
            refcount=self._refcount,
            ownership=self.ownership,
        )

        return result^

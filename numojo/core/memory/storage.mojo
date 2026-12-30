# ===----------------------------------------------------------------------=== #
# NuMojo: Storage
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Storage (numojo.core.memory.storage).
=====================================
Backend storage containers for accelerator-aware data management.

Provides reference-counted and device-aware memory storage with unified
container selection based on device type at compile time.

Exports
-------
- `HostStorage`: Reference-counted host (CPU) memory container.
- `DeviceStorage`: Device (GPU) memory container.
- `AcceleratorDataContainer`: Unified container selecting storage by device.
"""
# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.atomic import Atomic, Ordering, fence
from std.collections.optional import Optional
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.os import abort
from std.sys.info import has_accelerator

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.gpu.host import DeviceBuffer, DeviceContext

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator import Device, DeviceHandle
from numojo.core.accelerator.device import is_accelerator_available
from numojo.core.error import NumojoError
from numojo.core.memory.data_container import Ownership


# ===----------------------------------------------------------------------=== #
# HostStorage
# ===----------------------------------------------------------------------=== #


struct HostStorage[dtype: DType](Copyable & Sized & Writable):
    """Reference-counted host (CPU) memory container.

    Manages a contiguous buffer of `Scalar[dtype]` elements with two ownership
    modes controlled by `Ownership`:

    - **Managed**: The container owns the allocation and tracks shared
      references via an atomic reference count.  Memory is freed when the
      last reference is destroyed.
    - **External**: The container holds a non-owning view into memory
      managed elsewhere.  No reference counting or deallocation is performed.

    Parameters:
        dtype: The element type stored in the buffer.
    """

    comptime origin = MutUntrackedOrigin
    """Memory origin for the allocation."""

    var ptr: Pointer[Scalar[Self.dtype], Self.origin]
    """Pointer to the data array."""

    var _refcount: Pointer[Atomic[UInt64], Self.origin]
    """Pointer to the atomic reference count (null for external containers)."""

    var ownership: Ownership
    """Ownership status of the container (Managed or External)."""

    var size: Int
    """Number of elements in the data array."""

    # ===----------------------------------------------------------------------=== #
    # Constructors and Destructor
    # ===----------------------------------------------------------------------=== #

    # TODO: Replace UnsafePointer with Optional[UnsafePointer] for ptr.
    @always_inline
    def __init__(out self):
        """Create an empty managed container with size 0 and refcount 1.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32]()
                print(s)
                print(len(s))
            ```
            Output:
            ```
            HostStorage(managed, size=0, refcount=1)
            0
            ```
        """
        self.ptr = Pointer[Scalar[Self.dtype], Self.origin].unsafe_dangling()
        self._refcount = unsafe_alloc[Atomic[UInt64]](1)
        self._refcount[] = Atomic[UInt64](1)
        self.ownership = Ownership.Managed
        self.size = 0

    @always_inline
    def __init__(out self, size: Int):
        """Create a managed container with a buffer of `size` elements.

        The buffer is allocated but not initialized.  The reference count
        starts at 1.

        Args:
            size: Number of elements to allocate (must be non-negative).

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                for i in range(4):
                    s[i] = Float32(i) * 2.0
                print(s)
                print(s[3])
            ```
            Output:
            ```
            HostStorage(managed, size=4, refcount=1)
            6.0
            ```
        """
        if size < 0:
            abort("HostStorage: __init__() size must be non-negative")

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
        """Create a container from an existing buffer.

        When `copy` is False the container is **external**: it stores the
        pointer as-is and will never free it.  When `copy` is True the data
        is deep-copied into a new **managed** allocation.

        Args:
            ptr: Pointer to an existing data buffer (must be non-null).
            size: Number of elements in the buffer (must be non-negative).
            copy: If True, deep-copy into owned storage; otherwise create
                  a non-owning external view.

        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.memory.storage import HostStorage

            def main():
                var buf = unsafe_alloc[Float32](4)
                for i in range(4):
                    buf[unsafe_offset=i] = Float32(i)
                var view = HostStorage[DType.float32](buf, 4)
                var owned = HostStorage[DType.float32](buf, 4, copy=True)
                buf[unsafe_offset=2] = 99.0
                print(view)
                print(owned)
                print(view[2], owned[2])
                buf.unsafe_free()
            ```
            Output:
            ```
            HostStorage(external, size=4)
            HostStorage(managed, size=4, refcount=1)
            99.0 2.0
            ```
        """
        if size < 0:
            abort("HostStorage: __init__() size must be non-negative")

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
        """Create a HostStorage that shares an existing buffer and refcount.

        This constructor is used internally by `share()` to create a shared
        handle without allocating a new refcount. No validation is performed;
        the caller must ensure all arguments are valid.

        Args:
            ptr: Pointer to the shared data buffer.
            size: Number of elements in the buffer.
            refcount: Pointer to the shared atomic reference count.
            ownership: Ownership mode (should be Managed for shared handles).

        Examples:
            The count is incremented by hand, as `share()` does, so that the two handles stay balanced. This example reads the private `_refcount` field of `a`, an implementation detail; prefer `share()` in user code.
            ```mojo
            from std.atomic import Ordering
            from numojo.core.memory.storage import HostStorage

            def main():
                var a = HostStorage[DType.float32](4)
                var refcount = a._refcount
                _ = refcount[].fetch_add[ordering=Ordering.RELAXED](1)
                var b = HostStorage[DType.float32](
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
        """Deep-copy constructor.

        Matches `DataContainer`: allocate owned storage and copy the data.
        Use `share()` for a shallow shared handle.

        Args:
            copy: The source container.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var a = HostStorage[DType.float32](3)
                a[0] = 1.5
                var b = HostStorage[DType.float32](copy=a)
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
        """Move constructor.

        Transfers all fields without touching the reference count.

        Args:
            move: The source container (consumed).

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var a = HostStorage[DType.float32](3)
                a[1] = 4.0
                var b = HostStorage[DType.float32](move=a^)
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
        """Destructor.

        For managed containers the reference count is atomically
        decremented.  If this was the last reference, the data buffer and
        the refcount allocation are freed.  External containers are left
        untouched.
        """
        if self.ownership == Ownership.External:
            return

        # I think this branch might be redundant, check it.
        if not self.is_refcounted():
            return

        if self._refcount[].fetch_sub[ordering=Ordering.release](1) != 1:
            return

        fence[ordering=Ordering.acquire]()
        if self.size > 0:
            self.ptr.unsafe_free()
        self._refcount.unsafe_free()

    # ===----------------------------------------------------------------------=== #
    # Data Access
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def unsafe_ptr(
        ref self,
    ) -> ref[self.ptr] Pointer[Scalar[Self.dtype], Self.origin]:
        """Return a reference to the raw data pointer.

        Returns:
            A reference to `self.ptr`.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                var p = s.unsafe_ptr()
                p[unsafe_offset=1] = 7.0
                print(s[1])
            ```
            Output:
            ```
            7.0
            ```
        """
        return self.ptr

    @always_inline
    def get_ptr(
        ref self,
    ) -> ref[self.ptr] Pointer[Scalar[Self.dtype], Self.origin]:
        """Return a reference to the raw data pointer.

        This mirrors `DataContainer.get_ptr()`.

        Returns:
            A reference to `self.ptr`.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                var p = s.get_ptr()
                p[unsafe_offset=2] = 5.5
                print(s[2])
            ```
            Output:
            ```
            5.5
            ```
        """
        return self.ptr

    @always_inline
    def offset(self, offset: Int) -> Pointer[Scalar[Self.dtype], Self.origin]:
        """Return a pointer advanced by `offset` elements.

        Args:
            offset: Number of elements to advance.

        Returns:
            `self.ptr + offset`.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                s[2] = 5.5
                var p = s.offset(2)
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
        """Return the element at index `idx`.

        No bounds checking is performed.

        Args:
            idx: Element index.

        Returns:
            The scalar value at `idx`.
        """
        return self.ptr[unsafe_offset=idx]

    @always_inline
    def __setitem__(mut self, idx: Int, val: Scalar[Self.dtype]):
        """Set the element at index `idx` to `val`.

        No bounds checking is performed.

        Args:
            idx: Element index.
            val: Value to store.
        """
        self.ptr[unsafe_offset=idx] = val

    @always_inline
    def load[width: Int](self, offset: Int) -> SIMD[Self.dtype, width]:
        """Load a SIMD vector of `width` elements starting at `offset`.

        No bounds checking is performed.

        Parameters:
            width: Number of SIMD lanes.

        Args:
            offset: Element index of the first lane.

        Returns:
            A SIMD vector of the requested width.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                for i in range(4):
                    s[i] = Float32(i + 1)
                print(s.load[width=2](1))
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
        """Store a SIMD vector of `width` elements starting at `offset`.

        No bounds checking is performed.

        Parameters:
            width: Number of SIMD lanes.

        Args:
            offset: Element index of the first lane.
            value: The SIMD vector to write.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                s.store[width=2](0, SIMD[DType.float32, 2](9.0, 8.0))
                print(s[0], s[1])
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
        """Return the number of elements.

        Returns:
            `self.size`.
        """
        return self.size

    @always_inline
    def __str__(self) -> String:
        """Return a human-readable summary of the container.

        Returns:
            A string of the form
            ``HostStorage(managed, size=N, refcount=R)`` or
            ``HostStorage(external, size=N)``.
        """
        if self.ownership == Ownership.External:
            return "HostStorage(external, size=" + String(self.size) + ")"
        return (
            "HostStorage(managed, size="
            + String(self.size)
            + ", refcount="
            + String(self.ref_count())
            + ")"
        )

    @always_inline
    def write_to[W: Writer](self, mut writer: W):
        """Write a human-readable summary to `writer`.

        Parameters:
            W: The writer type.

        Args:
            writer: Destination writer.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main():
                var s = HostStorage[DType.float32](4)
                var out = String()
                s.write_to(out)
                print(out)
            ```
            Output:
            ```
            HostStorage(managed, size=4, refcount=1)
            ```
        """
        if self.ownership == Ownership.External:
            writer.write("HostStorage(external, size=")
            writer.write(String(self.size))
            writer.write(")")
        else:
            writer.write("HostStorage(managed, size=")
            writer.write(String(self.size))
            writer.write(", refcount=")
            writer.write(String(self.ref_count()))
            writer.write(")")

    # ===----------------------------------------------------------------------=== #
    # Reference Counting and Sharing
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def is_refcounted(ref self) -> Bool:
        """Return True if this container tracks a reference count.

        External containers and containers whose refcount pointer is null
        return False.

        Returns:
            Whether reference counting is active.

        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.memory.storage import HostStorage

            def main():
                var managed = HostStorage[DType.float32](4)
                var buf = unsafe_alloc[Float32](4)
                var external = HostStorage[DType.float32](buf, 4)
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
        """Return the current reference count, or 0 if not tracked.

        Returns:
            The atomic refcount value.

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main() raises:
                var s = HostStorage[DType.float32](4)
                print(s.ref_count())
                var t = s.share()
                print(s.ref_count(), t.ref_count(), s.size)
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

    def share(self) raises -> HostStorage[Self.dtype]:
        """Create a new handle that shares this container's data and refcount.

        The reference count is atomically incremented so both the original
        and the returned container keep the allocation alive.

        Returns:
            A new `HostStorage` pointing to the same buffer.

        Raises:
            NumojoError: If the container is externally managed (no refcount).

        Examples:
            ```mojo
            from numojo.core.memory.storage import HostStorage

            def main() raises:
                var a = HostStorage[DType.float32](4)
                a[0] = 3.0
                var b = a.share()
                b[0] = 6.0
                print(a[0], a.ref_count(), b.ref_count())
            ```
            Output:
            ```
            6.0 2 2
            ```
        """
        if self.ownership == Ownership.External or not self.is_refcounted():
            raise Error(
                NumojoError(
                    category="memory",
                    message="Cannot share externally managed data",
                    location="HostStorage.share()",
                )
            )

        _ = self._refcount[].fetch_add[ordering=Ordering.relaxed](1)

        var result = HostStorage[Self.dtype](
            ptr=self.ptr,
            size=self.size,
            refcount=self._refcount,
            ownership=self.ownership,
        )

        return result^


# ===----------------------------------------------------------------------=== #
# DeviceStorage
# ===----------------------------------------------------------------------=== #


struct DeviceStorage[dtype: DType, device: Device](Copyable, Movable):
    """Device (GPU) backing storage for `AcceleratorDataContainer`.

    Wraps a `DeviceBuffer[dtype]` obtained from a `DeviceContext`.
    Copying a `DeviceStorage` deep-copies into a newly allocated buffer on the
    same device context. Use `share()` for a shallow shared handle.

    Parameters:
        dtype: The element type stored in the buffer.
        device: The target GPU device descriptor.
    """

    var buffer: DeviceBuffer[Self.dtype]
    """The GPU-side data buffer."""

    var handle: DeviceHandle[Self.device]
    """Runtime handle that owns the device context used for this storage."""

    var size: Int
    """Number of elements in the buffer."""

    # ===----------------------------------------------------------------------=== #
    # Constructors
    # ===----------------------------------------------------------------------=== #

    def __init__(out self, size: Int) raises:
        """Allocate a new GPU buffer for `size` elements.

        Args:
            size: Number of elements to allocate.

        Raises:
            NumojoError: If no GPU accelerator is available.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var s = DeviceStorage[DType.float32, Device.MPS](4)
                print(s.size)
            ```
            Output:
            ```
            4
            ```
        """
        comptime assert is_accelerator_available[
            Self.device
        ](), "NuMojo: No GPU accelerator available."
        self.handle = DeviceHandle[Self.device]()
        var context = self.handle.device_context()
        self.buffer = context.enqueue_create_buffer[Self.dtype](size)
        self.size = size

    def __init__(
        out self,
        buffer: DeviceBuffer[Self.dtype],
        size: Int,
        var context: DeviceContext[],
    ) raises:
        """Wrap an existing `DeviceBuffer`.

        Args:
            buffer: An already-allocated device buffer.
            size: Number of elements accessible in `buffer`.
            context: The device context that owns `buffer`. `DeviceBuffer`
                no longer exposes a way to recover its owning context, so
                the caller must supply it.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage
            from numojo.core.accelerator import shared_device_context

            def main() raises:
                var ctx = shared_device_context[Device.MPS]()
                var buf = ctx.enqueue_create_buffer[DType.float32](4)
                var s = DeviceStorage[DType.float32, Device.MPS](buf, 4)
                print(s.size)
            ```
            Output:
            ```
            4
            ```
        """
        self.handle = DeviceHandle[Self.device](context^)
        self.buffer = buffer
        self.size = size

    def __init__(out self, *, copy: Self):
        """Deep-copy constructor.

        Allocates a new buffer on the same device context and copies all data.
        Use `share()` for a shallow shared handle.

        Args:
            copy: The source storage.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var a = DeviceStorage[DType.float32, Device.MPS](4)
                var b = DeviceStorage[DType.float32, Device.MPS](copy=a)
                print(b.size, a.size)
            ```
            Output:
            ```
            4 4
            ```
        """
        self.handle = copy.handle.copy()
        try:
            var context = self.handle.device_context()
            self.buffer = context.enqueue_create_buffer[Self.dtype](copy.size)
            self.size = copy.size
            copy.buffer.enqueue_copy_to(self.buffer)
        except e:
            abort("DeviceStorage: deep copy failed: " + String(e))

    def __init__(out self, *, deinit move: Self):
        """Move constructor.

        Transfers the buffer handle without copying.

        Args:
            move: The source storage (consumed).

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var a = DeviceStorage[DType.float32, Device.MPS](4)
                var b = DeviceStorage[DType.float32, Device.MPS](move=a^)
                print(b.size)
            ```
            Output:
            ```
            4
            ```
        """
        self.handle = move.handle^
        self.buffer = move.buffer^
        self.size = move.size

    # ===----------------------------------------------------------------------=== #
    # Trait Implementations
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def __len__(self) -> Int:
        """Return the number of elements.

        Returns:
            `self.size`.
        """
        return self.size

    @always_inline
    def __str__(self) -> String:
        """Return a human-readable summary of the container.

        Returns:
            A string of the form
            ``DeviceStorage(device, size=N)``.
        """
        return (
            "DeviceStorage("
            + String(Self.device)
            + ", size="
            + String(self.size)
            + ")"
        )

    @always_inline
    def write_to[W: Writer](self, mut writer: W):
        """Write a human-readable summary to `writer`.

        Parameters:
            W: The writer type.

        Args:
            writer: Destination writer.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var s = DeviceStorage[DType.float32, Device.MPS](4)
                var out = String()
                s.write_to(out)
                print(out)
            ```
            Output:
            ```
            DeviceStorage(Device(type='gpu', name='mps', id=0), size=4)
            ```
        """
        writer.write(self.__str__())

    # ===----------------------------------------------------------------------=== #
    # Access
    # ===----------------------------------------------------------------------=== #

    def get_buffer(ref self) -> ref[self.buffer] DeviceBuffer[Self.dtype]:
        """Return a reference to the underlying `DeviceBuffer`.

        Returns:
            A reference to `self.buffer`.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var s = DeviceStorage[DType.float32, Device.MPS](4)
                var buf = s.get_buffer()
                print(len(buf))
            ```
            Output:
            ```
            4
            ```
        """
        return self.buffer

    def unsafe_ptr(ref self) -> Pointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Return the raw device pointer to the buffer's data.

        Returns:
            An `UnsafePointer` to the first element on the device.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var s = DeviceStorage[DType.float32, Device.MPS](4)
                print(Int(s.unsafe_ptr()) != 0)
            ```
            Output:
            ```
            True
            ```
        """
        return (
            self.buffer.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )

    def synchronize(self) raises:
        """Wait for work queued on this storage's device context.

        Examples:
            `storage.synchronize()` establishes a host observation boundary.
        """
        self.handle.synchronize()

    def share(self) raises -> DeviceStorage[Self.dtype, Self.device]:
        """Create a shallow handle sharing this device buffer.

        Returns:
            A new `DeviceStorage` sharing this device buffer.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import DeviceStorage

            def main() raises:
                var a = DeviceStorage[DType.float32, Device.MPS](4)
                var b = a.share()
                print(a.size, b.size)
            ```
            Output:
            ```
            4 4
            ```
        """
        var shared_buffer = self.buffer.copy()
        return DeviceStorage[Self.dtype, Self.device](
            shared_buffer, self.size, self.handle.device_context()
        )


# ===----------------------------------------------------------------------=== #
# AcceleratorDataContainer
# ===----------------------------------------------------------------------=== #


struct AcceleratorDataContainer[dtype: DType, device: Device = Device.CPU](
    Copyable & Sized & Writable
):
    """Unified, reference-counted storage for Host (CPU) or Device (GPU) data.

    At compile time the `device` parameter selects the backend:

    - **CPU** — delegates to `HostStorage` (atomic refcounted host memory).
    - **GPU** — delegates to `DeviceStorage` (device buffer handle).

    Only the field corresponding to the active backend is populated;
    the other remains `None`.

    Copying via `__copyinit__` deep-copies the active backend storage.
    Use `.share()` for a shallow shared handle.

    Parameters:
        dtype: The element type stored in the container.
        device: The execution device (default `Device.CPU`).
    """

    comptime origin = MutUntrackedOrigin
    """Memory origin for the container."""

    var host_storage: Optional[HostStorage[Self.dtype]]
    """Host (CPU) storage backend.  `None` for GPU containers."""

    var device_storage: Optional[DeviceStorage[Self.dtype, Self.device]]
    """Device (GPU) storage backend.  `None` for CPU containers."""

    var size: Int
    """Number of elements in the container."""

    # ===----------------------------------------------------------------------=== #
    # Constructors and Destructor
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def __init__(out self, size: Int) raises:
        """Allocate storage for `size` elements on the target device.

        Args:
            size: Number of elements to allocate (must be non-negative).

        Raises:
            NumojoError: If the requested GPU backend is unavailable, or the
                   device type is unrecognised.

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                print(c)
                print(len(c))
            ```
            Output:
            ```
            AcceleratorDataContainer(cpu, HostStorage(managed, size=4, refcount=1))
            4
            ```
        """
        if size < 0:
            abort(
                "AcceleratorDataContainer: __init__() size must be non-negative"
            )

        self.size = size

        comptime if Self.device.type == "cpu":
            self.host_storage = HostStorage[Self.dtype](size)
            self.device_storage = None
        elif Self.device.type == "gpu":
            if not is_accelerator_available[Self.device]():
                raise Error(
                    NumojoError(
                        category="memory",
                        message="\n Requested GPU device: "
                        + String(Self.device)
                        + " is not available. The available devices are: "
                        + Device.available_devices(),
                        location="AcceleratorDataContainer.__init__",
                    )
                )
            self.host_storage = None
            self.device_storage = DeviceStorage[Self.dtype, Self.device](size)
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message="Unsupported device type: "
                    + String(Self.device.type),
                    location="AcceleratorDataContainer.__init__",
                )
            )

    @always_inline
    def __init__(out self):
        """Create an empty container with no storage allocated.

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main():
                var c = AcceleratorDataContainer[DType.float32]()
                print(c)
                print(len(c))
            ```
            Output:
            ```
            AcceleratorDataContainer(cpu, empty)
            0
            ```
        """
        self.host_storage = None
        self.device_storage = None
        self.size = 0

    @always_inline
    def __init__(
        out self,
        ptr: Pointer[Scalar[Self.dtype], MutAnyOrigin],
        size: Int,
        copy: Bool = False,
    ) raises:
        """Create a CPU container from an existing host pointer.

        When `copy` is False the underlying `HostStorage` is external
        (non-owning).  When `copy` is True the data is deep-copied into
        a new managed allocation.

        Args:
            ptr: Pointer to an existing data buffer (must be non-null).
            size: Number of elements in the buffer (must be non-negative).
            copy: If True, deep-copy into owned storage.

        Constraints:
            Only valid for CPU devices.

        Examples:
            ```mojo
            from std.memory.alloc import unsafe_alloc
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var buf = unsafe_alloc[Float32](4)
                for i in range(4):
                    buf[unsafe_offset=i] = Float32(i)
                var view = AcceleratorDataContainer[DType.float32](
                buf.unsafe_origin_cast[MutAnyOrigin](), 4
            )
                var owned = AcceleratorDataContainer[DType.float32](
                buf.unsafe_origin_cast[MutAnyOrigin](), 4, copy=True
            )
                buf[unsafe_offset=2] = 99.0
                print(view.host_storage.unsafe_value()[2], owned.host_storage.unsafe_value()[2])
                buf.unsafe_free()
            ```
            Output:
            ```
            99.0 2.0
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "Pointer-based constructor is only valid for CPU devices"
        if size < 0:
            abort(
                "AcceleratorDataContainer: __init__() size must be non-negative"
            )

        self.size = size
        self.host_storage = HostStorage[Self.dtype](
            ptr.unsafe_origin_cast[HostStorage[Self.dtype].origin](),
            size,
            copy,
        )
        self.device_storage = None

    @always_inline
    def __init__(out self, var host_storage: HostStorage[Self.dtype]):
        """Create a CPU container from an existing `HostStorage` handle.

        Args:
            host_storage: The host storage handle to take ownership of.

        Examples:
            This overload takes a `HostStorage` handle; the size-based constructor above builds the same kind of CPU container from a new allocation.
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                print(c)
            ```
            Output:
            ```
            AcceleratorDataContainer(cpu, HostStorage(managed, size=4, refcount=1))
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        self.size = host_storage.size
        self.host_storage = host_storage^
        self.device_storage = None

    @always_inline
    def __init__(
        out self, var device_storage: DeviceStorage[Self.dtype, Self.device]
    ):
        """Create a GPU container from an existing `DeviceStorage` handle.

        Args:
            device_storage: The device storage handle to take ownership of.

        Examples:
            This overload takes a `DeviceStorage` handle; the size-based constructor above builds the same kind of GPU container from a new allocation.
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32, Device.MPS](4)
                print(c)
                print(c.size, c.is_gpu())
            ```
            Output:
            ```
            AcceleratorDataContainer(gpu, size=4)
            4 True
            ```
        """
        comptime assert (
            Self.device.type == "gpu"
        ), "This method is only valid for GPU devices"
        self.size = device_storage.size
        self.host_storage = None
        self.device_storage = device_storage^

    @always_inline
    def __init__(out self, *, copy: Self):
        """Deep-copy constructor.

        Copies the active backend container. Use `share()` for a shallow
        shared handle.

        Args:
            copy: The source container.

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var a = AcceleratorDataContainer[DType.float32](3)
                a.host_storage.unsafe_value()[0] = 1.5
                var b = AcceleratorDataContainer[DType.float32](copy=a)
                a.host_storage.unsafe_value()[0] = 9.0
                print(b.host_storage.unsafe_value()[0], a.host_storage.unsafe_value()[0], b.host_storage.unsafe_value().ref_count())
            ```
            Output:
            ```
            1.5 9.0 1
            ```
        """
        self.host_storage = copy.host_storage.copy()
        self.device_storage = copy.device_storage.copy()
        self.size = copy.size

    @always_inline
    def __init__(out self, *, deinit move: Self):
        """Move constructor.

        Transfers all fields without touching reference counts.

        Args:
            move: The source container (consumed).

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var a = AcceleratorDataContainer[DType.float32](3)
                a.host_storage.unsafe_value()[1] = 4.0
                var b = AcceleratorDataContainer[DType.float32](move=a^)
                print(b.size, b.host_storage.unsafe_value()[1])
            ```
            Output:
            ```
            3 4.0
            ```
        """
        self.host_storage = move.host_storage^
        self.device_storage = move.device_storage^
        self.size = move.size

    # ===----------------------------------------------------------------------=== #
    # Data Access (CPU)
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def offset(
        self, offset: Int
    ) -> Pointer[Scalar[Self.dtype], MutUntrackedOrigin]:
        """Return a pointer advanced by `offset` elements.

        Args:
            offset: Number of elements to advance.

        Returns:
            `self.host_storage.ptr + offset`.

        Constraints:
            CPU containers only.

        Examples:
            The example reads through the underlying `HostStorage`, which holds the CPU buffer.
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                c.host_storage.unsafe_value()[2] = 5.5
                var p = c.host_storage.unsafe_value().offset(2)
                print(p[unsafe_offset=0])
            ```
            Output:
            ```
            5.5
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        return self.host_storage.unsafe_value().ptr.unsafe_offset(offset)

    @always_inline
    def __getitem__(self, idx: Int) -> Scalar[Self.dtype]:
        """Return the element at index `idx`.

        No bounds checking is performed.

        Args:
            idx: Element index.

        Returns:
            The scalar value at `idx`.

        Constraints:
            CPU containers only.
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        return self.host_storage.unsafe_value().ptr[unsafe_offset=idx]

    @always_inline
    def __setitem__(mut self, idx: Int, val: Scalar[Self.dtype]):
        """Set the element at index `idx` to `val`.

        No bounds checking is performed.

        Args:
            idx: Element index.
            val: Value to store.

        Constraints:
            CPU containers only.
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        self.host_storage.unsafe_value().ptr[unsafe_offset=idx] = val

    @always_inline
    def load[width: Int](self, offset: Int) -> SIMD[Self.dtype, width]:
        """Load a SIMD vector of `width` elements starting at `offset`.

        No bounds checking is performed.

        Parameters:
            width: Number of SIMD lanes.

        Args:
            offset: Element index of the first lane.

        Returns:
            A SIMD vector of the requested width.

        Constraints:
            CPU containers only.

        Examples:
            The example reads through the underlying `HostStorage`, which holds the CPU buffer.
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                for i in range(4):
                    c.host_storage.unsafe_value()[i] = Float32(i + 1)
                print(c.host_storage.unsafe_value().load[width=2](1))
            ```
            Output:
            ```
            [2.0, 3.0]
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        return self.host_storage.unsafe_value().ptr.unsafe_load[width=width](
            offset
        )

    @always_inline
    def store[
        width: Int = 1
    ](mut self, offset: Int, value: SIMD[Self.dtype, width]):
        """Store a SIMD vector of `width` elements starting at `offset`.

        No bounds checking is performed.

        Parameters:
            width: Number of SIMD lanes.

        Args:
            offset: Element index of the first lane.
            value: The SIMD vector to write.

        Constraints:
            CPU containers only.

        Examples:
            The example writes through the underlying `HostStorage`, which holds the CPU buffer.
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                c.host_storage.unsafe_value().store[width=2](0, SIMD[DType.float32, 2](9.0, 8.0))
                print(c.host_storage.unsafe_value()[0], c.host_storage.unsafe_value()[1])
            ```
            Output:
            ```
            9.0 8.0
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        self.host_storage.unsafe_value().ptr.unsafe_store[width=width](
            offset, value
        )

    # ===----------------------------------------------------------------------=== #
    # Trait Implementations
    # ===----------------------------------------------------------------------=== #

    @always_inline
    def __len__(self) -> Int:
        """Return the number of elements.

        Returns:
            `self.size`.
        """
        return self.size

    @always_inline
    def __str__(self) -> String:
        """Return a human-readable summary of the container.

        Returns:
            A string indicating the device backend, size, and (for CPU)
            the underlying `HostStorage` representation.
        """

        comptime if Self.device.type == "cpu":
            if self.host_storage:
                return (
                    "AcceleratorDataContainer(cpu, "
                    + String(self.host_storage.unsafe_value())
                    + ")"
                )
            return "AcceleratorDataContainer(cpu, empty)"
        else:
            return (
                "AcceleratorDataContainer(gpu, size=" + String(self.size) + ")"
            )

    @always_inline
    def write_to[W: Writer](self, mut writer: W):
        """Write a human-readable summary to `writer`.

        Parameters:
            W: The writer type.

        Args:
            writer: Destination writer.

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                var out = String()
                c.write_to(out)
                print(out)
            ```
            Output:
            ```
            AcceleratorDataContainer(cpu, HostStorage(managed, size=4, refcount=1))
            ```
        """
        writer.write(self.__str__())

    # ===----------------------------------------------------------------------=== #
    # Reference Counting and Sharing
    # ===----------------------------------------------------------------------=== #

    def share(self) raises -> AcceleratorDataContainer[Self.dtype, Self.device]:
        """Create a new handle that shares this container's storage.

        For CPU containers the `HostStorage` refcount is atomically
        incremented.  For GPU containers the `DeviceStorage` handle is
        copied (the runtime manages device-side sharing).

        Returns:
            A new `AcceleratorDataContainer` backed by the same allocation.

        Raises:
            NumojoError: If the active storage is missing or cannot be shared.

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var a = AcceleratorDataContainer[DType.float32](4)
                a.host_storage.unsafe_value()[0] = 3.0
                var b = a.share()
                b.host_storage.unsafe_value()[0] = 6.0
                print(a.host_storage.unsafe_value()[0], b.host_storage.unsafe_value().ref_count())
            ```
            Output:
            ```
            6.0 2
            ```
        """
        comptime if Self.device.type == "cpu":
            var shared = self.host_storage.unsafe_value().share()
            return AcceleratorDataContainer[Self.dtype, Self.device](shared^)
        elif Self.device.type == "gpu":
            var shared = self.device_storage.unsafe_value().share()
            return AcceleratorDataContainer[Self.dtype, Self.device](shared^)
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message="Unsupported device type for sharing",
                    location="AcceleratorDataContainer.share",
                )
            )

    # ===----------------------------------------------------------------------=== #
    # Device-Specific Access
    # ===----------------------------------------------------------------------=== #

    def is_cpu(self) -> Bool:
        """Return True if this container targets a CPU device.

        Returns:
            True if this container targets a CPU device, False otherwise.

        Examples:
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main():
                var c = AcceleratorDataContainer[DType.float32]()
                print(c.is_cpu(), c.is_gpu())
            ```
            Output:
            ```
            True False
            ```
        """
        return Self.device.type == "cpu"

    def is_gpu(self) -> Bool:
        """Return True if this container targets a GPU device.

        Returns:
            True if this container targets a GPU device, False otherwise.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main():
                var c = AcceleratorDataContainer[DType.float32, Device.MPS]()
                print(c.is_gpu(), c.is_cpu())
            ```
            Output:
            ```
            True False
            ```
        """
        return Self.device.type == "gpu"

    def is_cuda(self) -> Bool:
        """Return True if this container targets an NVIDIA CUDA device.

        Returns:
            True if this container targets an NVIDIA CUDA device, False otherwise.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main():
                var c = AcceleratorDataContainer[DType.float32, Device.CUDA]()
                print(c.is_cuda(), c.is_rocm())
            ```
            Output:
            ```
            True False
            ```
        """
        return Self.device == Device.CUDA

    def is_rocm(self) -> Bool:
        """Return True if this container targets an AMD ROCm device.

        Returns:
            True if this container targets an AMD ROCm device, False otherwise.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main():
                var c = AcceleratorDataContainer[DType.float32, Device.ROCM]()
                print(c.is_rocm(), c.is_cuda())
            ```
            Output:
            ```
            True False
            ```
        """
        return Self.device == Device.ROCM

    def is_mps(self) -> Bool:
        """Return True if this container targets an Apple Metal device.

        Returns:
            True if this container targets an Apple Metal device, False otherwise.

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main():
                var c = AcceleratorDataContainer[DType.float32, Device.MPS]()
                print(c.is_mps(), c.is_gpu())
            ```
            Output:
            ```
            True True
            ```
        """
        return Self.device == Device.MPS

    def host_ptr(
        self,
    ) -> Pointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Return the raw host pointer to the CPU allocation.

        Returns:
            An `UnsafePointer` to the first element on the host.

        Constraints:
            Only valid when `device` is `Device.CPU`.

        Examples:
            The example reads the raw pointer of the underlying `HostStorage`, which holds the CPU buffer.
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                c.host_storage.unsafe_value()[2] = 5.5
                var p = c.host_storage.unsafe_value().unsafe_ptr()
                print(p[unsafe_offset=2])
            ```
            Output:
            ```
            5.5
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        return (
            self.host_storage.unsafe_value().unsafe_ptr().as_unsafe_any_origin()
        )

    def device_ptr(
        self,
    ) -> Pointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Return the raw device pointer to the GPU allocation.

        Returns:
            An `UnsafePointer` to the first element on the device.

        Constraints:
            Only valid for GPU devices (CUDA / ROCm / MPS).

        Examples:
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32, Device.MPS](4)
                print(Int(c.device_storage.unsafe_value().unsafe_ptr()) != 0)
            ```
            Output:
            ```
            True
            ```
        """
        comptime assert (
            Self.device.type == "gpu"
        ), "This method is only valid for GPU devices"
        return self.device_storage.unsafe_value().unsafe_ptr()

    def host_buffer(
        self,
    ) -> HostStorage[Self.dtype]:
        """Return a deep copy of the underlying `HostStorage`.

        The copy owns a new buffer and refcount. Use `share()` on the
        container for a shared handle.

        Returns:
            A deep copy of the `HostStorage`.

        Constraints:
            Only valid for CPU containers.

        Examples:
            The example makes the copy through the underlying `HostStorage`, which holds the CPU buffer.
            ```mojo
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32](4)
                c.host_storage.unsafe_value()[0] = 1.5
                var h = c.host_storage.unsafe_value().copy()
                h[0] = 7.0
                print(c.host_storage.unsafe_value()[0], h[0], h.ref_count())
            ```
            Output:
            ```
            1.5 7.0 1
            ```
        """
        comptime assert (
            Self.device.type == "cpu"
        ), "This method is only valid for CPU devices"
        return self.host_storage.unsafe_value().copy()

    def device_buffer(
        self,
    ) -> DeviceStorage[Self.dtype, Self.device]:
        """Return a deep copy of the underlying `DeviceStorage`.

        The copy allocates a new device buffer and copies the data.

        Returns:
            A deep copy of the `DeviceStorage`.

        Constraints:
            Only valid for GPU devices (CUDA / ROCm / MPS).

        Examples:
            The example makes the copy through the underlying `DeviceStorage`, which holds the GPU buffer.
            ```mojo
            from numojo.core.accelerator import Device
            from numojo.core.memory.storage import AcceleratorDataContainer

            def main() raises:
                var c = AcceleratorDataContainer[DType.float32, Device.MPS](4)
                var d = c.device_storage.unsafe_value().copy()
                print(d.size)
            ```
            Output:
            ```
            4
            ```
        """
        comptime assert (
            Self.device.type == "gpu"
        ), "This method is only valid for GPU devices"
        return self.device_storage.unsafe_value().copy()

# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator NDArray
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
AcceleratorNDArray (numojo.core.accelerator_ndarray).
=====================================================
Device-aware NDArray with accelerator support.

Device-aware NDArray that stores data in AcceleratorDataContainer with
GPU acceleration support.

Exports
-------
- `AcceleratorNDArray`: Device-aware N-dimensional array type.
- `AcceleratorNDArrayView`: Borrowed device-aware N-dimensional array view.
- `NDArrayLike`: Common read-only array interface.
- `empty`, `empty_like`: Create uninitialized accelerator arrays.
- `full`, `full_like`: Create accelerator arrays filled with a value.
- `zeros`, `zeros_like`: Create zero-filled accelerator arrays.
- `ones`, `ones_like`: Create ones-filled accelerator arrays.
- `arange`: Create accelerator arrays of evenly spaced values.
- `elementwise`: Allocating unary and binary elementwise kernel dispatch.
- `elementwise_into`: In-place unary and binary elementwise kernel dispatch.
- `sum`, `prod`, `max`, `min`, `mean`: Full-array and axis reductions.
- `matmul`: Matrix multiplication, allocating the output.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator.array_like import NDArrayLike
from numojo.core.accelerator.device import Device, shared_device_context
import numojo.core.accelerator.kernels as kernels
from numojo.core.accelerator.kernels.elementwise import elementwise_into
from numojo.core.accelerator.kernels.matmul import (
    _matmul_out_dims,
    _matmul_shape,
    matmul_into,
)
from numojo.core.accelerator.ndarray_view import AcceleratorNDArrayView
from numojo.core.dtype.default_dtype import _concise_dtype_str
from numojo.core.error import NumojoError
from numojo.core.indexing.item import Item
from numojo.core.layout.flags import Flags
from numojo.core.layout.ndlayout import NDLayout, Shape, Strides
from numojo.core.memory.storage import AcceleratorDataContainer
from numojo.core.ndarray import NDArray


struct AcceleratorNDArray[
    dtype: DType = DType.float64, device: Device = Device.CPU
](
    Copyable,
    Movable,
    NDArrayLike,
    Sized,
    Writable,
):
    """Device-aware N-dimensional array.

    Parameters:
        dtype: Element dtype.
        device: Target device (`Device.CPU`, `Device.CUDA`, `Device.ROCM`,
            `Device.MPS`).
    """

    var _buf: AcceleratorDataContainer[Self.dtype, Self.device]
    var _layout: NDLayout
    var flags: Flags

    comptime ElementType = Self.dtype
    comptime DeviceType = Self.device
    comptime Writable = True

    # ===----------------------------------------------------------------------=== #
    # Lifecycle
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def __init__(out self):
        """Create an empty array with no allocated storage.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = AcceleratorNDArray[DType.float32, Device.CPU]()
                print(a.size(), a.ndim(), a.flags.OWNDATA)
            ```
            Output:
            ```
            0 0 False
            ```
        """
        self._buf = AcceleratorDataContainer[Self.dtype, Self.device]()
        self._layout = NDLayout()
        self.flags = Flags(
            c_contiguous=True,
            f_contiguous=True,
            owndata=False,
            writeable=False,
        )

    @always_inline("nodebug")
    def __init__(out self, shape: Shape, order: String = "C") raises:
        """Create an array of the given shape with uninitialized storage.

        Args:
            shape: The shape of the array.
            order: Memory order, either `"C"` or `"F"`.

        Raises:
            NumojoError: If `order` is not `"C"` or `"F"`.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = AcceleratorNDArray[DType.float32, Device.CPU](Shape(2, 3))
                print(a.shape().__str__())
                print(a.strides().__str__())
            ```
            Output:
            ```
            [2, 3]
            [3, 1]
            ```
        """
        self._layout = NDLayout(shape, order=order)
        self._buf = AcceleratorDataContainer[Self.dtype, Self.device](
            self._layout.size
        )
        self.flags = Flags(
            c_contiguous=self._layout.is_c_contiguous(),
            f_contiguous=self._layout.is_f_contiguous(),
            owndata=True,
            writeable=True,
        )

    @always_inline("nodebug")
    def __init__(out self, shape: List[Int], order: String = "C") raises:
        """Create an array from a list of dimension sizes.

        Args:
            shape: The dimension sizes of the array.
            order: Memory order, either `"C"` or `"F"`.

        Raises:
            NumojoError: If `order` is not `"C"` or `"F"`. Also raised for an invalid dimension.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = AcceleratorNDArray[DType.float32, Device.CPU]([2, 3])
                print(a.shape().__str__())
                print(a.size())
            ```
            Output:
            ```
            [2, 3]
            6
            ```
        """
        self = Self(shape=Shape(shape), order=order)

    @always_inline("nodebug")
    def __init__(out self, *shape: Int, order: String = "C") raises:
        """Create an array from variadic dimension sizes.

        Args:
            shape: The dimension sizes of the array.
            order: Memory order, either `"C"` or `"F"`.

        Raises:
            NumojoError: If `order` is not `"C"` or `"F"`. Also raised for an invalid dimension.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = AcceleratorNDArray[DType.float32, Device.CPU](2, 3)
                print(a.shape().__str__())
                print(a.size())
            ```
            Output:
            ```
            [2, 3]
            6
            ```
        """
        var dimensions = List[Int](capacity=len(shape))
        for dimension in shape:
            dimensions.append(dimension)
        self = Self(shape=Shape(dimensions), order=order)

    @always_inline("nodebug")
    def __init__(
        out self,
        shape: Shape,
        strides: Strides,
        offset: Int,
        flags: Flags,
    ) raises:
        """Create an array with an explicit layout and flags.

        Args:
            shape: The shape of the array.
            strides: The strides of the array, in elements.
            offset: The offset of the first element, in elements.
            flags: The flags to attach to the array.

        Raises:
            NumojoError: If the shape, strides, and offset do not form a valid layout.

        Examples:
            The storage is allocated from the layout size and is not initialized; `flags` is stored as given, without validation against the layout.
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray
            from numojo.core.layout.ndlayout import Shape, Strides
            from numojo.core.layout.flags import Flags


            def main() raises:
                var flags = Flags(
                    c_contiguous=True,
                    f_contiguous=False,
                    owndata=True,
                    writeable=True,
                )
                var a = AcceleratorNDArray[DType.float32, Device.CPU](
                    Shape(2, 3), Strides(3, 1), 0, flags
                )
                print(a.shape().__str__())
                print(a.strides().__str__())
                print(a.flags.C_CONTIGUOUS)
            ```
            Output:
            ```
            [2, 3]
            [3, 1]
            True
            ```
        """
        self._layout = NDLayout(shape, strides, offset)
        self._buf = AcceleratorDataContainer[Self.dtype, Self.device](
            self._layout.size
        )
        self.flags = flags

    @always_inline("nodebug")
    def __init__(out self, *, copy: Self):
        """Create a deep copy of another array.

        Args:
            copy: The array to copy.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = ones[DType.float32, Device.CPU](2, 2)
                var b = AcceleratorNDArray[DType.float32, Device.CPU](copy=a)
                b.itemset(0, 5.0)
                print(a.item(0), b.item(0))
            ```
            Output:
            ```
            1.0 5.0
            ```
        """
        self._layout = copy._layout.copy()
        self.flags = copy.flags
        self._buf = copy._buf.copy()

    @always_inline("nodebug")
    def __init__(out self, *, deinit move: Self):
        """Create an array by taking over the storage of another array.

        Args:
            move: The array to move from.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = ones[DType.float32, Device.CPU](2, 2)
                var b = a^
                print(b.shape().__str__(), b.item(0))
            ```
            Output:
            ```
            [2, 2] 1.0
            ```
        """
        self._layout = move._layout^
        self.flags = move.flags
        self._buf = move._buf^

    @always_inline("nodebug")
    def view[
        o: Origin
    ](
        ref[o] self,
    ) -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create an immutable borrowed view of this array.

        Parameters:
            o: Origin of the current owner borrow.

        Returns:
            A view whose storage origin is tied to this borrow.

        Examples:
            ```mojo
            var shared = array.view()
            ```
        """
        return AcceleratorNDArrayView[
            mut=False,
            dtype=Self.dtype,
            device=Self.device,
            origin=ImmOrigin(o),
        ](
            self._unsafe_base_ptr().as_imm(),
            self._layout.copy(),
        )

    @always_inline("nodebug")
    def view_mut[
        o: MutOrigin
    ](
        ref[o] self,
    ) -> AcceleratorNDArrayView[
        mut=True, dtype=Self.dtype, device=Self.device, origin=o
    ]:
        """Create a mutable borrowed view of this array.

        Parameters:
            o: Mutable origin of the current owner borrow.

        Returns:
            A writable view whose storage origin is tied to this mutable borrow.

        Examples:
            `var writable = array.view_mut()` creates a writable view.
        """
        return AcceleratorNDArrayView[
            mut=True, dtype=Self.dtype, device=Self.device, origin=o
        ](
            self._unsafe_base_ptr(),
            self._layout.copy(),
        )

    def slice[
        o: Origin
    ](
        ref[o] self,
        axis: Int,
        start: Int,
        count: Int,
        step: Int = 1,
    ) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create a view sliced along one axis.

        Parameters:
            o: Origin of the current owner borrow.

        Args:
            axis: Axis to slice.
            start: First selected index.
            count: Number of selected elements.
            step: Distance between selected elements.

        Returns:
            A view with updated layout metadata and shared storage.

        Examples:
            ```mojo
            var every_other = array.slice(0, 0, 3, 2)
            ```
        """
        return self._make_view(self._layout.slice(axis, start, count, step))

    def select[
        o: Origin
    ](ref[o] self, axis: Int, index: Int) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create a view with one indexed axis removed.

        Parameters:
            o: Origin of the current owner borrow.

        Args:
            axis: Axis to remove.
            index: Element selected from that axis.

        Returns:
            A rank-one-lower view sharing the source storage.

        Examples:
            ```mojo
            var row = array.select(0, 1)
            ```
        """
        return self._make_view(self._layout.select(axis, index))

    def transpose[
        o: Origin
    ](ref[o] self, axes: List[Int]) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create a view with axes in the requested order.

        Parameters:
            o: Origin of the current owner borrow.

        Args:
            axes: Complete axis permutation.

        Returns:
            A view with shape and strides permuted together.

        Examples:
            ```mojo
            var permuted = array.transpose([1, 0])
            ```
        """
        return self._make_view(self._layout.transpose(axes))

    def transpose[
        o: Origin
    ](ref[o] self) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create a view with reversed axis order.

        Parameters:
            o: Origin of the current owner borrow.

        Returns:
            A view with reversed shape and strides.

        Examples:
            ```mojo
            var transposed = array.transpose()
            ```
        """
        return self._make_view(self._layout.transpose())

    def reshape[
        o: Origin
    ](ref[o] self, shape: Shape) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create a C-contiguous view with a compatible shape.

        Parameters:
            o: Origin of the current owner borrow.

        Args:
            shape: Requested shape, optionally containing one `-1`.

        Returns:
            A reshaped view sharing the source storage.

        Examples:
            ```mojo
            var reshaped = array.reshape(Shape(3, 2))
            ```
        """
        return self._make_view(self._layout.reshape(shape))

    def reshape[
        o: Origin
    ](ref[o] self, shape: List[Int]) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        """Create a C-contiguous view with list-provided dimensions.

        Parameters:
            o: Origin of the current owner borrow.

        Args:
            shape: Requested dimensions, optionally containing one `-1`.

        Returns:
            A reshaped view sharing the source storage.

        Examples:
            ```mojo
            var reshaped = array.reshape([3, 2])
            ```
        """
        return self._make_view(self._layout.reshape(shape))

    @always_inline("nodebug")
    def _make_view[
        o: Origin
    ](
        ref[o] self,
        var layout: NDLayout,
    ) -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        return AcceleratorNDArrayView[
            mut=False,
            dtype=Self.dtype,
            device=Self.device,
            origin=ImmOrigin(o),
        ](
            self._unsafe_base_ptr().as_imm(),
            layout^,
        )

    # ===----------------------------------------------------------------------=== #
    # Layout metadata
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def ndim(self) -> Int:
        """Return the number of dimensions.

        Returns:
            The array rank.

        Examples:
            ```mojo
            var rank = array.ndim()
            ```
        """
        return len(self._layout)

    def shape(self) -> Shape:
        """Return the array shape.

        Returns:
            A copy of the array dimensions.

        Examples:
            ```mojo
            var shape = array.shape()
            ```
        """
        return self._layout.shape()

    def strides(self) -> Strides:
        """Return the element strides.

        Returns:
            A copy of the array's element strides.

        Examples:
            ```mojo
            var strides = array.strides()
            ```
        """
        return self._layout.strides()

    def layout(self) -> NDLayout:
        """Return a copy of the logical layout.

        Returns:
            Copied layout metadata.

        Examples:
            Use `array.layout()` in generic indexing code.
        """
        return self._layout.copy()

    @always_inline("nodebug")
    def size(self) -> Int:
        """Return the number of logical elements.

        Returns:
            The product of the array dimensions.

        Examples:
            ```mojo
            var element_count = array.size()
            ```
        """
        return self._layout.size

    @always_inline("nodebug")
    def offset(self) -> Int:
        """Return the first element's offset in the underlying storage.

        Returns:
            The element offset of the logical array origin.

        Examples:
            ```mojo
            var first_element = array.offset()
            ```
        """
        return self._layout.offset

    # ===----------------------------------------------------------------------=== #
    # Representation
    # ===----------------------------------------------------------------------=== #

    def _as_cpu_ndarray_for_display(self) raises -> NDArray[Self.dtype]:
        var shape = self._layout.shape_list()
        var contiguous_layout = NDLayout(shape)
        var out = NDArray[Self.dtype](
            shape, contiguous_layout.strides_list(), 0
        )
        for i in range(self.size()):
            out.itemset(i, self.item(i))
        return out^

    def __str__(self) -> String:
        var res: String
        try:
            if self.ndim() == 0:
                res = (
                    String(self.item(0))
                    + "  (0darray["
                    + _concise_dtype_str(self.dtype)
                    + "], use `[]` or `.item()` to unpack)"
                )
            else:
                comptime if Self.device.type == "cpu":
                    res = self._as_cpu_ndarray_for_display().__str__()
                else:
                    var host = self.to_host()
                    res = host._as_cpu_ndarray_for_display().__str__()
                var order = String("non-contiguous")
                if self.flags.C_CONTIGUOUS:
                    order = "C"
                elif self.flags.F_CONTIGUOUS:
                    order = "F"
                res += (
                    "\n"
                    + String(self.ndim())
                    + "D-array  Shape: "
                    + self.shape().__str__()
                    + "  Strides: "
                    + self.strides().__str__()
                    + "  DType: "
                    + _concise_dtype_str(self.dtype)
                    + "  order: "
                    + order
                    + "  own data: "
                    + String(self.flags.OWNDATA)
                    + "  device: "
                    + Self.device.device_name()
                )
        except e:
            res = String("Cannot convert array to string.\n") + String(e)
        return res

    def __repr__(self) -> String:
        return self.__str__()

    def write_to[W: Writer](self, mut writer: W):
        """Write the string representation of the array to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer that receives the text.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = ones[DType.float32, Device.CPU](2, 2)
                print(a)
            ```
            Output:
            ```
            [[1.0000 1.0000]
            [1.0000 1.0000]]
            2D-array  Shape: [2, 2]  Strides: [2, 1]  DType: f32  order: C  own data: True  device: cpu
            ```
        """
        writer.write(self.__str__())

    def __len__(self) -> Int:
        if self.ndim() == 0:
            return 1
        return self._layout.unsafe_shape_at(0)

    # ===----------------------------------------------------------------------=== #
    # Device helpers
    # ===----------------------------------------------------------------------=== #

    def is_cpu(self) -> Bool:
        """Return whether the array lives on a CPU device.

        Returns:
            `True` if `device` is a CPU device, otherwise `False`.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = zeros[DType.float32, Device.CPU](2)
                print(a.is_cpu(), a.is_gpu())
            ```
            Output:
            ```
            True False
            ```
        """
        return Self.device.type == "cpu"

    def is_gpu(self) -> Bool:
        """Return whether the array lives on a GPU device.

        Returns:
            `True` if `device` is a GPU device, otherwise `False`.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = zeros[DType.float32, Device.CPU](2)
                print(a.is_cpu(), a.is_gpu())
            ```
            Output:
            ```
            True False
            ```
        """
        return Self.device.type == "gpu"

    @always_inline("nodebug")
    def is_c_contiguous(self) -> Bool:
        """Return whether the array is C contiguous.

        Returns:
            C-contiguity of the logical layout.

        Examples:
            Check `array.is_c_contiguous()` before flat pointer traversal.
        """
        return self._layout.is_c_contiguous()

    @always_inline("nodebug")
    def is_f_contiguous(self) -> Bool:
        """Return whether the array is Fortran contiguous.

        Returns:
            Fortran-contiguity of the logical layout.

        Examples:
            Use `array.is_f_contiguous()` to select traversal order.
        """
        return self._layout.is_f_contiguous()

    @always_inline("nodebug")
    def owns_data(self) -> Bool:
        """Return whether this array owns its backing allocation.

        Returns:
            Ownership flag for the backing storage.

        Examples:
            `array.owns_data()` is true for a normally constructed owner.
        """
        return self.flags.OWNDATA

    @always_inline("nodebug")
    def is_writeable(self) -> Bool:
        """Return whether this array exposes mutable storage.

        Returns:
            Runtime writeability flag.

        Examples:
            Use `array.is_writeable()` for validation.
        """
        return self.flags.WRITEABLE

    @always_inline("nodebug")
    def _unsafe_base_ptr[
        o: Origin
    ](ref[o] self,) -> Pointer[Scalar[Self.dtype], o]:
        comptime if Self.device.type == "cpu":
            return (
                self._buf.host_storage.unsafe_value()
                .ptr.unsafe_mut_cast[o.mut]()
                .unsafe_origin_cast[o]()
            )
        else:
            return (
                self._buf.device_storage.unsafe_value()
                .unsafe_ptr()
                .unsafe_mut_cast[o.mut]()
                .unsafe_origin_cast[o]()
            )

    @always_inline("nodebug")
    def unsafe_ptr[
        o: Origin
    ](ref[o] self,) -> Pointer[Scalar[Self.dtype], ImmOrigin(o)]:
        """Return an immutable pointer to the first logical element.

        Parameters:
            o: Origin of the current owner borrow.

        Returns:
            Immutable pointer tied to the current owner borrow.

        Examples:
            Use `array.unsafe_ptr()` for a SIMD loop or kernel launch.
        """
        var offset = self._layout.offset
        return self._unsafe_base_ptr().as_imm().unsafe_offset(offset)

    @always_inline("nodebug")
    def unsafe_mut_ptr[
        o: MutOrigin
    ](ref[o] self,) -> Pointer[Scalar[Self.dtype], o]:
        """Return a mutable pointer to the first logical element.

        Parameters:
            o: Mutable origin of the current owner borrow.

        Returns:
            Mutable pointer tied to the current mutable owner borrow.

        Examples:
            Use `array.unsafe_mut_ptr()` for output SIMD loops.
        """
        comptime assert Self.Writable, "cannot mutate a read-only array"
        var offset = self._layout.offset
        return self._unsafe_base_ptr().unsafe_offset(offset)

    def device_context(
        self,
    ) -> DeviceContext[]:
        """Return the `DeviceContext` backing this array's GPU storage.

        Returns:
            The device context shared by this array's GPU storage.

        Notes:
            Only available when `device.type == "gpu"`; calling it on a CPU
            array is a compile-time error. No GPU is available where this
            documentation was written, so the example below was not run.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import zeros

            def main() raises:
                var a = zeros[DType.float32, Device.CUDA](2)
                var ctx = a.device_context()
                ctx.synchronize()
            ```
        """
        comptime assert (
            Self.device.type == "gpu"
        ), "This method is only valid for GPU devices"
        return self._buf.device_storage.unsafe_value().handle.device_context()

    def synchronize(self) raises:
        """Wait for queued work on this array's device to complete.

        CPU arrays have no queued device work, so this method is a no-op.
        GPU arrays synchronize their shared device context.

        Examples:
            Call `array.synchronize()` before timing queued GPU work.
        """
        comptime if Self.device.type == "gpu":
            self._buf.device_storage.unsafe_value().handle.synchronize()

    def num_elements(self) -> Int:
        """Return the number of elements in the array.

        Returns:
            The total number of logical elements.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = zeros[DType.float32, Device.CPU](2, 3)
                print(a.num_elements())
            ```
            Output:
            ```
            6
            ```
        """
        return self.size()

    # ===----------------------------------------------------------------------=== #
    # Indexing and scalar access
    # ===----------------------------------------------------------------------=== #

    @always_inline("nodebug")
    def normalize(self, index: Int, dim: Int) -> Int:
        """Wrap a possibly negative index into the range of an axis.

        Args:
            index: The index, where negative values count from the end.
            dim: The size of the axis.

        Returns:
            `index + dim` if `index` is negative, otherwise `index`. The result is not bounds-checked.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = zeros[DType.float32, Device.CPU](2, 3)
                print(a.normalize(-1, 3), a.normalize(1, 3))
            ```
            Output:
            ```
            2 1
            ```
        """
        return index if index >= 0 else index + dim

    @always_inline("nodebug")
    def _coordinates_offset(self, coordinates: Item) raises -> Int:
        var result = self.offset()
        for axis in range(self.ndim()):
            result += coordinates[axis] * self._layout.stride_at(axis)
        return result

    @always_inline("nodebug")
    def _flat_offset(self, flat_index: Int) raises -> Int:
        return self._layout.flat_position(flat_index)

    def item(self, flat_index: Int) raises -> Scalar[Self.dtype]:
        """Return the element at a flat (row-major) index.

        Args:
            flat_index: The flat index of the element in logical order.

        Returns:
            The element at `flat_index`.

        Raises:
            NumojoError: If `flat_index` is out of range, or if the array is on a GPU device. Call `to_host()` first for GPU arrays.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, arange
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = arange[DType.float32, Device.CPU](6.0)
                print(a.item(4))
                print(a.item(-1))
            ```
            Output:
            ```
            4.0
            5.0
            ```
        """
        comptime if Self.device.type == "cpu":
            var off = self._flat_offset(flat_index)
            return self._buf[off]
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Direct host-side item access is not available for GPU"
                        " arrays. Call `.to_host()` first."
                    ),
                    location="AcceleratorNDArray.item(flat_index)",
                )
            )

    def item(self, *indices: Int) raises -> Scalar[Self.dtype]:
        """Return the element at the given multi-dimensional indices.

        Args:
            indices: One index per axis; negative values count from the end.

        Returns:
            The element at the given position.

        Raises:
            NumojoError: If the number of indices differs from `ndim`, an index is out of range, or the array is on a GPU device. Call `to_host()` first for GPU arrays.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = zeros[DType.float32, Device.CPU](2, 3)
                a.itemset(5, 9.0)
                print(a.item(1, 2))
                print(a.item(-1, -1))
            ```
            Output:
            ```
            9.0
            9.0
            ```
        """
        if len(indices) != self.ndim():
            raise Error(
                NumojoError(
                    category="index",
                    message=String("Expected {} indices but got {}.").format(
                        self.ndim(), len(indices)
                    ),
                    location="AcceleratorNDArray.item(*indices)",
                )
            )

        var coords = Item(ndim=self.ndim())
        for i in range(self.ndim()):
            var extent = self._layout.shape_at(i)
            var n = self.normalize(indices[i], extent)
            if n < 0 or n >= extent:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index {} out of range for axis {} with size {}."
                        ).format(indices[i], i, extent),
                        location="AcceleratorNDArray.item(*indices)",
                    )
                )
            coords[i] = n

        comptime if Self.device.type == "cpu":
            return self._buf[self._coordinates_offset(coords)]
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Direct host-side item access is not available for GPU"
                        " arrays. Call `.to_host()` first."
                    ),
                    location="AcceleratorNDArray.item(*indices)",
                )
            )

    def itemset(mut self, flat_index: Int, value: Scalar[Self.dtype]) raises:
        """Set the element at a flat (row-major) index.

        Args:
            flat_index: The flat index of the element in logical order.
            value: The value to store.

        Raises:
            NumojoError: If `flat_index` is out of range, or if the array is on a GPU device. Modify a host copy and call `to_device()` instead.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = zeros[DType.float32, Device.CPU](2, 2)
                a.itemset(3, 7.0)
                print(a.item(3))
            ```
            Output:
            ```
            7.0
            ```
        """
        comptime if Self.device.type == "cpu":
            var off = self._flat_offset(flat_index)
            self._buf[off] = value
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Direct host-side itemset is not available for GPU"
                        " arrays. Call `.to_host()`, modify, then"
                        " `.to_device()`."
                    ),
                    location="AcceleratorNDArray.itemset(flat_index)",
                )
            )

    def __getitem__(self) raises -> Scalar[Self.dtype]:
        if self.ndim() != 0 and self.size() != 1:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Use `a[]` only for 0-D or size-1 arrays. Use `item()`"
                        " or regular indexing for other shapes."
                    ),
                    location="AcceleratorNDArray.__getitem__()",
                )
            )
        return self.item(0)

    def __getitem__(self, index: Item) raises -> Scalar[Self.dtype]:
        if index.__len__() != self.ndim():
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Expected {} indices in Item but got {}."
                    ).format(self.ndim(), index.__len__()),
                    location="AcceleratorNDArray.__getitem__(index: Item)",
                )
            )
        var normalized = Item(ndim=self.ndim())
        for i in range(self.ndim()):
            var extent = self._layout.shape_at(i)
            var n = self.normalize(index[i], extent)
            if n < 0 or n >= extent:
                raise Error(
                    NumojoError(
                        category="index",
                        message=String(
                            "Index {} out of range for axis {} with size {}."
                        ).format(index[i], i, extent),
                        location="AcceleratorNDArray.__getitem__(index: Item)",
                    )
                )
            normalized[i] = n

        comptime if Self.device.type == "cpu":
            var off = self._coordinates_offset(normalized)
            return self._buf[off]
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Direct host-side item access is not available for GPU"
                        " arrays. Call `.to_host()` first."
                    ),
                    location="AcceleratorNDArray.__getitem__(index: Item)",
                )
            )

    def __getitem__[
        o: Origin
    ](ref[o] self, idx: Int) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        return self.select(0, idx)

    def __getitem__[
        o: Origin
    ](ref[o] self, var *slices: Slice) raises -> AcceleratorNDArrayView[
        mut=False,
        dtype=Self.dtype,
        device=Self.device,
        origin=ImmOrigin(o),
    ]:
        if self.ndim() == 0:
            raise Error(
                NumojoError(
                    category="index",
                    message="Cannot slice a 0-D array.",
                    location="AcceleratorNDArray.__getitem__(*slices: Slice)",
                )
            )

        var n_slices = len(slices)
        if n_slices > self.ndim():
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Too many slices: got {}, but array ndim is {}."
                    ).format(n_slices, self.ndim()),
                    location="AcceleratorNDArray.__getitem__(*slices: Slice)",
                )
            )

        var new_layout = self._layout.copy()

        for axis in range(self.ndim()):
            var s = slices[axis] if axis < n_slices else Slice(
                0, new_layout.shape_at(axis), 1
            )

            var step = s.step.or_else(1)
            if step == 0:
                raise Error(
                    NumojoError(
                        category="value",
                        message="Slice step cannot be zero.",
                        location=(
                            "AcceleratorNDArray.__getitem__(*slices: Slice)"
                        ),
                    )
                )

            var start, stop, increment = s.indices(new_layout.shape_at(axis))
            var count = 0
            if increment > 0 and start < stop:
                count = 1 + (stop - start - 1) // increment
            elif increment < 0 and start > stop:
                count = 1 + (start - stop - 1) // (-increment)
            new_layout = new_layout.slice(axis, start, count, increment)

        return self._make_view(new_layout^)

    def __setitem__(mut self, index: Item, value: Scalar[Self.dtype]) raises:
        if index.__len__() != self.ndim():
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Expected {} indices in Item but got {}."
                    ).format(self.ndim(), index.__len__()),
                    location=(
                        "AcceleratorNDArray.__setitem__(index: Item, value)"
                    ),
                )
            )
        var coords = List[Int](capacity=self.ndim())
        for i in range(self.ndim()):
            coords.append(index[i])

        comptime if Self.device.type == "cpu":
            var normalized = Item(ndim=self.ndim())
            for i in range(self.ndim()):
                var extent = self._layout.shape_at(i)
                var n = self.normalize(coords[i], extent)
                if n < 0 or n >= extent:
                    raise Error(
                        NumojoError(
                            category="index",
                            message=String(
                                "Index {} out of range for axis {} with"
                                " size {}."
                            ).format(coords[i], i, extent),
                            location=(
                                "AcceleratorNDArray.__setitem__(index: Item,"
                                " value)"
                            ),
                        )
                    )
                normalized[i] = n
            var off = self._coordinates_offset(normalized)
            self._buf[off] = value
        else:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Direct host-side itemset is not available for GPU"
                        " arrays. Call `.to_host()`, modify, then"
                        " `.to_device()`."
                    ),
                    location=(
                        "AcceleratorNDArray.__setitem__(index: Item, value)"
                    ),
                )
            )

    # ===----------------------------------------------------------------------=== #
    # Host/Device transfer
    # ===----------------------------------------------------------------------=== #

    def to_host(self) raises -> AcceleratorNDArray[Self.dtype, Device.CPU]:
        """Copy the array to a CPU-resident array.

        Returns:
            A new CPU array with the same layout and contents.

        Raises:
            NumojoError: If the copy fails.

        Examples:
            For a GPU array the device-to-host copy is synchronized before returning. The GPU path cannot run on a machine without a GPU, so the example below uses a CPU array.
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = ones[DType.float32, Device.CPU](2)
                var h = a.to_host()
                print(h.shape().__str__(), h.item(1), h.is_cpu())
            ```
            Output:
            ```
            [2] 1.0 True
            ```
        """
        var out = AcceleratorNDArray[Self.dtype, Device.CPU](shape=self.shape())
        out._layout = self._layout.copy()
        out.flags = self.flags

        comptime if Self.device.type == "cpu":
            var src_ptr = self.unsafe_ptr()
            var dst_ptr = out.unsafe_mut_ptr()
            for i in range(self.size()):
                dst_ptr[unsafe_offset=i] = src_ptr[unsafe_offset=i]
        else:
            ref storage = self._buf.device_storage.unsafe_value()
            storage.get_buffer().enqueue_copy_to(out.unsafe_mut_ptr())
            storage.synchronize()

        return out^

    def to_device[
        target: Device
    ](self,) raises -> AcceleratorNDArray[Self.dtype, target]:
        """Copy the array to the target device.

        Parameters:
            target: The destination device.

        Returns:
            A new array on `target` with the same layout and contents.

        Raises:
            NumojoError: If the copy fails.

        Examples:
            The data is staged through a host copy. The GPU path cannot run on a machine without a GPU, so the example below uses a CPU target.
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = ones[DType.float32, Device.CPU](2)
                var b = a.to_device[Device.CPU]()
                print(b.shape().__str__(), b.item(0), b.is_cpu())
            ```
            Output:
            ```
            [2] 1.0 True
            ```
        """
        comptime if target.type == "cpu":
            var host = self.to_host()
            var out = AcceleratorNDArray[Self.dtype, target](shape=host.shape())
            out._layout = host._layout.copy()
            out.flags = host.flags
            var src_ptr = host.unsafe_ptr()
            var dst_ptr = out.unsafe_mut_ptr()
            for i in range(host.size()):
                dst_ptr[unsafe_offset=i] = src_ptr[unsafe_offset=i]
            return out^
        else:
            var host = self.to_host()
            var out = AcceleratorNDArray[Self.dtype, target](shape=host.shape())
            out._layout = host._layout.copy()
            out.flags = host.flags
            ref out_storage = out._buf.device_storage.unsafe_value()
            out_storage.get_buffer().enqueue_copy_from(host.unsafe_ptr())
            out_storage.synchronize()
            return out^

    def to[
        target: Device
    ](self,) raises -> AcceleratorNDArray[Self.dtype, target]:
        """Copy the array to the target device. Alias of `to_device`.

        Parameters:
            target: The destination device.

        Returns:
            A new array on `target` with the same layout and contents.

        Raises:
            NumojoError: If the copy fails.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
            from numojo.core.layout.ndlayout import Shape


            def main() raises:
                var a = ones[DType.float32, Device.CPU](2)
                var b = a.to[Device.CPU]()
                print(b.shape().__str__(), b.item(0))
            ```
            Output:
            ```
            [2] 1.0
            ```
        """
        return self.to_device[target]()

    # ===----------------------------------------------------------------------=== #
    # Elementwise operations
    # ===----------------------------------------------------------------------=== #

    def elementwise[
        step: def[w: Int](SIMD[Self.dtype, w]) thin -> SIMD[Self.dtype, w],
        threaded: Bool = True,
    ](self) raises -> Self:
        """Apply unary `step` elementwise, returning a new array on the same device.

        Parameters:
            step: Pure SIMD kernel `def[w: Int](SIMD[dtype, w]) -> SIMD[dtype, w]`.
            threaded: Whether to parallelize large contiguous CPU inputs.

        Returns:
            A new `AcceleratorNDArray` containing `step(x)` for each element.

        Raises:
            NumojoError: If GPU operands are not C-contiguous.
        """
        return elementwise[step=step, threaded=threaded](self)

    def elementwise[
        out_dtype: DType,
        step: def[w: Int](SIMD[Self.dtype, w]) thin -> SIMD[out_dtype, w],
        threaded: Bool = True,
    ](self) raises -> AcceleratorNDArray[out_dtype, Self.device]:
        """Apply unary `step` elementwise with a custom output dtype.

        Parameters:
            out_dtype: Output element dtype.
            step: Pure SIMD kernel `def[w: Int](SIMD[dtype, w]) -> SIMD[out_dtype, w]`.
            threaded: Whether to parallelize large contiguous CPU inputs.

        Returns:
            A new `AcceleratorNDArray[out_dtype, Self.device]`.

        Raises:
            NumojoError: If GPU operands are not C-contiguous.
        """
        return elementwise[out_dtype=out_dtype, step=step, threaded=threaded](
            self
        )

    def elementwise[
        RhsType: NDArrayLike,
        //,
        step: def[w: Int](
            SIMD[Self.dtype, w], SIMD[RhsType.ElementType, w]
        ) thin -> SIMD[Self.dtype, w],
        threaded: Bool = True,
    ](self, other: RhsType) raises -> Self:
        """Apply binary `step` elementwise across `self` and `other`.

        Parameters:
            RhsType: Right-hand `NDArrayLike` owner or view type on the same device.
            step: Pure SIMD binary kernel.
            threaded: Whether to parallelize large contiguous CPU inputs.

        Args:
            other: Right-hand operand with the same shape and device as `self`.

        Returns:
            A new `AcceleratorNDArray` containing `step(self, other)`.

        Raises:
            NumojoError: If shapes differ or GPU operands are not C-contiguous.
        """
        return elementwise[step=step, threaded=threaded](self, other)

    def elementwise[
        RhsType: NDArrayLike,
        //,
        out_dtype: DType,
        step: def[w: Int](
            SIMD[Self.dtype, w], SIMD[RhsType.ElementType, w]
        ) thin -> SIMD[out_dtype, w],
        threaded: Bool = True,
    ](self, other: RhsType) raises -> AcceleratorNDArray[
        out_dtype, Self.device
    ]:
        """Apply binary `step` elementwise with a custom output dtype.

        Parameters:
            RhsType: Right-hand `NDArrayLike` owner or view type on the same device.
            out_dtype: Output element dtype.
            step: Pure SIMD binary kernel returning `SIMD[out_dtype, w]`.
            threaded: Whether to parallelize large contiguous CPU inputs.

        Args:
            other: Right-hand operand with the same shape and device as `self`.

        Returns:
            A new `AcceleratorNDArray[out_dtype, Self.device]`.

        Raises:
            NumojoError: If shapes differ or GPU operands are not C-contiguous.
        """
        return elementwise[out_dtype=out_dtype, step=step, threaded=threaded](
            self, other
        )

    def __add__(self, other: Self) raises -> Self:
        """Elementwise addition (asynchronous on GPU)."""
        return elementwise[_add_step[Self.dtype, _]](self, other)

    def __sub__(self, other: Self) raises -> Self:
        """Elementwise subtraction (asynchronous on GPU)."""
        return elementwise[_sub_step[Self.dtype, _]](self, other)

    def __mul__(self, other: Self) raises -> Self:
        """Elementwise multiplication (asynchronous on GPU)."""
        return elementwise[_mul_step[Self.dtype, _]](self, other)

    def __truediv__(self, other: Self) raises -> Self:
        """Elementwise division (asynchronous on GPU)."""
        return elementwise[_div_step[Self.dtype, _]](self, other)

    def sum(self) raises -> Scalar[Self.dtype]:
        """Sum all elements of the array.

        Returns:
            The sum of all elements.

        Raises:
            NumojoError: If the array is a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange

            def main() raises:
                var a = arange[DType.float32, Device.CPU](5.0)
                print(a.sum())
            ```
            Output:
            ```
            10.0
            ```
        """
        return kernels.reduce_all["sum"](self)

    def sum(self, axis: Int, keepdims: Bool = False) raises -> Self:
        """Sum the array along one axis.

        Args:
            axis: The axis to reduce; negative counts from the end.
            keepdims: Whether the reduced axis survives with extent `1`.

        Returns:
            A new array with `axis` folded away (or kept at extent `1`).

        Raises:
            NumojoError: If `axis` is out of range or the array is a
                non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](6.0).reshape(
                    Shape(2, 3)
                )
                print(a.sum(1).item(0), a.sum(1).item(1))
            ```
            Output:
            ```
            3.0 12.0
            ```
        """
        var out = _axis_reduced(self, axis, keepdims)
        kernels.reduce_axis_into["sum"](self, out, axis)
        return out^

    def prod(self) raises -> Scalar[Self.dtype]:
        """Multiply all elements of the array.

        Returns:
            The product of all elements.

        Raises:
            NumojoError: If the array is a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange

            def main() raises:
                var a = arange[DType.float32, Device.CPU](1.0, 5.0)
                print(a.prod())
            ```
            Output:
            ```
            24.0
            ```
        """
        return kernels.reduce_all["prod"](self)

    def prod(self, axis: Int, keepdims: Bool = False) raises -> Self:
        """Multiply the array along one axis.

        Args:
            axis: The axis to reduce; negative counts from the end.
            keepdims: Whether the reduced axis survives with extent `1`.

        Returns:
            A new array with `axis` folded away (or kept at extent `1`).

        Raises:
            NumojoError: If `axis` is out of range or the array is a
                non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](1.0, 7.0).reshape(
                    Shape(2, 3)
                )
                print(a.prod(1).item(0), a.prod(1).item(1))
            ```
            Output:
            ```
            6.0 120.0
            ```
        """
        var out = _axis_reduced(self, axis, keepdims)
        kernels.reduce_axis_into["prod"](self, out, axis)
        return out^

    def max(self) raises -> Scalar[Self.dtype]:
        """Return the largest element of the array.

        Returns:
            The maximum element.

        Raises:
            NumojoError: If the array is empty or a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange

            def main() raises:
                var a = arange[DType.float32, Device.CPU](5.0)
                print(a.max())
            ```
            Output:
            ```
            4.0
            ```
        """
        return kernels.reduce_all["max"](self)

    def max(self, axis: Int, keepdims: Bool = False) raises -> Self:
        """Return the largest element along one axis.

        Args:
            axis: The axis to reduce; negative counts from the end.
            keepdims: Whether the reduced axis survives with extent `1`.

        Returns:
            A new array with `axis` folded away (or kept at extent `1`).

        Raises:
            NumojoError: If `axis` is out of range, the reduced axis is
                empty, or the array is a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](6.0).reshape(
                    Shape(2, 3)
                )
                print(a.max(1).item(0), a.max(1).item(1))
            ```
            Output:
            ```
            2.0 5.0
            ```
        """
        var out = _axis_reduced(self, axis, keepdims)
        kernels.reduce_axis_into["max"](self, out, axis)
        return out^

    def min(self) raises -> Scalar[Self.dtype]:
        """Return the smallest element of the array.

        Returns:
            The minimum element.

        Raises:
            NumojoError: If the array is empty or a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange

            def main() raises:
                var a = arange[DType.float32, Device.CPU](5.0)
                print(a.min())
            ```
            Output:
            ```
            0.0
            ```
        """
        return kernels.reduce_all["min"](self)

    def min(self, axis: Int, keepdims: Bool = False) raises -> Self:
        """Return the smallest element along one axis.

        Args:
            axis: The axis to reduce; negative counts from the end.
            keepdims: Whether the reduced axis survives with extent `1`.

        Returns:
            A new array with `axis` folded away (or kept at extent `1`).

        Raises:
            NumojoError: If `axis` is out of range, the reduced axis is
                empty, or the array is a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](6.0).reshape(
                    Shape(2, 3)
                )
                print(a.min(1).item(0), a.min(1).item(1))
            ```
            Output:
            ```
            0.0 3.0
            ```
        """
        var out = _axis_reduced(self, axis, keepdims)
        kernels.reduce_axis_into["min"](self, out, axis)
        return out^

    def mean(self) raises -> Scalar[Self.dtype]:
        """Return the arithmetic mean of all elements.

        Integer dtypes divide with integer division, matching
        `AcceleratorNDArray`'s dtype-preserving arithmetic elsewhere.

        Returns:
            The mean of all elements.

        Raises:
            NumojoError: If the array is empty or a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange

            def main() raises:
                var a = arange[DType.float32, Device.CPU](5.0)
                print(a.mean())
            ```
            Output:
            ```
            2.0
            ```
        """
        var n = self.size()
        if n == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="mean of an empty array is undefined.",
                    location="AcceleratorNDArray.mean",
                )
            )
        return kernels.reduce_all["sum"](self) / Scalar[Self.dtype](n)

    def mean(self, axis: Int, keepdims: Bool = False) raises -> Self:
        """Return the arithmetic mean of the array along one axis.

        Integer dtypes divide with integer division, matching
        `AcceleratorNDArray`'s dtype-preserving arithmetic elsewhere.

        Args:
            axis: The axis to reduce; negative counts from the end.
            keepdims: Whether the reduced axis survives with extent `1`.

        Returns:
            A new array with `axis` folded away (or kept at extent `1`).

        Raises:
            NumojoError: If `axis` is out of range, the reduced axis is
                empty, or the array is a non-contiguous GPU array.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](6.0).reshape(
                    Shape(2, 3)
                )
                print(a.mean(1).item(0), a.mean(1).item(1))
            ```
            Output:
            ```
            1.0 4.0
            ```
        """
        var ndim = self.ndim()
        var norm_axis = axis + ndim if axis < 0 else axis
        if norm_axis < 0 or norm_axis >= ndim:
            raise Error(
                NumojoError(
                    category="index",
                    message=String(
                        "Axis {} is out of range for a {}-D array."
                    ).format(axis, ndim),
                    location="AcceleratorNDArray.mean",
                )
            )
        var axis_len = self.shape()[norm_axis]
        if axis_len == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="mean of an empty axis is undefined.",
                    location="AcceleratorNDArray.mean",
                )
            )

        var out = _axis_reduced(self, axis, keepdims)
        kernels.reduce_axis_into["sum"](self, out, axis)
        _divide_in_place(out, Scalar[Self.dtype](axis_len))
        return out^

    def __matmul__(self, other: Self) raises -> Self:
        """Matrix-multiply `self` with `other` (asynchronous on GPU).

        Raises:
            NumojoError: Anything `matmul_into` raises.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](4.0).reshape(
                    Shape(2, 2)
                )
                var b = a @ a
                print(b.item(0, 0), b.item(0, 1))
            ```
            Output:
            ```
            2.0 3.0
            ```
        """
        return matmul(self, other)

    def matmul(self, other: Self) raises -> Self:
        """Matrix-multiply `self` with `other`. Alias of `__matmul__`.

        Args:
            other: Right-hand operand.

        Returns:
            `self @ other`, allocated from NumPy's `matmul` shape rules.

        Raises:
            NumojoError: Anything `matmul_into` raises.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device
            from numojo.core.accelerator_ndarray import arange
            from numojo.core.layout.ndlayout import Shape

            def main() raises:
                var a = arange[DType.float32, Device.CPU](4.0).reshape(
                    Shape(2, 2)
                )
                var b = a.matmul(a)
                print(b.item(0, 0), b.item(0, 1))
            ```
            Output:
            ```
            2.0 3.0
            ```
        """
        return matmul(self, other)

    def __neg__(self) raises -> Self:
        """Elementwise negation (asynchronous on GPU)."""
        return elementwise[_neg_step[Self.dtype, _]](self)


# ===----------------------------------------------------------------------=== #
# Elementwise free functions and operator steps
# ===----------------------------------------------------------------------=== #


@always_inline
def _neg_step[dtype: DType, w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return -x


@always_inline
def _add_step[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a + b


@always_inline
def _sub_step[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a - b


@always_inline
def _mul_step[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a * b


@always_inline
def _div_step[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a / b


def elementwise[
    SrcType: NDArrayLike,
    //,
    step: def[w: Int](SIMD[SrcType.ElementType, w]) thin -> SIMD[
        SrcType.ElementType, w
    ],
    threaded: Bool = True,
](x: SrcType) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Apply unary `step` elementwise to `x`, allocating a new array.

    Works on both `AcceleratorNDArray` owners and `AcceleratorNDArrayView`
    views on CPU or GPU. GPU launches are asynchronous and stream-ordered.

    Parameters:
        SrcType: Input `NDArrayLike` owner or view type.
        step: Pure SIMD kernel `def[w: Int](SIMD[dtype, w]) -> SIMD[dtype, w]`.
        threaded: Whether to parallelize large contiguous CPU inputs.

    Args:
        x: Input array or view.

    Returns:
        A newly allocated C-contiguous `AcceleratorNDArray` on `x`'s device.

    Raises:
        NumojoError: If GPU input is not C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import elementwise, full
        from numojo.core.layout.ndlayout import Shape

        def square[w: Int](v: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
            return v * v

        def main() raises:
            var x = full[DType.float32, Device.CPU](Shape([4]), 3.0)
            var y = elementwise[square](x)
            print(y.item(0))
        ```
    """
    return elementwise[
        out_dtype=SrcType.ElementType, step=step, threaded=threaded
    ](x)


def elementwise[
    SrcType: NDArrayLike,
    //,
    out_dtype: DType,
    step: def[w: Int](SIMD[SrcType.ElementType, w]) thin -> SIMD[out_dtype, w],
    threaded: Bool = True,
](x: SrcType) raises -> AcceleratorNDArray[out_dtype, SrcType.DeviceType]:
    """Apply unary `step` elementwise to `x`, allocating an `out_dtype` array.

    Parameters:
        SrcType: Input `NDArrayLike` owner or view type.
        out_dtype: Output element dtype.
        step: Pure SIMD kernel `def[w: Int](SIMD[in_dtype, w]) -> SIMD[out_dtype, w]`.
        threaded: Whether to parallelize large contiguous CPU inputs.

    Args:
        x: Input array or view.

    Returns:
        A newly allocated `AcceleratorNDArray[out_dtype, SrcType.DeviceType]`.

    Raises:
        NumojoError: If GPU input is not C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import elementwise, full
        from numojo.core.layout.ndlayout import Shape

        def is_pos[w: Int](v: SIMD[DType.float32, w]) -> SIMD[DType.bool, w]:
            return v.gt(0.0)

        def main() raises:
            var x = full[DType.float32, Device.CPU](Shape([4]), 1.0)
            var mask = elementwise[DType.bool, is_pos](x)
            print(mask.item(0))
        ```
    """
    var out = AcceleratorNDArray[out_dtype, SrcType.DeviceType](shape=x.shape())
    elementwise_into[step=step, threaded=threaded](x, out)
    return out^


def elementwise[
    LhsType: NDArrayLike,
    RhsType: NDArrayLike,
    //,
    step: def[w: Int](
        SIMD[LhsType.ElementType, w], SIMD[RhsType.ElementType, w]
    ) thin -> SIMD[LhsType.ElementType, w],
    threaded: Bool = True,
](lhs: LhsType, rhs: RhsType) raises -> AcceleratorNDArray[
    LhsType.ElementType, LhsType.DeviceType
]:
    """Apply binary `step` elementwise to `lhs` and `rhs`, allocating a new array.

    Parameters:
        LhsType: Left-hand `NDArrayLike` owner or view type.
        RhsType: Right-hand `NDArrayLike` owner or view type on the same device.
        step: Pure SIMD binary kernel returning `SIMD[LhsType.ElementType, w]`.
        threaded: Whether to parallelize large contiguous CPU inputs.

    Args:
        lhs: First input array or view.
        rhs: Second input array or view with the same shape and device.

    Returns:
        A newly allocated `AcceleratorNDArray` on `lhs`'s device.

    Raises:
        NumojoError: If shapes differ or GPU operands are not C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import elementwise, full
        from numojo.core.layout.ndlayout import Shape

        def fma_add[
            w: Int
        ](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[
            DType.float32, w
        ]:
            return a * b + 1.0

        def main() raises:
            var a = full[DType.float32, Device.CPU](Shape([4]), 2.0)
            var b = full[DType.float32, Device.CPU](Shape([4]), 3.0)
            var y = elementwise[fma_add](a, b)
            print(y.item(0))
        ```
    """
    return elementwise[
        out_dtype=LhsType.ElementType, step=step, threaded=threaded
    ](lhs, rhs)


def elementwise[
    LhsType: NDArrayLike,
    RhsType: NDArrayLike,
    //,
    out_dtype: DType,
    step: def[w: Int](
        SIMD[LhsType.ElementType, w], SIMD[RhsType.ElementType, w]
    ) thin -> SIMD[out_dtype, w],
    threaded: Bool = True,
](lhs: LhsType, rhs: RhsType) raises -> AcceleratorNDArray[
    out_dtype, LhsType.DeviceType
]:
    """Apply binary `step` elementwise to `lhs` and `rhs` with a custom output dtype.

    Parameters:
        LhsType: Left-hand `NDArrayLike` owner or view type.
        RhsType: Right-hand `NDArrayLike` owner or view type on the same device.
        out_dtype: Output element dtype.
        step: Pure SIMD binary kernel returning `SIMD[out_dtype, w]`.
        threaded: Whether to parallelize large contiguous CPU inputs.

    Args:
        lhs: First input array or view.
        rhs: Second input array or view with the same shape and device.

    Returns:
        A newly allocated `AcceleratorNDArray[out_dtype, LhsType.DeviceType]`.

    Raises:
        NumojoError: If shapes differ or GPU operands are not C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import elementwise, full
        from numojo.core.layout.ndlayout import Shape

        def gt[
            w: Int
        ](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[
            DType.bool, w
        ]:
            return a.gt(b)

        def main() raises:
            var a = full[DType.float32, Device.CPU](Shape([4]), 5.0)
            var b = full[DType.float32, Device.CPU](Shape([4]), 2.0)
            var mask = elementwise[DType.bool, gt](a, b)
            print(mask.item(0))
        ```
    """
    var out = AcceleratorNDArray[out_dtype, LhsType.DeviceType](
        shape=lhs.shape()
    )
    elementwise_into[step=step, threaded=threaded](lhs, rhs, out)
    return out^


# ===----------------------------------------------------------------------=== #
# Reductions
# ===----------------------------------------------------------------------=== #


def _axis_reduced[
    SrcType: NDArrayLike
](src: SrcType, axis: Int, keepdims: Bool) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Allocate the output of an axis reduction: `src`'s shape with `axis`
    removed, or kept at extent `1` under `keepdims`. Out-of-range `axis`
    (including a 0-D `src`) is passed through unresolved; the subsequent
    `reduce_axis_into` call raises with a clearer message than this
    allocation step could."""
    var ndim = src.ndim()
    var norm_axis = axis + ndim if axis < 0 else axis
    var shape = src.shape()
    var dims = List[Int]()
    for a in range(ndim):
        if a == norm_axis:
            if keepdims:
                dims.append(1)
        else:
            dims.append(shape[a])
    return AcceleratorNDArray[SrcType.ElementType, SrcType.DeviceType](
        shape=Shape(dims)
    )


def _divide_scalar_gpu_kernel[
    dtype: DType
](
    ptr: Pointer[Scalar[dtype], MutAnyOrigin],
    divisor: Scalar[dtype],
    size: Int64,
):
    """GPU kernel body: divide one element of `ptr` by `divisor` in place.
    Not meant to be called directly; `_divide_in_place` dispatches it."""
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        var idx = Int(i)
        ptr.unsafe_store(idx, ptr.unsafe_load[width=1](idx) / divisor)


def _divide_in_place[
    DstType: NDArrayLike
](mut arr: DstType, divisor: Scalar[DstType.ElementType]) raises:
    """Divide every element of `arr` by the runtime scalar `divisor`, in
    place (asynchronous on GPU). Backs `mean`'s axis division: dividing by
    a per-call axis length rules out a `thin` (non-capturing) elementwise
    step, so this takes the divisor as an ordinary kernel argument instead.
    """
    comptime dtype = DstType.ElementType
    var n = arr.size()
    if n == 0:
        return

    var ptr = arr.unsafe_mut_ptr()
    comptime if DstType.DeviceType.type == "cpu":
        for i in range(n):
            ptr.unsafe_store[width=1](
                i, ptr.unsafe_load[width=1](i) / divisor
            )
    else:
        comptime assert DstType.DeviceType.type == "gpu"
        var context = shared_device_context[DstType.DeviceType]()
        var grid_dim: Int
        var block_dim_size: Int
        grid_dim, block_dim_size = kernels.launch_config(n)
        context.enqueue_function[_divide_scalar_gpu_kernel[dtype]](
            ptr.unsafe_origin_cast[MutAnyOrigin](),
            divisor,
            Int64(n),
            grid_dim=grid_dim,
            block_dim=block_dim_size,
        )


def sum[
    SrcType: NDArrayLike
](x: SrcType) raises -> Scalar[SrcType.ElementType]:
    """Sum all elements of `x`. Free-function form of `AcceleratorNDArray.sum`,
    also usable directly on an `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.

    Returns:
        The sum of all elements of `x`.

    Raises:
        NumojoError: If `x` is a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, sum

        def main() raises:
            var a = arange[DType.float32, Device.CPU](5.0)
            print(sum(a))
        ```
        Output:
        ```
        10.0
        ```
    """
    return kernels.reduce_all["sum"](x)


def sum[
    SrcType: NDArrayLike
](x: SrcType, axis: Int, keepdims: Bool = False) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Sum `x` along one axis. Free-function form of `AcceleratorNDArray.sum`,
    also usable directly on an `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.
        axis: Axis to reduce along; negative values count from the end.
        keepdims: Whether to keep the reduced axis at extent `1` instead
            of removing it.

    Returns:
        A new `AcceleratorNDArray` with `axis` reduced.

    Raises:
        NumojoError: If `axis` is out of range or `x` is a non-contiguous
            GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, sum
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](6.0).reshape(
                Shape(2, 3)
            )
            var out = sum(a, 1)
            print(out.item(0), out.item(1))
        ```
        Output:
        ```
        3.0 12.0
        ```
    """
    var out = _axis_reduced(x, axis, keepdims)
    kernels.reduce_axis_into["sum"](x, out, axis)
    return out^


def prod[
    SrcType: NDArrayLike
](x: SrcType) raises -> Scalar[SrcType.ElementType]:
    """Multiply all elements of `x`. Free-function form of
    `AcceleratorNDArray.prod`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.

    Returns:
        The product of all elements of `x`.

    Raises:
        NumojoError: If `x` is a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, prod

        def main() raises:
            var a = arange[DType.float32, Device.CPU](1.0, 5.0)
            print(prod(a))
        ```
        Output:
        ```
        24.0
        ```
    """
    return kernels.reduce_all["prod"](x)


def prod[
    SrcType: NDArrayLike
](x: SrcType, axis: Int, keepdims: Bool = False) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Multiply `x` along one axis. Free-function form of
    `AcceleratorNDArray.prod`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.
        axis: Axis to reduce along; negative values count from the end.
        keepdims: Whether to keep the reduced axis at extent `1` instead
            of removing it.

    Returns:
        A new `AcceleratorNDArray` with `axis` reduced.

    Raises:
        NumojoError: If `axis` is out of range or `x` is a non-contiguous
            GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, prod
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](1.0, 7.0).reshape(
                Shape(2, 3)
            )
            var out = prod(a, 1)
            print(out.item(0), out.item(1))
        ```
        Output:
        ```
        6.0 120.0
        ```
    """
    var out = _axis_reduced(x, axis, keepdims)
    kernels.reduce_axis_into["prod"](x, out, axis)
    return out^


def max[
    SrcType: NDArrayLike
](x: SrcType) raises -> Scalar[SrcType.ElementType]:
    """Return the largest element of `x`. Free-function form of
    `AcceleratorNDArray.max`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.

    Returns:
        The largest element of `x`.

    Raises:
        NumojoError: If `x` is empty or a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, max

        def main() raises:
            var a = arange[DType.float32, Device.CPU](5.0)
            print(max(a))
        ```
        Output:
        ```
        4.0
        ```
    """
    return kernels.reduce_all["max"](x)


def max[
    SrcType: NDArrayLike
](x: SrcType, axis: Int, keepdims: Bool = False) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Return the largest element of `x` along one axis. Free-function form
    of `AcceleratorNDArray.max`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.
        axis: Axis to reduce along; negative values count from the end.
        keepdims: Whether to keep the reduced axis at extent `1` instead
            of removing it.

    Returns:
        A new `AcceleratorNDArray` with `axis` reduced.

    Raises:
        NumojoError: If `axis` is out of range, the reduced axis is empty,
            or `x` is a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, max
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](6.0).reshape(
                Shape(2, 3)
            )
            var out = max(a, 1)
            print(out.item(0), out.item(1))
        ```
        Output:
        ```
        2.0 5.0
        ```
    """
    var out = _axis_reduced(x, axis, keepdims)
    kernels.reduce_axis_into["max"](x, out, axis)
    return out^


def min[
    SrcType: NDArrayLike
](x: SrcType) raises -> Scalar[SrcType.ElementType]:
    """Return the smallest element of `x`. Free-function form of
    `AcceleratorNDArray.min`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.

    Returns:
        The smallest element of `x`.

    Raises:
        NumojoError: If `x` is empty or a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, min

        def main() raises:
            var a = arange[DType.float32, Device.CPU](5.0)
            print(min(a))
        ```
        Output:
        ```
        0.0
        ```
    """
    return kernels.reduce_all["min"](x)


def min[
    SrcType: NDArrayLike
](x: SrcType, axis: Int, keepdims: Bool = False) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Return the smallest element of `x` along one axis. Free-function form
    of `AcceleratorNDArray.min`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.
        axis: Axis to reduce along; negative values count from the end.
        keepdims: Whether to keep the reduced axis at extent `1` instead
            of removing it.

    Returns:
        A new `AcceleratorNDArray` with `axis` reduced.

    Raises:
        NumojoError: If `axis` is out of range, the reduced axis is empty,
            or `x` is a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, min
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](6.0).reshape(
                Shape(2, 3)
            )
            var out = min(a, 1)
            print(out.item(0), out.item(1))
        ```
        Output:
        ```
        0.0 3.0
        ```
    """
    var out = _axis_reduced(x, axis, keepdims)
    kernels.reduce_axis_into["min"](x, out, axis)
    return out^


def mean[
    SrcType: NDArrayLike
](x: SrcType) raises -> Scalar[SrcType.ElementType]:
    """Return the arithmetic mean of all elements of `x`. Free-function form
    of `AcceleratorNDArray.mean`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.

    Returns:
        The arithmetic mean of all elements of `x`.

    Raises:
        NumojoError: If `x` is empty or a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, mean

        def main() raises:
            var a = arange[DType.float32, Device.CPU](5.0)
            print(mean(a))
        ```
        Output:
        ```
        2.0
        ```
    """
    var n = x.size()
    if n == 0:
        raise Error(
            NumojoError(
                category="value",
                message="mean of an empty array is undefined.",
                location="mean(x)",
            )
        )
    return kernels.reduce_all["sum"](x) / Scalar[SrcType.ElementType](n)


def mean[
    SrcType: NDArrayLike
](x: SrcType, axis: Int, keepdims: Bool = False) raises -> AcceleratorNDArray[
    SrcType.ElementType, SrcType.DeviceType
]:
    """Return the arithmetic mean of `x` along one axis. Free-function form
    of `AcceleratorNDArray.mean`, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        SrcType: `NDArrayLike` owner or view type.

    Args:
        x: Array or view to reduce.
        axis: Axis to reduce along; negative values count from the end.
        keepdims: Whether to keep the reduced axis at extent `1` instead
            of removing it.

    Returns:
        A new `AcceleratorNDArray` with `axis` reduced.

    Raises:
        NumojoError: If `axis` is out of range, the reduced axis is empty,
            or `x` is a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, mean
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](6.0).reshape(
                Shape(2, 3)
            )
            var out = mean(a, 1)
            print(out.item(0), out.item(1))
        ```
        Output:
        ```
        1.0 4.0
        ```
    """
    comptime dtype = SrcType.ElementType
    var ndim = x.ndim()
    var norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis {} is out of range for a {}-D array."
                ).format(axis, ndim),
                location="mean(x, axis)",
            )
        )
    var axis_len = x.shape()[norm_axis]
    if axis_len == 0:
        raise Error(
            NumojoError(
                category="value",
                message="mean of an empty axis is undefined.",
                location="mean(x, axis)",
            )
        )

    var out = _axis_reduced(x, axis, keepdims)
    kernels.reduce_axis_into["sum"](x, out, axis)
    _divide_in_place(out, Scalar[dtype](axis_len))
    return out^


# ===----------------------------------------------------------------------=== #
# Matrix multiplication
# ===----------------------------------------------------------------------=== #


def matmul[
    LhsType: NDArrayLike, RhsType: NDArrayLike
](lhs: LhsType, rhs: RhsType) raises -> AcceleratorNDArray[
    LhsType.ElementType, LhsType.DeviceType
]:
    """Compute `lhs @ rhs`, allocating the output from NumPy's `matmul`
    shape rules. Free-function form, also usable directly on an
    `AcceleratorNDArrayView`.

    Parameters:
        LhsType: Left-hand `NDArrayLike` owner or view type.
        RhsType: Right-hand `NDArrayLike` owner or view type.

    Args:
        lhs: Left-hand operand; rank 1 or more.
        rhs: Right-hand operand; rank 1 or more, sharing `lhs`'s inner
            dimension.

    Returns:
        `lhs @ rhs`, with `lhs`'s batch shape broadcast against `rhs`'s,
        and the surviving `(M, N)`, `(M,)`, `(N,)`, or scalar trailing
        shape.

    Raises:
        NumojoError: Anything `matmul_into` raises.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import arange, matmul
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](4.0).reshape(
                Shape(2, 2)
            )
            var b = matmul(a, a)
            print(b.item(0, 0), b.item(0, 1))
        ```
        Output:
        ```
        2.0 3.0
        ```
    """
    var m: Int
    var n: Int
    var lhs_is_1d: Bool
    var rhs_is_1d: Bool
    var batch_shape: List[Int]
    (m, n, _, lhs_is_1d, rhs_is_1d, _, _, batch_shape) = _matmul_shape(
        lhs, rhs, location="matmul(lhs, rhs)"
    )
    var out_dims = _matmul_out_dims(lhs_is_1d, rhs_is_1d, m, n, batch_shape)

    var out = AcceleratorNDArray[LhsType.ElementType, LhsType.DeviceType](
        shape=Shape(out_dims)
    )
    kernels.matmul_into(lhs, rhs, out)
    return out^


# ===----------------------------------------------------------------------=== #
# Creation routines
# ===----------------------------------------------------------------------=== #


def empty[
    dtype: DType = DType.float64, device: Device = Device.CPU
](shape: Shape, order: String = "C") raises -> AcceleratorNDArray[
    dtype, device
]:
    """Create an uninitialized accelerator array.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The shape of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        The contents are uninitialized; do not read them before writing.
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, empty
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = empty[DType.float32, Device.CPU](Shape(2, 3))
            print(a.shape().__str__(), a.size())
        ```
        Output:
        ```
        [2, 3] 6
        ```
    """
    return AcceleratorNDArray[dtype, device](shape=shape, order=order)


def empty[
    dtype: DType = DType.float64, device: Device = Device.CPU
](shape: List[Int], order: String = "C") raises -> AcceleratorNDArray[
    dtype, device
]:
    """Create an uninitialized accelerator array.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        The contents are uninitialized; do not read them before writing.
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, empty
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = empty[DType.float32, Device.CPU]([2, 3])
            print(a.shape().__str__(), a.size())
        ```
        Output:
        ```
        [2, 3] 6
        ```
    """
    return empty[dtype, device](Shape(shape), order=order)


def empty[
    dtype: DType = DType.float64, device: Device = Device.CPU
](*shape: Int, order: String = "C") raises -> AcceleratorNDArray[dtype, device]:
    """Create an uninitialized accelerator array.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        The contents are uninitialized; do not read them before writing.
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, empty
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = empty[DType.float32, Device.CPU](2, 3)
            print(a.shape().__str__(), a.size())
        ```
        Output:
        ```
        [2, 3] 6
        ```
    """
    var dimensions = List[Int](capacity=len(shape))
    for dimension in shape:
        dimensions.append(dimension)
    return empty[dtype, device](Shape(dimensions), order=order)


def full[
    dtype: DType = DType.float64, device: Device = Device.CPU
](
    shape: Shape,
    fill_value: Scalar[dtype],
    order: String = "C",
) raises -> AcceleratorNDArray[dtype, device]:
    """Create an accelerator array filled with a value.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The shape of the array.
        fill_value: The value to fill the array with.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, full
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = full[DType.float32, Device.CPU](Shape(2, 2), 7.0)
            print(a)
        ```
        Output:
        ```
        [[7.0000 7.0000]
        [7.0000 7.0000]]
        2D-array  Shape: [2, 2]  Strides: [2, 1]  DType: f32  order: C  own data: True  device: cpu
        ```
    """
    comptime if device.type == "cpu":
        var out = AcceleratorNDArray[dtype, device](shape=shape, order=order)
        for i in range(out.size()):
            out.itemset(i, fill_value)
        return out^
    else:
        var host = full[dtype, Device.CPU](shape, fill_value, order=order)
        return host.to[device]()


def full[
    dtype: DType = DType.float64, device: Device = Device.CPU
](
    shape: List[Int],
    fill_value: Scalar[dtype],
    order: String = "C",
) raises -> AcceleratorNDArray[dtype, device]:
    """Create an accelerator array filled with a value.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        fill_value: The value to fill the array with.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, full
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = full[DType.float32, Device.CPU]([2, 2], 7.0)
            print(a.shape().__str__(), a.item(3))
        ```
        Output:
        ```
        [2, 2] 7.0
        ```
    """
    return full[dtype, device](Shape(shape), fill_value, order=order)


def zeros[
    dtype: DType = DType.float64, device: Device = Device.CPU
](shape: Shape, order: String = "C") raises -> AcceleratorNDArray[
    dtype, device
]:
    """Create an accelerator array filled with zeros.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The shape of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = zeros[DType.float32, Device.CPU](Shape(2, 2))
            print(a)
        ```
        Output:
        ```
        [[0.0000 0.0000]
        [0.0000 0.0000]]
        2D-array  Shape: [2, 2]  Strides: [2, 1]  DType: f32  order: C  own data: True  device: cpu
        ```
    """
    return full[dtype, device](shape, Scalar[dtype](0), order=order)


def zeros[
    dtype: DType = DType.float64, device: Device = Device.CPU
](shape: List[Int], order: String = "C") raises -> AcceleratorNDArray[
    dtype, device
]:
    """Create an accelerator array filled with zeros.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = zeros[DType.float32, Device.CPU]([2, 2])
            print(a.shape().__str__(), a.sum())
        ```
        Output:
        ```
        [2, 2] 0.0
        ```
    """
    return zeros[dtype, device](Shape(shape), order=order)


def zeros[
    dtype: DType = DType.float64, device: Device = Device.CPU
](*shape: Int, order: String = "C") raises -> AcceleratorNDArray[dtype, device]:
    """Create an accelerator array filled with zeros.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = zeros[DType.float32, Device.CPU](2, 2)
            print(a.shape().__str__(), a.sum())
        ```
        Output:
        ```
        [2, 2] 0.0
        ```
    """
    var dimensions = List[Int](capacity=len(shape))
    for dimension in shape:
        dimensions.append(dimension)
    return zeros[dtype, device](Shape(dimensions), order=order)


def ones[
    dtype: DType = DType.float64, device: Device = Device.CPU
](shape: Shape, order: String = "C") raises -> AcceleratorNDArray[
    dtype, device
]:
    """Create an accelerator array filled with ones.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The shape of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = ones[DType.float32, Device.CPU](Shape(2, 2))
            print(a)
        ```
        Output:
        ```
        [[1.0000 1.0000]
        [1.0000 1.0000]]
        2D-array  Shape: [2, 2]  Strides: [2, 1]  DType: f32  order: C  own data: True  device: cpu
        ```
    """
    return full[dtype, device](shape, Scalar[dtype](1), order=order)


def ones[
    dtype: DType = DType.float64, device: Device = Device.CPU
](shape: List[Int], order: String = "C") raises -> AcceleratorNDArray[
    dtype, device
]:
    """Create an accelerator array filled with ones.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = ones[DType.float32, Device.CPU]([2, 2])
            print(a.shape().__str__(), a.sum())
        ```
        Output:
        ```
        [2, 2] 4.0
        ```
    """
    return ones[dtype, device](Shape(shape), order=order)


def ones[
    dtype: DType = DType.float64, device: Device = Device.CPU
](*shape: Int, order: String = "C") raises -> AcceleratorNDArray[dtype, device]:
    """Create an accelerator array filled with ones.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        shape: The dimension sizes of the array.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = ones[DType.float32, Device.CPU](2, 2)
            print(a.shape().__str__(), a.sum())
        ```
        Output:
        ```
        [2, 2] 4.0
        ```
    """
    var dimensions = List[Int](capacity=len(shape))
    for dimension in shape:
        dimensions.append(dimension)
    return ones[dtype, device](Shape(dimensions), order=order)


def empty_like[
    dtype: DType, device: Device
](
    a: AcceleratorNDArray[dtype, device], order: String = "C"
) raises -> AcceleratorNDArray[dtype, device]:
    """Create an uninitialized array with the shape and device of `a`.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        a: The array whose shape is reused.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        The contents are uninitialized; do not read them before writing.
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones, empty_like
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = ones[DType.float32, Device.CPU](2, 3)
            var b = empty_like(a)
            print(b.shape().__str__(), b.is_cpu())
        ```
        Output:
        ```
        [2, 3] True
        ```
    """
    return empty[dtype, device](a.shape(), order=order)


def zeros_like[
    dtype: DType, device: Device
](
    a: AcceleratorNDArray[dtype, device], order: String = "C"
) raises -> AcceleratorNDArray[dtype, device]:
    """Create a zero-filled array with the shape and device of `a`.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        a: The array whose shape is reused.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, ones, zeros_like
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = ones[DType.float32, Device.CPU](2, 3)
            var b = zeros_like(a)
            print(b.shape().__str__(), b.sum())
        ```
        Output:
        ```
        [2, 3] 0.0
        ```
    """
    return zeros[dtype, device](a.shape(), order=order)


def ones_like[
    dtype: DType, device: Device
](
    a: AcceleratorNDArray[dtype, device], order: String = "C"
) raises -> AcceleratorNDArray[dtype, device]:
    """Create a ones-filled array with the shape and device of `a`.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        a: The array whose shape is reused.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros, ones_like
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = zeros[DType.float32, Device.CPU](2, 3)
            var b = ones_like(a)
            print(b.shape().__str__(), b.sum())
        ```
        Output:
        ```
        [2, 3] 6.0
        ```
    """
    return ones[dtype, device](a.shape(), order=order)


def full_like[
    dtype: DType, device: Device
](
    a: AcceleratorNDArray[dtype, device],
    fill_value: Scalar[dtype],
    order: String = "C",
) raises -> AcceleratorNDArray[dtype, device]:
    """Create a filled array with the shape and device of `a`.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        a: The array whose shape is reused.
        fill_value: The value to fill the array with.
        order: Memory order, either `"C"` or `"F"`.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If `order` is not `"C"` or `"F"`.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, zeros, full_like
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = zeros[DType.float32, Device.CPU](2, 3)
            var b = full_like(a, 2.0)
            print(b.shape().__str__(), b.sum())
        ```
        Output:
        ```
        [2, 3] 12.0
        ```
    """
    return full[dtype, device](a.shape(), fill_value, order=order)


def arange[
    dtype: DType = DType.float64, device: Device = Device.CPU
](
    start: Scalar[dtype],
    stop: Scalar[dtype],
    step: Scalar[dtype] = Scalar[dtype](1),
) raises -> AcceleratorNDArray[dtype, device]:
    """Create an accelerator array of evenly spaced values.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        start: The first value.
        stop: The exclusive end of the range.
        step: The spacing between values.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If the array cannot be created.

    Examples:
        The length is `Int((stop - start) / step)`. A zero `step` is not checked.
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, arange
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = arange[DType.float32, Device.CPU](1.0, 10.0, 3.0)
            print(a.shape().__str__(), a.item(0), a.item(1), a.item(2))
        ```
        Output:
        ```
        [3] 1.0 4.0 7.0
        ```
    """
    var num = Int((stop - start) / step)
    comptime if device.type == "cpu":
        var out = AcceleratorNDArray[dtype, device](Shape([num]))
        for i in range(num):
            out.itemset(i, start + step * Scalar[dtype](i))
        return out^
    else:
        var host = AcceleratorNDArray[dtype, Device.CPU](Shape([num]))
        for i in range(num):
            host.itemset(i, start + step * Scalar[dtype](i))
        return host.to[device]()


def arange[
    dtype: DType = DType.float64, device: Device = Device.CPU
](stop: Scalar[dtype]) raises -> AcceleratorNDArray[dtype, device]:
    """Create an accelerator array with values from zero to `stop`.

    Parameters:
        dtype: The data type of the array elements.
        device: The device that stores the array data.

    Args:
        stop: The exclusive end of the range.

    Returns:
        A new array on `device`.

    Raises:
        NumojoError: If the array cannot be created.

    Examples:
        Equivalent to `arange(0, stop, 1)`.
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator_ndarray import AcceleratorNDArray, arange
        from numojo.core.layout.ndlayout import Shape


        def main() raises:
            var a = arange[DType.float32, Device.CPU](4.0)
            print(a)
        ```
        Output:
        ```
        [0.0000 1.0000 2.0000 3.0000]
        1D-array  Shape: [4]  Strides: [1]  DType: f32  order: C  own data: True  device: cpu
        ```
    """
    return arange[dtype, device](Scalar[dtype](0), stop, Scalar[dtype](1))

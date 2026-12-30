# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator elementwise kernels
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Elementwise Kernels (numojo.core.accelerator.kernels.elementwise).
==================================================================
Unified CPU (SIMD / threaded / strided) and GPU (asynchronous direct launch) elementwise kernel drivers for `NDArrayLike` owners and views.

Exports
-------
- `launch_config`: One-dimensional GPU launch dimensions.
- `elementwise_into`: In-place unary and binary elementwise kernel dispatch.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm.functional import vectorize
from std.sys.info import num_logical_cores, simd_width_of

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.algorithm import parallelize
from max.gpu import block_dim, block_idx, thread_idx

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator.array_like import NDArrayLike
from numojo.core.accelerator.device import Device, shared_device_context
from numojo.core.error import NumojoError
from numojo.core.layout.ndlayout import NDLayout


comptime _THREADED_FROM = 1 << 16
comptime _MIN_ELEMENTS_PER_TASK = 4096
comptime _GPU_BLOCK_SIZE = 256


# ===----------------------------------------------------------------------=== #
# Shared launch and layout helpers
# ===----------------------------------------------------------------------=== #


def launch_config(size: Int) -> Tuple[Int, Int]:
    """Compute `(grid_dim, block_dim)` for a one-thread-per-element GPU launch.

    Args:
        size: Number of elements the kernel needs to cover.

    Returns:
        A tuple of `(num_blocks, threads_per_block)`.

    Examples:
        ```mojo
        from numojo.core.accelerator.kernels.elementwise import launch_config

        def main():
            var grid_dim, block_dim = launch_config(1024)
            print(grid_dim, block_dim)
        ```
    """
    var num_blocks = (size + _GPU_BLOCK_SIZE - 1) // _GPU_BLOCK_SIZE
    return (max(1, num_blocks), _GPU_BLOCK_SIZE)


@always_inline
def _relative_flat_offset(layout: NDLayout, var index: Int) -> Int:
    """Compute physical offset relative to `layout.offset` for a C-order flat index."""
    var result = 0
    for reverse_axis in range(len(layout)):
        var axis = len(layout) - 1 - reverse_axis
        var extent = layout.unsafe_shape_at(axis)
        result += (index % extent) * layout.unsafe_stride_at(axis)
        index //= extent
    return result


@always_inline
def _num_cpu_tasks(size: Int) -> Int:
    """Choose the number of CPU worker tasks for `size` contiguous elements."""
    if size < _THREADED_FROM:
        return 1
    var max_tasks = max(1, num_logical_cores())
    var by_work = max(1, (size + _MIN_ELEMENTS_PER_TASK - 1) // _MIN_ELEMENTS_PER_TASK)
    return min(max_tasks, by_work)


# ===----------------------------------------------------------------------=== #
# GPU kernels
# ===----------------------------------------------------------------------=== #


def _elementwise_unary_gpu_kernel[
    in_dtype: DType,
    out_dtype: DType,
    step: def[w: Int](SIMD[in_dtype, w]) thin -> SIMD[out_dtype, w],
](
    in_ptr: Pointer[Scalar[in_dtype], ImmAnyOrigin],
    out_ptr: Pointer[Scalar[out_dtype], MutAnyOrigin],
    size: Int64,
):
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        var idx = Int(i)
        var v = in_ptr.unsafe_load[width=1](idx)
        out_ptr.unsafe_store(idx, step[1](v))


def _elementwise_binary_gpu_kernel[
    lhs_dtype: DType,
    rhs_dtype: DType,
    out_dtype: DType,
    step: def[w: Int](
        SIMD[lhs_dtype, w], SIMD[rhs_dtype, w]
    ) thin -> SIMD[out_dtype, w],
](
    lhs_ptr: Pointer[Scalar[lhs_dtype], ImmAnyOrigin],
    rhs_ptr: Pointer[Scalar[rhs_dtype], ImmAnyOrigin],
    out_ptr: Pointer[Scalar[out_dtype], MutAnyOrigin],
    size: Int64,
):
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        var idx = Int(i)
        var a = lhs_ptr.unsafe_load[width=1](idx)
        var b = rhs_ptr.unsafe_load[width=1](idx)
        out_ptr.unsafe_store(idx, step[1](a, b))


# ===----------------------------------------------------------------------=== #
# Public in-place elementwise dispatch
# ===----------------------------------------------------------------------=== #


def elementwise_into[
    SrcType: NDArrayLike,
    DstType: NDArrayLike,
    //,
    step: def[w: Int](SIMD[SrcType.ElementType, w]) thin -> SIMD[
        DstType.ElementType, w
    ],
    threaded: Bool = True,
](
    x: SrcType,
    mut out: DstType,
) raises:
    """Apply unary `step` elementwise from `x` into `out` on CPU or GPU.

    Dispatches at compile time on `SrcType.DeviceType`:

    - **CPU (C-contiguous):** SIMD `vectorize` (serial below 65,536 elements,
      threaded via `parallelize` at or above 65,536 when `threaded=True`).
    - **CPU (non-contiguous):** Strided traversal via `NDLayout`.
    - **GPU (C-contiguous):** Asynchronous direct kernel launch on the shared
      device context; does not call `synchronize()`.

    Parameters:
        SrcType: Input `NDArrayLike` owner or view type.
        DstType: Writable destination `NDArrayLike` owner or view type.
        step: Pure SIMD kernel `def[w: Int](SIMD[in_dtype, w]) -> SIMD[out_dtype, w]`.
        threaded: Whether to parallelize large contiguous CPU inputs.

    Args:
        x: Input array or view.
        out: Writable output array or view with the same shape and device as `x`.

    Raises:
        NumojoError: If shapes do not match, or if GPU operands are not
            C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator.kernels.elementwise import elementwise_into
        from numojo.core.accelerator_ndarray import full, zeros
        from numojo.core.layout.ndlayout import Shape

        def double[w: Int](v: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
            return v + v

        def main() raises:
            var x = full[DType.float32, Device.CPU](Shape([4]), 3.0)
            var out = zeros[DType.float32, Device.CPU](Shape([4]))
            elementwise_into[double](x, out)
            print(out.item(0))
        ```
    """
    comptime assert (
        DstType.Writable
    ), "elementwise_into requires a writable destination"
    comptime assert (
        SrcType.DeviceType == DstType.DeviceType
    ), "elementwise_into requires input and output to be on the same device"

    var x_layout = x.layout()
    var out_layout = out.layout()
    if not x_layout.has_same_shape(out_layout):
        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "Shapes {} and {} do not match for elementwise_into."
                ).format(
                    x_layout.shape().__str__(),
                    out_layout.shape().__str__(),
                ),
                location="elementwise_into(x, out)",
            )
        )

    var n = x.size()
    if n == 0:
        return

    var in_ptr = x.unsafe_ptr()
    var out_ptr = out.unsafe_mut_ptr()

    comptime if SrcType.DeviceType.type == "cpu":
        if x.is_c_contiguous() and out.is_c_contiguous():
            comptime simd_w = min(
                simd_width_of[SrcType.ElementType](),
                simd_width_of[DstType.ElementType](),
            )
            comptime if threaded:
                var num_tasks = _num_cpu_tasks(n)
                if num_tasks > 1:
                    var raw_chunk = (n + num_tasks - 1) // num_tasks
                    var chunk_size = (
                        (raw_chunk + simd_w - 1) // simd_w
                    ) * simd_w

                    def worker(tid: Int) {chunk_size, n, in_ptr, out_ptr}:
                        var start = tid * chunk_size
                        var end = min(start + chunk_size, n)
                        if end <= start:
                            return
                        var count = end - start

                        @always_inline
                        def body[
                            w: Int
                        ](offset: Int) {start, in_ptr, out_ptr}:
                            var idx = start + offset
                            var v = in_ptr.unsafe_load[width=w](idx)
                            out_ptr.unsafe_store(idx, step[w](v))

                        vectorize[simd_w](count, body)

                    parallelize(worker, num_tasks)
                    return

            @always_inline
            def serial_body[w: Int](i: Int) {in_ptr, out_ptr}:
                var v = in_ptr.unsafe_load[width=w](i)
                out_ptr.unsafe_store(i, step[w](v))

            vectorize[simd_w](n, serial_body)
        else:
            for i in range(n):
                var in_off = _relative_flat_offset(x_layout, i)
                var out_off = _relative_flat_offset(out_layout, i)
                var v = in_ptr.unsafe_load[width=1](in_off)
                out_ptr.unsafe_store(out_off, step[1](v))
    else:
        comptime assert SrcType.DeviceType.type == "gpu"
        if not x.is_c_contiguous() or not out.is_c_contiguous():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "GPU elementwise_into currently requires C-contiguous"
                        " input and output arrays."
                    ),
                    location="elementwise_into(x, out)",
                )
            )

        var context = shared_device_context[SrcType.DeviceType]()
        var grid_dim: Int
        var block_dim_size: Int
        grid_dim, block_dim_size = launch_config(n)
        context.enqueue_function[
            _elementwise_unary_gpu_kernel[
                SrcType.ElementType, DstType.ElementType, step
            ]
        ](
            in_ptr.unsafe_origin_cast[ImmAnyOrigin](),
            out_ptr.unsafe_origin_cast[MutAnyOrigin](),
            Int64(n),
            grid_dim=grid_dim,
            block_dim=block_dim_size,
        )


def elementwise_into[
    LhsType: NDArrayLike,
    RhsType: NDArrayLike,
    DstType: NDArrayLike,
    //,
    step: def[w: Int](
        SIMD[LhsType.ElementType, w], SIMD[RhsType.ElementType, w]
    ) thin -> SIMD[DstType.ElementType, w],
    threaded: Bool = True,
](
    lhs: LhsType,
    rhs: RhsType,
    mut out: DstType,
) raises:
    """Apply binary `step` elementwise from `lhs` and `rhs` into `out`.

    Dispatches at compile time on `LhsType.DeviceType`:

    - **CPU (C-contiguous):** SIMD `vectorize` (serial below 65,536 elements,
      threaded via `parallelize` at or above 65,536 when `threaded=True`).
    - **CPU (non-contiguous):** Strided traversal via `NDLayout`.
    - **GPU (C-contiguous):** Asynchronous direct kernel launch on the shared
      device context; does not call `synchronize()`.

    Parameters:
        LhsType: Left-hand `NDArrayLike` owner or view type.
        RhsType: Right-hand `NDArrayLike` owner or view type.
        DstType: Writable destination `NDArrayLike` owner or view type.
        step: Pure SIMD kernel
            `def[w: Int](SIMD[lhs_dtype, w], SIMD[rhs_dtype, w]) -> SIMD[out_dtype, w]`.
        threaded: Whether to parallelize large contiguous CPU inputs.

    Args:
        lhs: First input array or view.
        rhs: Second input array or view with the same shape and device as `lhs`.
        out: Writable output array or view with the same shape and device.

    Raises:
        NumojoError: If shapes do not match, or if GPU operands are not
            C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator.kernels.elementwise import elementwise_into
        from numojo.core.accelerator_ndarray import full, zeros
        from numojo.core.layout.ndlayout import Shape

        def add_scaled[
            w: Int
        ](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[
            DType.float32, w
        ]:
            return a + 2.0 * b

        def main() raises:
            var a = full[DType.float32, Device.CPU](Shape([4]), 1.0)
            var b = full[DType.float32, Device.CPU](Shape([4]), 3.0)
            var out = zeros[DType.float32, Device.CPU](Shape([4]))
            elementwise_into[add_scaled](a, b, out)
            print(out.item(0))
        ```
    """
    comptime assert (
        DstType.Writable
    ), "elementwise_into requires a writable destination"
    comptime assert (
        LhsType.DeviceType == RhsType.DeviceType
        and LhsType.DeviceType == DstType.DeviceType
    ), "elementwise_into requires all operands to be on the same device"

    var lhs_layout = lhs.layout()
    var rhs_layout = rhs.layout()
    var out_layout = out.layout()
    if not lhs_layout.has_same_shape(rhs_layout):
        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "Shapes {} and {} do not match for elementwise_into."
                ).format(
                    lhs_layout.shape().__str__(),
                    rhs_layout.shape().__str__(),
                ),
                location="elementwise_into(lhs, rhs, out)",
            )
        )
    if not lhs_layout.has_same_shape(out_layout):
        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "Output shape {} does not match input shape {} for"
                    " elementwise_into."
                ).format(
                    out_layout.shape().__str__(),
                    lhs_layout.shape().__str__(),
                ),
                location="elementwise_into(lhs, rhs, out)",
            )
        )

    var n = lhs.size()
    if n == 0:
        return

    var lhs_ptr = lhs.unsafe_ptr()
    var rhs_ptr = rhs.unsafe_ptr()
    var out_ptr = out.unsafe_mut_ptr()

    comptime if LhsType.DeviceType.type == "cpu":
        if (
            lhs.is_c_contiguous()
            and rhs.is_c_contiguous()
            and out.is_c_contiguous()
        ):
            comptime simd_w = min(
                min(
                    simd_width_of[LhsType.ElementType](),
                    simd_width_of[RhsType.ElementType](),
                ),
                simd_width_of[DstType.ElementType](),
            )
            comptime if threaded:
                var num_tasks = _num_cpu_tasks(n)
                if num_tasks > 1:
                    var raw_chunk = (n + num_tasks - 1) // num_tasks
                    var chunk_size = (
                        (raw_chunk + simd_w - 1) // simd_w
                    ) * simd_w

                    def worker(
                        tid: Int
                    ) {chunk_size, n, lhs_ptr, rhs_ptr, out_ptr}:
                        var start = tid * chunk_size
                        var end = min(start + chunk_size, n)
                        if end <= start:
                            return
                        var count = end - start

                        @always_inline
                        def body[
                            w: Int
                        ](offset: Int) {start, lhs_ptr, rhs_ptr, out_ptr}:
                            var idx = start + offset
                            var a = lhs_ptr.unsafe_load[width=w](idx)
                            var b = rhs_ptr.unsafe_load[width=w](idx)
                            out_ptr.unsafe_store(idx, step[w](a, b))

                        vectorize[simd_w](count, body)

                    parallelize(worker, num_tasks)
                    return

            @always_inline
            def serial_body[w: Int](i: Int) {lhs_ptr, rhs_ptr, out_ptr}:
                var a = lhs_ptr.unsafe_load[width=w](i)
                var b = rhs_ptr.unsafe_load[width=w](i)
                out_ptr.unsafe_store(i, step[w](a, b))

            vectorize[simd_w](n, serial_body)
        else:
            for i in range(n):
                var lhs_off = _relative_flat_offset(lhs_layout, i)
                var rhs_off = _relative_flat_offset(rhs_layout, i)
                var out_off = _relative_flat_offset(out_layout, i)
                var a = lhs_ptr.unsafe_load[width=1](lhs_off)
                var b = rhs_ptr.unsafe_load[width=1](rhs_off)
                out_ptr.unsafe_store(out_off, step[1](a, b))
    else:
        comptime assert LhsType.DeviceType.type == "gpu"
        if (
            not lhs.is_c_contiguous()
            or not rhs.is_c_contiguous()
            or not out.is_c_contiguous()
        ):
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "GPU elementwise_into currently requires C-contiguous"
                        " input and output arrays."
                    ),
                    location="elementwise_into(lhs, rhs, out)",
                )
            )

        var context = shared_device_context[LhsType.DeviceType]()
        var grid_dim: Int
        var block_dim_size: Int
        grid_dim, block_dim_size = launch_config(n)
        context.enqueue_function[
            _elementwise_binary_gpu_kernel[
                LhsType.ElementType,
                RhsType.ElementType,
                DstType.ElementType,
                step,
            ]
        ](
            lhs_ptr.unsafe_origin_cast[ImmAnyOrigin](),
            rhs_ptr.unsafe_origin_cast[ImmAnyOrigin](),
            out_ptr.unsafe_origin_cast[MutAnyOrigin](),
            Int64(n),
            grid_dim=grid_dim,
            block_dim=block_dim_size,
        )

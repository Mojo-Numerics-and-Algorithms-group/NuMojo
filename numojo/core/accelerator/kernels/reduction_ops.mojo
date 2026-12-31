# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator reduction kernels
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Reduction Ops Kernels (numojo.core.accelerator.kernels.reduction_ops).
======================================================================
Unified CPU/GPU full-array and axis reduction kernels for `NDArrayLike`
owners and views, built on MAX's `algorithm.rowwise` scaffolder.

Exports
-------
- `reduce_all`: Full-array reduction to a scalar under a named monoid.
- `reduce_axis_into`: In-place single-axis reduction under a named monoid.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.algorithm.functional import vectorize
from std.memory.alloc import unsafe_alloc
from std.sys.info import CompilationTarget, num_logical_cores, simd_width_of
from std.utils import IndexList

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from algorithm import rowwise
from builtin_kernels.monoids import (
    ReduceMax,
    ReduceMin,
    ReduceProduct,
    ReduceSum,
)
from layout import Coord
from max.algorithm import parallelize
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext, get_gpu_target

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator.array_like import NDArrayLike
from numojo.core.accelerator.device import shared_device_context
from numojo.core.error import NumojoError

# ===----------------------------------------------------------------------=== #
# Local
# ===----------------------------------------------------------------------=== #
from .elementwise import _relative_flat_offset, launch_config


comptime _GPU_TWO_PASS_MIN = 65536
"""Minimum element count for `reduce_all`'s two-pass chunked GPU reduction;
below this, a single `rowwise.launch` pass is cheaper than the extra
partials buffer and second pass."""
comptime _GPU_CHUNKS = 2048
"""Number of partial-reduction chunks `reduce_all`'s two-pass GPU path
splits the input into, so all GPU cores stay saturated."""
comptime _CPU_PARALLEL_MIN = 65536
"""Minimum total element count for `_cpu_reduce_non_last_axis` to
parallelize across cores instead of running single-threaded."""
comptime _CPU_INNER_TILE = 2048
"""Inner-axis tile width `_cpu_reduce_non_last_axis` sweeps per row, sized
to stay L1-cache-resident."""


@always_inline
def _pick_width[
    dtype: DType, monoid: StaticString, target: CompilationTarget
]() -> Int:
    """Pick the monoid's tile width for `target` via `rowwise.pick_simd_width`.

    Instantiated at width 1 (what `pick_simd_width` inspects), because the
    monoid family -- not its width -- is what each branch names.
    """
    comptime if monoid == "sum":
        return rowwise.pick_simd_width[ReduceSum[dtype, 1], target, 64, dtype]()
    elif monoid == "prod":
        return rowwise.pick_simd_width[
            ReduceProduct[dtype, 1], target, 64, dtype
        ]()
    elif monoid == "max":
        return rowwise.pick_simd_width[ReduceMax[dtype, 1], target, 64, dtype]()
    elif monoid == "min":
        return rowwise.pick_simd_width[ReduceMin[dtype, 1], target, 64, dtype]()
    else:
        comptime assert (
            False
        ), "reduction_ops: unknown monoid; expected sum, prod, max or min"


@always_inline
def _combine_simd[
    dtype: DType, monoid: StaticString, w: Int
](acc: SIMD[dtype, w], v: SIMD[dtype, w]) -> SIMD[dtype, w]:
    """Apply `monoid` elementwise to two SIMD vectors."""
    comptime if monoid == "sum":
        return acc + v
    elif monoid == "prod":
        return acc * v
    elif monoid == "max":
        return max(acc, v)
    else:
        comptime assert monoid == "min"
        return min(acc, v)


def _gpu_reduce_1d[
    src_origin: Origin,
    dst_origin: MutOrigin,
    //,
    dtype: DType,
    monoid: StaticString,
    width: Int,
](
    context: DeviceContext[],
    src_ptr: Pointer[Scalar[dtype], src_origin],
    dst_ptr: Pointer[Scalar[dtype], dst_origin],
    n: Int,
    src_offset: Int = 0,
    dst_offset: Int = 0,
) raises:
    """Single-pass GPU 1-D reduction of `src_ptr[src_offset..src_offset+n]`
    into `dst_ptr[dst_offset]`."""

    @always_inline
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut c: rowwise.Context[params]) {
        var src_ptr, var dst_ptr, var n, var src_offset, var dst_offset
    }:
        @always_inline
        def load[
            w: Int, alignment: Int
        ](idx: Coord[Int]) {var src_ptr, var src_offset} -> SIMD[dtype, w]:
            return src_ptr.unsafe_load[width=w](
                src_offset + Int(idx[0].value())
            )

        var row = rowwise.Row[params, dtype, dtype, 0, 1, keep_tile=False](
            row_coords, n, c, load
        )

        @always_inline
        def id_fn[w: Int](v: SIMD[dtype, w], idx: Coord[Int]) -> SIMD[dtype, w]:
            return v

        comptime if monoid == "sum":
            var state = row.reduce[ReduceSum[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_sum(
                oc: Coord[Int],
            ) {var state, var dst_ptr, var dst_offset}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    dst_offset + Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_sum)
        elif monoid == "prod":
            var state = row.reduce[ReduceProduct[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_prod(
                oc: Coord[Int],
            ) {var state, var dst_ptr, var dst_offset}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    dst_offset + Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_prod)
        elif monoid == "max":
            var state = row.reduce[ReduceMax[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_max(
                oc: Coord[Int],
            ) {var state, var dst_ptr, var dst_offset}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    dst_offset + Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_max)
        else:
            comptime assert monoid == "min"
            var state = row.reduce[ReduceMin[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_min(
                oc: Coord[Int],
            ) {var state, var dst_ptr, var dst_offset}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    dst_offset + Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_min)

    rowwise.launch[axis=0, simd_width=width, num_phases=1](
        body, Coord(IndexList[1](n)), context
    )


def _gpu_reduce_last_axis_2d[
    src_origin: Origin,
    dst_origin: MutOrigin,
    //,
    dtype: DType,
    monoid: StaticString,
    width: Int,
](
    context: DeviceContext[],
    src_ptr: Pointer[Scalar[dtype], src_origin],
    dst_ptr: Pointer[Scalar[dtype], dst_origin],
    outer: Int,
    axis_len: Int,
) raises:
    """GPU 2-D last-axis reduction of `(outer, axis_len)` into `(outer,)`."""

    @always_inline
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut c: rowwise.Context[params]) {
        var src_ptr, var dst_ptr, var axis_len
    }:
        @always_inline
        def load[
            w: Int, alignment: Int
        ](idx: Coord[Int, Int]) {var src_ptr, var axis_len} -> SIMD[dtype, w]:
            var o = Int(idx[0].value())
            var k = Int(idx[1].value())
            return src_ptr.unsafe_load[width=w](o * axis_len + k)

        var row = rowwise.Row[params, dtype, dtype, 1, 2, keep_tile=False](
            row_coords, axis_len, c, load
        )

        @always_inline
        def id_fn[
            w: Int
        ](v: SIMD[dtype, w], idx: Coord[Int, Int]) -> SIMD[dtype, w]:
            return v

        comptime if monoid == "sum":
            var state = row.reduce[ReduceSum[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_sum(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_sum)
        elif monoid == "prod":
            var state = row.reduce[ReduceProduct[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_prod(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_prod)
        elif monoid == "max":
            var state = row.reduce[ReduceMax[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_max(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_max)
        else:
            comptime assert monoid == "min"
            var state = row.reduce[ReduceMin[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_min(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_min)

    rowwise.launch[axis=1, simd_width=width, num_phases=1](
        body, Coord(IndexList[2](outer, axis_len)), context
    )


def _cpu_reduce_last_axis_2d[
    src_origin: Origin,
    dst_origin: MutOrigin,
    //,
    dtype: DType,
    monoid: StaticString,
    width: Int,
](
    src_ptr: Pointer[Scalar[dtype], src_origin],
    dst_ptr: Pointer[Scalar[dtype], dst_origin],
    outer: Int,
    axis_len: Int,
) raises:
    """CPU 2-D last-axis reduction of `(outer, axis_len)` into `(outer,)`
    via `rowwise.launch[axis=1]` with full SIMD vectorization."""

    @always_inline
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut c: rowwise.Context[params]) {
        var src_ptr, var dst_ptr, var axis_len
    }:
        @always_inline
        def load[
            w: Int, alignment: Int
        ](idx: Coord[Int, Int]) {var src_ptr, var axis_len} -> SIMD[dtype, w]:
            var o = Int(idx[0].value())
            var k = Int(idx[1].value())
            return src_ptr.unsafe_load[width=w](o * axis_len + k)

        var row = rowwise.Row[params, dtype, dtype, 1, 2, keep_tile=False](
            row_coords, axis_len, c, load
        )

        @always_inline
        def id_fn[
            w: Int
        ](v: SIMD[dtype, w], idx: Coord[Int, Int]) -> SIMD[dtype, w]:
            return v

        comptime if monoid == "sum":
            var state = row.reduce[ReduceSum[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_sum(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_sum)
        elif monoid == "prod":
            var state = row.reduce[ReduceProduct[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_prod(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_prod)
        elif monoid == "max":
            var state = row.reduce[ReduceMax[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_max(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_max)
        else:
            comptime assert monoid == "min"
            var state = row.reduce[ReduceMin[dtype, params.simd_width]](
                id_fn, load
            )

            @always_inline
            def write_min(oc: Coord[Int, Int]) {var state, var dst_ptr}:
                dst_ptr.unsafe_store[width=params.emit_tile_width](
                    Int(oc[0].value()),
                    state.acc.slice[params.emit_tile_width](),
                )

            row.emit(write_min)

    rowwise.launch[axis=1, simd_width=width, num_phases=1](
        body, Coord(IndexList[2](outer, axis_len))
    )


def _cpu_reduce_non_last_axis[
    src_origin: Origin,
    dst_origin: MutOrigin,
    //,
    dtype: DType,
    monoid: StaticString,
](
    src_ptr: Pointer[Scalar[dtype], src_origin],
    dst_ptr: Pointer[Scalar[dtype], dst_origin],
    outer: Int,
    axis_len: Int,
    inner: Int,
):
    """Cache-tiled, SIMD-vectorized CPU reduction over `(outer, axis_len, inner)`
    with `inner > 1`. Sweeps row-by-row across L1-sized `inner` tiles so all
    reads and writes are unit-stride and contiguous."""
    comptime simd_w = simd_width_of[dtype]()
    var num_inner_tiles = (inner + _CPU_INNER_TILE - 1) // _CPU_INNER_TILE
    var total_tiles = outer * num_inner_tiles
    var total_elems = outer * axis_len * inner

    def run_tile(
        tile_idx: Int,
    ) {var src_ptr, var dst_ptr, var num_inner_tiles, var inner, var axis_len,}:
        var o = tile_idx // num_inner_tiles
        var it = tile_idx % num_inner_tiles
        var i_start = it * _CPU_INNER_TILE
        var tile_len = min(_CPU_INNER_TILE, inner - i_start)
        var dst_base = o * inner + i_start
        var src_o_base = o * axis_len * inner + i_start

        @always_inline
        def init_vec[
            w: Int
        ](offset: Int) {var src_ptr, var dst_ptr, var src_o_base, var dst_base}:
            var v = src_ptr.unsafe_load[width=w](src_o_base + offset)
            dst_ptr.unsafe_store[width=w](dst_base + offset, v)

        vectorize[simd_w](tile_len, init_vec)

        for k in range(1, axis_len):
            var src_row_base = src_o_base + k * inner

            @always_inline
            def accum_vec[
                w: Int
            ](offset: Int) {
                var src_ptr, var dst_ptr, var src_row_base, var dst_base
            }:
                var acc = dst_ptr.unsafe_load[width=w](dst_base + offset)
                var v = src_ptr.unsafe_load[width=w](src_row_base + offset)
                dst_ptr.unsafe_store[width=w](
                    dst_base + offset, _combine_simd[dtype, monoid, w](acc, v)
                )

            vectorize[simd_w](tile_len, accum_vec)

    if total_elems >= _CPU_PARALLEL_MIN and total_tiles > 1:
        var num_workers = min(total_tiles, max(1, num_logical_cores()))
        parallelize(run_tile, total_tiles, num_workers)
    else:
        for t in range(total_tiles):
            run_tile(t)


def reduce_all[
    SrcType: NDArrayLike,
    //,
    monoid: StaticString,
](src: SrcType) raises -> Scalar[SrcType.ElementType]:
    """Fold every element of `src` to one scalar under `monoid`.

    Dispatches at compile time on `SrcType.DeviceType`:

    - **CPU (C-contiguous):** `rowwise.launch` over a rank-1 view.
    - **CPU (non-contiguous):** Strided scalar walk via `NDLayout`.
    - **GPU (C-contiguous):** `rowwise.launch` on the shared device context,
      using a two-pass chunked reduction for large arrays (`n >= 65536`) so
      all GPU cores are saturated before folding the partial results.
      Synchronizes once to bring the 1-element result back to the host.

    An empty array returns the monoid's identity for `"sum"` (`0`) and
    `"prod"` (`1`); `"max"` and `"min"` have no identity and raise,
    matching `numpy.max`/`numpy.min` on an empty array.

    Parameters:
        SrcType: Input `NDArrayLike` owner or view type.
        monoid: The fold: `"sum"`, `"prod"`, `"max"`, or `"min"`; anything
            else fails to compile.

    Args:
        src: The input array or view.

    Returns:
        The folded scalar.

    Raises:
        NumojoError: If `monoid` is `"max"` or `"min"` and `src` is empty,
            or if `src` is a non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator.kernels.reduction_ops import reduce_all
        from numojo.core.accelerator_ndarray import arange

        def main() raises:
            var a = arange[DType.float32, Device.CPU](5.0)
            print(reduce_all["sum"](a))
        ```
        Output:
        ```
        10.0
        ```
    """
    comptime dtype = SrcType.ElementType
    var n = src.size()

    if n == 0:
        comptime if monoid == "sum":
            return Scalar[dtype](0)
        elif monoid == "prod":
            return Scalar[dtype](1)
        else:
            comptime assert monoid == "max" or monoid == "min"
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "zero-size array to reduction operation " + monoid
                    ),
                    location="reduce_all(src)",
                )
            )

    comptime if SrcType.DeviceType.type == "cpu":
        if src.is_c_contiguous():
            comptime target = CompilationTarget[]()
            comptime width = _pick_width[dtype, monoid, target]()
            var src_ptr = src.unsafe_ptr()
            var dst = Scalar[dtype](0)
            var dst_ptr = Pointer(to=dst)

            @always_inline
            def body[
                params: rowwise.ContextParams
            ](row_coords: Coord, mut c: rowwise.Context[params]) {
                var src_ptr, var dst_ptr, var n
            }:
                @always_inline
                def load[
                    w: Int, alignment: Int
                ](idx: Coord[Int]) {var src_ptr} -> SIMD[dtype, w]:
                    return src_ptr.unsafe_load[width=w](Int(idx[0].value()))

                var row = rowwise.Row[
                    params, dtype, dtype, 0, 1, keep_tile=False
                ](row_coords, n, c, load)

                @always_inline
                def id_fn[
                    w: Int
                ](v: SIMD[dtype, w], idx: Coord[Int]) -> SIMD[dtype, w]:
                    return v

                comptime if monoid == "sum":
                    var state = row.reduce[ReduceSum[dtype, params.simd_width]](
                        id_fn, load
                    )

                    @always_inline
                    def write_sum(oc: Coord[Int]) {var state, var dst_ptr}:
                        dst_ptr.unsafe_store[width=params.emit_tile_width](
                            Int(oc[0].value()),
                            state.acc.slice[params.emit_tile_width](),
                        )

                    row.emit(write_sum)
                elif monoid == "prod":
                    var state = row.reduce[
                        ReduceProduct[dtype, params.simd_width]
                    ](id_fn, load)

                    @always_inline
                    def write_prod(oc: Coord[Int]) {var state, var dst_ptr}:
                        dst_ptr.unsafe_store[width=params.emit_tile_width](
                            Int(oc[0].value()),
                            state.acc.slice[params.emit_tile_width](),
                        )

                    row.emit(write_prod)
                elif monoid == "max":
                    var state = row.reduce[ReduceMax[dtype, params.simd_width]](
                        id_fn, load
                    )

                    @always_inline
                    def write_max(oc: Coord[Int]) {var state, var dst_ptr}:
                        dst_ptr.unsafe_store[width=params.emit_tile_width](
                            Int(oc[0].value()),
                            state.acc.slice[params.emit_tile_width](),
                        )

                    row.emit(write_max)
                else:
                    comptime assert monoid == "min"
                    var state = row.reduce[ReduceMin[dtype, params.simd_width]](
                        id_fn, load
                    )

                    @always_inline
                    def write_min(oc: Coord[Int]) {var state, var dst_ptr}:
                        dst_ptr.unsafe_store[width=params.emit_tile_width](
                            Int(oc[0].value()),
                            state.acc.slice[params.emit_tile_width](),
                        )

                    row.emit(write_min)

            rowwise.launch[axis=0, simd_width=width, num_phases=1](
                body, Coord(IndexList[1](n))
            )
            return dst
        else:
            var layout = src.layout()
            var ptr = src.unsafe_ptr()
            var result = ptr.unsafe_load[width=1](
                _relative_flat_offset(layout, 0)
            )
            for i in range(1, n):
                var v = ptr.unsafe_load[width=1](
                    _relative_flat_offset(layout, i)
                )
                comptime if monoid == "sum":
                    result += v
                elif monoid == "prod":
                    result *= v
                elif monoid == "max":
                    result = max(result, v)
                else:
                    comptime assert monoid == "min"
                    result = min(result, v)
            return result
    else:
        comptime assert SrcType.DeviceType.type == "gpu"
        if not src.is_c_contiguous():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "GPU reduce_all currently requires a C-contiguous"
                        " array."
                    ),
                    location="reduce_all(src)",
                )
            )

        comptime target = get_gpu_target[]()
        comptime width = _pick_width[dtype, monoid, target]()
        var src_ptr = src.unsafe_ptr()
        var context = shared_device_context[SrcType.DeviceType]()
        var d_dst = context.enqueue_create_buffer[dtype](1)
        var d_dst_ptr = d_dst.unsafe_ptr()

        var chunk_len = (n // (_GPU_CHUNKS * width)) * width
        if n >= _GPU_TWO_PASS_MIN and chunk_len > 0:
            var covered = _GPU_CHUNKS * chunk_len
            var has_tail = covered < n
            var partials_n = _GPU_CHUNKS + (1 if has_tail else 0)
            var d_partials = context.enqueue_create_buffer[dtype](partials_n)
            var partials_ptr = d_partials.unsafe_ptr()

            _gpu_reduce_last_axis_2d[dtype, monoid, width](
                context, src_ptr, partials_ptr, _GPU_CHUNKS, chunk_len
            )
            if has_tail:
                _gpu_reduce_1d[dtype, monoid, width](
                    context,
                    src_ptr,
                    partials_ptr,
                    n - covered,
                    src_offset=covered,
                    dst_offset=_GPU_CHUNKS,
                )
            _gpu_reduce_1d[dtype, monoid, width](
                context, partials_ptr, d_dst_ptr, partials_n
            )
        else:
            _gpu_reduce_1d[dtype, monoid, width](context, src_ptr, d_dst_ptr, n)

        var host_one = unsafe_alloc[Scalar[dtype]](1)
        d_dst.enqueue_copy_to(host_one)
        context.synchronize()
        var result = host_one[unsafe_offset=0]
        host_one.unsafe_free()
        return result


def _fill_scalar_gpu_kernel[
    dtype: DType
](ptr: Pointer[Scalar[dtype], MutAnyOrigin], value: Scalar[dtype], size: Int64):
    """GPU kernel body: store `value` into one element of `ptr`. Not meant
    to be called directly; `_fill_scalar_gpu` dispatches it."""
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        ptr.unsafe_store(Int(i), value)


def _fill_scalar_gpu[
    DstType: NDArrayLike
](mut dst: DstType, value: Scalar[DstType.ElementType]) raises:
    """Fill `dst`'s GPU buffer with `value`, asynchronously on the shared
    device context. Backs `reduce_axis_into`'s zero-length-axis identity
    fill: a host `for` loop cannot write through a GPU pointer."""
    var n = dst.size()
    var ptr = dst.unsafe_mut_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var context = shared_device_context[DstType.DeviceType]()
    var grid_dim: Int
    var block_dim_size: Int
    grid_dim, block_dim_size = launch_config(n)
    context.enqueue_function[_fill_scalar_gpu_kernel[DstType.ElementType]](
        ptr, value, Int64(n), grid_dim=grid_dim, block_dim=block_dim_size
    )


def reduce_axis_into[
    SrcType: NDArrayLike,
    DstType: NDArrayLike,
    //,
    monoid: StaticString,
](src: SrcType, mut dst: DstType, axis: Int) raises:
    """Fold `src` along one axis into `dst` under `monoid`.

    `src` and `dst` must agree on every axis except `axis`; `dst`'s extent
    along `axis` must be `1` (`keepdims=True`) or `axis` must be absent
    from `dst`'s shape entirely (`keepdims=False`) -- either way, `dst`'s
    element count must equal `src`'s with `axis` divided out. Any
    contiguous N-D array folds into `(outer, axis_len, inner)`:

    - When `inner == 1` (reducing the last axis), both CPU and GPU launch a
      2-D `rowwise.launch[axis=1]` over `(outer, axis_len)` for full SIMD /
      coalesced vectorization.
    - When `inner > 1` on CPU, a cache-tiled, SIMD-vectorized, parallelized
      row-by-row sweep keeps reads unit-stride and accumulators L1-resident.
    - When `inner > 1` on GPU, a 3-D `rowwise.launch[axis=1]` over
      `(outer, axis_len, inner)` runs asynchronously on the shared context.

    Parameters:
        SrcType: Input `NDArrayLike` owner or view type.
        DstType: Writable destination `NDArrayLike` owner or view type.
        monoid: The fold: `"sum"`, `"prod"`, `"max"`, or `"min"`; anything
            else fails to compile.

    Args:
        src: The input array or view.
        dst: The writable output array or view; receives one folded value
            per surviving coordinate, in row-major order.
        axis: The axis to reduce; negative counts from the end.

    Raises:
        NumojoError: If `src` is 0-D, `axis` is out of range, `dst`'s
            element count does not match, the reduced axis is empty and
            `monoid` is `"max"` or `"min"`, or `src`/`dst` are a
            non-contiguous GPU array.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator.kernels.reduction_ops import reduce_axis_into
        from numojo.core.accelerator_ndarray import arange, zeros
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](6.0).reshape(Shape(2, 3))
            var out = zeros[DType.float32, Device.CPU](Shape(2))
            reduce_axis_into["sum"](a, out, 1)
            print(out.item(0), out.item(1))
        ```
        Output:
        ```
        3.0 12.0
        ```
    """
    comptime dtype = SrcType.ElementType
    comptime assert (
        DstType.Writable
    ), "reduce_axis_into requires a writable destination"
    comptime assert (
        SrcType.ElementType == DstType.ElementType
    ), "reduce_axis_into requires src and dst to share an element type"
    comptime assert (
        SrcType.DeviceType == DstType.DeviceType
    ), "reduce_axis_into requires src and dst to be on the same device"

    var ndim = src.ndim()
    if ndim == 0:
        raise Error(
            NumojoError(
                category="index",
                message="Cannot reduce an axis of a 0-D array.",
                location="reduce_axis_into(src, dst, axis)",
            )
        )

    var norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise Error(
            NumojoError(
                category="index",
                message=String(
                    "Axis {} is out of range for a {}-D array."
                ).format(axis, ndim),
                location="reduce_axis_into(src, dst, axis)",
            )
        )

    var shape = src.shape()
    var outer = 1
    for a in range(norm_axis):
        outer *= shape[a]
    var axis_len = shape[norm_axis]
    var inner = 1
    for a in range(norm_axis + 1, ndim):
        inner *= shape[a]

    if dst.size() != outer * inner:
        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "Output array has {} elements; expected {} for axis {}"
                    " of shape {}."
                ).format(dst.size(), outer * inner, axis, shape.__str__()),
                location="reduce_axis_into(src, dst, axis)",
            )
        )

    if axis_len == 0:
        comptime if monoid == "max" or monoid == "min":
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "zero-size array to reduction operation " + monoid
                    ),
                    location="reduce_axis_into(src, dst, axis)",
                )
            )
        else:
            comptime identity = 0 if monoid == "sum" else 1
            if outer * inner != 0:
                comptime if DstType.DeviceType.type == "cpu":
                    var dst_ptr = dst.unsafe_mut_ptr()
                    if dst.is_c_contiguous():
                        for i in range(dst.size()):
                            dst_ptr.unsafe_store[width=1](
                                i, Scalar[DstType.ElementType](identity)
                            )
                    else:
                        var dst_layout = dst.layout()
                        for i in range(dst.size()):
                            dst_ptr.unsafe_store[width=1](
                                _relative_flat_offset(dst_layout, i),
                                Scalar[DstType.ElementType](identity),
                            )
                else:
                    if not dst.is_c_contiguous():
                        raise Error(
                            NumojoError(
                                category="value",
                                message=(
                                    "GPU reduce_axis_into currently requires"
                                    " C-contiguous input and output arrays."
                                ),
                                location="reduce_axis_into(src, dst, axis)",
                            )
                        )
                    _fill_scalar_gpu(dst, Scalar[DstType.ElementType](identity))
            return

    if outer * inner == 0:
        return

    comptime if SrcType.DeviceType.type == "cpu":
        if src.is_c_contiguous() and dst.is_c_contiguous():
            var src_ptr = src.unsafe_ptr()
            var dst_ptr = dst.unsafe_mut_ptr().unsafe_bitcast[Scalar[dtype]]()
            if inner == 1:
                comptime target = CompilationTarget[]()
                comptime width = _pick_width[dtype, monoid, target]()
                _cpu_reduce_last_axis_2d[dtype, monoid, width](
                    src_ptr, dst_ptr, outer, axis_len
                )
            else:
                _cpu_reduce_non_last_axis[dtype, monoid](
                    src_ptr, dst_ptr, outer, axis_len, inner
                )
        else:
            var src_layout = src.layout()
            var dst_layout = dst.layout()
            var dst_ptr = dst.unsafe_mut_ptr()
            var src_ptr = src.unsafe_ptr()
            for o in range(outer):
                for i in range(inner):
                    var flat_out = o * inner + i
                    var result = src_ptr.unsafe_load[width=1](
                        _relative_flat_offset(
                            src_layout, (o * axis_len) * inner + i
                        )
                    )
                    for k in range(1, axis_len):
                        var v = src_ptr.unsafe_load[width=1](
                            _relative_flat_offset(
                                src_layout, (o * axis_len + k) * inner + i
                            )
                        )
                        comptime if monoid == "sum":
                            result += v
                        elif monoid == "prod":
                            result *= v
                        elif monoid == "max":
                            result = max(result, v)
                        else:
                            comptime assert monoid == "min"
                            result = min(result, v)
                    dst_ptr.unsafe_store[width=1](
                        _relative_flat_offset(dst_layout, flat_out),
                        Scalar[DstType.ElementType](result),
                    )
    else:
        comptime assert SrcType.DeviceType.type == "gpu"
        if not src.is_c_contiguous() or not dst.is_c_contiguous():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "GPU reduce_axis_into currently requires"
                        " C-contiguous input and output arrays."
                    ),
                    location="reduce_axis_into(src, dst, axis)",
                )
            )

        comptime target = get_gpu_target[]()
        comptime width = _pick_width[dtype, monoid, target]()
        var src_ptr = src.unsafe_ptr()
        var dst_ptr = dst.unsafe_mut_ptr().unsafe_bitcast[Scalar[dtype]]()
        var context = shared_device_context[SrcType.DeviceType]()

        if inner == 1:
            _gpu_reduce_last_axis_2d[dtype, monoid, width](
                context, src_ptr, dst_ptr, outer, axis_len
            )
            return

        @always_inline
        def gpu_body[
            params: rowwise.ContextParams
        ](row_coords: Coord, mut c: rowwise.Context[params]) {
            var src_ptr, var dst_ptr, var axis_len, var inner
        }:
            @always_inline
            def gpu_load[
                w: Int, alignment: Int
            ](idx: Coord[Int, Int, Int]) {
                var src_ptr, var axis_len, var inner
            } -> SIMD[dtype, w]:
                var o = Int(idx[0].value())
                var k = Int(idx[1].value())
                var i = Int(idx[2].value())
                return src_ptr.unsafe_load[width=w](
                    (o * axis_len + k) * inner + i
                )

            var row = rowwise.Row[params, dtype, dtype, 1, 3, keep_tile=False](
                row_coords, axis_len, c, gpu_load
            )

            @always_inline
            def gpu_id_fn[
                w: Int
            ](v: SIMD[dtype, w], idx: Coord[Int, Int, Int]) -> SIMD[dtype, w]:
                return v

            comptime if monoid == "sum":
                var state = row.reduce[ReduceSum[dtype, params.simd_width]](
                    gpu_id_fn, gpu_load
                )

                @always_inline
                def gpu_write_sum(
                    oc: Coord[Int, Int, Int]
                ) {var state, var dst_ptr, var inner}:
                    var o = Int(oc[0].value())
                    var i = Int(oc[2].value())
                    dst_ptr.unsafe_store[width=params.emit_tile_width](
                        o * inner + i,
                        state.acc.slice[params.emit_tile_width](),
                    )

                row.emit(gpu_write_sum)
            elif monoid == "prod":
                var state = row.reduce[ReduceProduct[dtype, params.simd_width]](
                    gpu_id_fn, gpu_load
                )

                @always_inline
                def gpu_write_prod(
                    oc: Coord[Int, Int, Int]
                ) {var state, var dst_ptr, var inner}:
                    var o = Int(oc[0].value())
                    var i = Int(oc[2].value())
                    dst_ptr.unsafe_store[width=params.emit_tile_width](
                        o * inner + i,
                        state.acc.slice[params.emit_tile_width](),
                    )

                row.emit(gpu_write_prod)
            elif monoid == "max":
                var state = row.reduce[ReduceMax[dtype, params.simd_width]](
                    gpu_id_fn, gpu_load
                )

                @always_inline
                def gpu_write_max(
                    oc: Coord[Int, Int, Int]
                ) {var state, var dst_ptr, var inner}:
                    var o = Int(oc[0].value())
                    var i = Int(oc[2].value())
                    dst_ptr.unsafe_store[width=params.emit_tile_width](
                        o * inner + i,
                        state.acc.slice[params.emit_tile_width](),
                    )

                row.emit(gpu_write_max)
            else:
                comptime assert monoid == "min"
                var state = row.reduce[ReduceMin[dtype, params.simd_width]](
                    gpu_id_fn, gpu_load
                )

                @always_inline
                def gpu_write_min(
                    oc: Coord[Int, Int, Int]
                ) {var state, var dst_ptr, var inner}:
                    var o = Int(oc[0].value())
                    var i = Int(oc[2].value())
                    dst_ptr.unsafe_store[width=params.emit_tile_width](
                        o * inner + i,
                        state.acc.slice[params.emit_tile_width](),
                    )

                row.emit(gpu_write_min)

        rowwise.launch[axis=1, simd_width=width, num_phases=1](
            gpu_body, Coord(IndexList[3](outer, axis_len, inner)), context
        )

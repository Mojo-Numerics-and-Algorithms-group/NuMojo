# ===----------------------------------------------------------------------=== #
# NuMojo: Math backend
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Operations Backend (numojo.routines.operations.backend).
========================================================
Vectorized backend for math operations.

Defines backend structures and SIMD primitives for math operations.

Exports
-------
- `HostExecutor`: CPU backend executor.
- `MIN_SIMD_WIDTHS_PER_TASK`: Minimum SIMD widths of work per parallel task.
- `bool_simd_store`: Workaround for storing bools from a SIMD vector.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.sys import simd_width_of
from std.sys.info import num_performance_cores

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.algorithm import parallelize

# ===----------------------------------------------------------------------=== #
# numojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.layout import NDArrayShape, NDArrayStrides
from numojo.core.ndarray import NDArray
from numojo.routines.creation import _0darray
from numojo.routines.manipulation import broadcast_to


comptime MIN_SIMD_WIDTHS_PER_TASK = 8
"""Minimum number of SIMD-widths of work each parallel task should get before
splitting across cores is worth the thread-dispatch overhead. This is a heuristic
that can be tuned.
"""


@always_inline
def _num_tasks_for(size: Int, simd_width: Int) -> Int:
    """
    Decide how many parallel tasks to split `size` elements into.

    Returns 1 (i.e. no parallelism) when there isn't enough work per task
    to justify the overhead of spawning threads.
    """
    var min_chunk = simd_width * MIN_SIMD_WIDTHS_PER_TASK
    var max_tasks_by_size = size // min_chunk
    if max_tasks_by_size <= 1:
        return 1
    var cores = num_performance_cores()
    return min(cores, max_tasks_by_size)


# NOTE: These chunk-application helpers are top-level (non-nested) functions
# on purpose. This is to prevent the mojo compiler crash from nested clsoure funcs.
@always_inline
def _apply_unary_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
        type, simd_w
    ],
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i, kernel[dtype, width](src.unsafe_load[width=width](i))
        )
        i += width
    while i < end:
        dst.unsafe_store(i, kernel[dtype, 1](src.unsafe_load[width=1](i)))
        i += 1


@always_inline
def _apply_unary_chunk_float[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
        type, simd_w
    ] where type.is_floating_point(),
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    start: Int,
    end: Int,
) where dtype.is_floating_point():
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i, kernel[dtype, width](src.unsafe_load[width=width](i))
        )
        i += width
    while i < end:
        dst.unsafe_store(i, kernel[dtype, 1](src.unsafe_load[width=1](i)))
        i += 1


@always_inline
def _apply_binary_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w],
    src1_origin: Origin,
    src2_origin: Origin,
    dst_origin: MutOrigin,
](
    src1: Pointer[Scalar[dtype], src1_origin],
    src2: Pointer[Scalar[dtype], src2_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i,
            kernel[dtype, width](
                src1.unsafe_load[width=width](i),
                src2.unsafe_load[width=width](i),
            ),
        )
        i += width
    while i < end:
        dst.unsafe_store(
            i,
            kernel[dtype, 1](
                src1.unsafe_load[width=1](i), src2.unsafe_load[width=1](i)
            ),
        )
        i += 1


@always_inline
def _apply_binary_chunk_float[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
    src1_origin: Origin,
    src2_origin: Origin,
    dst_origin: MutOrigin,
](
    src1: Pointer[Scalar[dtype], src1_origin],
    src2: Pointer[Scalar[dtype], src2_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    start: Int,
    end: Int,
) where dtype.is_floating_point():
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i,
            kernel[dtype, width](
                src1.unsafe_load[width=width](i),
                src2.unsafe_load[width=width](i),
            ),
        )
        i += width
    while i < end:
        dst.unsafe_store(
            i,
            kernel[dtype, 1](
                src1.unsafe_load[width=1](i), src2.unsafe_load[width=1](i)
            ),
        )
        i += 1


@always_inline
def _apply_binary_scalar_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w],
    *,
    scalar_first: Bool,
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    scalar: Scalar[dtype],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        var data = src.unsafe_load[width=width](i)
        comptime if scalar_first:
            dst.unsafe_store(i, kernel[dtype, width](scalar, data))
        else:
            dst.unsafe_store(i, kernel[dtype, width](data, scalar))
        i += width
    while i < end:
        var data = src.unsafe_load[width=1](i)
        comptime if scalar_first:
            dst.unsafe_store(i, kernel[dtype, 1](scalar, data))
        else:
            dst.unsafe_store(i, kernel[dtype, 1](data, scalar))
        i += 1


@always_inline
def _apply_binary_scalar_chunk_float[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
    *,
    scalar_first: Bool,
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    scalar: Scalar[dtype],
    start: Int,
    end: Int,
) where dtype.is_floating_point():
    var i = start
    while i + width <= end:
        var data = src.unsafe_load[width=width](i)
        comptime if scalar_first:
            dst.unsafe_store(i, kernel[dtype, width](scalar, data))
        else:
            dst.unsafe_store(i, kernel[dtype, width](data, scalar))
        i += width
    while i < end:
        var data = src.unsafe_load[width=1](i)
        comptime if scalar_first:
            dst.unsafe_store(i, kernel[dtype, 1](scalar, data))
        else:
            dst.unsafe_store(i, kernel[dtype, 1](data, scalar))
        i += 1


@always_inline
def _apply_binary_int_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w], Int) thin -> SIMD[
        type, simd_w
    ],
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    intval: Int,
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i, kernel[dtype, width](src.unsafe_load[width=width](i), intval)
        )
        i += width
    while i < end:
        dst.unsafe_store(
            i, kernel[dtype, 1](src.unsafe_load[width=1](i), intval)
        )
        i += 1


@always_inline
def _apply_binary_predicate_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[DType.bool, simd_w],
    src1_origin: Origin,
    src2_origin: Origin,
    dst_origin: MutOrigin,
](
    src1: Pointer[Scalar[dtype], src1_origin],
    src2: Pointer[Scalar[dtype], src2_origin],
    dst: Pointer[Scalar[DType.bool], dst_origin],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        bool_simd_store[width](
            dst,
            i,
            kernel[dtype, width](
                src1.unsafe_load[width=width](i),
                src2.unsafe_load[width=width](i),
            ),
        )
        i += width
    while i < end:
        bool_simd_store[1](
            dst,
            i,
            kernel[dtype, 1](
                src1.unsafe_load[width=1](i), src2.unsafe_load[width=1](i)
            ),
        )
        i += 1


@always_inline
def _apply_binary_predicate_scalar_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[DType.bool, simd_w],
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[DType.bool], dst_origin],
    scalar: Scalar[dtype],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        bool_simd_store[width](
            dst,
            i,
            kernel[dtype, width](
                src.unsafe_load[width=width](i), SIMD[dtype, width](scalar)
            ),
        )
        i += width
    while i < end:
        bool_simd_store[1](
            dst,
            i,
            kernel[dtype, 1](
                src.unsafe_load[width=1](i), SIMD[dtype, 1](scalar)
            ),
        )
        i += 1


@always_inline
def _apply_unary_predicate_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
        DType.bool, simd_w
    ],
    src_origin: Origin,
    dst_origin: MutOrigin,
](
    src: Pointer[Scalar[dtype], src_origin],
    dst: Pointer[Scalar[DType.bool], dst_origin],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        bool_simd_store[width](
            dst, i, kernel[dtype, width](src.unsafe_load[width=width](i))
        )
        i += width
    while i < end:
        bool_simd_store[1](
            dst, i, kernel[dtype, 1](src.unsafe_load[width=1](i))
        )
        i += 1


@always_inline
def _apply_ternary_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w],
    src1_origin: Origin,
    src2_origin: Origin,
    src3_origin: Origin,
    dst_origin: MutOrigin,
](
    src1: Pointer[Scalar[dtype], src1_origin],
    src2: Pointer[Scalar[dtype], src2_origin],
    src3: Pointer[Scalar[dtype], src3_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i,
            kernel(
                src1.unsafe_load[width=width](i),
                src2.unsafe_load[width=width](i),
                src3.unsafe_load[width=width](i),
            ),
        )
        i += width
    while i < end:
        dst.unsafe_store(
            i,
            kernel[dtype, 1](
                src1.unsafe_load[width=1](i),
                src2.unsafe_load[width=1](i),
                src3.unsafe_load[width=1](i),
            ),
        )
        i += 1


@always_inline
def _apply_ternary_scalar_chunk[
    dtype: DType,
    width: Int,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w],
    src1_origin: Origin,
    src2_origin: Origin,
    dst_origin: MutOrigin,
](
    src1: Pointer[Scalar[dtype], src1_origin],
    src2: Pointer[Scalar[dtype], src2_origin],
    dst: Pointer[Scalar[dtype], dst_origin],
    scalar: Scalar[dtype],
    start: Int,
    end: Int,
):
    var i = start
    while i + width <= end:
        dst.unsafe_store(
            i,
            kernel(
                src1.unsafe_load[width=width](i),
                src2.unsafe_load[width=width](i),
                SIMD[dtype, width](scalar),
            ),
        )
        i += width
    while i < end:
        dst.unsafe_store(
            i,
            kernel[dtype, 1](
                src1.unsafe_load[width=1](i),
                src2.unsafe_load[width=1](i),
                SIMD[dtype, 1](scalar),
            ),
        )
        i += 1


@always_inline
def _fill_chunk[
    dtype: DType,
    width: Int,
    dst_origin: MutOrigin,
](
    dst: Pointer[Scalar[dtype], dst_origin],
    value: Scalar[dtype],
    start: Int,
    end: Int,
):
    """Stores a single scalar `value` into every position of `dst[start:end)`.
    """
    var i = start
    while i + width <= end:
        dst.unsafe_store(i, SIMD[dtype, width](value))
        i += width
    while i < end:
        dst.unsafe_store(i, value)
        i += 1


@always_inline
def _broadcast_inner_stride_ok(strides: NDArrayStrides, ndim: Int) -> Bool:
    """
    Whether the innermost (last) axis of `strides` is cheap to walk directly:
    either a dense stride of 1 (plain SIMD load/store) or a broadcast stride
    of 0 (read-once-and-splat). Any other stride means a genuinely strided
    innermost axis, which is left to the existing `.contiguous()` fallback.
    """
    if ndim == 0:
        return True
    var s = Int(strides.unsafe_load(ndim - 1))
    return s == 0 or s == 1


@always_inline
def _broadcast_outer_offset(
    strides: NDArrayStrides, shape: NDArrayShape, var outer_idx: Int, ndim: Int
) -> Int:
    """
    Decomposes a flat index over the "outer" axes (every axis except the
    last) into a per-axis multi-index and dots it with `strides`, so that a
    stride-0 broadcast axis contributes 0 (pointer reuse) and any other axis
    contributes its real offset -- without ever materializing a contiguous
    copy.
    """
    var offset = 0
    for axis in range(ndim - 2, -1, -1):
        var dim = Int(shape.unsafe_load(axis))
        var idx = outer_idx % dim
        outer_idx //= dim
        offset += idx * Int(strides.unsafe_load(axis))
    return offset


def _stride_walk_apply_binary[
    dtype: DType,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w],
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Applies a binary SIMD kernel to two same-shape arrays whose innermost
    axis is either dense (stride 1) or a broadcast axis (stride 0) on either
    operand, without materializing either operand into a contiguous buffer.
    Caller must have already verified eligibility via
    `_broadcast_inner_stride_ok` on both operands' strides.
    """
    var shape = array1.shape
    var ndim = array1.ndim
    var inner_len = Int(shape.unsafe_load(ndim - 1)) if ndim > 0 else 1
    var outer_count = array1.size // inner_len if inner_len > 0 else array1.size
    comptime width = simd_width_of[dtype]()

    var result = NDArray[dtype](shape)
    var ptr1 = array1.unsafe_ptr()
    var ptr2 = array2.unsafe_ptr()
    var dst = result.unsafe_ptr()
    var s1_inner = Int(array1.strides.unsafe_load(ndim - 1)) if ndim > 0 else 0
    var s2_inner = Int(array2.strides.unsafe_load(ndim - 1)) if ndim > 0 else 0

    for outer in range(outer_count):
        var off1 = _broadcast_outer_offset(array1.strides, shape, outer, ndim)
        var off2 = _broadcast_outer_offset(array2.strides, shape, outer, ndim)
        var dst_off = outer * inner_len

        if s1_inner == 1 and s2_inner == 1:
            _apply_binary_chunk[dtype, width, kernel](
                ptr1.unsafe_offset(off1),
                ptr2.unsafe_offset(off2),
                dst.unsafe_offset(dst_off),
                0,
                inner_len,
            )
        elif s1_inner == 0 and s2_inner == 1:
            var scalar1 = array1.unsafe_get(off1)
            _apply_binary_scalar_chunk[dtype, width, kernel, scalar_first=True](
                ptr2.unsafe_offset(off2),
                dst.unsafe_offset(dst_off),
                scalar1,
                0,
                inner_len,
            )
        elif s1_inner == 1 and s2_inner == 0:
            var scalar2 = array2.unsafe_get(off2)
            _apply_binary_scalar_chunk[
                dtype, width, kernel, scalar_first=False
            ](
                ptr1.unsafe_offset(off1),
                dst.unsafe_offset(dst_off),
                scalar2,
                0,
                inner_len,
            )
        else:  # both innermost axes are broadcast (stride 0)
            var scalar1 = array1.unsafe_get(off1)
            var scalar2 = array2.unsafe_get(off2)
            var value = kernel[dtype, 1](scalar1, scalar2)
            _fill_chunk[dtype, width](
                dst.unsafe_offset(dst_off), value, 0, inner_len
            )

    return result^


def _stride_walk_apply_binary_float[
    dtype: DType,
    kernel: def[type: DType, simd_w: Int](
        SIMD[type, simd_w], SIMD[type, simd_w]
    ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Floating-point-kernel counterpart of `_stride_walk_apply_binary`."""
    var shape = array1.shape
    var ndim = array1.ndim
    var inner_len = Int(shape.unsafe_load(ndim - 1)) if ndim > 0 else 1
    var outer_count = array1.size // inner_len if inner_len > 0 else array1.size
    comptime width = simd_width_of[dtype]()

    var result = NDArray[dtype](shape)
    var ptr1 = array1.unsafe_ptr()
    var ptr2 = array2.unsafe_ptr()
    var dst = result.unsafe_ptr()
    var s1_inner = Int(array1.strides.unsafe_load(ndim - 1)) if ndim > 0 else 0
    var s2_inner = Int(array2.strides.unsafe_load(ndim - 1)) if ndim > 0 else 0

    for outer in range(outer_count):
        var off1 = _broadcast_outer_offset(array1.strides, shape, outer, ndim)
        var off2 = _broadcast_outer_offset(array2.strides, shape, outer, ndim)
        var dst_off = outer * inner_len

        if s1_inner == 1 and s2_inner == 1:
            _apply_binary_chunk_float[dtype, width, kernel](
                ptr1.unsafe_offset(off1),
                ptr2.unsafe_offset(off2),
                dst.unsafe_offset(dst_off),
                0,
                inner_len,
            )
        elif s1_inner == 0 and s2_inner == 1:
            var scalar1 = array1.unsafe_get(off1)
            _apply_binary_scalar_chunk_float[
                dtype, width, kernel, scalar_first=True
            ](
                ptr2.unsafe_offset(off2),
                dst.unsafe_offset(dst_off),
                scalar1,
                0,
                inner_len,
            )
        elif s1_inner == 1 and s2_inner == 0:
            var scalar2 = array2.unsafe_get(off2)
            _apply_binary_scalar_chunk_float[
                dtype, width, kernel, scalar_first=False
            ](
                ptr1.unsafe_offset(off1),
                dst.unsafe_offset(dst_off),
                scalar2,
                0,
                inner_len,
            )
        else:  # both innermost axes are broadcast (stride 0)
            var scalar1 = array1.unsafe_get(off1)
            var scalar2 = array2.unsafe_get(off2)
            var value = kernel[dtype, 1](scalar1, scalar2)
            _fill_chunk[dtype, width](
                dst.unsafe_offset(dst_off), value, 0, inner_len
            )

    return result^


def _stride_walk_apply_unary[
    dtype: DType,
    kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
        type, simd_w
    ],
](array: NDArray[dtype]) raises -> NDArray[dtype]:
    """
    Applies a unary SIMD kernel to an array whose innermost axis is a
    broadcast axis (stride 0), without materializing it into a contiguous
    buffer. Caller must have already verified eligibility via
    `_broadcast_inner_stride_ok`.
    """
    var shape = array.shape
    var ndim = array.ndim
    var inner_len = Int(shape.unsafe_load(ndim - 1)) if ndim > 0 else 1
    var outer_count = array.size // inner_len if inner_len > 0 else array.size
    comptime width = simd_width_of[dtype]()

    var result = NDArray[dtype](shape)
    var src = array.unsafe_ptr()
    var dst = result.unsafe_ptr()
    var s_inner = Int(array.strides.unsafe_load(ndim - 1)) if ndim > 0 else 0

    for outer in range(outer_count):
        var off = _broadcast_outer_offset(array.strides, shape, outer, ndim)
        var dst_off = outer * inner_len

        if s_inner == 1:
            _apply_unary_chunk[dtype, width, kernel](
                src.unsafe_offset(off), dst.unsafe_offset(dst_off), 0, inner_len
            )
        else:  # broadcast innermost axis (stride 0)
            var value = kernel[dtype, 1](array.unsafe_get(off))
            _fill_chunk[dtype, width](
                dst.unsafe_offset(dst_off), value, 0, inner_len
            )

    return result^


def _stride_walk_apply_unary_float[
    dtype: DType,
    kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
        type, simd_w
    ] where type.is_floating_point(),
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Floating-point-kernel counterpart of `_stride_walk_apply_unary`."""
    var shape = array.shape
    var ndim = array.ndim
    var inner_len = Int(shape.unsafe_load(ndim - 1)) if ndim > 0 else 1
    var outer_count = array.size // inner_len if inner_len > 0 else array.size
    comptime width = simd_width_of[dtype]()

    var result = NDArray[dtype](shape)
    var src = array.unsafe_ptr()
    var dst = result.unsafe_ptr()
    var s_inner = Int(array.strides.unsafe_load(ndim - 1)) if ndim > 0 else 0

    for outer in range(outer_count):
        var off = _broadcast_outer_offset(array.strides, shape, outer, ndim)
        var dst_off = outer * inner_len

        if s_inner == 1:
            _apply_unary_chunk_float[dtype, width, kernel](
                src.unsafe_offset(off), dst.unsafe_offset(dst_off), 0, inner_len
            )
        else:  # broadcast innermost axis (stride 0)
            var value = kernel[dtype, 1](array.unsafe_get(off))
            _fill_chunk[dtype, width](
                dst.unsafe_offset(dst_off), value, 0, inner_len
            )

    return result^


# TODO: Add overloads for complexndarray.
# TODO: Add NumojoError as argument so that the calling function can modify the error message with more context.
# NOTE: We currently do all checks within these backend functions,
# but it'll be ideal to have these check done at higher level callers and keep the backend functions clean.
# We will revisit this decision in future.
struct HostExecutor:
    """
    Vectorized CPU Backend.

    This struct provides static methods to apply SIMD-compatible
    unary and binary functions to NDArrays, Scalars.
    """

    def __init__(out self):
        """
        Construct a stateless HostExecutor.

        Examples:
            ```mojo
            from numojo.routines import HostExecutor

            def main():
                _ = HostExecutor()
            ```
        """
        pass

    @staticmethod
    def apply_unary[
        dtype: DType,
        simd_width: Int,
        kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
            type, simd_w
        ],
    ](scalar: SIMD[dtype, simd_width]) -> SIMD[dtype, simd_width]:
        """
        Applies a SIMD-compatible unary function to a SIMD value.

        Parameters:
            dtype: The element type.
            simd_width: The SIMD width of the input and output.
            kernel: The SIMD-compatible function to apply.

        Args:
            scalar: The input SIMD value.

        Returns:
            A new SIMD value containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor

            def main() raises:
                def double[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return x + x

                var v = SIMD[DType.int64, 4](1, 2, 3, 4)
                print(HostExecutor.apply_unary[DType.int64, 4, double](v))
            ```
        Output:
            ```
            [2, 4, 6, 8]
            ```
        """
        return kernel[dtype, simd_width](scalar)

    @staticmethod
    def apply_unary_float[
        dtype: DType,
        simd_width: Int,
        kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
            type, simd_w
        ] where type.is_floating_point(),
    ](scalar: SIMD[dtype, simd_width]) -> SIMD[
        dtype, simd_width
    ] where dtype.is_floating_point():
        """
        Applies a SIMD-compatible unary function that requires a
        floating-point `dtype` to a SIMD value.

        Parameters:
            dtype: The element type.
            simd_width: The SIMD width of the input and output.
            kernel: The SIMD-compatible function to apply.

        Args:
            scalar: The input SIMD value.

        Returns:
            A new SIMD value containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor

            def main() raises:
                def sqrt_kernel[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w]) -> SIMD[type, simd_w] where type.is_floating_point():
                    return math.sqrt(x)

                var v = SIMD[DType.float64, 4](1.0, 4.0, 9.0, 16.0)
                print(HostExecutor.apply_unary_float[DType.float64, 4, sqrt_kernel](v))
            ```
        Output:
            ```
            [1.0, 2.0, 3.0, 4.0]
            ```
        """
        return kernel[dtype, simd_width](scalar)

    @staticmethod
    def apply_binary[
        dtype: DType,
        simd_width: Int,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](simd1: SIMD[dtype, simd_width], simd2: SIMD[dtype, simd_width]) -> SIMD[
        dtype, simd_width
    ]:
        """
        Applies a SIMD-compatible binary function to two SIMD values.

        Parameters:
            dtype: The element type.
            simd_width: The SIMD width of the input and output.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            simd1: The first input SIMD value.
            simd2: The second input SIMD value.

        Returns:
            A new SIMD value containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor

            def main() raises:
                def add[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return a + b

                var a = SIMD[DType.int32, 4](1, 2, 3, 4)
                var b = SIMD[DType.int32, 4](10, 20, 30, 40)
                print(HostExecutor.apply_binary[DType.int32, 4, add](a, b))
            ```
        Output:
            ```
            [11, 22, 33, 44]
            ```
        """
        return kernel[dtype, simd_width](simd1, simd2)

    @staticmethod
    def apply_binary_float[
        dtype: DType,
        simd_width: Int,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
    ](simd1: SIMD[dtype, simd_width], simd2: SIMD[dtype, simd_width]) -> SIMD[
        dtype, simd_width
    ] where dtype.is_floating_point():
        """
        Applies a SIMD-compatible binary function that requires a
        floating-point `dtype` to two SIMD values.

        Parameters:
            dtype: The element type.
            simd_width: The SIMD width of the input and output.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            simd1: The first input SIMD value.
            simd2: The second input SIMD value.

        Returns:
            A new SIMD value containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor

            def main() raises:
                def mul[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w] where type.is_floating_point():
                    return a * b

                var a = SIMD[DType.float32, 4](1.5, 2.0, 3.0, 4.0)
                var b = SIMD[DType.float32, 4](2.0, 2.0, 2.0, 0.5)
                print(HostExecutor.apply_binary_float[DType.float32, 4, mul](a, b))
            ```
        Output:
            ```
            [3.0, 4.0, 6.0, 2.0]
            ```
        """
        return kernel[dtype, simd_width](simd1, simd2)

    @staticmethod
    def apply_unary_predicate[
        dtype: DType,
        simd_width: Int,
        kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
            DType.bool, simd_w
        ],
    ](simd: SIMD[dtype, simd_width]) -> SIMD[DType.bool, simd_width]:
        """
        Applies a SIMD-compatible unary predicate to a SIMD value.

        Parameters:
            dtype: The element type.
            simd_width: The SIMD width of the input and output.
            kernel: The SIMD-compatible unary predicate function to apply.

        Args:
            simd: The input SIMD value.

        Returns:
            A SIMD boolean value containing the predicate result.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor

            def main() raises:
                def is_positive[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w]) capturing -> SIMD[DType.bool, simd_w]:
                    return x.gt(SIMD[type, simd_w](0))

                var v = SIMD[DType.float64, 4](-1.0, 0.0, 2.0, 3.5)
                print(HostExecutor.apply_unary_predicate[DType.float64, 4, is_positive](v))
            ```
        Output:
            ```
            [False, False, True, True]
            ```
        """
        return kernel[dtype, simd_width](simd)

    @staticmethod
    def apply_binary_predicate[
        dtype: DType,
        simd_width: Int,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[DType.bool, simd_w],
    ](simd1: SIMD[dtype, simd_width], simd2: SIMD[dtype, simd_width]) -> SIMD[
        DType.bool, simd_width
    ]:
        """
        Applies a SIMD-compatible binary predicate to two SIMD values.

        Parameters:
            dtype: The element type.
            simd_width: The SIMD width of the input and output (should be 1 for SIMD).
            kernel: The SIMD-compatible binary predicate function to apply.

        Args:
            simd1: The first input SIMD value.
            simd2: The second input SIMD value.

        Returns:
            A SIMD boolean value containing the predicate result.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor

            def main() raises:
                def greater[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[DType.bool, simd_w]:
                    return a.gt(b)

                var a = SIMD[DType.int64, 4](1, 5, 3, 7)
                var b = SIMD[DType.int64, 4](2, 2, 3, 6)
                print(HostExecutor.apply_binary_predicate[DType.int64, 4, greater](a, b))
            ```
        Output:
            ```
            [False, True, False, True]
            ```
        """
        return kernel[dtype, simd_width](simd1, simd2)

    @staticmethod
    def apply_unary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
            type, simd_w
        ],
    ](array: NDArray[dtype]) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible unary function to an NDArray.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible function to apply.

        Args:
            array: The input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def double[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return x + x

                var arr = nm.array[nm.i64]("[1, 2, 3]")
                print(HostExecutor.apply_unary[DType.int64, double](arr))
            ```
        Output:
            ```
            [     2      4      6]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            if _broadcast_inner_stride_ok(array.strides, array.ndim):
                return _stride_walk_apply_unary[dtype, kernel](array)
            return Self.apply_unary[dtype, kernel](array.contiguous())

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array.ndim == 0:
            var result_array = _0darray(
                val=kernel[dtype, 1](array.unsafe_get(0))
            )
            return result_array^

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var num_tasks = _num_tasks_for(array.size, width)
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        if num_tasks == 1:
            _apply_unary_chunk[dtype, width, kernel](src, dst, 0, array.size)
        else:
            var chunk_size = (array.size + num_tasks - 1) // num_tasks

            def worker(tid: Int) {chunk_size, array, src, dst}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array.size)
                if end > start:
                    _apply_unary_chunk[dtype, width, kernel](
                        src, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_unary_float[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
            type, simd_w
        ] where type.is_floating_point(),
    ](array: NDArray[dtype]) raises -> NDArray[
        dtype
    ] where dtype.is_floating_point():
        """
        Applies a SIMD-compatible unary function that requires a
        floating-point `dtype` to an NDArray.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible function to apply.

        Args:
            array: The input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def sqrt_kernel[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w]) -> SIMD[type, simd_w] where type.is_floating_point():
                    return math.sqrt(x)

                var arr = nm.array[nm.f64]("[1.0, 4.0, 9.0]")
                print(HostExecutor.apply_unary_float[DType.float64, sqrt_kernel](arr))
            ```
        Output:
            ```
            [1.0000 2.0000 3.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            if _broadcast_inner_stride_ok(array.strides, array.ndim):
                return _stride_walk_apply_unary_float[dtype, kernel](array)
            return Self.apply_unary_float[dtype, kernel](array.contiguous())

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array.ndim == 0:
            var result_array = _0darray(
                val=kernel[dtype, 1](array.unsafe_get(0))
            )
            return result_array^

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var num_tasks = _num_tasks_for(array.size, width)
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        if num_tasks == 1:
            _apply_unary_chunk_float[dtype, width, kernel](
                src, dst, 0, array.size
            )
        else:
            var chunk_size = (array.size + num_tasks - 1) // num_tasks

            def worker(tid: Int) {chunk_size, array, src, dst}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array.size)
                if end > start:
                    _apply_unary_chunk_float[dtype, width, kernel](
                        src, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible binary function to two NDArrays.

        Parameters:
            dtype: The element type of the NDArrays.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            array1: The first input NDArray.
            array2: The second input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def add[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return a + b

                var a = nm.array[nm.i64]("[1, 2, 3]")
                var b = nm.array[nm.i64]("[10, 20, 30]")
                print(HostExecutor.apply_binary[DType.int64, add](a, b))
            ```
        Output:
            ```
            [    11     22     33]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """
        if not array1.is_c_contiguous() and not array2.is_c_contiguous():
            if (
                array1.shape == array2.shape
                and _broadcast_inner_stride_ok(array1.strides, array1.ndim)
                and _broadcast_inner_stride_ok(array2.strides, array2.ndim)
            ):
                return _stride_walk_apply_binary[dtype, kernel](array1, array2)
            return Self.apply_binary[dtype, kernel](
                array1.contiguous(), array2.contiguous()
            )

        if not array1.is_c_contiguous():
            if array1.shape == array2.shape and _broadcast_inner_stride_ok(
                array1.strides, array1.ndim
            ):
                return _stride_walk_apply_binary[dtype, kernel](array1, array2)
            return Self.apply_binary[dtype, kernel](array1.contiguous(), array2)
        if not array2.is_c_contiguous():
            if array1.shape == array2.shape and _broadcast_inner_stride_ok(
                array2.strides, array2.ndim
            ):
                return _stride_walk_apply_binary[dtype, kernel](array1, array2)
            return Self.apply_binary[dtype, kernel](array1, array2.contiguous())

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array1.ndim == 0:
            return Self.apply_binary[dtype, kernel](array1[], array2)
        if array2.ndim == 0:
            return Self.apply_binary[dtype, kernel](array1, array2[])

        if array1.shape != array2.shape:
            var common_shape = array1.shape.broadcast(array2.shape)
            return Self.apply_binary[dtype, kernel](
                broadcast_to(array1, common_shape),
                broadcast_to(array2, common_shape),
            )

        var result_array: NDArray[dtype] = NDArray[dtype](array1.shape)
        comptime width = simd_width_of[dtype]()
        var src1 = array1.unsafe_ptr()
        var src2 = array2.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(result_array.size, width)
        if num_tasks == 1:
            _apply_binary_chunk[dtype, width, kernel](
                src1, src2, dst, 0, result_array.size
            )
        else:
            var chunk_size = (result_array.size + num_tasks - 1) // num_tasks
            var res_arr_size = result_array.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, res_arr_size, src1, src2}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, res_arr_size)
                if end > start:
                    _apply_binary_chunk[dtype, width, kernel](
                        src1, src2, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary_float[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
    ](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
        dtype
    ] where dtype.is_floating_point():
        """
        Applies a SIMD-compatible binary function that requires a
        floating-point `dtype` to two NDArrays.

        Parameters:
            dtype: The element type of the NDArrays.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            array1: The first input NDArray.
            array2: The second input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def mul[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w] where type.is_floating_point():
                    return a * b

                var a = nm.array[nm.f64]("[1.0, 2.0, 3.0]")
                var b = nm.array[nm.f64]("[4.0, 5.0, 6.0]")
                print(HostExecutor.apply_binary_float[DType.float64, mul](a, b))
            ```
        Output:
            ```
            [4.0000 10.0000 18.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        if not array1.is_c_contiguous() and not array2.is_c_contiguous():
            if (
                array1.shape == array2.shape
                and _broadcast_inner_stride_ok(array1.strides, array1.ndim)
                and _broadcast_inner_stride_ok(array2.strides, array2.ndim)
            ):
                return _stride_walk_apply_binary_float[dtype, kernel](
                    array1, array2
                )
            return Self.apply_binary_float[dtype, kernel](
                array1.contiguous(), array2.contiguous()
            )

        if not array1.is_c_contiguous():
            if array1.shape == array2.shape and _broadcast_inner_stride_ok(
                array1.strides, array1.ndim
            ):
                return _stride_walk_apply_binary_float[dtype, kernel](
                    array1, array2
                )
            return Self.apply_binary_float[dtype, kernel](
                array1.contiguous(), array2
            )
        if not array2.is_c_contiguous():
            if array1.shape == array2.shape and _broadcast_inner_stride_ok(
                array2.strides, array2.ndim
            ):
                return _stride_walk_apply_binary_float[dtype, kernel](
                    array1, array2
                )
            return Self.apply_binary_float[dtype, kernel](
                array1, array2.contiguous()
            )

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array1.ndim == 0:
            return Self.apply_binary_float[dtype, kernel](array1[], array2)
        if array2.ndim == 0:
            return Self.apply_binary_float[dtype, kernel](array1, array2[])

        if array1.shape != array2.shape:
            var common_shape = array1.shape.broadcast(array2.shape)
            return Self.apply_binary_float[dtype, kernel](
                broadcast_to(array1, common_shape),
                broadcast_to(array2, common_shape),
            )

        var result_array: NDArray[dtype] = NDArray[dtype](array1.shape)
        comptime width = simd_width_of[dtype]()
        var src1 = array1.unsafe_ptr()
        var src2 = array2.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(result_array.size, width)
        if num_tasks == 1:
            _apply_binary_chunk_float[dtype, width, kernel](
                src1, src2, dst, 0, result_array.size
            )
        else:
            var chunk_size = (result_array.size + num_tasks - 1) // num_tasks
            var res_arr_size = result_array.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, res_arr_size, src1, src2}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, res_arr_size)
                if end > start:
                    _apply_binary_chunk_float[dtype, width, kernel](
                        src1, src2, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary_float[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
    ](array: NDArray[dtype], scalar: SIMD[dtype, 1]) raises -> NDArray[
        dtype
    ] where dtype.is_floating_point():
        """
        Applies a SIMD-compatible binary function that requires a
        floating-point `dtype` to an NDArray and a scalar.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            array: The input NDArray.
            scalar: The input scalar value.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def mul[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w] where type.is_floating_point():
                    return a * b

                var arr = nm.array[nm.f64]("[1.0, 2.0, 3.0]")
                print(HostExecutor.apply_binary_float[DType.float64, mul](arr, 2.5))
            ```
        Output:
            ```
            [2.5000 5.0000 7.5000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            return Self.apply_binary_float[dtype, kernel](
                array.contiguous(), scalar
            )

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array.ndim == 0:
            var result_array = _0darray(val=kernel[dtype, 1](array[], scalar))
            return result_array^

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(result_array.size, width)
        if num_tasks == 1:
            _apply_binary_scalar_chunk_float[
                dtype, width, kernel, scalar_first=False
            ](src, dst, scalar, 0, result_array.size)
        else:
            var chunk_size = (result_array.size + num_tasks - 1) // num_tasks
            var res_arr_size = result_array.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, res_arr_size, src, scalar}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, res_arr_size)
                if end > start:
                    _apply_binary_scalar_chunk_float[
                        dtype, width, kernel, scalar_first=False
                    ](src, dst, scalar, start, end)

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](array: NDArray[dtype], scalar: SIMD[dtype, 1]) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible binary function to an NDArray and a scalar.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            array: The input NDArray.
            scalar: The input scalar value.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def add[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return a + b

                var arr = nm.array[nm.i64]("[1, 2, 3]")
                print(HostExecutor.apply_binary[DType.int64, add](arr, 10))
            ```
        Output:
            ```
            [    11     12     13]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            return Self.apply_binary[dtype, kernel](array.contiguous(), scalar)

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array.ndim == 0:
            var result_array = _0darray(val=kernel[dtype, 1](array[], scalar))
            return result_array^

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(result_array.size, width)
        if num_tasks == 1:
            _apply_binary_scalar_chunk[
                dtype, width, kernel, scalar_first=False
            ](src, dst, scalar, 0, result_array.size)
        else:
            var chunk_size = (result_array.size + num_tasks - 1) // num_tasks
            var res_arr_size = result_array.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, res_arr_size, src, scalar}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, res_arr_size)
                if end > start:
                    _apply_binary_scalar_chunk[
                        dtype, width, kernel, scalar_first=False
                    ](src, dst, scalar, start, end)

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](scalar: SIMD[dtype, 1], array: NDArray[dtype]) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible binary function to a scalar and an NDArray.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            scalar: The input scalar value.
            array: The input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def sub[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return a - b

                var arr = nm.array[nm.i64]("[1, 2, 3]")
                print(HostExecutor.apply_binary[DType.int64, sub](100, arr))
            ```
        Output:
            ```
            [    99     98     97]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """

        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            return Self.apply_binary[dtype, kernel](scalar, array.contiguous())

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array.ndim == 0:
            var result_array = _0darray(val=kernel[dtype, 1](scalar, array[]))
            return result_array^

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(result_array.size, width)
        if num_tasks == 1:
            _apply_binary_scalar_chunk[dtype, width, kernel, scalar_first=True](
                src, dst, scalar, 0, result_array.size
            )
        else:
            var chunk_size = (result_array.size + num_tasks - 1) // num_tasks
            var res_arr_size = result_array.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, res_arr_size, src, scalar}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, res_arr_size)
                if end > start:
                    _apply_binary_scalar_chunk[
                        dtype, width, kernel, scalar_first=True
                    ](src, dst, scalar, start, end)

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary_float[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w] where type.is_floating_point(),
    ](scalar: SIMD[dtype, 1], array: NDArray[dtype]) raises -> NDArray[
        dtype
    ] where dtype.is_floating_point():
        """
        Applies a SIMD-compatible binary function that requires a
        floating-point `dtype` to a scalar and an NDArray.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            scalar: The input scalar value.
            array: The input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def sub_f[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) -> SIMD[type, simd_w] where type.is_floating_point():
                    return a - b

                var arr = nm.array[nm.f64]("[1.0, 2.0, 3.0]")
                print(HostExecutor.apply_binary_float[DType.float64, sub_f](10.0, arr))
            ```
        Output:
            ```
            [9.0000 8.0000 7.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """

        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            return Self.apply_binary_float[dtype, kernel](
                scalar, array.contiguous()
            )

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array.ndim == 0:
            var result_array = _0darray(val=kernel[dtype, 1](scalar, array[]))
            return result_array^

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(result_array.size, width)
        if num_tasks == 1:
            _apply_binary_scalar_chunk_float[
                dtype, width, kernel, scalar_first=True
            ](src, dst, scalar, 0, result_array.size)
        else:
            var chunk_size = (result_array.size + num_tasks - 1) // num_tasks
            var res_arr_size = result_array.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, res_arr_size, src, scalar}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, res_arr_size)
                if end > start:
                    _apply_binary_scalar_chunk_float[
                        dtype, width, kernel, scalar_first=True
                    ](src, dst, scalar, start, end)

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], Int
        ) thin -> SIMD[type, simd_w],
    ](array: NDArray[dtype], intval: Int) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible binary function to an NDArray and an Int scalar.

        Parameters:
            dtype: The element type of the NDArray.
            kernel: The SIMD-compatible binary function to apply.

        Args:
            array: The input NDArray.
            intval: The input integer value.

        Returns:
            A new NDArray containing the result of applying the function.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def add_int[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w], n: Int) capturing -> SIMD[type, simd_w]:
                    return x + SIMD[type, simd_w](n)

                var arr = nm.array[nm.i64]("[1, 2, 3]")
                print(HostExecutor.apply_binary[DType.int64, add_int](arr, 5))
            ```
        Output:
            ```
            [     6      7      8]
            1D-array  Shape: (3)  Strides: (1)  DType: i64  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            return Self.apply_binary[dtype, kernel](array.contiguous(), intval)

        var result_array: NDArray[dtype] = NDArray[dtype](array.shape)
        comptime width = simd_width_of[dtype]()
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(array.size, width)
        if num_tasks == 1:
            _apply_binary_int_chunk[dtype, width, kernel](
                src, dst, intval, 0, array.size
            )
        else:
            var chunk_size = (array.size + num_tasks - 1) // num_tasks
            var array_size = array.size

            def worker(tid: Int) {mut dst, chunk_size, array_size, src, intval}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array_size)
                if end > start:
                    _apply_binary_int_chunk[dtype, width, kernel](
                        src, dst, intval, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary_predicate[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[DType.bool, simd_w],
    ](array1: NDArray[dtype], array2: NDArray[dtype]) raises -> NDArray[
        DType.bool
    ]:
        """
        Applies a SIMD-compatible binary predicate to two NDArrays, returning a boolean NDArray.

        Parameters:
            dtype: The element type of the input NDArrays.
            kernel: The SIMD-compatible binary predicate function to apply.

        Args:
            array1: The first input NDArray.
            array2: The second input NDArray.

        Returns:
            A new boolean NDArray containing the result of the predicate.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def greater[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[DType.bool, simd_w]:
                    return a.gt(b)

                var a = nm.array[nm.i64]("[1, 5, 3]")
                var b = nm.array[nm.i64]("[2, 2, 3]")
                print(HostExecutor.apply_binary_predicate[DType.int64, greater](a, b))
            ```
        Output:
            ```
            [ False   True  False]
            1D-array  Shape: (3)  Strides: (1)  DType: boolean  order: C  own data: True
            ```
        """
        if not array1.is_c_contiguous() and not array2.is_c_contiguous():
            return Self.apply_binary_predicate[dtype, kernel](
                array1.contiguous(), array2.contiguous()
            )

        # View safety guard: ensure inputs are C-contiguous before SIMD access.
        if not array1.is_c_contiguous():
            return Self.apply_binary_predicate[dtype, kernel](
                array1.contiguous(), array2
            )
        if not array2.is_c_contiguous():
            return Self.apply_binary_predicate[dtype, kernel](
                array1, array2.contiguous()
            )

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array2.ndim == 0:
            return Self.apply_binary_predicate[dtype, kernel](array1, array2[])

        if array1.shape != array2.shape:
            # Shapes differ: broadcast both operands (zero-copy views) to
            # their common shape, then fall through to the equal-shape path.
            var common_shape = array1.shape.broadcast(array2.shape)
            return Self.apply_binary_predicate[dtype, kernel](
                broadcast_to(array1, common_shape),
                broadcast_to(array2, common_shape),
            )

        var result_array: NDArray[DType.bool] = NDArray[DType.bool](
            array1.shape
        )
        comptime width = simd_width_of[DType.bool]()
        var src1 = array1.unsafe_ptr()
        var src2 = array2.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(array1.size, width)
        if num_tasks == 1:
            _apply_binary_predicate_chunk[dtype, width, kernel](
                src1, src2, dst, 0, array1.size
            )
        else:
            var chunk_size = (array1.size + num_tasks - 1) // num_tasks
            var array_size = array1.size

            def worker(tid: Int) {mut dst, chunk_size, array_size, src1, src2}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array_size)
                if end > start:
                    _apply_binary_predicate_chunk[dtype, width, kernel](
                        src1, src2, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_binary_predicate[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[DType.bool, simd_w],
    ](array1: NDArray[dtype], scalar: SIMD[dtype, 1]) raises -> NDArray[
        DType.bool
    ]:
        """
        Applies a SIMD-compatible binary predicate to an NDArray and a scalar, returning a boolean NDArray.

        Parameters:
            dtype: The element type of the input NDArray.
            kernel: The SIMD-compatible binary predicate function to apply.

        Args:
            array1: The input NDArray.
            scalar: The input scalar value.

        Returns:
            A new boolean NDArray containing the result of the predicate.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def greater[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w]) capturing -> SIMD[DType.bool, simd_w]:
                    return a.gt(b)

                var arr = nm.array[nm.i64]("[1, 5, 3]")
                print(HostExecutor.apply_binary_predicate[DType.int64, greater](arr, 2))
            ```
        Output:
            ```
            [ False   True   True]
            1D-array  Shape: (3)  Strides: (1)  DType: boolean  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array1.is_c_contiguous():
            return Self.apply_binary_predicate[dtype, kernel](
                array1.contiguous(), scalar
            )

        # For 0darray (numojo scalar)
        # Treat it as a scalar and apply the function
        if array1.ndim == 0:
            var result_array = _0darray(val=kernel[dtype, 1](array1[], scalar))
            return result_array^

        var result_array: NDArray[DType.bool] = NDArray[DType.bool](
            array1.shape
        )
        comptime width = simd_width_of[DType.bool]()
        var src = array1.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(array1.size, width)
        if num_tasks == 1:
            _apply_binary_predicate_scalar_chunk[dtype, width, kernel](
                src, dst, scalar, 0, array1.size
            )
        else:
            var chunk_size = (array1.size + num_tasks - 1) // num_tasks
            var array_size = array1.size

            def worker(tid: Int) {mut dst, chunk_size, array_size, src, scalar}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array_size)
                if end > start:
                    _apply_binary_predicate_scalar_chunk[dtype, width, kernel](
                        src, dst, scalar, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_unary_predicate[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](SIMD[type, simd_w]) thin -> SIMD[
            DType.bool, simd_w
        ],
    ](array: NDArray[dtype]) raises -> NDArray[DType.bool]:
        """
        Applies a SIMD-compatible unary predicate to an NDArray, returning a boolean NDArray.

        Parameters:
            dtype: The element type of the input NDArray.
            kernel: The SIMD-compatible unary predicate function to apply.

        Args:
            array: The input NDArray.

        Returns:
            A new boolean NDArray containing the result of the predicate.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def is_positive[
                    type: DType, simd_w: Int
                ](x: SIMD[type, simd_w]) capturing -> SIMD[DType.bool, simd_w]:
                    return x.gt(SIMD[type, simd_w](0))

                var arr = nm.array[nm.f64]("[-1.0, 0.0, 2.0, 3.5]")
                print(HostExecutor.apply_unary_predicate[DType.float64, is_positive](arr))
            ```
        Output:
            ```
            [ False  False   True   True]
            1D-array  Shape: (4)  Strides: (1)  DType: boolean  order: C  own data: True
            ```
        """
        # View safety guard: ensure input is C-contiguous before SIMD access.
        if not array.is_c_contiguous():
            return Self.apply_unary_predicate[dtype, kernel](array.contiguous())

        var result_array: NDArray[DType.bool] = NDArray[DType.bool](array.shape)
        comptime width = simd_width_of[DType.bool]()
        var src = array.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(array.size, width)
        if num_tasks == 1:
            _apply_unary_predicate_chunk[dtype, width, kernel](
                src, dst, 0, array.size
            )
        else:
            var chunk_size = (array.size + num_tasks - 1) // num_tasks
            var array_size = array.size

            def worker(tid: Int) {mut dst, chunk_size, array_size, src}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array_size)
                if end > start:
                    _apply_unary_predicate_chunk[dtype, width, kernel](
                        src, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_ternary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](
        array1: NDArray[dtype], array2: NDArray[dtype], array3: NDArray[dtype]
    ) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible ternary function to three NDArrays.

        Parameters:
            dtype: The element type of the NDArrays.
            kernel: The SIMD-compatible ternary function to apply.

        Args:
            array1: The first input NDArray.
            array2: The second input NDArray.
            array3: The third input NDArray.

        Returns:
            A new NDArray containing the result of applying the function.

        Raises:
            NumojoError: If the input arrays do not all have the same shape.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def fma[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w], c: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return a * b + c

                var a = nm.array[nm.f64]("[1.0, 2.0, 3.0]")
                var b = nm.array[nm.f64]("[4.0, 5.0, 6.0]")
                var c = nm.array[nm.f64]("[7.0, 8.0, 9.0]")
                print(HostExecutor.apply_ternary[DType.float64, fma](a, b, c))
            ```
        Output:
            ```
            [11.0000 18.0000 27.0000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        if (
            not array1.is_c_contiguous()
            and not array2.is_c_contiguous()
            and not array3.is_c_contiguous()
        ):
            return Self.apply_ternary[dtype, kernel](
                array1.contiguous(), array2.contiguous(), array3.contiguous()
            )

        if not array1.is_c_contiguous():
            return Self.apply_ternary[dtype, kernel](
                array1.contiguous(), array2, array3
            )
        if not array2.is_c_contiguous():
            return Self.apply_ternary[dtype, kernel](
                array1, array2.contiguous(), array3
            )
        if not array3.is_c_contiguous():
            return Self.apply_ternary[dtype, kernel](
                array1, array2, array3.contiguous()
            )

        if array1.shape != array2.shape and array1.shape != array3.shape:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "Shape Mismatch error shapes must match for this"
                        " function"
                    ),
                    location="HostExecutor.apply_ternary",
                )
            )

        var result_array: NDArray[dtype] = NDArray[dtype](array1.shape)
        comptime width = simd_width_of[dtype]()
        var src1 = array1.unsafe_ptr()
        var src2 = array2.unsafe_ptr()
        var src3 = array3.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(array1.size, width)
        if num_tasks == 1:
            _apply_ternary_chunk[dtype, width, kernel](
                src1, src2, src3, dst, 0, array1.size
            )
        else:
            var chunk_size = (array1.size + num_tasks - 1) // num_tasks
            var array_size = array1.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, array_size, src1, src2, src3}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array_size)
                if end > start:
                    _apply_ternary_chunk[dtype, width, kernel](
                        src1, src2, src3, dst, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^

    @staticmethod
    def apply_ternary[
        dtype: DType,
        kernel: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w], SIMD[type, simd_w]
        ) thin -> SIMD[type, simd_w],
    ](
        array1: NDArray[dtype], array2: NDArray[dtype], scalar: SIMD[dtype, 1]
    ) raises -> NDArray[dtype]:
        """
        Applies a SIMD-compatible ternary function to two NDArrays and a scalar.

        Parameters:
            dtype: The element type of the input NDArrays.
            kernel: The SIMD-compatible ternary function to apply.

        Args:
            array1: The first input NDArray.
            array2: The second input NDArray.
            scalar: The input scalar value.

        Returns:
            A new NDArray containing the result of applying the function.

        Raises:
            NumojoError: If the input arrays do not all have the same shape.

        Examples:
            ```mojo
            from std import math
            from numojo.prelude import *
            from numojo.routines import HostExecutor
            import numojo as nm

            def main() raises:
                def fma[
                    type: DType, simd_w: Int
                ](a: SIMD[type, simd_w], b: SIMD[type, simd_w], c: SIMD[type, simd_w]) capturing -> SIMD[type, simd_w]:
                    return a * b + c

                var a = nm.array[nm.f64]("[1.0, 2.0, 3.0]")
                var b = nm.array[nm.f64]("[4.0, 5.0, 6.0]")
                print(HostExecutor.apply_ternary[DType.float64, fma](a, b, SIMD[DType.float64, 1](0.5)))
            ```
        Output:
            ```
            [4.5000 10.5000 18.5000]
            1D-array  Shape: (3)  Strides: (1)  DType: f64  order: C  own data: True
            ```
        """
        if not array1.is_c_contiguous() and not array2.is_c_contiguous():
            return Self.apply_ternary[dtype, kernel](
                array1.contiguous(), array2.contiguous(), scalar
            )

        if not array1.is_c_contiguous():
            return Self.apply_ternary[dtype, kernel](
                array1.contiguous(), array2, scalar
            )
        if not array2.is_c_contiguous():
            return Self.apply_ternary[dtype, kernel](
                array1, array2.contiguous(), scalar
            )

        if array1.shape != array2.shape:
            raise Error(
                NumojoError(
                    category="shape",
                    message=(
                        "Shape Mismatch error shapes must match for this"
                        " function"
                    ),
                    location="HostExecutor.apply_ternary",
                )
            )

        var result_array: NDArray[dtype] = NDArray[dtype](array1.shape)
        comptime width = simd_width_of[dtype]()
        var src1 = array1.unsafe_ptr()
        var src2 = array2.unsafe_ptr()
        var dst = result_array.unsafe_ptr()

        var num_tasks = _num_tasks_for(array1.size, width)
        if num_tasks == 1:
            _apply_ternary_scalar_chunk[dtype, width, kernel](
                src1, src2, dst, scalar, 0, array1.size
            )
        else:
            var chunk_size = (array1.size + num_tasks - 1) // num_tasks
            var array1_size = array1.size

            def worker(
                tid: Int,
            ) {mut dst, chunk_size, array1_size, src1, src2, scalar}:
                var start = tid * chunk_size
                var end = min(start + chunk_size, array1_size)
                if end > start:
                    _apply_ternary_scalar_chunk[dtype, width, kernel](
                        src1, src2, dst, scalar, start, end
                    )

            parallelize(worker, num_tasks)

        return result_array^


# This provides a way to bypass bitpacking issues with Bool
def bool_simd_store[
    ptr_origin: MutOrigin,
    //,
    simd_width: Int,
](
    ptr: Pointer[Scalar[DType.bool], ptr_origin],
    start: Int,
    val: SIMD[DType.bool, simd_width],
):
    """
    Workaround function for storing bools from a SIMD vector into an UnsafePointer.

    Parameters:
        ptr_origin: Origin of the pointer.
        simd_width: The SIMD width of the stored value.

    Args:
        ptr: Pointer to be written to.
        start: Start position in the pointer.
        val: SIMD boolean value to store.

    Examples:
        ```mojo
        from std import math
        from numojo.prelude import *
        from numojo.routines import HostExecutor
        import numojo as nm
        from numojo.routines.operations.backend import bool_simd_store


        def main() raises:
            var out = nm.zeros[nm.boolean](Shape(4))
            bool_simd_store[4](out.unsafe_ptr(), 0, SIMD[DType.bool, 4](True, False, True, False))
            print(out)
        ```
    Output:
        ```
        [  True  False   True  False]
        1D-array  Shape: (4)  Strides: (1)  DType: boolean  order: C  own data: True
        ```
    """
    (ptr.unsafe_offset(start)).unsafe_strided_store[width=simd_width](
        val=val, stride=1
    )

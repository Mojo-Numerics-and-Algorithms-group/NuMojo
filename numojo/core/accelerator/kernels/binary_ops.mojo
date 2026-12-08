# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator binary op kernels
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Binary Ops Kernels (numojo.core.accelerator.kernels.binary_ops).
================================================================
GPU kernels for binary operations.

GPU kernel functions and launch helpers for element-wise binary operations
on contiguous AcceleratorNDArray buffers.

Exports
-------
- `ADD`, `SUB`, `MUL`, `DIV`: Op codes selecting which operation
  `binary_op_kernel`/`launch_binary_op` perform.
- `binary_op_kernel`: GPU kernel body for an element-wise binary op.
- `launch_config`: Grid/block sizing for a one-thread-per-element launch.
- `launch_binary_op`: Launches `binary_op_kernel` over a pair of buffers.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.gpu import (
    block_dim,
    block_idx,
    thread_idx,
)
from max.gpu.host import DeviceContext


comptime ADD = 0
comptime SUB = 1
comptime MUL = 2
comptime DIV = 3


@always_inline
def _binary_op[
    dtype: DType, op_code: Int
](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    comptime if op_code == ADD:
        return a + b
    elif op_code == SUB:
        return a - b
    elif op_code == MUL:
        return a * b
    else:
        return a / b


def binary_op_kernel[
    dtype: DType, op_code: Int
](
    result: Pointer[Scalar[dtype], MutAnyOrigin],
    a: Pointer[Scalar[dtype], MutAnyOrigin],
    b: Pointer[Scalar[dtype], MutAnyOrigin],
    size: Int64,
):
    """GPU kernel body for `result[i] = op(a[i], b[i])`, one thread per element.

    `op_code` picks the operation at compile time via `_binary_op`; each
    thread computes its own flat index and writes a single output
    element, so `result`, `a`, and `b` must be contiguous device buffers
    of at least `size` elements. Not meant to be called directly;
    `launch_binary_op` dispatches it.

    Parameters:
        dtype: The element type.
        op_code: Which operation to apply (`ADD`, `SUB`, `MUL`, or `DIV`).

    Args:
        result: Output buffer, same length as `a` and `b`.
        a: First input buffer.
        b: Second input buffer.
        size: Number of elements to process.

    Examples:
        Invoked by `launch_binary_op`, not called directly.
    """
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        result[unsafe_offset=Int(i)] = _binary_op[dtype, op_code](
            a[unsafe_offset=Int(i)], b[unsafe_offset=Int(i)]
        )


def launch_config(size: Int) -> Tuple[Int, Int]:
    """Compute (grid_dim, block_dim) for a one-thread-per-element launch.

    Args:
        size: Number of elements the kernel needs to cover.

    Returns:
        A tuple of (number of blocks, threads per block).

    Examples:
        `var grid_dim, block_dim = launch_config(size)`.
    """
    comptime threads_per_block = 256
    var num_blocks = (size + threads_per_block - 1) // threads_per_block
    return (max(1, num_blocks), threads_per_block)


def launch_binary_op[
    dtype: DType, op_code: Int
](
    context: DeviceContext,
    result: Pointer[Scalar[dtype], MutAnyOrigin],
    a: Pointer[Scalar[dtype], MutAnyOrigin],
    b: Pointer[Scalar[dtype], MutAnyOrigin],
    size: Int,
    sync: Bool = True,
) raises:
    """Apply a binary op to `a` and `b` into `result` on the GPU.

    Picks a grid/block configuration for `size`, enqueues
    `binary_op_kernel`, and optionally blocks until it finishes.

    Parameters:
        dtype: The element type.
        op_code: Which operation to apply (`ADD`, `SUB`, `MUL`, or `DIV`).

    Args:
        context: The device context to enqueue the kernel on.
        result: Output buffer, same length as `a` and `b`.
        a: First input buffer.
        b: Second input buffer.
        size: Number of elements to process.
        sync: Whether to call `context.synchronize()` before returning.
            Defaults to `True`; pass `False` to overlap this launch with
            other work and synchronize later yourself.

    Examples:
        `launch_binary_op[dtype, ADD](context, result_ptr, a_ptr, b_ptr,
        size)`.
    """
    var grid_dim: Int
    var block_dim: Int
    grid_dim, block_dim = launch_config(size)
    context.enqueue_function[binary_op_kernel[dtype, op_code]](
        result,
        a,
        b,
        Int64(size),
        grid_dim=grid_dim,
        block_dim=block_dim,
    )
    if sync:
        context.synchronize()

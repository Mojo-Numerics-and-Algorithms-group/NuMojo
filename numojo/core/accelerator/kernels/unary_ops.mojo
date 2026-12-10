# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator unary op kernels
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Unary Ops Kernels (numojo.core.accelerator.kernels.unary_ops).
==============================================================
GPU kernels for unary operations.

GPU kernel functions and launch helpers for element-wise unary operations
on contiguous AcceleratorNDArray buffers.

Exports
-------
- `neg_kernel`: GPU kernel body for element-wise negation.
- `launch_neg`: Launches `neg_kernel` over a buffer.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from max.gpu import (
    block_dim,
    block_idx,
    thread_idx,
)

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.gpu.host import DeviceContext

# ===----------------------------------------------------------------------=== #
# Local
# ===----------------------------------------------------------------------=== #
from .binary_ops import launch_config


def neg_kernel[
    dtype: DType
](
    result: Pointer[Scalar[dtype], MutAnyOrigin],
    a: Pointer[Scalar[dtype], MutAnyOrigin],
    size: Int64,
):
    """GPU kernel body for `result[i] = -a[i]`, one thread per element.

    Each thread computes its own flat index from the built-in thread/block
    coordinates and writes a single output element, so `result` and `a`
    must be contiguous device buffers of at least `size` elements. Not
    meant to be called directly; `launch_neg` dispatches it.

    Parameters:
        dtype: The element type.

    Args:
        result: Output buffer, same length as `a`.
        a: Input buffer to negate.
        size: Number of elements to process.

    Examples:
        Invoked by `launch_neg`, not called directly.
    """
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        result[unsafe_offset=Int(i)] = -a[unsafe_offset=Int(i)]


def launch_neg[
    dtype: DType
](
    context: DeviceContext,
    result: Pointer[Scalar[dtype], MutAnyOrigin],
    a: Pointer[Scalar[dtype], MutAnyOrigin],
    size: Int,
    sync: Bool = True,
) raises:
    """Negate `a` into `result` on the GPU, `size` elements at a time.

    Picks a grid/block configuration for `size`, enqueues `neg_kernel`,
    and optionally blocks until it finishes.

    Parameters:
        dtype: The element type.

    Args:
        context: The device context to enqueue the kernel on.
        result: Output buffer, same length as `a`.
        a: Input buffer to negate.
        size: Number of elements to process.
        sync: Whether to call `context.synchronize()` before returning.
            Defaults to `True`; pass `False` to overlap this launch with
            other work and synchronize later yourself.

    Examples:
        `launch_neg[dtype](context, result_ptr, a_ptr, size)`.
    """
    var grid_dim: Int
    var block_dim: Int
    grid_dim, block_dim = launch_config(size)
    context.enqueue_function[neg_kernel[dtype]](
        result,
        a,
        Int64(size),
        grid_dim=grid_dim,
        block_dim=block_dim,
    )
    if sync:
        context.synchronize()

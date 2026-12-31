# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator kernels
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Accelerator kernels (numojo.core.accelerator.kernels).
======================================================
CPU/GPU kernel functions for `AcceleratorNDArray` operation dispatch.

Exports
-------
- Elementwise operations: `elementwise_into`, `launch_config`.
- Reduction operations: `sum_reduce_kernel`, `launch_sum_reduce`.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from .elementwise import (
    elementwise_into,
    launch_config,
)
from .reduction_ops import (
    launch_sum_reduce,
    sum_reduce_kernel,
)

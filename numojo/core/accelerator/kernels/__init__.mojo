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
- Reduction operations: `reduce_all`, `reduce_axis_into`.
- Matrix multiplication: `matmul_into`.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from .elementwise import (
    elementwise_into,
    launch_config,
)
from .matmul import matmul_into
from .reduction_ops import (
    reduce_all,
    reduce_axis_into,
)

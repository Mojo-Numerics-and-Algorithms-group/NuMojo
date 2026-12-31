# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator (GPU) support
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Accelerator (numojo.core.accelerator).
======================================
Accelerator (GPU) support namespace for NuMojo.

Exports
-------
- `NDArrayLike`: Common read-only accelerator-array interface.
- `AcceleratorNDArrayView`: Borrowed accelerator-array view.
- `elementwise_into`: In-place unary and binary elementwise kernel dispatch.
- `reduce_all`, `reduce_axis_into`: Full-array and single-axis reductions.
- `matmul_into`: Matrix multiplication kernel dispatch.
- `Device`: Abstract device interface.
- `DeviceHandle`: Handle for device instances.
- `DeviceSpec`: Device specification and capabilities.
- `shared_device_context`: Lazily shared context for a physical GPU.
- `cpu`: CPU device instance.
- `cuda`: CUDA device instance.
- `mps`: Metal Performance Shaders device instance.
- `rocm`: ROCm device instance.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from .array_like import NDArrayLike
from .device import (
    cpu,
    cuda,
    Device,
    DeviceHandle,
    DeviceSpec,
    mps,
    rocm,
    shared_device_context,
)
from .kernels.elementwise import elementwise_into
from .kernels.matmul import matmul_into
from .kernels.reduction_ops import reduce_all, reduce_axis_into
from .ndarray_view import AcceleratorNDArrayView

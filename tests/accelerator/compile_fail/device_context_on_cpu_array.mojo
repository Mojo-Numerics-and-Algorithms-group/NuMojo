# ===----------------------------------------------------------------------=== #
# NuMojo: compile-fail case, run by tests/test_accelerator_compile_fail.sh.
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# ===----------------------------------------------------------------------=== #
# A CPU array has no GPU device context.
# EXPECT-ERROR: This method is only valid for GPU devices

from numojo.core.accelerator.device import Device
from numojo.core.accelerator_ndarray import zeros
from numojo.core.layout.ndlayout import Shape


def main() raises:
    var array = zeros[DType.float32, Device.CPU](Shape(2))
    _ = array.device_context()

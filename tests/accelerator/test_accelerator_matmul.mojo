# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator matmul kernel tests
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Accelerator matmul tests (tests.accelerator.test_accelerator_matmul).
========================================================================
Tests `matmul`, `matmul_into`, `AcceleratorNDArray.matmul`, and `@` across CPU
(2D, 1D, batched, zero-sized dims, error cases) and GPU (async chaining).

Exports
-------
- CPU and GPU unit tests for matrix multiplication.
- `main`: Runs all discovered tests.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.testing import TestSuite, assert_raises
from std.testing.testing import assert_equal, assert_true

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator.device import Device, is_accelerator_available
from numojo.core.accelerator_ndarray import (
    AcceleratorNDArray,
    arange,
    matmul,
    matmul_into,
    zeros,
)
from numojo.core.layout.ndlayout import Shape


def test_matmul_2d_cpu() raises:
    var a_owner = arange[DType.float32, Device.CPU](6.0)
    var a = a_owner.reshape(Shape(2, 3))
    var b_owner = arange[DType.float32, Device.CPU](6.0)
    var b = b_owner.reshape(Shape(3, 2))

    var expected00 = Float32(0 * 0 + 1 * 2 + 2 * 4)
    var expected01 = Float32(0 * 1 + 1 * 3 + 2 * 5)
    var expected10 = Float32(3 * 0 + 4 * 2 + 5 * 4)
    var expected11 = Float32(3 * 1 + 4 * 3 + 5 * 5)

    var c = matmul(a, b)
    assert_equal(c.shape()[0], 2, "matmul shape dim0")
    assert_equal(c.shape()[1], 2, "matmul shape dim1")
    assert_equal(c.item(0, 0), expected00, "matmul (0,0)")
    assert_equal(c.item(0, 1), expected01, "matmul (0,1)")
    assert_equal(c.item(1, 0), expected10, "matmul (1,0)")
    assert_equal(c.item(1, 1), expected11, "matmul (1,1)")

    var a_square_owner = AcceleratorNDArray[DType.float32, Device.CPU](
        Shape(2, 2)
    )
    for i in range(4):
        a_square_owner.itemset(i, Float32(i))
    var at = a_square_owner @ a_square_owner
    var am = a_square_owner.matmul(a_square_owner)
    assert_equal(at.item(0, 0), am.item(0, 0), "__matmul__ matches .matmul")
    assert_equal(at.item(0, 1), am.item(0, 1), "__matmul__ matches .matmul")

    var out = zeros[DType.float32, Device.CPU](Shape(2, 2))
    matmul_into(a, b, out)
    assert_equal(out.item(0, 0), expected00, "matmul_into (0,0)")
    assert_equal(out.item(1, 1), expected11, "matmul_into (1,1)")


def test_matmul_1d_cpu() raises:
    var v1 = AcceleratorNDArray[DType.float32, Device.CPU](Shape(3))
    var v2 = AcceleratorNDArray[DType.float32, Device.CPU](Shape(3))
    for i in range(3):
        v1.itemset(i, Float32(i + 1))
        v2.itemset(i, Float32(i + 1))

    var dot = matmul(v1, v2)
    assert_equal(dot.ndim(), 0, "1D@1D dot result is 0-D")
    assert_equal(dot.item(0), Float32(1 + 4 + 9), "1D@1D dot value")

    var mat_owner = arange[DType.float32, Device.CPU](6.0)
    var mat = mat_owner.reshape(Shape(2, 3))
    var mat_at_v = matmul(mat, v1)
    assert_equal(mat_at_v.ndim(), 1, "2D@1D result rank")
    assert_equal(mat_at_v.shape()[0], 2, "2D@1D result shape")
    assert_equal(
        mat_at_v.item(0), Float32(0 * 1 + 1 * 2 + 2 * 3), "2D@1D row0"
    )
    assert_equal(
        mat_at_v.item(1), Float32(3 * 1 + 4 * 2 + 5 * 3), "2D@1D row1"
    )

    var mat2_owner = arange[DType.float32, Device.CPU](6.0)
    var mat2 = mat2_owner.reshape(Shape(3, 2))
    var v_at_mat = matmul(v1, mat2)
    assert_equal(v_at_mat.ndim(), 1, "1D@2D result rank")
    assert_equal(v_at_mat.shape()[0], 2, "1D@2D result shape")
    assert_equal(
        v_at_mat.item(0), Float32(1 * 0 + 2 * 2 + 3 * 4), "1D@2D value0"
    )
    assert_equal(
        v_at_mat.item(1), Float32(1 * 1 + 2 * 3 + 3 * 5), "1D@2D value1"
    )


def test_matmul_batched_cpu() raises:
    var a_owner = arange[DType.float32, Device.CPU](12.0)
    var a = a_owner.reshape(Shape(2, 2, 3))
    var b_owner = arange[DType.float32, Device.CPU](18.0)
    var b = b_owner.reshape(Shape(2, 3, 3))

    var c = matmul(a, b)
    assert_equal(c.shape()[0], 2, "batched matmul batch dim")
    assert_equal(c.shape()[1], 2, "batched matmul m dim")
    assert_equal(c.shape()[2], 3, "batched matmul n dim")
    # a[0] @ b[0] and a[1] @ b[1], verified against NumPy.
    assert_equal(c.item(0, 0, 0), Float32(15.0), "batch0 (0,0)")
    assert_equal(c.item(0, 1, 2), Float32(66.0), "batch0 (1,2)")
    assert_equal(c.item(1, 0, 0), Float32(258.0), "batch1 (0,0)")
    assert_equal(c.item(1, 1, 2), Float32(426.0), "batch1 (1,2)")


def test_matmul_batch_broadcast_cpu() raises:
    # (2, 1, 3, 4) @ (1, 2, 4, 2) -> (2, 2, 3, 2), broadcasting both batch
    # axes against each other.
    var a_owner = arange[DType.float32, Device.CPU](24.0)
    var a = a_owner.reshape(Shape(2, 1, 3, 4))
    var b_owner = arange[DType.float32, Device.CPU](16.0)
    var b = b_owner.reshape(Shape(1, 2, 4, 2))

    var c = matmul(a, b)
    assert_equal(c.shape()[0], 2, "broadcast batch dim0")
    assert_equal(c.shape()[1], 2, "broadcast batch dim1")
    assert_equal(c.item(0, 0, 0, 0), Float32(28.0), "broadcast (0,0,0,0)")
    assert_equal(c.item(0, 0, 1, 1), Float32(98.0), "broadcast (0,0,1,1)")
    assert_equal(c.item(1, 1, 2, 0), Float32(956.0), "broadcast (1,1,2,0)")
    assert_equal(c.item(1, 1, 2, 1), Float32(1042.0), "broadcast (1,1,2,1)")

    # (2, 3, 4) @ (4, 2) -> (2, 3, 2): a non-batched rhs broadcasts across
    # every batch slice of a batched lhs.
    var a2_owner = arange[DType.float32, Device.CPU](24.0)
    var a2 = a2_owner.reshape(Shape(2, 3, 4))
    var b2_owner = arange[DType.float32, Device.CPU](8.0)
    var b2 = b2_owner.reshape(Shape(4, 2))

    var c2 = matmul(a2, b2)
    assert_equal(c2.shape()[0], 2, "rhs-broadcast shape dim0")
    assert_equal(c2.item(0, 0, 0), Float32(28.0), "rhs-broadcast (0,0,0)")
    assert_equal(c2.item(1, 2, 1), Float32(354.0), "rhs-broadcast (1,2,1)")

    # (0, 3, 4) @ (1, 4, 2) -> (0, 3, 2): a zero batch dim must broadcast
    # against a `1` batch dim as `0`, not `1` (NumPy semantics).
    var a3 = zeros[DType.float32, Device.CPU](Shape(0, 3, 4))
    var b3 = zeros[DType.float32, Device.CPU](Shape(1, 4, 2))
    var c3 = matmul(a3, b3)
    assert_equal(c3.shape()[0], 0, "zero-batch broadcast dim0")
    assert_equal(c3.shape()[1], 3, "zero-batch broadcast dim1")
    assert_equal(c3.shape()[2], 2, "zero-batch broadcast dim2")


def test_matmul_2d_cpu_float64() raises:
    var a_owner = arange[DType.float64, Device.CPU](6.0)
    var a = a_owner.reshape(Shape(2, 3))
    var b_owner = arange[DType.float64, Device.CPU](6.0)
    var b = b_owner.reshape(Shape(3, 2))

    var c = matmul(a, b)
    assert_equal(c.item(0, 0), Float64(0 * 0 + 1 * 2 + 2 * 4), "f64 (0,0)")
    assert_equal(c.item(1, 1), Float64(3 * 1 + 4 * 3 + 5 * 5), "f64 (1,1)")


def test_matmul_zero_sized_cpu() raises:
    var a = zeros[DType.float32, Device.CPU](Shape(2, 0))
    var b = zeros[DType.float32, Device.CPU](Shape(0, 3))
    var c = matmul(a, b)
    assert_equal(c.shape()[0], 2, "zero-K matmul shape dim0")
    assert_equal(c.shape()[1], 3, "zero-K matmul shape dim1")
    assert_equal(c.item(0, 0), Float32(0.0), "zero-K matmul fills zero")

    var empty_batch_a = zeros[DType.float32, Device.CPU](Shape(0, 2, 3))
    var empty_batch_b = zeros[DType.float32, Device.CPU](Shape(0, 3, 2))
    var empty_batch_c = matmul(empty_batch_a, empty_batch_b)
    assert_equal(empty_batch_c.size(), 0, "zero-batch matmul is empty")


def test_matmul_errors_cpu() raises:
    var a = zeros[DType.float32, Device.CPU](Shape(2, 3))
    var b = zeros[DType.float32, Device.CPU](Shape(4, 2))
    with assert_raises():
        _ = matmul(a, b)

    var scalar = zeros[DType.float32, Device.CPU](Shape())
    with assert_raises():
        _ = matmul(scalar, a)

    var transposed = a.view().transpose()
    var out = zeros[DType.float32, Device.CPU](Shape(3, 3))
    with assert_raises():
        matmul_into(transposed, transposed, out)

    var wrong_shape_out = zeros[DType.float32, Device.CPU](Shape(2, 5))
    with assert_raises():
        matmul_into(a, zeros[DType.float32, Device.CPU](Shape(3, 2)), wrong_shape_out)


def _run_gpu_matmul_tests[device: Device]() raises:
    var a_cpu_owner = arange[DType.float32, Device.CPU](6.0)
    var a_cpu = a_cpu_owner.reshape(Shape(2, 3))
    var b_cpu_owner = arange[DType.float32, Device.CPU](6.0)
    var b_cpu = b_cpu_owner.reshape(Shape(3, 2))
    var c_cpu = matmul(a_cpu, b_cpu)

    var a_gpu_owner = a_cpu_owner.to[device]()
    var a_gpu = a_gpu_owner.reshape(Shape(2, 3))
    var b_gpu_owner = b_cpu_owner.to[device]()
    var b_gpu = b_gpu_owner.reshape(Shape(3, 2))

    var c_gpu = matmul(a_gpu, b_gpu)
    c_gpu.synchronize()
    var c_gpu_host = c_gpu.to_host()
    assert_equal(c_gpu_host.item(0, 0), c_cpu.item(0, 0), "gpu matmul (0,0)")
    assert_equal(c_gpu_host.item(1, 1), c_cpu.item(1, 1), "gpu matmul (1,1)")

    # Async chaining: matmul feeding directly into another matmul, with a
    # single sync only at the final host read-back.
    var chained = matmul(matmul(a_gpu, b_gpu), a_gpu)
    chained.synchronize()
    var chained_host = chained.to_host()
    var chained_cpu = matmul(matmul(a_cpu, b_cpu), a_cpu)
    assert_equal(
        chained_host.item(0, 0),
        chained_cpu.item(0, 0),
        "gpu chained matmul matches cpu",
    )

    # Batched 3D matmul on GPU.
    var batch_a_cpu_owner = arange[DType.float32, Device.CPU](12.0)
    var batch_a_cpu = batch_a_cpu_owner.reshape(Shape(2, 2, 3))
    var batch_b_cpu_owner = arange[DType.float32, Device.CPU](18.0)
    var batch_b_cpu = batch_b_cpu_owner.reshape(Shape(2, 3, 3))
    var batch_c_cpu = matmul(batch_a_cpu, batch_b_cpu)

    var batch_a_gpu = batch_a_cpu_owner.to[device]().reshape(Shape(2, 2, 3))
    var batch_b_gpu = batch_b_cpu_owner.to[device]().reshape(Shape(2, 3, 3))
    var batch_c_gpu_host = matmul(batch_a_gpu, batch_b_gpu).to_host()
    assert_equal(
        batch_c_gpu_host.item(0, 0, 0),
        batch_c_cpu.item(0, 0, 0),
        "gpu batched matmul (0,0,0)",
    )
    assert_equal(
        batch_c_gpu_host.item(1, 1, 2),
        batch_c_cpu.item(1, 1, 2),
        "gpu batched matmul (1,1,2)",
    )

    # `k == 0` on GPU must zero-fill asynchronously rather than crash.
    var zero_k_a = zeros[DType.float32, device](Shape(2, 0))
    var zero_k_b = zeros[DType.float32, device](Shape(0, 3))
    var zero_k_c = matmul(zero_k_a, zero_k_b)
    zero_k_c.synchronize()
    var zero_k_host = zero_k_c.to_host()
    assert_equal(zero_k_host.item(0, 0), Float32(0.0), "gpu k=0 fills zero")
    assert_equal(zero_k_host.item(1, 2), Float32(0.0), "gpu k=0 fills zero")


def test_matmul_gpu_when_available() raises:
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_matmul_tests[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_matmul_tests[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_matmul_tests[Device.MPS]()
    else:
        assert_true(True, "no gpu available; gpu matmul tests skipped")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

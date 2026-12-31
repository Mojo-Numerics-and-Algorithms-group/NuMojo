# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator reduction kernel tests
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Accelerator reduction tests (tests.accelerator.test_accelerator_reductions).
==============================================================================
Tests `sum`, `prod`, `max`, `min`, `mean` (full-array and single-axis) across
CPU (contiguous, strided/transposed views, float32/float64/int32) and GPU
(contiguous, small/large N, async chaining).

Exports
-------
- CPU and GPU unit tests for the reduction free functions and methods.
- `main`: Runs all discovered tests.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.testing import TestSuite, assert_raises
from std.testing.testing import assert_almost_equal, assert_equal, assert_true

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
import numojo.core.accelerator.kernels as kernels
from numojo.core.accelerator.device import Device, is_accelerator_available
from numojo.core.accelerator_ndarray import (
    AcceleratorNDArray,
    arange,
    max,
    mean,
    min,
    prod,
    sum,
    zeros,
)
from numojo.core.layout.ndlayout import Shape


def test_sum_prod_full_cpu_float32() raises:
    var a = zeros[DType.float32, Device.CPU](Shape(5))
    for i in range(5):
        a.itemset(i, Float32(i + 1))

    assert_equal(sum(a), Float32(15.0), "free sum")
    assert_equal(a.sum(), Float32(15.0), "method sum")
    assert_equal(prod(a), Float32(120.0), "free prod")
    assert_equal(a.prod(), Float32(120.0), "method prod")


def test_max_min_mean_full_cpu_float64() raises:
    var a = zeros[DType.float64, Device.CPU](Shape(4))
    a.itemset(0, 3.0)
    a.itemset(1, -1.0)
    a.itemset(2, 7.0)
    a.itemset(3, 2.0)

    assert_equal(a.max(), Float64(7.0), "method max")
    assert_equal(max(a), Float64(7.0), "free max")
    assert_equal(a.min(), Float64(-1.0), "method min")
    assert_equal(min(a), Float64(-1.0), "free min")
    assert_equal(a.mean(), Float64(11.0 / 4.0), "method mean")
    assert_equal(mean(a), Float64(11.0 / 4.0), "free mean")


def test_full_reduce_int32_cpu() raises:
    var a = zeros[DType.int32, Device.CPU](Shape(4))
    for i in range(4):
        a.itemset(i, Int32(i - 2))

    assert_equal(sum(a), Int32(-2), "int32 sum")
    assert_equal(a.max(), Int32(1), "int32 max")
    assert_equal(a.min(), Int32(-2), "int32 min")


def test_axis_reduce_last_axis_cpu() raises:
    var a_owner = arange[DType.float32, Device.CPU](6.0)
    var a = a_owner.reshape(Shape(2, 3))

    var s = sum(a, 1)
    assert_equal(s.shape()[0], 2, "axis1 sum shape")
    assert_equal(s.item(0), Float32(3.0), "axis1 sum row0")
    assert_equal(s.item(1), Float32(12.0), "axis1 sum row1")

    var s_keep = sum(a, 1, keepdims=True)
    assert_equal(s_keep.ndim(), 2, "axis1 keepdims rank")
    assert_equal(s_keep.shape()[0], 2, "axis1 keepdims dim0")
    assert_equal(s_keep.shape()[1], 1, "axis1 keepdims dim1")

    var mx = max(a, 1)
    assert_equal(mx.item(0), Float32(2.0), "axis1 max row0")
    assert_equal(mx.item(1), Float32(5.0), "axis1 max row1")

    var me = mean(a, 1)
    assert_equal(me.item(0), Float32(1.0), "axis1 mean row0")
    assert_equal(me.item(1), Float32(4.0), "axis1 mean row1")


def test_axis_reduce_first_axis_cpu() raises:
    var a_owner = arange[DType.float32, Device.CPU](6.0)
    var a = a_owner.reshape(Shape(2, 3))

    var s = sum(a, 0)
    assert_equal(s.item(0), Float32(3.0), "axis0 sum col0")
    assert_equal(s.item(1), Float32(5.0), "axis0 sum col1")
    assert_equal(s.item(2), Float32(7.0), "axis0 sum col2")

    var mn = min(a, 0)
    assert_equal(mn.item(0), Float32(0.0), "axis0 min col0")
    assert_equal(mn.item(1), Float32(1.0), "axis0 min col1")
    assert_equal(mn.item(2), Float32(2.0), "axis0 min col2")


def test_axis_reduce_methods_on_owner_cpu() raises:
    var a = AcceleratorNDArray[DType.float32, Device.CPU](Shape(2, 3))
    for i in range(6):
        a.itemset(i, Float32(i))

    var s = a.sum(1)
    assert_equal(s.item(0), Float32(3.0), "method axis1 sum row0")
    assert_equal(s.item(1), Float32(12.0), "method axis1 sum row1")

    var s_keep = a.sum(1, keepdims=True)
    assert_equal(s_keep.shape()[1], 1, "method axis1 keepdims dim1")

    var mx = a.max(1)
    assert_equal(mx.item(0), Float32(2.0), "method axis1 max row0")

    var mn = a.min(0)
    assert_equal(mn.item(0), Float32(0.0), "method axis0 min col0")

    var me = a.mean(1)
    assert_equal(me.item(0), Float32(1.0), "method axis1 mean row0")


def test_axis_reduce_middle_axis_cpu() raises:
    var b_owner = arange[DType.float32, Device.CPU](24.0)
    var b = b_owner.reshape(Shape(2, 3, 4))

    var s = sum(b, 1)
    assert_equal(s.shape()[0], 2, "3D axis1 sum dim0")
    assert_equal(s.shape()[1], 4, "3D axis1 sum dim1")
    # b[0, :, 0] = [0, 4, 8] -> 12 ; b[0, :, 1] = [1, 5, 9] -> 15
    # b[1, :, 3] = [15, 19, 23] -> 57
    assert_equal(s.item(0, 0), Float32(12.0), "3D axis1 sum (0,0)")
    assert_equal(s.item(0, 1), Float32(15.0), "3D axis1 sum (0,1)")
    assert_equal(s.item(1, 3), Float32(57.0), "3D axis1 sum (1,3)")


def test_reduce_strided_and_transposed_views_cpu() raises:
    var base = zeros[DType.float32, Device.CPU](Shape(10))
    for i in range(10):
        base.itemset(i, Float32(i))

    var evens = base.view().slice(0, 0, 5, 2)
    assert_equal(sum(evens), Float32(0 + 2 + 4 + 6 + 8), "strided sum")
    assert_equal(max(evens), Float32(8.0), "strided max")

    var mat_owner = zeros[DType.float32, Device.CPU](Shape(2, 3))
    for r in range(2):
        for c in range(3):
            mat_owner.itemset(r * 3 + c, Float32(r * 10 + c + 1))
    var mat_t = mat_owner.view().transpose()
    # mat = [[1,2,3],[11,12,13]] ; mat_t = [[1,11],[2,12],[3,13]]
    var row_sums = sum(mat_t, 1)
    assert_equal(row_sums.item(0), Float32(12.0), "transposed axis1 row0")
    assert_equal(row_sums.item(1), Float32(14.0), "transposed axis1 row1")
    assert_equal(row_sums.item(2), Float32(16.0), "transposed axis1 row2")


def test_reduce_edge_cases_cpu() raises:
    var empty = zeros[DType.float32, Device.CPU](Shape(0))
    assert_equal(sum(empty), Float32(0.0), "empty sum identity")
    assert_equal(prod(empty), Float32(1.0), "empty prod identity")

    with assert_raises():
        _ = max(empty)
    with assert_raises():
        _ = min(empty)
    with assert_raises():
        _ = mean(empty)


def test_reduce_errors_cpu() raises:
    var a_owner = arange[DType.float32, Device.CPU](6.0)
    var a = a_owner.reshape(Shape(2, 3))

    with assert_raises():
        _ = sum(a, 5)
    with assert_raises():
        _ = sum(a, -5)

    var scalar = zeros[DType.float32, Device.CPU](Shape())
    scalar.itemset(0, Float32(1.0))
    with assert_raises():
        _ = sum(scalar, 0)


def test_axis_reduce_non_contiguous_dst_cpu() raises:
    var a_owner = arange[DType.float32, Device.CPU](6.0)
    var a = a_owner.reshape(Shape(2, 3))

    var dst_buf = zeros[DType.float32, Device.CPU](Shape(4))
    var dst_view = dst_buf.view_mut().slice(0, 0, 2, 2)
    kernels.reduce_axis_into["sum"](a, dst_view, 1)

    assert_equal(dst_buf.item(0), Float32(3.0), "strided dst axis1 row0")
    assert_equal(dst_buf.item(2), Float32(12.0), "strided dst axis1 row1")
    assert_equal(dst_buf.item(1), Float32(0.0), "untouched strided slot")
    assert_equal(dst_buf.item(3), Float32(0.0), "untouched strided slot")


def test_axis_reduce_empty_axis_max_min_cpu() raises:
    var a = zeros[DType.float32, Device.CPU](Shape(0, 0))

    with assert_raises():
        _ = max(a, 0)
    with assert_raises():
        _ = min(a, 0)

    # `sum`/`prod` fill the (empty) output with the identity instead of
    # raising; nothing to check element-wise since the output is empty.
    var s = sum(a, 0)
    assert_equal(s.size(), 0, "empty-axis sum output is empty")


def _run_gpu_reduction_tests[device: Device]() raises:
    var a_cpu_owner = arange[DType.float32, Device.CPU](6.0)
    var a_cpu = a_cpu_owner.reshape(Shape(2, 3))
    var a_gpu_owner = a_cpu_owner.to[device]()
    var a = a_gpu_owner.reshape(Shape(2, 3))

    assert_equal(sum(a), sum(a_cpu), "gpu full sum matches cpu")
    assert_equal(max(a), max(a_cpu), "gpu full max matches cpu")
    assert_equal(min(a), min(a_cpu), "gpu full min matches cpu")
    assert_almost_equal(
        mean(a), mean(a_cpu), atol=1e-5, rtol=1e-5, msg="gpu mean matches cpu"
    )

    var s1_host = sum(a, 1).to_host()
    var s1_cpu = sum(a_cpu, 1)
    assert_equal(s1_host.item(0), s1_cpu.item(0), "gpu axis1 sum row0")
    assert_equal(s1_host.item(1), s1_cpu.item(1), "gpu axis1 sum row1")

    var mx0_host = max(a, 0).to_host()
    var mx0_cpu = max(a_cpu, 0)
    for i in range(3):
        assert_equal(
            mx0_host.item(i), mx0_cpu.item(i), "gpu axis0 max matches cpu"
        )

    # Large-N full reduction, no manual host sync: `rowwise` handles its own
    # tiering internally for this installed MAX version (see
    # accel_reduce_matmul_plan.md Part A); only the final scalar copy-back
    # synchronizes.
    var n = 200000
    var big_cpu = zeros[DType.float32, Device.CPU](Shape(n))
    for i in range(n):
        big_cpu.itemset(i, Float32(1))
    var big_gpu = big_cpu.to[device]()
    assert_equal(sum(big_gpu), Float32(n), "gpu large-N sum")

    # Async chaining: no intermediate host sync between ops.
    var doubled = a_gpu_owner + a_gpu_owner
    var doubled_view = doubled.reshape(Shape(2, 3))
    assert_equal(
        sum(doubled_view),
        sum(a_cpu) * 2.0,
        "gpu async chained sum matches cpu",
    )

    assert_equal(prod(a), prod(a_cpu), "gpu full prod matches cpu")

    # 3D middle-axis reduction on GPU, with `keepdims=True`.
    var b_cpu_owner = arange[DType.float32, Device.CPU](24.0)
    var b_cpu = b_cpu_owner.reshape(Shape(2, 3, 4))
    var b_gpu_owner = b_cpu_owner.to[device]()
    var b_gpu = b_gpu_owner.reshape(Shape(2, 3, 4))

    var b_sum_cpu = sum(b_cpu, 1, keepdims=True)
    var b_sum_gpu_host = sum(b_gpu, 1, keepdims=True).to_host()
    assert_equal(b_sum_gpu_host.ndim(), 3, "gpu 3D keepdims rank")
    assert_equal(b_sum_gpu_host.shape()[1], 1, "gpu 3D keepdims dim1")
    assert_equal(
        b_sum_gpu_host.item(0, 0, 0),
        b_sum_cpu.item(0, 0, 0),
        "gpu 3D middle-axis sum matches cpu",
    )
    assert_equal(
        b_sum_gpu_host.item(1, 0, 3),
        b_sum_cpu.item(1, 0, 3),
        "gpu 3D middle-axis sum matches cpu",
    )

    # Non-contiguous GPU view raises cleanly instead of launching a kernel
    # over memory it cannot address correctly.
    var strided_gpu_view = a_gpu_owner.view().slice(0, 0, 3, 2)
    with assert_raises():
        _ = sum(strided_gpu_view)

    # Zero-length axis on GPU: `sum` zero-fills and `prod` one-fills
    # asynchronously, matching the CPU identity-fill path.
    var zero_axis_cpu = zeros[DType.float32, Device.CPU](Shape(2, 0))
    var zero_axis_gpu = zero_axis_cpu.to[device]()
    var zero_axis_sum_host = sum(zero_axis_gpu, 1).to_host()
    var zero_axis_prod_host = prod(zero_axis_gpu, 1).to_host()
    assert_equal(zero_axis_sum_host.item(0), Float32(0.0), "gpu axis_len=0 sum")
    assert_equal(zero_axis_sum_host.item(1), Float32(0.0), "gpu axis_len=0 sum")
    assert_equal(
        zero_axis_prod_host.item(0), Float32(1.0), "gpu axis_len=0 prod"
    )
    assert_equal(
        zero_axis_prod_host.item(1), Float32(1.0), "gpu axis_len=0 prod"
    )


def test_reduce_gpu_when_available() raises:
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_reduction_tests[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_reduction_tests[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_reduction_tests[Device.MPS]()
    else:
        assert_true(True, "no gpu available; gpu reduction tests skipped")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

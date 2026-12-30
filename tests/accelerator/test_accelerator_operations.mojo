# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator array operation tests
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Accelerator operation tests (tests.accelerator.test_accelerator_operations).
============================================================================
Tests `AcceleratorNDArray` elementwise and reduction dispatch.

Exports
-------
- `test_add_cpu_uniform`, `test_add_cpu_distinct_values`.
- `test_sub_cpu_distinct_values`, `test_mul_cpu_distinct_values`.
- `test_div_cpu_distinct_values`, `test_neg_cpu_distinct_values`.
- `test_sum_cpu_distinct_values`, `test_add_cpu_shape_mismatch_raises`.
- `test_elementwise_ops_gpu_match_cpu_when_available`.
- `test_sum_gpu_matches_cpu_when_available`.
- `test_synchronize_cpu`, `test_synchronize_gpu_when_available`.
- `main`: Runs discovered tests when an accelerator is available.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.testing import TestSuite
from std.testing.testing import assert_equal, assert_true

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator.device import Device, is_accelerator_available
from numojo.core.accelerator_ndarray import AcceleratorNDArray, full, zeros
from numojo.core.layout.ndlayout import Shape


def test_add_cpu_uniform() raises:
    var a = full[DType.float32, Device.CPU](Shape([8]), 3.0)
    var b = full[DType.float32, Device.CPU](Shape([8]), 4.0)
    var c = a + b
    for i in range(8):
        assert_equal(c.item(i), 7.0, "cpu add uniform")


def test_synchronize_cpu() raises:
    """Test that synchronizing a CPU array is a harmless no-op."""
    var array = zeros[DType.float32, Device.CPU](Shape([4]))
    array.synchronize()
    assert_equal(array.sum(), 0.0, "cpu synchronize is a no-op")


def _make_distinct_operands() raises -> (
    Tuple[
        AcceleratorNDArray[DType.float32, Device.CPU],
        AcceleratorNDArray[DType.float32, Device.CPU],
    ]
):
    var a = zeros[DType.float32, Device.CPU](Shape([6]))
    var b = zeros[DType.float32, Device.CPU](Shape([6]))
    for i in range(6):
        a.itemset(i, Float32(i + 1))
        b.itemset(i, Float32(2 * (i + 1)))
    return (a^, b^)


def test_add_cpu_distinct_values() raises:
    var ab = _make_distinct_operands()
    var c = ab[0] + ab[1]
    for i in range(6):
        assert_equal(
            c.item(i), ab[0].item(i) + ab[1].item(i), "cpu add distinct"
        )


def test_sub_cpu_distinct_values() raises:
    var ab = _make_distinct_operands()
    var c = ab[0] - ab[1]
    for i in range(6):
        assert_equal(
            c.item(i), ab[0].item(i) - ab[1].item(i), "cpu sub distinct"
        )


def test_mul_cpu_distinct_values() raises:
    var ab = _make_distinct_operands()
    var c = ab[0] * ab[1]
    for i in range(6):
        assert_equal(
            c.item(i), ab[0].item(i) * ab[1].item(i), "cpu mul distinct"
        )


def test_div_cpu_distinct_values() raises:
    var ab = _make_distinct_operands()
    var c = ab[0] / ab[1]
    for i in range(6):
        assert_equal(
            c.item(i), ab[0].item(i) / ab[1].item(i), "cpu div distinct"
        )


def test_neg_cpu_distinct_values() raises:
    var ab = _make_distinct_operands()
    var c = -ab[0]
    for i in range(6):
        assert_equal(c.item(i), -ab[0].item(i), "cpu neg distinct")


def test_sum_cpu_distinct_values() raises:
    var ab = _make_distinct_operands()
    var a = ab[0].copy()
    # a = [1, 2, 3, 4, 5, 6] -> expected sum 21
    var expected = Float32(0)
    for i in range(6):
        expected += a.item(i)
    assert_equal(a.sum(), expected, "cpu sum distinct")
    assert_equal(
        a.sum(), Float32(21), "cpu sum distinct matches hand-computed value"
    )


def test_add_cpu_shape_mismatch_raises() raises:
    var a = full[DType.float32, Device.CPU](Shape([4]), 1.0)
    var b = full[DType.float32, Device.CPU](Shape([5]), 1.0)
    var raised = False
    try:
        _ = a + b
    except:
        raised = True
    assert_true(raised, "shape mismatch should raise")


def _run_gpu_elementwise_op_test[device: Device]() raises:
    var ab = _make_distinct_operands()
    var a_gpu = ab[0].to[device]()
    var b_gpu = ab[1].to[device]()

    var add_host = (a_gpu + b_gpu).to_host()
    var sub_host = (a_gpu - b_gpu).to_host()
    var mul_host = (a_gpu * b_gpu).to_host()
    var div_host = (a_gpu / b_gpu).to_host()
    var neg_host = (-a_gpu).to_host()

    for i in range(6):
        var av = ab[0].item(i)
        var bv = ab[1].item(i)
        assert_equal(add_host.item(i), av + bv, "gpu add matches cpu")
        assert_equal(sub_host.item(i), av - bv, "gpu sub matches cpu")
        assert_equal(mul_host.item(i), av * bv, "gpu mul matches cpu")
        assert_equal(div_host.item(i), av / bv, "gpu div matches cpu")
        assert_equal(neg_host.item(i), -av, "gpu neg matches cpu")


def test_elementwise_ops_gpu_match_cpu_when_available() raises:
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_elementwise_op_test[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_elementwise_op_test[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_elementwise_op_test[Device.MPS]()
    else:
        assert_true(True, "no gpu available; gpu binary op tests skipped")


def _run_gpu_sum_test[device: Device]() raises:
    # Larger, non-uniform array spanning multiple thread blocks so the
    # reduction kernel's block-tree-reduction + host-combine path is
    # actually exercised (not just a single-block edge case).
    var size = 1000
    var a = zeros[DType.float32, Device.CPU](Shape([size]))
    var expected = Float32(0)
    for i in range(size):
        var v = Float32((i % 53) - 26)
        a.itemset(i, v)
        expected += v

    var a_gpu = a.to[device]()
    var gpu_sum = a_gpu.sum()
    assert_equal(gpu_sum, expected, "gpu sum matches hand-accumulated cpu sum")
    assert_equal(gpu_sum, a.sum(), "gpu sum matches AcceleratorNDArray cpu sum")


def test_sum_gpu_matches_cpu_when_available() raises:
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_sum_test[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_sum_test[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_sum_test[Device.MPS]()
    else:
        assert_true(True, "no gpu available; gpu sum test skipped")


def _run_gpu_synchronize_test[device: Device]() raises:
    var host = full[DType.float32, Device.CPU](Shape([4]), 3.0)
    var array = host.to[device]()
    array.synchronize()
    var roundtrip = array.to_host()
    assert_equal(roundtrip.sum(), 12.0, "gpu synchronize preserves values")


def test_synchronize_gpu_when_available() raises:
    """Test explicit array synchronization on the available GPU."""
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_synchronize_test[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_synchronize_test[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_synchronize_test[Device.MPS]()
    else:
        assert_true(True, "no gpu available; synchronize test skipped")


def _run_gpu_copy_independence_test[device: Device]() raises:
    """Test that copying a GPU array allocates independent device storage."""
    var host = full[DType.float32, Device.CPU](Shape([4]), 2.0)
    var original = host.to[device]()
    var copied = original.copy()
    original._buf.device_storage.unsafe_value().buffer.enqueue_fill(9.0)
    original.synchronize()
    var original_host = original.to_host()
    var copied_host = copied.to_host()
    for i in range(4):
        assert_equal(
            original_host.item(i), 9.0, "gpu original mutated in place"
        )
        assert_equal(copied_host.item(i), 2.0, "gpu copy remains independent")


def test_copy_gpu_independence_when_available() raises:
    """Test that GPU array copy does not alias the original buffer."""
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_copy_independence_test[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_copy_independence_test[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_copy_independence_test[Device.MPS]()
    else:
        assert_true(True, "no gpu available; gpu copy test skipped")


def main() raises:
    if (
        is_accelerator_available[Device.CUDA]()
        or is_accelerator_available[Device.ROCM]()
        or is_accelerator_available[Device.MPS]()
    ):
        TestSuite.discover_tests[__functions_in_module()]().run()
    else:
        print("No GPU available; skipping GPU tests.")

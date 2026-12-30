# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator elementwise kernel tests
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Accelerator elementwise tests (tests.accelerator.test_accelerator_elementwise).
===============================================================================
Tests `elementwise` and `elementwise_into` across CPU (serial, threaded,
strided views, cross-dtype) and GPU (async chained ops, fused user kernels).

Exports
-------
- CPU and GPU unit tests for `elementwise` and `elementwise_into`.
- `main`: Runs all discovered tests.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import exp as _std_exp
from std.testing import TestSuite
from std.testing.testing import assert_almost_equal, assert_equal, assert_true

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
import numojo as nm
from numojo.core.accelerator.device import Device, is_accelerator_available
from numojo.core.accelerator_ndarray import (
    AcceleratorNDArray,
    arange,
    elementwise,
    elementwise_into,
    full,
    zeros,
)
from numojo.core.layout.ndlayout import LayoutIndex, Shape


@always_inline
def _square_plus_one[w: Int](x: SIMD[DType.float32, w]) -> SIMD[
    DType.float32, w
]:
    return x * x + 1.0


@always_inline
def _gaussian[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    return _std_exp(-(x * x))


@always_inline
def _is_positive[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.bool, w]:
    return x.gt(0.0)


@always_inline
def _widen_f64[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float64, w]:
    return x.cast[DType.float64]() * 2.0


@always_inline
def _fma_step[
    w: Int
](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[
    DType.float32, w
]:
    return a * b + 0.5


@always_inline
def _gt_step[
    w: Int
](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[DType.bool, w]:
    return a.gt(b)


def test_elementwise_unary_cpu_serial_and_method() raises:
    var x = zeros[DType.float32, Device.CPU](Shape([10]))
    for i in range(10):
        x.itemset(i, Float32(i - 4))

    var y1 = elementwise[_square_plus_one](x)
    var y2 = x.elementwise[_square_plus_one]()
    var y3 = nm.elementwise[_square_plus_one](x)

    for i in range(10):
        var expected = Float32(i - 4) * Float32(i - 4) + 1.0
        assert_equal(y1.item(i), expected, "free elementwise unary")
        assert_equal(y2.item(i), expected, "method elementwise unary")
        assert_equal(y3.item(i), expected, "top-level nm.elementwise unary")


def test_elementwise_binary_cpu() raises:
    var a = zeros[DType.float32, Device.CPU](Shape([8]))
    var b = zeros[DType.float32, Device.CPU](Shape([8]))
    for i in range(8):
        a.itemset(i, Float32(i + 1))
        b.itemset(i, Float32(2 * i - 3))

    var y1 = elementwise[_fma_step](a, b)
    var y2 = a.elementwise[_fma_step](b)
    var out = zeros[DType.float32, Device.CPU](Shape([8]))
    elementwise_into[_fma_step](a, b, out)

    for i in range(8):
        var expected = a.item(i) * b.item(i) + 0.5
        assert_equal(y1.item(i), expected, "free elementwise binary")
        assert_equal(y2.item(i), expected, "method elementwise binary")
        assert_equal(out.item(i), expected, "elementwise_into binary")


def test_elementwise_cpu_threaded_large() raises:
    var n = 80000
    var x = zeros[DType.float32, Device.CPU](Shape([n]))
    var y = zeros[DType.float32, Device.CPU](Shape([n]))
    for i in range(n):
        x.itemset(i, Float32((i % 17) - 8) * 0.25)
        y.itemset(i, Float32((i % 13) - 6) * 0.5)

    var u_par = elementwise[_square_plus_one, threaded=True](x)
    var u_ser = elementwise[_square_plus_one, threaded=False](x)
    var b_par = elementwise[_fma_step, threaded=True](x, y)
    var b_ser = elementwise[_fma_step, threaded=False](x, y)

    for i in range(0, n, 97):
        assert_equal(
            u_par.item(i), u_ser.item(i), "threaded unary matches serial"
        )
        assert_equal(
            b_par.item(i), b_ser.item(i), "threaded binary matches serial"
        )
    assert_equal(
        u_par.item(n - 1), u_ser.item(n - 1), "threaded unary tail matches"
    )
    assert_equal(
        b_par.item(n - 1), b_ser.item(n - 1), "threaded binary tail matches"
    )


def test_elementwise_cross_dtype_cpu() raises:
    var a = zeros[DType.float32, Device.CPU](Shape([6]))
    var b = zeros[DType.float32, Device.CPU](Shape([6]))
    for i in range(6):
        a.itemset(i, Float32(i - 2))
        b.itemset(i, Float32(1))

    var pos_mask = elementwise[DType.bool, _is_positive](a)
    var widened = a.elementwise[DType.float64, _widen_f64]()
    var gt_mask = a.elementwise[DType.bool, _gt_step](b)

    for i in range(6):
        assert_equal(
            pos_mask.item(i),
            a.item(i) > 0.0,
            "unary cross-dtype bool predicate",
        )
        assert_equal(
            widened.item(i),
            Float64(a.item(i)) * 2.0,
            "unary cross-dtype f32->f64",
        )
        assert_equal(
            gt_mask.item(i),
            a.item(i) > b.item(i),
            "binary cross-dtype bool predicate",
        )


def test_elementwise_cpu_strided_and_transposed_views() raises:
    # 1-D strided slice view
    var base = zeros[DType.float32, Device.CPU](Shape([10]))
    for i in range(10):
        base.itemset(i, Float32(i))

    var evens = base.view().slice(0, 0, 5, 2)
    var mapped_evens = elementwise[_square_plus_one](evens)
    assert_equal(mapped_evens.size(), 5, "strided slice size")
    for i in range(5):
        var v = Float32(2 * i)
        assert_equal(
            mapped_evens.item(i), v * v + 1.0, "strided slice unary values"
        )

    # Write into a mutable strided view via elementwise_into
    var dst = zeros[DType.float32, Device.CPU](Shape([10]))
    var dst_odds = dst.view_mut().slice(0, 1, 5, 2)
    elementwise_into[_square_plus_one](evens, dst_odds)
    for i in range(5):
        assert_equal(dst.item(2 * i), Float32(0.0), "untouched even slots")
        var v = Float32(2 * i)
        assert_equal(
            dst.item(2 * i + 1), v * v + 1.0, "written strided odd slots"
        )

    # 2-D transposed view binary op
    var mat = zeros[DType.float32, Device.CPU](Shape([2, 3]))
    for r in range(2):
        for c in range(3):
            mat.itemset(r * 3 + c, Float32(r * 10 + c + 1))
    var mat_t = mat.view().transpose()
    var ones_3x2 = full[DType.float32, Device.CPU](Shape([3, 2]), 2.0)
    var prod = elementwise[_fma_step](mat_t, ones_3x2)
    assert_equal(prod.shape()[0], 3, "transposed result dim 0")
    assert_equal(prod.shape()[1], 2, "transposed result dim 1")
    for r in range(3):
        for c in range(2):
            var expected = Float32(c * 10 + r + 1) * 2.0 + 0.5
            assert_equal(prod.item(r, c), expected, "transposed binary result")


def test_elementwise_zero_dim_and_empty_cpu() raises:
    var scalar = full[DType.float32, Device.CPU](Shape(), 3.0)
    var scalar_out = elementwise[_square_plus_one](scalar)
    assert_equal(scalar_out.ndim(), 0, "0-D output rank")
    assert_equal(scalar_out.item(0), Float32(10.0), "0-D output value")

    var empty_arr = zeros[DType.float32, Device.CPU](Shape([0]))
    var empty_out = elementwise[_square_plus_one](empty_arr)
    assert_equal(empty_out.size(), 0, "empty output size")


def test_elementwise_shape_mismatch_raises() raises:
    var a = full[DType.float32, Device.CPU](Shape([4]), 1.0)
    var b = full[DType.float32, Device.CPU](Shape([5]), 1.0)
    var out = zeros[DType.float32, Device.CPU](Shape([5]))

    var unary_raised = False
    try:
        elementwise_into[_square_plus_one](a, out)
    except:
        unary_raised = True
    assert_true(unary_raised, "unary shape mismatch should raise")

    var binary_raised = False
    try:
        _ = elementwise[_fma_step](a, b)
    except:
        binary_raised = True
    assert_true(binary_raised, "binary shape mismatch should raise")


def _run_gpu_elementwise_tests[device: Device]() raises:
    var n = 1024
    var a_cpu = zeros[DType.float32, Device.CPU](Shape([n]))
    var b_cpu = zeros[DType.float32, Device.CPU](Shape([n]))
    var c_cpu = zeros[DType.float32, Device.CPU](Shape([n]))
    for i in range(n):
        a_cpu.itemset(i, Float32((i % 21) - 10) * 0.1)
        b_cpu.itemset(i, Float32((i % 15) - 7) * 0.2)
        c_cpu.itemset(i, Float32((i % 9) + 1) * 0.5)

    var a_gpu = a_cpu.to[device]()
    var b_gpu = b_cpu.to[device]()
    var c_gpu = c_cpu.to[device]()

    # 1. Fused user-defined unary kernel on GPU
    var g_cpu = elementwise[_gaussian](a_cpu)
    var g_gpu_host = elementwise[_gaussian](a_gpu).to_host()
    for i in range(0, n, 17):
        assert_almost_equal(
            g_gpu_host.item(i),
            g_cpu.item(i),
            atol=1e-5,
            rtol=1e-5,
            msg="gpu gaussian matches cpu",
        )

    # 2. Binary fused kernel + cross-dtype predicate on GPU
    var fma_gpu_host = a_gpu.elementwise[_fma_step](b_gpu).to_host()
    var mask_gpu_host = elementwise[DType.bool, _is_positive](a_gpu).to_host()
    for i in range(0, n, 19):
        var expected_fma = a_cpu.item(i) * b_cpu.item(i) + 0.5
        assert_almost_equal(
            fma_gpu_host.item(i),
            expected_fma,
            atol=1e-5,
            rtol=1e-5,
            msg="gpu binary fma matches cpu",
        )
        assert_equal(
            mask_gpu_host.item(i),
            a_cpu.item(i) > 0.0,
            "gpu bool predicate matches cpu",
        )

    # 3. Async chained eager operations (no intermediate host sync)
    var chained_host = (((a_gpu + b_gpu) * c_gpu) - a_gpu).to_host()
    for i in range(0, n, 23):
        var expected = (a_cpu.item(i) + b_cpu.item(i)) * c_cpu.item(
            i
        ) - a_cpu.item(i)
        assert_almost_equal(
            chained_host.item(i),
            expected,
            atol=1e-5,
            rtol=1e-5,
            msg="gpu async chained ops match cpu",
        )

    # 4. Contiguous view on GPU via elementwise_into
    var dst_gpu = zeros[DType.float32, device](Shape([n]))
    var dst_view = dst_gpu.view_mut()
    elementwise_into[_square_plus_one](a_gpu.view(), dst_view)
    var dst_host = dst_gpu.to_host()
    for i in range(0, n, 31):
        var av = a_cpu.item(i)
        assert_almost_equal(
            dst_host.item(i),
            av * av + 1.0,
            atol=1e-5,
            rtol=1e-5,
            msg="gpu view elementwise_into matches cpu",
        )

    # 5. Non-contiguous GPU view raises cleanly
    var strided_gpu_view = a_gpu.view().slice(0, 0, n // 2, 2)
    var non_contig_raised = False
    try:
        _ = elementwise[_square_plus_one](strided_gpu_view)
    except:
        non_contig_raised = True
    assert_true(non_contig_raised, "non-contiguous gpu view should raise")


def test_elementwise_gpu_when_available() raises:
    comptime if is_accelerator_available[Device.CUDA]():
        _run_gpu_elementwise_tests[Device.CUDA]()
    elif is_accelerator_available[Device.ROCM]():
        _run_gpu_elementwise_tests[Device.ROCM]()
    elif is_accelerator_available[Device.MPS]():
        _run_gpu_elementwise_tests[Device.MPS]()
    else:
        assert_true(True, "no gpu available; gpu elementwise tests skipped")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

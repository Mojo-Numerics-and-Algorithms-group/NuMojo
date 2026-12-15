"""Regression tests: device-gated storage methods are callable on the CPU.

They were declared with `where` clauses the compiler could not prove, so any
call failed to compile.
"""

from numojo.core.accelerator.device import Device
from numojo.core.memory.storage import AcceleratorDataContainer, HostStorage
from std.testing import TestSuite, assert_equal


def test_element_access() raises:
    var c = AcceleratorDataContainer[DType.float32, Device.CPU](4)
    c[0] = 1.5
    assert_equal(c[0], 1.5)


def test_load_store() raises:
    var c = AcceleratorDataContainer[DType.float32, Device.CPU](4)
    c.store[width=2](1, SIMD[DType.float32, 2](2.5, 3.5))
    assert_equal(c.load[2](1), SIMD[DType.float32, 2](2.5, 3.5))


def test_pointers() raises:
    var c = AcceleratorDataContainer[DType.float32, Device.CPU](4)
    c[0] = 1.5
    c[1] = 2.5
    assert_equal(c.offset(1)[], 2.5)
    assert_equal(c.host_ptr()[], 1.5)


def test_host_buffer_round_trip() raises:
    var c = AcceleratorDataContainer[DType.float32, Device.CPU](4)
    c[0] = 1.5
    var other = AcceleratorDataContainer[DType.float32, Device.CPU](
        c.host_buffer()
    )
    assert_equal(other.size, 4)
    assert_equal(other[0], 1.5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

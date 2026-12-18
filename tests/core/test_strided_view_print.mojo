import numojo as nm
from numojo.prelude import *
from std.testing import assert_true, TestSuite


def test_step_view() raises:
    var a = nm.arange[nm.f64](6)
    var v = a.view_with_layout(Shape(3), nm.NDArrayStrides(2), 0)
    assert_true(String(v).startswith("[0.0000 2.0000 4.0000]"))


def test_reversed_view() raises:
    var a = nm.arange[nm.f64](6)
    var v = a.view_with_layout(Shape(3), nm.NDArrayStrides(-2), 5)
    assert_true(String(v).startswith("[5.0000 3.0000 1.0000]"))


def test_2d_view_with_offset() raises:
    var a = nm.arange[nm.f64](20).reshape(Shape(4, 5))
    var s = String(a.view_with_layout(Shape(2, 2), nm.NDArrayStrides(10, 3), 1))
    assert_true("1.0000" in s and "4.0000" in s)
    assert_true("11.0000" in s and "14.0000" in s)
    assert_true("Cannot convert" not in s)


def test_complex_step_view() raises:
    var re = nm.arange[nm.f64](6)
    var im = nm.arange[nm.f64](6) + 10.0
    var v = nm.ComplexNDArray[cf64](
        re.view_with_layout(Shape(3), nm.NDArrayStrides(2), 0),
        im.view_with_layout(Shape(3), nm.NDArrayStrides(2), 0),
    )
    var s = String(v)
    assert_true("Cannot convert" not in s)
    assert_true("4" in s and "14" in s)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

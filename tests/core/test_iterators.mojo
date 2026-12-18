import numojo as nm
from numojo.prelude import *
from numojo.core.indexing.item import Item
from std.testing import assert_equal, TestSuite


def test_ndarray_iter() raises:
    var a = nm.arange[nm.f64](6).reshape(Shape(2, 3))
    var n = 0
    for row in a:
        assert_equal(row.size, 3)
        assert_equal(row.item(0), Float64(3 * n))
        n += 1
        if n > 2:
            break
    assert_equal(n, 2)


def test_iter_over_dimension_backward() raises:
    var a = nm.arange[nm.f64](6).reshape(Shape(2, 3))
    var n = 0
    for col in a.iter_over_dimension[forward=False](1):
        assert_equal(col.item(0), Float64(2 - n))
        n += 1
        if n > 3:
            break
    assert_equal(n, 3)


def test_iter_along_axis() raises:
    var a = nm.arange[nm.f64](6).reshape(Shape(2, 3))
    var n = 0
    for col in a.iter_along_axis(0):
        assert_equal(col.size, 2)
        assert_equal(col.item(0), Float64(n))
        n += 1
        if n > 3:
            break
    assert_equal(n, 3)


def test_nditer() raises:
    var a = nm.arange[nm.f64](6).reshape(Shape(2, 3))
    var n = 0
    for x in a.nditer():
        assert_equal(x, Float64(n))
        n += 1
        if n > 6:
            break
    assert_equal(n, 6)


def test_shape_iter() raises:
    var s = Shape(2, 3)
    var forward = List[Int]()
    for d in s:
        forward.append(Int(d))
    assert_equal(forward, [2, 3])
    var backward = List[Int]()
    for d in s.__reversed__():
        backward.append(Int(d))
        if len(backward) > 2:
            break
    assert_equal(backward, [3, 2])


def test_strides_iter() raises:
    var s = nm.NDArrayStrides(3, 1)
    var forward = List[Int]()
    for d in s:
        forward.append(Int(d))
    assert_equal(forward, [3, 1])
    var backward = List[Int]()
    for d in s.__reversed__():
        backward.append(Int(d))
        if len(backward) > 2:
            break
    assert_equal(backward, [1, 3])


def test_item_iter() raises:
    var item = Item(4, 5)
    var forward = List[Int]()
    for d in item:
        forward.append(Int(d))
    assert_equal(forward, [4, 5])
    var backward = List[Int]()
    for d in item.__reversed__():
        backward.append(Int(d))
        if len(backward) > 2:
            break
    assert_equal(backward, [5, 4])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

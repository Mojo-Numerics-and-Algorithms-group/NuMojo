# ===----------------------------------------------------------------------=== #
# NuMojo: Utility functions
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Utility functions (numojo.core.indexing.utility).
=================================================
N-dimensional array utility functions.

Covers dtype conversions, conversion to other collections, and a few
miscellaneous indexing helpers.

Exports
-------
- `bool_to_numeric`: Convert a boolean NDArray to a numeric NDArray.
- `to_numpy`: Convert an NDArray to a NumPy array.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.memory import unsafe_memcpy
from std.python import (
    Python,
    PythonObject,
)

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# NDArray dtype conversions
# ===----------------------------------------------------------------------=== #


def bool_to_numeric[
    dtype: DType
](array: NDArray[DType.bool]) raises -> NDArray[dtype]:
    """Convert a boolean NDArray to a numeric NDArray of 1s and 0s.

    Done element-by-element rather than with a SIMD cast, since `Bool`'s
    bit-packed storage doesn't cast cleanly to a numeric dtype.

    Parameters:
        dtype: The data type of the output NDArray elements.

    Args:
        array: The boolean NDArray to convert.

    Returns:
        The converted NDArray of type `dtype` with 1s (True) and 0s (False).

    Examples:
    ```mojo
    import numojo as nm
    from numojo.core.indexing.utility import bool_to_numeric
    def main() raises:
        var mask = nm.array[nm.boolean]("[1, 0, 1]")
        print(bool_to_numeric[nm.i32](mask))  # [1, 0, 1]
    ```
    """
    # Can't use simd becuase of bit packing error
    var result: NDArray[dtype] = NDArray[dtype](array.shape)
    for i in range(array.size):
        var t: Bool = array.item(i)
        if t:
            result.unsafe_set(i, 1)
        else:
            result.unsafe_set(i, 0)
    return result^


# ===----------------------------------------------------------------------=== #
# Numojo.NDArray to other collections
# ===----------------------------------------------------------------------=== #
def to_numpy[dtype: DType](array: NDArray[dtype]) raises -> PythonObject:
    """Convert an NDArray to a NumPy array, copying the data.

    Views and non-contiguous arrays are materialized first, since the
    underlying copy needs a contiguous source buffer.

    Parameters:
        dtype: The data type of the NDArray elements.

    Args:
        array: The NDArray to convert.

    Returns:
        The converted numpy array.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var arr = nm.zeros[nm.f32](nm.Shape(3, 3, 3))
        var np_arr = arr.to_numpy()
    ```
    """
    try:
        # to support non contiguous arrays/views.
        if not array.is_c_contiguous() and not array.is_f_contiguous():
            return to_numpy(array.contiguous())

        var np = Python.import_module("numpy")

        np.set_printoptions(4)

        var dimension = array.ndim
        var np_arr_dim = Python.list()

        for i in range(dimension):
            np_arr_dim.append(array.shape[i])

        # Implement a dictionary for this later
        var numpyarray: PythonObject
        var np_dtype = np.float64
        if dtype == DType.float16:
            np_dtype = np.float16
        elif dtype == DType.float32:
            np_dtype = np.float32
        elif dtype == DType.int64:
            np_dtype = np.int64
        elif dtype == DType.int32:
            np_dtype = np.int32
        elif dtype == DType.int16:
            np_dtype = np.int16
        elif dtype == DType.int8:
            np_dtype = np.int8
        elif dtype == DType.int:
            np_dtype = np.intp
        elif dtype == DType.uint64:
            np_dtype = np.uint64
        elif dtype == DType.uint32:
            np_dtype = np.uint32
        elif dtype == DType.uint16:
            np_dtype = np.uint16
        elif dtype == DType.uint8:
            np_dtype = np.uint8
        elif dtype == DType.bool:
            np_dtype = np.bool_

        var order = "C" if array.flags.C_CONTIGUOUS else "F"
        numpyarray = np.empty(
            np_arr_dim, dtype=np_dtype, order=PythonObject(order)
        )
        var pointer_d = numpyarray.__array_interface__[PythonObject("data")][
            0
        ].unsafe_get_as_pointer[dtype]()
        unsafe_memcpy(dest=pointer_d, src=array.unsafe_ptr(), count=array.size)

        return numpyarray^

    except e:
        print("Error in converting to numpy", e)
        return PythonObject()


# ===----------------------------------------------------------------------=== #
# Miscellaneous utility functions
# ===----------------------------------------------------------------------=== #


def _list_of_range(n: Int) -> List[Int]:
    """
    Generate a list of integers starting from 0 and of size n.
    """

    var list_of_range: List[Int] = List[Int]()
    for i in range(n):
        list_of_range.append(i)
    return list_of_range^


def _list_of_flipped_range(n: Int) -> List[Int]:
    """
    Generate a list of integers starting from n-1 to 0 and of size n.
    """

    var list_of_range: List[Int] = List[Int]()
    for i in range(n - 1, -1, -1):
        list_of_range.append(i)
    return list_of_range^

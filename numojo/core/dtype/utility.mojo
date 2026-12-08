# ===----------------------------------------------------------------------=== #
# NuMojo: Datatype utilities
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Datatype Utilities (numojo.core.dtype.utility).
===============================================
Type checking utilities for DType inspection.

Functions for checking properties of data types (DType) at both compile time
and runtime.

Exports
-------
- `is_inttype`: Check if DType is integer.
- `is_floattype`: Check if DType is floating-point.
- `is_booltype`: Check if DType is boolean.
- `is_complextype`: Check if DType is complex.
"""


def is_inttype[dtype: DType]() -> Bool:
    """Check at compile time whether `dtype` is one of the integer types.

    Parameters:
        dtype: The dtype to check.

    Returns:
        `True` for `int8`/`int16`/`int32`/`int64`, `False` otherwise.

    Examples:
    ```mojo
    from numojo.core.dtype.utility import is_inttype
    def main():
        print(is_inttype[DType.int32]())  # True
        print(is_inttype[DType.float32]())  # False
    ```
    """

    comptime if (
        dtype == DType.int8
        or dtype == DType.int16
        or dtype == DType.int32
        or dtype == DType.int64
    ):
        return True
    return False


def is_inttype(dtype: DType) -> Bool:
    """Check at runtime whether `dtype` is one of the integer types.

    Same check as the compile-time overload, for callers holding a
    `DType` value rather than a compile-time parameter.

    Args:
        dtype: The dtype to check.

    Returns:
        `True` for `int8`/`int16`/`int32`/`int64`, `False` otherwise.

    Examples:
    ```mojo
    from numojo.core.dtype.utility import is_inttype
    def main():
        var dtype = DType.int32
        print(is_inttype(dtype))  # True
    ```
    """
    if (
        dtype == DType.int8
        or dtype == DType.int16
        or dtype == DType.int32
        or dtype == DType.int64
    ):
        return True
    return False


def is_floattype[dtype: DType]() -> Bool:
    """Check at compile time whether `dtype` is one of the float types.

    Parameters:
        dtype: The dtype to check.

    Returns:
        `True` for `float16`/`float32`/`float64`, `False` otherwise.

    Examples:
    ```mojo
    from numojo.core.dtype.utility import is_floattype
    def main():
        print(is_floattype[DType.float64]())  # True
        print(is_floattype[DType.int64]())  # False
    ```
    """

    comptime if (
        dtype == DType.float16
        or dtype == DType.float32
        or dtype == DType.float64
    ):
        return True
    return False


def is_floattype(dtype: DType) -> Bool:
    """Check at runtime whether `dtype` is one of the float types.

    Same check as the compile-time overload, for callers holding a
    `DType` value rather than a compile-time parameter.

    Args:
        dtype: The dtype to check.

    Returns:
        `True` for `float16`/`float32`/`float64`, `False` otherwise.

    Examples:
    ```mojo
    from numojo.core.dtype.utility import is_floattype
    def main():
        var dtype = DType.float64
        print(is_floattype(dtype))  # True
    ```
    """
    if (
        dtype == DType.float16
        or dtype == DType.float32
        or dtype == DType.float64
    ):
        return True
    return False


def is_booltype[dtype: DType]() -> Bool:
    """Check at compile time whether `dtype` is `DType.bool`.

    Parameters:
        dtype: The dtype to check.

    Returns:
        `True` for `DType.bool`, `False` otherwise.

    Examples:
    ```mojo
    from numojo.core.dtype.utility import is_booltype
    def main():
        print(is_booltype[DType.bool]())  # True
        print(is_booltype[DType.int8]())  # False
    ```
    """

    comptime if dtype == DType.bool:
        return True
    return False


def is_booltype(dtype: DType) -> Bool:
    """Check at runtime whether `dtype` is `DType.bool`.

    Same check as the compile-time overload, for callers holding a
    `DType` value rather than a compile-time parameter.

    Args:
        dtype: The dtype to check.

    Returns:
        `True` for `DType.bool`, `False` otherwise.

    Examples:
    ```mojo
    from numojo.core.dtype.utility import is_booltype
    def main():
        var dtype = DType.bool
        print(is_booltype(dtype))  # True
    ```
    """
    if dtype == DType.bool:
        return True
    return False

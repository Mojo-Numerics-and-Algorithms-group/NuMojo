# ===----------------------------------------------------------------------=== #
# NuMojo: Window functions
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Window functions (numojo.routines.math.windows).
================================================
One-dimensional tapering windows commonly used in signal processing.

Exports
-------
- `bartlett`: Triangular window with zero-valued endpoints.
- `blackman`: Blackman window.
- `hamming`: Hamming window.
- `hanning`: Hanning window.
- `kaiser`: Kaiser window.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
import std.math as math

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.indexing.item import Item
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import Shape
from numojo.routines.constants import Constants
from numojo.routines.math.signal import _i0_scalar, i0


def hanning[
    returned_dtype: DType = DType.float64
](M: Int) raises -> NDArray[
    returned_dtype
] where returned_dtype.is_floating_point():
    """
    Return a Hanning window of length `M`.

    Matches `numpy.hanning`: `w[n] = 0.5 - 0.5*cos(2*pi*n/(M-1))`.

    Parameters:
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        M: The number of points in the window. If `M < 1`, an empty
            array is returned; if `M == 1`, `[1.0]` is returned.

    Returns:
        The window, of length `M`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        print(nm.hanning(5))
    ```
    """

    if M < 1:
        return NDArray[returned_dtype](Shape(0))
    if M == 1:
        var result = NDArray[returned_dtype](Shape(1))
        result[Item(0)] = Scalar[returned_dtype](1)
        return result^

    var result = NDArray[returned_dtype](Shape(M))
    var denom = Scalar[returned_dtype](M - 1)
    for n in range(M):
        var angle = (
            Scalar[returned_dtype](2)
            * Scalar[returned_dtype](Constants.pi)
            * Scalar[returned_dtype](n)
            / denom
        )
        result[Item(n)] = Scalar[returned_dtype](0.5) - Scalar[returned_dtype](
            0.5
        ) * math.cos(angle)
    return result^


def hamming[
    returned_dtype: DType = DType.float64
](M: Int) raises -> NDArray[
    returned_dtype
] where returned_dtype.is_floating_point():
    """
    Return a Hamming window of length `M`.

    Matches `numpy.hamming`: `w[n] = 0.54 - 0.46*cos(2*pi*n/(M-1))`.

    Parameters:
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        M: The number of points in the window. If `M < 1`, an empty
            array is returned; if `M == 1`, `[1.0]` is returned.

    Returns:
        The window, of length `M`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        print(nm.hamming(5))
    ```
    """

    if M < 1:
        return NDArray[returned_dtype](Shape(0))
    if M == 1:
        var result = NDArray[returned_dtype](Shape(1))
        result[Item(0)] = Scalar[returned_dtype](1)
        return result^

    var result = NDArray[returned_dtype](Shape(M))
    var denom = Scalar[returned_dtype](M - 1)
    for n in range(M):
        var angle = (
            Scalar[returned_dtype](2)
            * Scalar[returned_dtype](Constants.pi)
            * Scalar[returned_dtype](n)
            / denom
        )
        result[Item(n)] = Scalar[returned_dtype](0.54) - Scalar[returned_dtype](
            0.46
        ) * math.cos(angle)
    return result^


def bartlett[
    returned_dtype: DType = DType.float64
](M: Int) raises -> NDArray[
    returned_dtype
] where returned_dtype.is_floating_point():
    """
    Return a Bartlett (triangular) window of length `M`.

    Matches `numpy.bartlett`: for `n = 0 .. M-1`, with `h = (M-1)/2`,
    `w[n] = n/h` for `n <= h`, otherwise `w[n] = 2 - n/h`.

    Parameters:
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        M: The number of points in the window. If `M < 1`, an empty
            array is returned; if `M == 1`, `[1.0]` is returned.

    Returns:
        The window, of length `M`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        print(nm.bartlett(5))
    ```
    """

    if M < 1:
        return NDArray[returned_dtype](Shape(0))
    if M == 1:
        var result = NDArray[returned_dtype](Shape(1))
        result[Item(0)] = Scalar[returned_dtype](1)
        return result^

    var result = NDArray[returned_dtype](Shape(M))
    var half = Scalar[returned_dtype](M - 1) / Scalar[returned_dtype](2)
    for n in range(M):
        var nf = Scalar[returned_dtype](n)
        if nf <= half:
            result[Item(n)] = nf / half
        else:
            result[Item(n)] = Scalar[returned_dtype](2) - nf / half
    return result^


def blackman[
    returned_dtype: DType = DType.float64
](M: Int) raises -> NDArray[
    returned_dtype
] where returned_dtype.is_floating_point():
    """
    Return a Blackman window of length `M`.

    Matches `numpy.blackman`:
    `w[n] = 0.42 - 0.5*cos(2*pi*n/(M-1)) + 0.08*cos(4*pi*n/(M-1))`.

    Parameters:
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        M: The number of points in the window. If `M < 1`, an empty
            array is returned; if `M == 1`, `[1.0]` is returned.

    Returns:
        The window, of length `M`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        print(nm.blackman(5))
    ```
    """

    if M < 1:
        return NDArray[returned_dtype](Shape(0))
    if M == 1:
        var result = NDArray[returned_dtype](Shape(1))
        result[Item(0)] = Scalar[returned_dtype](1)
        return result^

    var result = NDArray[returned_dtype](Shape(M))
    var denom = Scalar[returned_dtype](M - 1)
    for n in range(M):
        var angle = (
            Scalar[returned_dtype](2)
            * Scalar[returned_dtype](Constants.pi)
            * Scalar[returned_dtype](n)
            / denom
        )
        result[Item(n)] = (
            Scalar[returned_dtype](0.42)
            - Scalar[returned_dtype](0.5) * math.cos(angle)
            + Scalar[returned_dtype](0.08) * math.cos(angle * 2)
        )
    return result^


def kaiser[
    returned_dtype: DType = DType.float64
](M: Int, beta: Scalar[returned_dtype]) raises -> NDArray[
    returned_dtype
] where returned_dtype.is_floating_point():
    """
    Return a Kaiser window of length `M`.

    Matches `numpy.kaiser`: with `alpha = (M-1)/2`,
    `w[n] = I0(beta*sqrt(1 - ((n-alpha)/alpha)^2)) / I0(beta)`.

    Parameters:
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        M: The number of points in the window. If `M < 1`, an empty
            array is returned; if `M == 1`, `[1.0]` is returned.
        beta: The shape parameter.

    Returns:
        The window, of length `M`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        print(nm.kaiser(5, Float64(14.0)))
    ```
    """

    if M < 1:
        return NDArray[returned_dtype](Shape(0))
    if M == 1:
        var result = NDArray[returned_dtype](Shape(1))
        result[Item(0)] = Scalar[returned_dtype](1)
        return result^

    var alpha = Scalar[returned_dtype](M - 1) / Scalar[returned_dtype](2)
    var args = NDArray[returned_dtype](Shape(M))
    for n in range(M):
        var ratio = (Scalar[returned_dtype](n) - alpha) / alpha
        var inner = Scalar[returned_dtype](1) - ratio * ratio
        var safe_inner = inner if inner > 0 else Scalar[returned_dtype](0)
        args[Item(n)] = beta * math.sqrt(safe_inner)

    var numerator = i0(args)
    var i0_beta = _i0_scalar(beta)

    var result = NDArray[returned_dtype](Shape(M))
    for n in range(M):
        result[Item(n)] = numerator.item(n) / i0_beta
    return result^

# ===----------------------------------------------------------------------=== #
# NuMojo: Convolution and interpolation
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Signal routines (numojo.routines.math.signal).
==============================================
Discrete convolution/correlation, interpolation, and a few signal helpers.


Exports
-------
- `convolve`: Discrete, linear convolution of two 1-d arrays.
- `correlate`: Discrete, linear cross-correlation of two 1-d arrays.
- `interp`: One-dimensional linear interpolation.
- `sinc`: The normalized sinc function.
- `i0`: The order-0 modified Bessel function of the first kind.
- `unwrap`: Unwrap a 1-d array of phase values by flipping large jumps.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
import std.math as math

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.indexing.item import Item
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import Shape
from numojo.routines import HostExecutor
from numojo.routines.constants import Constants
from numojo.routines.manipulation import ravel


def convolve[
    dtype: DType, //, returned_dtype: DType = DType.float64
](
    a: NDArray[dtype], v: NDArray[dtype], mode: String = "full"
) raises -> NDArray[returned_dtype]:
    """
    Compute the discrete, linear convolution of two 1-d arrays.

    Matches `numpy.convolve`.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: A 1-d array.
        v: A 1-d array.
        mode: One of `"full"` (the default), `"same"`, or `"valid"`.

    Returns:
        The convolution of `a` and `v`. For `"full"`, the length is
        `a.size + v.size - 1`; for `"same"`, `max(a.size, v.size)`;
        for `"valid"`, `max(a.size, v.size) - min(a.size, v.size) + 1`.

    Raises:
        NumojoError: If `a` or `v` is not 1-dimensional, or either is
            empty.
        NumojoError: If `mode` is not one of `"full"`, `"same"`, or
            `"valid"`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring("[1.0, 2.0, 3.0]")
        var v = nm.fromstring("[0.0, 1.0, 0.5]")
        print(nm.convolve(a, v))  # [0.0, 1.0, 2.5, 4.0, 1.5]
    ```
    """

    if (a.ndim != 1) or (v.ndim != 1):
        raise Error(
            NumojoError(
                category="shape",
                message="`convolve` only supports 1-dimensional arrays.",
                location="convolve",
            )
        )
    if (a.size == 0) or (v.size == 0):
        raise Error(
            NumojoError(
                category="value",
                message="`convolve` does not support empty arrays.",
                location="convolve",
            )
        )
    if (mode != "full") and (mode != "same") and (mode != "valid"):
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    '`mode` must be "full", "same", or "valid", got "{}"'
                ).format(mode),
                location="convolve",
            )
        )

    var m = a.size
    var n = v.size
    var full_len = m + n - 1
    var full = NDArray[returned_dtype](Shape(full_len))

    for k in range(full_len):
        var total = Scalar[returned_dtype](0)
        var lo = max(0, k - n + 1)
        var hi = min(k, m - 1)
        for i in range(lo, hi + 1):
            total += (
                a.item(i).cast[returned_dtype]()
                * v.item(k - i).cast[returned_dtype]()
            )
        full[Item(k)] = total

    if mode == "full":
        return full^

    var short_len = min(m, n)
    var long_len = max(m, n)
    var out_len: Int
    var offset: Int
    if mode == "same":
        out_len = long_len
        offset = (full_len - out_len) // 2
    else:  # valid
        out_len = long_len - short_len + 1
        offset = short_len - 1

    var result = NDArray[returned_dtype](Shape(out_len))
    for i in range(out_len):
        result[Item(i)] = full.item(offset + i)

    return result^


def correlate[
    dtype: DType, //, returned_dtype: DType = DType.float64
](
    a: NDArray[dtype], v: NDArray[dtype], mode: String = "valid"
) raises -> NDArray[returned_dtype]:
    """
    Compute the discrete, linear cross-correlation of two 1-d arrays.

    Matches `numpy.correlate` for real-valued input: `c[k] = sum_n
    a[n + k] * v[n]`. Note that NumPy's default `mode` for `correlate`
    is `"valid"`, unlike `convolve`'s `"full"`.

    Parameters:
        dtype: The element type.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        a: A 1-d array.
        v: A 1-d array.
        mode: One of `"valid"` (the default), `"full"`, or `"same"`.

    Returns:
        The cross-correlation of `a` and `v`. For `"full"`, the length
        is `a.size + v.size - 1`; for `"same"`, `max(a.size, v.size)`;
        for `"valid"`, `max(a.size, v.size) - min(a.size, v.size) + 1`.

    Raises:
        NumojoError: If `a` or `v` is not 1-dimensional, or either is
            empty.
        NumojoError: If `mode` is not one of `"full"`, `"same"`, or
            `"valid"`.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring("[1.0, 2.0, 3.0]")
        var v = nm.fromstring("[0.0, 1.0, 0.5]")
        print(nm.correlate(a, v))  # [3.5]
    ```
    """

    if (a.ndim != 1) or (v.ndim != 1):
        raise Error(
            NumojoError(
                category="shape",
                message="`correlate` only supports 1-dimensional arrays.",
                location="correlate",
            )
        )
    if (a.size == 0) or (v.size == 0):
        raise Error(
            NumojoError(
                category="value",
                message="`correlate` does not support empty arrays.",
                location="correlate",
            )
        )
    if (mode != "full") and (mode != "same") and (mode != "valid"):
        raise Error(
            NumojoError(
                category="value",
                message=String(
                    '`mode` must be "full", "same", or "valid", got "{}"'
                ).format(mode),
                location="correlate",
            )
        )

    var m = a.size
    var n = v.size
    var full_len = m + n - 1
    var full = NDArray[returned_dtype](Shape(full_len))

    for idx in range(full_len):
        var k = idx - (n - 1)
        var total = Scalar[returned_dtype](0)
        var lo = max(0, -k)
        var hi = min(n - 1, m - 1 - k)
        for i in range(lo, hi + 1):
            total += (
                a.item(i + k).cast[returned_dtype]()
                * v.item(i).cast[returned_dtype]()
            )
        full[Item(idx)] = total

    if mode == "full":
        return full^

    var short_len = min(m, n)
    var long_len = max(m, n)
    var out_len: Int
    var offset: Int
    if mode == "same":
        out_len = long_len
        offset = (full_len - out_len) // 2
    else:  # valid
        out_len = long_len - short_len + 1
        offset = short_len - 1

    var result = NDArray[returned_dtype](Shape(out_len))
    for i in range(out_len):
        result[Item(i)] = full.item(offset + i)

    return result^


def interp[
    dtype: DType,
    xpdtype: DType,
    fpdtype: DType,
    //,
    returned_dtype: DType = DType.float64,
](
    x: Scalar[dtype],
    xp: NDArray[xpdtype],
    fp: NDArray[fpdtype],
    left: Optional[Scalar[returned_dtype]] = None,
    right: Optional[Scalar[returned_dtype]] = None,
) raises -> Scalar[returned_dtype]:
    """
    One-dimensional linear interpolation of a scalar sample point.

    Matches `numpy.interp` for a scalar `x`. `xp` must be sorted in
    increasing order.

    Parameters:
        dtype: The element type of `x`.
        xpdtype: The element type of `xp`.
        fpdtype: The element type of `fp`.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        x: The sample point at which to interpolate.
        xp: The x-coordinates of the data points, increasing.
        fp: The y-coordinates of the data points, the same length as
            `xp`.
        left: The value to return for `x < xp[0]`. Defaults to
            `fp[0]`.
        right: The value to return for `x > xp[-1]`. Defaults to
            `fp[-1]`.

    Returns:
        The interpolated value at `x`.

    Raises:
        NumojoError: If `xp` and `fp` are not 1-dimensional and the
            same length, or if `xp` is empty.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var xp = nm.fromstring("[1.0, 2.0, 3.0]")
        var fp = nm.fromstring("[3.0, 2.0, 0.0]")
        print(nm.interp(Float64(2.5), xp, fp))  # 1.0
    ```
    """

    if (xp.ndim != 1) or (fp.ndim != 1) or (xp.size != fp.size):
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "`xp` and `fp` must be 1-dimensional and the same length."
                ),
                location="interp",
            )
        )
    if xp.size == 0:
        raise Error(
            NumojoError(
                category="value",
                message="`xp` must not be empty.",
                location="interp",
            )
        )

    var n = xp.size
    var xf = x.cast[returned_dtype]()
    var xp0 = xp.item(0).cast[returned_dtype]()
    var xpn = xp.item(n - 1).cast[returned_dtype]()

    if xf < xp0:
        return left.value() if left else fp.item(0).cast[returned_dtype]()
    if xf > xpn:
        return right.value() if right else fp.item(n - 1).cast[returned_dtype]()

    var lo = 0
    var hi = n - 1
    while lo < hi - 1:
        var mid = (lo + hi) // 2
        if xp.item(mid).cast[returned_dtype]() <= xf:
            lo = mid
        else:
            hi = mid

    var x_lo = xp.item(lo).cast[returned_dtype]()
    var x_hi = xp.item(hi).cast[returned_dtype]()
    var f_lo = fp.item(lo).cast[returned_dtype]()
    var f_hi = fp.item(hi).cast[returned_dtype]()

    if x_hi == x_lo:
        return f_lo
    return f_lo + (f_hi - f_lo) * (xf - x_lo) / (x_hi - x_lo)


def interp[
    dtype: DType,
    xpdtype: DType,
    fpdtype: DType,
    //,
    returned_dtype: DType = DType.float64,
](
    x: NDArray[dtype],
    xp: NDArray[xpdtype],
    fp: NDArray[fpdtype],
    left: Optional[Scalar[returned_dtype]] = None,
    right: Optional[Scalar[returned_dtype]] = None,
) raises -> NDArray[returned_dtype]:
    """
    One-dimensional linear interpolation at an array of sample points.

    Matches `numpy.interp`. `xp` must be sorted in increasing order.

    Parameters:
        dtype: The element type of `x`.
        xpdtype: The element type of `xp`.
        fpdtype: The element type of `fp`.
        returned_dtype: The returned data type, defaulting to float64.

    Args:
        x: An array of sample points. It is treated as flat
            regardless of its shape.
        xp: The x-coordinates of the data points, increasing.
        fp: The y-coordinates of the data points, the same length as
            `xp`.
        left: The value to return for `x < xp[0]`. Defaults to
            `fp[0]`.
        right: The value to return for `x > xp[-1]`. Defaults to
            `fp[-1]`.

    Returns:
        The interpolated values, flat and the same length as `x`.

    Raises:
        NumojoError: If `xp` and `fp` are not 1-dimensional and the
            same length, or if `xp` is empty.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var x = nm.fromstring("[0.0, 1.5, 4.0]")
        var xp = nm.fromstring("[1.0, 2.0, 3.0]")
        var fp = nm.fromstring("[3.0, 2.0, 0.0]")
        print(nm.interp(x, xp, fp))  # [3.0, 1.5, 0.0]
    ```
    """

    var flat_x = ravel(x)
    var result = NDArray[returned_dtype](Shape(flat_x.size))
    for i in range(flat_x.size):
        result[Item(i)] = interp[returned_dtype=returned_dtype](
            flat_x.item(i), xp, fp, left, right
        )
    return result^


def sinc[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """
    Return the normalized sinc function, `sin(pi*x) / (pi*x)`.

    Matches `numpy.sinc`. `sinc(0)` is defined as `1`.

    Parameters:
        dtype: The element type.

    Args:
        array: The input array.

    Returns:
        The element-wise normalized sinc of `array`.

    Constraints:
        The element type must be floating point.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring("[0.0, 0.5, 1.0]")
        print(nm.sinc(a))  # [1.0, 0.6366..., 0.0]
    ```
    """

    def _kernel[
        dtype: DType, width: Int
    ](value: SIMD[dtype, width]) {} -> SIMD[
        dtype, width
    ] where dtype.is_floating_point():
        var px = Scalar[dtype](Constants.pi) * value
        var result = math.sin(px) / px
        return value.eq(0).select(SIMD[dtype, width](1), result)

    return HostExecutor.apply_unary_float[dtype, _kernel](array)


def _i0_simd[
    dtype: DType, width: Int
](value: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Fixed-length power-series evaluation of `I0`, shared by `i0` and
    `kaiser`."""
    var x2 = (value * value) * Scalar[dtype](0.25)
    var term = SIMD[dtype, width](1)
    var total = SIMD[dtype, width](1)
    for k in range(1, 75):
        term = term * (x2 / Scalar[dtype](k * k))
        total = total + term
    return total


def i0[
    dtype: DType
](array: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """
    Return the order-0 modified Bessel function of the first kind.

    Matches `numpy.i0`. Evaluated with a fixed-length power series
    (`I0(x) = sum_k ((x/2)^k / k!)^2`), which converges quickly for the
    moderate argument range `i0` is typically used over (e.g. the
    `kaiser` window's `beta`).

    Parameters:
        dtype: The element type.

    Args:
        array: The input array.

    Returns:
        The element-wise `I0(x)`.

    Constraints:
        The element type must be floating point.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var a = nm.fromstring("[0.0, 1.0, 5.0]")
        print(nm.i0(a))  # [1.0, 1.2660..., 27.2398...]
    ```
    """

    def _kernel[
        dtype: DType, width: Int
    ](value: SIMD[dtype, width]) capturing -> SIMD[dtype, width]:
        return _i0_simd(value)

    return HostExecutor.apply_unary[dtype, _kernel](array)


def _i0_scalar[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    """Scalar `I0`, for callers (e.g. `kaiser`) that need one value."""
    return _i0_simd[dtype, 1](x)


def unwrap[
    dtype: DType
](p: NDArray[dtype], discont: Scalar[dtype] = Constants.pi) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """
    Unwrap a 1-d array of phase values by flipping jumps larger than
    `discont`.

    Matches `numpy.unwrap` for a 1-d array and the default period of
    `2*pi`: wherever the difference between consecutive elements is
    larger in magnitude than `discont`, the later values are shifted
    by a multiple of `2*pi` so that the jump is no larger than `pi`.

    Parameters:
        dtype: The element type.

    Args:
        p: A 1-d array of phase values.
        discont: The maximum discontinuity between values, below
            which no correction is applied. Defaults to `pi`.

    Returns:
        The unwrapped array, the same shape as `p`.

    Raises:
        NumojoError: If `p` is not 1-dimensional.

    Constraints:
        The element type must be floating point.

    Examples:
    ```mojo
    import numojo as nm
    def main() raises:
        var p = nm.fromstring("[0.0, 3.1, -3.1, 0.0]")
        print(nm.unwrap(p))  # [0.0, 3.1, 3.183..., 6.283...]
    ```
    """

    if p.ndim != 1:
        raise Error(
            NumojoError(
                category="shape",
                message="`unwrap` only supports 1-dimensional arrays.",
                location="unwrap",
            )
        )

    var two_pi = Scalar[dtype](2) * Scalar[dtype](Constants.pi)
    var n = p.size
    var result = NDArray[dtype](Shape(n))
    if n == 0:
        return result^

    result[Item(0)] = p.item(0)
    var correction = Scalar[dtype](0)
    for i in range(1, n):
        var dd = p.item(i) - p.item(i - 1)
        var wrapped = dd + Scalar[dtype](Constants.pi)
        var ddmod = (wrapped - two_pi * math.floor(wrapped / two_pi)) - Scalar[
            dtype
        ](Constants.pi)
        if (ddmod == -Scalar[dtype](Constants.pi)) and (dd > 0):
            ddmod = Scalar[dtype](Constants.pi)
        var ph_correct = ddmod - dd
        if abs(dd) < discont:
            ph_correct = 0
        correction += ph_correct
        result[Item(i)] = p.item(i) + correction

    return result^

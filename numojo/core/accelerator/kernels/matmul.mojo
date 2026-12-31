# ===----------------------------------------------------------------------=== #
# NuMojo: Accelerator matmul kernels
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Matmul Kernels (numojo.core.accelerator.kernels.matmul).
========================================================
Unified CPU/GPU matrix multiplication for `NDArrayLike` owners and views.
Built on MAX's `linalg.matmul` over an inline `TileTensor`.

Exports
-------
- `matmul_into`: In-place matrix multiplication kernel dispatch.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.sys.info import CompilationTarget

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from layout import Coord, TileTensor
from layout.layout import row_major
from linalg.matmul import matmul as _max_matmul
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.accelerator.array_like import NDArrayLike
from numojo.core.accelerator.device import shared_device_context
from numojo.core.error import NumojoError
from numojo.core.layout.ndlayout import Shape

# ===----------------------------------------------------------------------=== #
# Local
# ===----------------------------------------------------------------------=== #
from .elementwise import launch_config


def matmul_into[
    LhsType: NDArrayLike,
    RhsType: NDArrayLike,
    DstType: NDArrayLike,
](lhs: LhsType, rhs: RhsType, mut out: DstType) raises:
    """Compute `lhs @ rhs` into `out`, following NumPy's `matmul` shape rules.

    A 1-D operand is treated as a `(1, K)` row (left operand) or `(K, 1)`
    column (right operand) matrix for the multiply itself; `out`'s shape
    is whatever the caller already gave it, and drives the dimensions the
    multiply targets rather than being recomputed here -- use the
    allocating `matmul` free function when the output shape should be
    derived from `lhs`/`rhs` automatically. Leading dimensions beyond the
    trailing matrix (or vector) dims are batch dimensions, broadcast by
    NumPy's rules (a size-`1` batch dimension aligns with anything).

    Dispatches at compile time on `LhsType.DeviceType`:

    - **CPU:** `linalg.matmul.matmul` over an inline `TileTensor` per batch
      slice, on `DeviceContext.CPU` tier.
    - **GPU:** The same call per batch slice on the shared device context;
      asynchronous and stream-ordered, with one `synchronize()` call made
      only for the empty-input early return (nothing to launch there).

    Parameters:
        LhsType: Left-hand `NDArrayLike` owner or view type.
        RhsType: Right-hand `NDArrayLike` owner or view type.
        DstType: Writable destination `NDArrayLike` owner or view type.

    Args:
        lhs: Left-hand operand; rank 1 or more.
        rhs: Right-hand operand; rank 1 or more, sharing `lhs`'s inner
            dimension.
        out: Writable destination with `lhs`'s batch shape broadcast
            against `rhs`'s, and the surviving `(M, N)`, `(M,)`, `(N,)`,
            or scalar trailing shape.

    Raises:
        NumojoError: If either operand is 0-D, the inner dimensions
            disagree, the batch shapes do not broadcast, or any operand
            is not C-contiguous.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device
        from numojo.core.accelerator.kernels.matmul import matmul_into
        from numojo.core.accelerator_ndarray import arange, zeros
        from numojo.core.layout.ndlayout import Shape

        def main() raises:
            var a = arange[DType.float32, Device.CPU](6.0).reshape(Shape(2, 3))
            var b = arange[DType.float32, Device.CPU](3.0).reshape(
                Shape(3, 1)
            ) + 1.0
            var out = zeros[DType.float32, Device.CPU](Shape(2, 1))
            matmul_into(a, b, out)
            print(out.item(0, 0), out.item(1, 0))
        ```
        Output:
        ```
        8.0 26.0
        ```
    """
    comptime dtype = LhsType.ElementType
    comptime assert (
        DstType.Writable
    ), "matmul_into requires a writable destination"
    comptime assert (
        LhsType.DeviceType == RhsType.DeviceType
        and LhsType.DeviceType == DstType.DeviceType
    ), "matmul_into requires all operands to be on the same device"
    comptime assert (
        LhsType.ElementType == RhsType.ElementType
        and LhsType.ElementType == DstType.ElementType
    ), "matmul_into requires all operands to share an element type"

    var m: Int
    var n: Int
    var k: Int
    var lhs_is_1d: Bool
    var rhs_is_1d: Bool
    var lhs_batch: List[Int]
    var rhs_batch: List[Int]
    var batch_shape: List[Int]
    (
        m,
        n,
        k,
        lhs_is_1d,
        rhs_is_1d,
        lhs_batch,
        rhs_batch,
        batch_shape,
    ) = _matmul_shape(lhs, rhs, location="matmul_into(lhs, rhs, out)")

    var expected_dims = _matmul_out_dims(
        lhs_is_1d, rhs_is_1d, m, n, batch_shape
    )
    if not _dims_equal(out.shape().tolist(), expected_dims):
        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "matmul_into: out has shape {} but expected {}."
                ).format(out.shape().__str__(), Shape(expected_dims).__str__()),
                location="matmul_into(lhs, rhs, out)",
            )
        )

    var batch_size = 1
    for d in batch_shape:
        batch_size *= d

    if batch_size == 0 or m == 0 or n == 0:
        return

    if (
        not lhs.is_c_contiguous()
        or not rhs.is_c_contiguous()
        or not out.is_c_contiguous()
    ):
        raise Error(
            NumojoError(
                category="value",
                message=(
                    "matmul_into currently requires C-contiguous operands"
                    " and destination."
                ),
                location="matmul_into(lhs, rhs, out)",
            )
        )

    var lhs_ptr = (
        lhs.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var rhs_ptr = (
        rhs.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var out_ptr = out.unsafe_mut_ptr().unsafe_origin_cast[MutAnyOrigin]()

    var lhs_matrix_size = m * k
    var rhs_matrix_size = k * n
    var out_matrix_size = m * n

    if k == 0:
        comptime if DstType.DeviceType.type == "cpu":
            for i in range(batch_size * out_matrix_size):
                out_ptr.unsafe_store[width=1](i, Scalar[DstType.ElementType](0))
        else:
            _fill_scalar_gpu(out, Scalar[DstType.ElementType](0))
        return

    comptime if LhsType.DeviceType.type == "cpu":
        comptime target = CompilationTarget[]()
        var context = DeviceContext[target]()
        for bi in range(batch_size):
            var batch_idx = _unravel(bi, batch_shape)
            var lhs_off = _batch_offset(lhs_batch, batch_idx, lhs_matrix_size)
            var rhs_off = _batch_offset(rhs_batch, batch_idx, rhs_matrix_size)
            var out_off = bi * out_matrix_size

            var a_tile = TileTensor(
                lhs_ptr.unsafe_offset(lhs_off), row_major(Coord(m, k))
            )
            var b_tile = TileTensor(
                rhs_ptr.unsafe_offset(rhs_off), row_major(Coord(k, n))
            )
            var c_tile = TileTensor(
                out_ptr.unsafe_offset(out_off), row_major(Coord(m, n))
            )
            _max_matmul(c_tile, a_tile, b_tile, context)
    else:
        comptime assert LhsType.DeviceType.type == "gpu"
        var context = shared_device_context[LhsType.DeviceType]()
        for bi in range(batch_size):
            var batch_idx = _unravel(bi, batch_shape)
            var lhs_off = _batch_offset(lhs_batch, batch_idx, lhs_matrix_size)
            var rhs_off = _batch_offset(rhs_batch, batch_idx, rhs_matrix_size)
            var out_off = bi * out_matrix_size

            var a_tile = TileTensor(
                lhs_ptr.unsafe_offset(lhs_off), row_major(Coord(m, k))
            )
            var b_tile = TileTensor(
                rhs_ptr.unsafe_offset(rhs_off), row_major(Coord(k, n))
            )
            var c_tile = TileTensor(
                out_ptr.unsafe_offset(out_off), row_major(Coord(m, n))
            )
            _max_matmul(c_tile, a_tile, b_tile, context)


def _matmul_shape[
    LhsType: NDArrayLike, RhsType: NDArrayLike
](lhs: LhsType, rhs: RhsType, location: String) raises -> Tuple[
    Int, Int, Int, Bool, Bool, List[Int], List[Int], List[Int]
]:
    """Validate `lhs`/`rhs` and compute `(m, n, k, lhs_is_1d, rhs_is_1d,
    lhs_batch, rhs_batch, batch_shape)`, following NumPy's `matmul` shape
    rules. Shared by `matmul_into` (to validate a caller-supplied `out`)
    and the allocating `matmul` free function (to size a new `out`), so the
    broadcast rules live in exactly one place.
    """
    var lhs_ndim = lhs.ndim()
    var rhs_ndim = rhs.ndim()
    if lhs_ndim == 0 or rhs_ndim == 0:
        raise Error(
            NumojoError(
                category="shape",
                message="matmul does not accept 0-D operands.",
                location=location,
            )
        )

    var lhs_shape = lhs.shape().tolist()
    var rhs_shape = rhs.shape().tolist()
    var lhs_is_1d = lhs_ndim == 1
    var rhs_is_1d = rhs_ndim == 1

    var m = 1 if lhs_is_1d else lhs_shape[lhs_ndim - 2]
    var k_a = lhs_shape[lhs_ndim - 1]
    var k_b: Int
    var n: Int
    if rhs_is_1d:
        k_b = rhs_shape[0]
        n = 1
    else:
        k_b = rhs_shape[rhs_ndim - 2]
        n = rhs_shape[rhs_ndim - 1]

    if k_a != k_b:
        raise Error(
            NumojoError(
                category="shape",
                message=String(
                    "matmul: inner dimensions {} and {} do not match."
                ).format(k_a, k_b),
                location=location,
            )
        )

    var lhs_batch_ndim = lhs_ndim - (1 if lhs_is_1d else 2)
    var rhs_batch_ndim = rhs_ndim - (1 if rhs_is_1d else 2)
    var lhs_batch = List[Int]()
    for a in range(lhs_batch_ndim):
        lhs_batch.append(lhs_shape[a])
    var rhs_batch = List[Int]()
    for a in range(rhs_batch_ndim):
        rhs_batch.append(rhs_shape[a])

    var batch_ndim = max(lhs_batch_ndim, rhs_batch_ndim)
    var batch_shape = List[Int]()
    for i in range(batch_ndim):
        var lhs_dim = _dim_from_right(lhs_batch, batch_ndim, i)
        var rhs_dim = _dim_from_right(rhs_batch, batch_ndim, i)
        if lhs_dim != 1 and rhs_dim != 1 and lhs_dim != rhs_dim:
            raise Error(
                NumojoError(
                    category="shape",
                    message=String(
                        "matmul: batch dimensions {} and {} do not broadcast."
                    ).format(lhs_dim, rhs_dim),
                    location=location,
                )
            )
        # NumPy broadcasting: the non-`1` side wins, including when it is
        # `0` -- `max(lhs_dim, rhs_dim)` would wrongly broadcast `0` and
        # `1` to `1`.
        batch_shape.append(rhs_dim if lhs_dim == 1 else lhs_dim)

    return (
        m,
        n,
        k_a,
        lhs_is_1d,
        rhs_is_1d,
        lhs_batch^,
        rhs_batch^,
        batch_shape^,
    )


@always_inline
def _matmul_out_dims(
    lhs_is_1d: Bool, rhs_is_1d: Bool, m: Int, n: Int, batch_shape: List[Int]
) -> List[Int]:
    """Build matmul's output shape: `batch_shape` plus the surviving
    `(M, N)`, `(M,)`, `(N,)`, or scalar trailing dims."""
    var out_dims = List[Int]()
    for d in batch_shape:
        out_dims.append(d)
    if not lhs_is_1d:
        out_dims.append(m)
    if not rhs_is_1d:
        out_dims.append(n)
    return out_dims^


@always_inline
def _dims_equal(a: List[Int], b: List[Int]) -> Bool:
    """Elementwise-compare two shape lists."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _fill_scalar_gpu_kernel[
    dtype: DType
](ptr: Pointer[Scalar[dtype], MutAnyOrigin], value: Scalar[dtype], size: Int64):
    """GPU kernel body: store `value` into one element of `ptr`. Not meant
    to be called directly; `_fill_scalar_gpu` dispatches it."""
    var i = Int64(thread_idx.x) + Int64(block_idx.x) * Int64(block_dim.x)
    if i < size:
        ptr.unsafe_store(Int(i), value)


def _fill_scalar_gpu[
    DstType: NDArrayLike
](mut dst: DstType, value: Scalar[DstType.ElementType]) raises:
    """Fill `dst`'s GPU buffer with `value`, asynchronously on the shared
    device context. Backs `matmul_into`'s zero-`k` fill: a host `for` loop
    cannot write through a GPU pointer."""
    var n = dst.size()
    var ptr = dst.unsafe_mut_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var context = shared_device_context[DstType.DeviceType]()
    var grid_dim: Int
    var block_dim_size: Int
    grid_dim, block_dim_size = launch_config(n)
    context.enqueue_function[_fill_scalar_gpu_kernel[DstType.ElementType]](
        ptr, value, Int64(n), grid_dim=grid_dim, block_dim=block_dim_size
    )


@always_inline
def _dim_from_right(shape: List[Int], full_ndim: Int, i: Int) -> Int:
    """Read `shape[i]` right-aligned against a `full_ndim`-long axis list,
    returning `1` for an axis `shape` does not have."""
    var own_ndim = len(shape)
    var pad = full_ndim - own_ndim
    if i < pad:
        return 1
    return shape[i - pad]


@always_inline
def _unravel(var flat: Int, shape: List[Int]) -> List[Int]:
    """Decode a flat row-major index into per-axis coordinates."""
    var ndim = len(shape)
    var result = List[Int](length=ndim, fill=0)
    for rev in range(ndim):
        var axis = ndim - 1 - rev
        result[axis] = flat % shape[axis]
        flat //= shape[axis]
    return result^


@always_inline
def _batch_offset(
    own_shape: List[Int], batch_idx: List[Int], matrix_size: Int
) -> Int:
    """Flat element offset of one batch slice within a C-contiguous array
    whose batch dimensions are `own_shape`, under broadcasting against the
    wider `batch_idx` coordinate (a size-`1` own axis always resolves to
    index `0`)."""
    var own_ndim = len(own_shape)
    var full_ndim = len(batch_idx)
    var offset = 0
    var stride = matrix_size
    for rev in range(own_ndim):
        var own_axis = own_ndim - 1 - rev
        var full_axis = full_ndim - 1 - rev
        var dim = own_shape[own_axis]
        var idx = batch_idx[full_axis] if dim != 1 else 0
        offset += idx * stride
        stride *= dim
    return offset

# ===----------------------------------------------------------------------=== #
# NuMojo: Routines module
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Routines (numojo.routines).
===========================
NumPy-like functionality grouped by topic.

Topics include math, linalg, statistics, creation, manipulation, and more.

Exports
-------
- Topic namespaces (e.g. `numojo.routines.math`, `numojo.routines.linalg`, ...).
- A curated set of convenience functions at `numojo.routines.*` for ergonomic
  internal use and power users.

Notes
-----
- Public user-facing imports should generally come from the top-level `numojo`
  module (or `numojo.prelude`) rather than importing deeply from this package.
- Keep this initializer predictable: add new re-exports only when they are
  stable and widely used.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from . import (
    bitwise,
    creation,
    functional,
    indexing,
    linalg,
    logic,
    manipulation,
    math,
    operations,
    random,
    searching,
    setops,
    sorting,
    statistics,
)
from .bitwise import (
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    invert,
    left_shift,
    right_shift,
)
from .creation import (
    arange,
    array,
    diag,
    diagflat,
    empty,
    empty_like,
    eye,
    fromstring,
    full,
    full_like,
    geomspace,
    identity,
    linspace,
    logspace,
    meshgrid,
    ones,
    ones_like,
    tri,
    tril,
    triu,
    vander,
    zeros,
    zeros_like,
)
from .functional import (
    apply_along_axis_indices,
    apply_along_axis_inplace,
    apply_along_axis_preserve,
    apply_along_axis_reduce,
    apply_along_axis_reduce_to_int,
    apply_along_axis_reduce_with_dtype,
)
from .indexing import (
    compress,
    fancy_index,
    flatnonzero,
    nonzero,
    put,
    ravel_multi_index,
    take,
    take_along_axis,
    unravel_index,
    `where`,
)
from .io import (
    load,
    load_npy,
    load_torch,
    loadtxt,
    save,
    save_npy,
    save_torch,
    savetxt,
    set_printoptions,
)
from .linalg.misc import diagonal
from .logic import (
    all,
    any,
    equal,
    greater,
    greater_equal,
    isfinite,
    isinf,
    isnan,
    less,
    less_equal,
    not_equal,
)
from .manipulation import (
    append,
    array_split,
    atleast_1d,
    atleast_2d,
    atleast_3d,
    broadcast_arrays,
    broadcast_shapes,
    broadcast_to,
    column_stack,
    concatenate,
    copyto,
    delete,
    expand_dims,
    flip,
    fliplr,
    flipud,
    hstack,
    matrix_transpose,
    moveaxis,
    ndim,
    pad,
    permute_dims,
    ravel,
    repeat,
    reshape,
    roll,
    row_stack,
    shape,
    size,
    split,
    squeeze,
    swapaxes,
    transpose,
    vstack,
)
from .math import (
    acos,
    acosh,
    add,
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctanh,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cbrt,
    clip,
    copysign,
    cos,
    cosh,
    cumprod,
    cumsum,
    diff,
    div,
    exp,
    exp2,
    expm1,
    floor_div,
    fma,
    fmax,
    fmin,
    fmod,
    gradient,
    hypot,
    hypot_fma,
    log,
    log10,
    log1p,
    log2,
    max,
    maximum,
    min,
    minimum,
    mod,
    mul,
    negative,
    nextafter,
    positive,
    pow,
    power,
    prod,
    remainder,
    rint,
    roundeven,
    rsqrt,
    scalb,
    sign,
    sin,
    sinh,
    sqrt,
    square,
    sub,
    sum,
    tabs,
    tan,
    tanh,
    tceil,
    tfloor,
    tround,
    ttrunc,
)
from .operations import HostExecutor
from .searching import (
    argmax,
    argmin,
    count_nonzero,
)
from .setops import (
    unique,
    unique_all,
    unique_counts,
    unique_index,
    unique_inverse,
)
from .sorting import (
    argsort,
    sort,
)
from .statistics import (
    mean,
    median,
    mode,
    stddev,
    variance,
)

# ===----------------------------------------------------------------------=== #
# NuMojo: Flags
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Flags (numojo.core.layout.flags).
=================================
Memory layout information for NuMojo arrays.

Exports
-------
- `Flags`: Layout flags.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.layout.ndshape import NDArrayShape
from numojo.core.layout.ndstrides import NDArrayStrides


struct Flags(ImplicitlyCopyable, RegisterPassable):
    """
    Information about the memory layout of the array.
    The Flags object can be accessed dictionary-like.
    or by using lowercased attribute names.
    Short names are available for convenience when using dictionary-like access.
    """

    # attributes
    var C_CONTIGUOUS: Bool
    """C_CONTIGUOUS (C): The data is in a C-style contiguous segment."""
    var F_CONTIGUOUS: Bool
    """F_CONTIGUOUS (F): The data is in a Fortran-style contiguous segment."""
    var OWNDATA: Bool
    """OWNDATA (O): The array owns the underlying data buffer."""
    var WRITEABLE: Bool
    """
    The data area can be written to.
    If it is False, the data is read-only and be blocked from writing.
    The WRITEABLE field of a view or slice is inherited from the array where
    it is derived. If the parent object is not writeable, the child object is
    also not writeable. If the parent object is writeable, the child object may
    be not writeable.
    """
    var FORC: Bool
    """F_CONTIGUOUS or C_CONTIGUOUS."""

    # ===----------------------------------------------------------------------=== #
    # Lifecycle Methods
    # ===----------------------------------------------------------------------=== #

    def __init__(
        out self,
        c_contiguous: Bool,
        f_contiguous: Bool,
        owndata: Bool,
        writeable: Bool,
    ):
        """Create `Flags` directly from already-known contiguity bits.

        Use this overload when the caller already knows whether the
        layout is C/F-contiguous (for example, a freshly allocated array
        is always both); use the `shape`/`strides` overload below when
        contiguity itself needs to be derived.

        Args:
            c_contiguous: The data is in a C-style contiguous segment.
            f_contiguous: The data is in a Fortran-style contiguous segment.
            owndata: The array owns the underlying data buffer.
            writeable: The data area can be written to.

        Examples:
        ```mojo
        from numojo.core.layout.flags import Flags
        def main():
            var flags = Flags(
                c_contiguous=True, f_contiguous=False, owndata=True, writeable=True
            )
        ```
        """

        self.C_CONTIGUOUS = c_contiguous
        self.F_CONTIGUOUS = f_contiguous
        self.OWNDATA = owndata
        self.WRITEABLE = writeable
        self.FORC = f_contiguous or c_contiguous

    def __init__(
        out self,
        shape: NDArrayShape,
        strides: NDArrayStrides,
        owndata: Bool,
        writeable: Bool,
    ) raises:
        """Create `Flags`, deriving C/F-contiguity from `shape`/`strides`.

        Use this overload whenever contiguity isn't already known, such
        as after a reshape or a sliced view.

        Args:
            shape: The shape of the array.
            strides: The strides of the array.
            owndata: The array owns the underlying data buffer.
            writeable: The data area can be written to.

        Examples:
        ```mojo
        import numojo as nm
        from numojo.core.layout import NDArrayShape, NDArrayStrides
        from numojo.core.layout.flags import Flags
        def main() raises:
            var shape = NDArrayShape(2, 3)
            var strides = NDArrayStrides(shape=shape)
            var flags = Flags(shape, strides, owndata=True, writeable=True)
        ```
        """
        var ndim = len(shape)
        # 0-D and 1-D arrays are both C and F contiguous
        if ndim == 0 or ndim == 1:
            self.C_CONTIGUOUS = True
            self.F_CONTIGUOUS = True
        else:
            # C-contiguity: last stride == 1, strides/shape scan from back
            self.C_CONTIGUOUS = True
            if strides[ndim - 1] != 1:
                self.C_CONTIGUOUS = False
            else:
                var expected = strides[ndim - 1]
                for k in range(ndim - 2, -1, -1):
                    expected = expected * (shape[k + 1] if k + 1 < ndim else 1)
                    # Only multiply if that dimension is not 1, otherwise skip
                    if shape[k + 1] != 1:
                        if strides[k] != expected:
                            self.C_CONTIGUOUS = False
                            break
                    else:
                        # When shape of that dimension is 1, skip the stride check and reset expected
                        expected = strides[k]
            # F-contiguity: first stride == 1, strides/shape scan from front
            self.F_CONTIGUOUS = True
            if strides[0] != 1:
                self.F_CONTIGUOUS = False
            else:
                var expected = strides[0]
                for k in range(1, ndim):
                    expected = expected * (shape[k - 1] if k - 1 >= 0 else 1)
                    if shape[k - 1] != 1:
                        if strides[k] != expected:
                            self.F_CONTIGUOUS = False
                            break
                    else:
                        expected = strides[k]
        self.OWNDATA = owndata
        self.WRITEABLE = writeable
        self.FORC = self.F_CONTIGUOUS or self.C_CONTIGUOUS

    def __init__(
        out self,
        shape: Tuple[Int, Int],
        strides: Tuple[Int, Int],
        owndata: Bool,
        writeable: Bool,
    ):
        """Create `Flags` for a 2-D array, from tuple shape/strides.

        A cheaper specialization of the `NDArrayShape`/`NDArrayStrides`
        overload above for the common 2-D (matrix) case.

        Args:
            shape: The `(rows, cols)` shape of the array.
            strides: The `(row_stride, col_stride)` strides of the array.
            owndata: The array owns the underlying data buffer.
            writeable: The data area can be written to.

        Examples:
        ```mojo
        from numojo.core.layout.flags import Flags
        def main():
            var flags = Flags((2, 3), (3, 1), owndata=True, writeable=True)
        ```
        """

        self.C_CONTIGUOUS = (
            True if (strides[1] == 1) or (shape[1] == 1) else False
        )
        self.F_CONTIGUOUS = (
            True if (strides[0] == 1) or (shape[0] == 1) else False
        )
        self.OWNDATA = owndata
        self.WRITEABLE = writeable
        self.FORC = self.F_CONTIGUOUS or self.C_CONTIGUOUS

    def __init__(out self, *, copy: Self):
        """Create `Flags` by copying another `Flags` instance.

        Args:
            copy: The `Flags` object to copy information from.

        Examples:
        ```mojo
        from numojo.core.layout.flags import Flags
        def main():
            var original = Flags(
                c_contiguous=True, f_contiguous=False, owndata=True, writeable=True
            )
            var duplicate = original.copy()
        ```
        """

        self.C_CONTIGUOUS = copy.C_CONTIGUOUS
        self.F_CONTIGUOUS = copy.F_CONTIGUOUS
        self.OWNDATA = copy.OWNDATA
        self.WRITEABLE = copy.WRITEABLE
        self.FORC = copy.FORC

    # ===----------------------------------------------------------------------=== #
    # Get and Set Dunder Methods
    # ===----------------------------------------------------------------------=== #

    def __getitem__(self, key: String) raises -> Bool:
        """
        Get the value of the fields with the given key.
        The Flags object can be accessed dictionary-like.
        Short names are available for convenience.

        Args:
            key: The key of the field to get.

        Returns:
            The value of the field with the given key.
        """
        if (
            (key != "C_CONTIGUOUS")
            and (key != "C")
            and (key != "F_CONTIGUOUS")
            and (key != "F")
            and (key != "OWNDATA")
            and (key != "O")
            and (key != "WRITEABLE")
            and (key != "W")
            and (key != "FORC")
        ):
            # raise Error(
            #     String(
            #         "\nError in `Flags.__getitem__()`: "
            #         "Invalid field name or short name: {}"
            #     ).format(key)
            # )
            raise Error(
                NumojoError(
                    category="memory",
                    message=String(
                        "Invalid Flags key: '{}'. Valid keys: C_CONTIGUOUS, C,"
                        " F_CONTIGUOUS, F, OWNDATA, O, WRITEABLE, W, FORC."
                    ).format(key),
                    location=String("numojo.core.flags.__getitem__"),
                )
            )
        if (key == "C_CONTIGUOUS") or (key == "C"):
            return self.C_CONTIGUOUS
        elif (key == "F_CONTIGUOUS") or (key == "F"):
            return self.F_CONTIGUOUS
        elif (key == "OWNDATA") or (key == "O"):
            return self.OWNDATA
        elif (key == "WRITEABLE") or (key == "W"):
            return self.WRITEABLE
        else:
            return self.FORC

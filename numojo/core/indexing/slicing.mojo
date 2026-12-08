# ===----------------------------------------------------------------------=== #
# NuMojo: Slicing
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Slicing (numojo.core.indexing.slicing).
=======================================
Internal data structures and utilities for handling array slicing operations.

This module provides the internal infrastructure for slicing arrays, including
type information tracking for different index types (integer, slice, ellipsis, newaxis).

Notes:
    - This module is internal to NuMojo and not part of the public API.
    - Used internally for slice parsing and validation.

Exports
-------
- `Slice`: Slice representation.
- `IndexTypeInfo`: Tags one index-list entry by which of
  integer/slice/ellipsis/newaxis it is.
- `InternalSlice`: A fully resolved (start, end, step), post-normalization.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import ceil

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.layout.ndshape import NDArrayShape


# ===----------------------------------------------------------------------=== #
# Internal Data Structure: IndexTypeInfo
# ===----------------------------------------------------------------------=== #
struct IndexTypeInfo(ImplicitlyCopyable):
    """Tags one entry of a parsed index list by its kind.

    Exactly one of the four fields is expected to be `True` at a time;
    used internally while resolving a mixed `[int, slice, ..., newaxis]`
    index list into separate per-kind handling.
    """

    var is_integer: Bool
    var is_slice: Bool
    var is_ellipsis: Bool
    var is_newaxis: Bool

    def __init__(
        out self,
        is_integer: Bool = False,
        is_slice: Bool = False,
        is_ellipsis: Bool = False,
        is_newaxis: Bool = False,
    ):
        """Create an `IndexTypeInfo`, defaulting every kind to `False`.

        Args:
            is_integer: Whether this entry is a plain integer index.
            is_slice: Whether this entry is a `Slice`.
            is_ellipsis: Whether this entry is `...`.
            is_newaxis: Whether this entry is a `NewAxis`/`newaxis`.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import IndexTypeInfo
        def main():
            var info = IndexTypeInfo(is_slice=True)
        ```
        """
        self.is_integer = is_integer
        self.is_slice = is_slice
        self.is_ellipsis = is_ellipsis
        self.is_newaxis = is_newaxis

    def __repr__(self) -> String:
        return (
            "IndexTypeInfo(is_integer={}, is_slice={}, is_ellipsis={},"
            " is_newaxis={})".format(
                self.is_integer,
                self.is_slice,
                self.is_ellipsis,
                self.is_newaxis,
            )
        )

    def __str__(self) -> String:
        return (
            "IndexTypeInfo(is_integer={}, is_slice={}, is_ellipsis={},"
            " is_newaxis={})".format(
                self.is_integer,
                self.is_slice,
                self.is_ellipsis,
                self.is_newaxis,
            )
        )

    def size(self) -> Int:
        """Count how many of the four kind fields are `True`.

        Normally `0` or `1`, since exactly one kind applies; mostly
        useful as a sanity check.

        Returns:
            The number of `True` fields.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import IndexTypeInfo
        def main():
            print(IndexTypeInfo(is_slice=True).size())  # 1
        ```
        """
        var size = 0
        if self.is_integer:
            size += 1
        if self.is_slice:
            size += 1
        if self.is_ellipsis:
            size += 1
        if self.is_newaxis:
            size += 1
        return size


# ===----------------------------------------------------------------------=== #
# Internal Data Structure: InternalSlice
# ===----------------------------------------------------------------------=== #
struct InternalSlice(ImplicitlyCopyable):
    """A fully resolved `(start, end, step)`, with no `Optional` fields.

    Unlike `Slice`, whose `start`/`end`/`step` are each `Optional[Int]`
    with Python-style defaults, every field here is a concrete `Int`.
    Produced by `adjust_list` once a `Slice`'s defaults and negative
    indices have been resolved against a specific dimension size.
    """

    var start: Int
    var end: Int
    var step: Int

    def __init__(out self, start: Int, end: Int, step: Int):
        """Create an `InternalSlice` from already-resolved bounds.

        Args:
            start: The concrete start index.
            end: The concrete end index (exclusive).
            step: The concrete step; must be non-zero to be usable with
                `check_bounds`/traversal.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main():
            var s = InternalSlice(0, 5, 1)
        ```
        """
        self.start = start
        self.end = end
        self.step = step

    def __repr__(self) -> String:
        return "InternalSlice(start={}, end={}, step={})".format(
            self.start, self.end, self.step
        )

    def __str__(self) -> String:
        return "InternalSlice(start={}, end={}, step={})".format(
            self.start, self.end, self.step
        )

    def __eq__(self, other: Self) -> Bool:
        return (
            self.start == other.start
            and self.end == other.end
            and self.step == other.step
        )

    def __ne__(self, other: Self) -> Bool:
        return not self.__eq__(other)

    def to_tuple(self) -> Tuple[Int, Int, Int]:
        """Return `(start, end, step)` as a plain tuple.

        Returns:
            The `(start, end, step)` tuple.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main():
            print(InternalSlice(0, 5, 1).to_tuple())  # (0, 5, 1)
        ```
        """
        return (self.start, self.end, self.step)

    def to_slice(self) -> Slice:
        """Convert back to a `Slice` with the same concrete bounds.

        Returns:
            A `Slice(start, end, step)`.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main():
            var s = InternalSlice(0, 5, 1).to_slice()
        ```
        """
        return Slice(self.start, self.end, self.step)

    def normalize(self, dim: Int) -> InternalSlice:
        """Resolve a negative `start`/`end` against dimension size `dim`.

        Args:
            dim: The size of the dimension this slice indexes into.

        Returns:
            A new `InternalSlice` with `start`/`end` made non-negative
            (counted from the end of the dimension), `step` unchanged.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main():
            print(InternalSlice(-2, -1, 1).normalize(5).to_tuple())  # (3, 4, 1)
        ```
        """
        var start_norm = self.start
        var end_norm = self.end

        if self.start < 0:
            start_norm = dim + self.start
        if self.end < 0:
            end_norm = dim + self.end

        return InternalSlice(start_norm, end_norm, self.step)

    def check_bounds(self, dim: Int) raises:
        """Check that `start`/`end` fall within `[0, dim]` and `step != 0`.

        Expects `start`/`end` to already be non-negative, e.g. via
        `normalize`.

        Args:
            dim: The size of the dimension this slice indexes into.

        Raises:
            NumojoError: If `start` is outside `[0, dim)`, `end` is
                outside `[0, dim]`, or `step == 0`.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main() raises:
            InternalSlice(0, 5, 1).check_bounds(5)  # ok
        ```
        """
        if self.start < 0 or self.start >= dim:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Slice start index {} out of bounds for dimension of"
                        " size {}".format(self.start, dim)
                    ),
                    location="InternalSlice.check_bounds()",
                )
            )
        if self.end < 0 or self.end > dim:
            raise Error(
                NumojoError(
                    category="index",
                    message=(
                        "Slice end index {} out of bounds for dimension of"
                        " size {}".format(self.end, dim)
                    ),
                    location="InternalSlice.check_bounds()",
                )
            )
        if self.step == 0:
            raise Error(
                NumojoError(
                    category="index",
                    message="Slice step cannot be zero",
                    location="InternalSlice.check_bounds()",
                )
            )

    @staticmethod
    def get_slice_info(s: Slice, dim: Int) -> Tuple[Int, Int, Int, Int]:
        """
        Get complete slice information for a given dimension.

        Args:
            s: The slice to process.
            dim: The dimension size to process against.

        Returns:
            A tuple of (start, end, step, length) for the slice.

        Notes:
            For cases with step = 0, error handling should be done prior to calling this function.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main():
            print(InternalSlice.get_slice_info(Slice(1, 4), 5))  # (1, 4, 1, 3)
        ```
        """
        var start: Int
        var end: Int
        var step: Int = s.step.or_else(1)
        var length: Int

        if step > 0:
            start = s.start.or_else(0)
            end = s.end.or_else(dim)
        else:
            start = s.start.or_else(dim - 1)
            end = s.end.or_else(-dim - 1)

        if start < 0:
            start += dim
        if end < 0:
            end += dim

        if step > 0:
            length = max((end - start + step - 1) // step, 0)
        else:
            length = max((start - end - step - 1) // -step, 0)

        return (start, end, step, length)

    def get_slice_info(self, dim: Int) -> Tuple[Int, Int, Int, Int]:
        """
        Get complete slice information for a given dimension.

        Args:
            dim: The dimension size to process against.

        Returns:
            A tuple of (start, end, step, length) for the slice.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        def main():
            print(InternalSlice(1, 4, 1).get_slice_info(5))  # (1, 4, 1, 3)
        ```
        """
        var length = Int(ceil((self.end - self.start) / self.step))
        return (self.start, self.end, self.step, length)

    @staticmethod
    def adjust_list(
        shape: NDArrayShape, slice_list: List[Slice]
    ) raises -> List[InternalSlice]:
        """Normalises a list of `Slice` objects against the given array shape.

        For each slice, resolves defaults, wraps negative indices, clamps
        out-of-bounds values, and validates that the step is non-zero.
        Returns one `InternalSlice` per input slice with concrete start, end,
        and step values ready for use in traversal.

        Args:
            shape: The array shape; `shape[i]` is the size of dimension `i`.
            slice_list: Raw slices to normalise (one per dimension to process).

        Returns:
            A list of `InternalSlice` values parallel to `slice_list`.

        Raises:
            NumojoError: If any slice has a step of zero.

        Examples:
        ```mojo
        from numojo.core.indexing.slicing import InternalSlice
        from numojo.core.layout import NDArrayShape
        def main() raises:
            var shape = NDArrayShape(5, 5)
            var result = InternalSlice.adjust_list(shape, [Slice(1, 4)])
            print(result[0].to_tuple())  # (1, 4, 1)
        ```
        """
        var n_slices: Int = len(slice_list)
        var slices = List[InternalSlice](capacity=n_slices)
        for i in range(n_slices):
            var dim_size = Int(shape[i])
            var step = slice_list[i].step.or_else(1)

            if step == 0:
                raise Error(
                    NumojoError(
                        category="value",
                        message=String(
                            "Slice step cannot be zero (dimension {}). Use"
                            " positive or negative non-zero step."
                        ).format(i),
                        location="InternalSlice.adjust_list",
                    )
                )

            var start: Int
            var end: Int
            if step > 0:
                start = 0
                end = dim_size
            else:
                start = dim_size - 1
                end = -1

            var raw_start = slice_list[i].start.or_else(start)
            if raw_start < 0:
                raw_start += dim_size
            if step > 0:
                start = 0 if raw_start < 0 else (
                    dim_size if raw_start > dim_size else raw_start
                )
            else:
                start = -1 if raw_start < -1 else (
                    dim_size - 1 if raw_start >= dim_size else raw_start
                )

            var raw_end = slice_list[i].end.or_else(end)
            if raw_end < 0:
                raw_end += dim_size
            if step > 0:
                end = 0 if raw_end < 0 else (
                    dim_size if raw_end > dim_size else raw_end
                )
            else:
                end = -1 if raw_end < -1 else (
                    dim_size if raw_end > dim_size else raw_end
                )

            slices.append(InternalSlice(start=start, end=end, step=step))

        return slices^

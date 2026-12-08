# ===----------------------------------------------------------------------=== #
# NuMojo: Validation module
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Validation (numojo.core.indexing.validation).
=============================================
Utilities for validating indices, shapes, and axes.

Used throughout indexing and reduction operations to normalize negative
indices/axes and raise a consistent `NumojoError` on anything out of range.

Exports
-------
- `Validator`: Index validation utilities.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.layout import NDArrayShape


struct Validator:
    @staticmethod
    def normalize(index: Int, dim: Int) -> Int:
        """Normalize a possibly negative index against a dimension's size.

        A negative `index` is interpreted the NumPy way, counting back
        from the end of the dimension (`-1` is the last element).

        Args:
            index: The index to normalize.
            dim: The size of the dimension.

        Returns:
            `index` unchanged if non-negative, otherwise `index + dim`.

        Examples:
        ```mojo
        from numojo.core.indexing.validation import Validator
        def main():
            print(Validator.normalize(-1, 5))  # 4
            print(Validator.normalize(2, 5))  # 2
        ```
        """
        return index if index >= 0 else index + dim

    @staticmethod
    def check_bounds(index: Int, dim: Int, axis: Int = 0) raises:
        """Check that an index falls within `[-dim, dim)`.

        Takes an already-normalized-or-not index, so negative indices
        (counted from the end) are accepted up to `-dim`.

        Args:
            index: The index to check.
            dim: The size of the dimension.
            axis: The axis index, used only to name it in the error
                message. Defaults to `0`.

        Raises:
            NumojoError: If `index` is outside `[-dim, dim)`.

        Examples:
        ```mojo
        from numojo.core.indexing.validation import Validator
        def main() raises:
            Validator.check_bounds(2, 5)  # ok
            Validator.check_bounds(5, 5)  # raises NumojoError
        ```
        """
        if index >= dim or index < -dim:
            raise Error(
                NumojoError(
                    category="index",
                    message="Index "
                    + String(index)
                    + " out of bounds for axis "
                    + String(axis)
                    + " with size "
                    + String(dim),
                    location="Validator.check_bounds",
                )
            )

    @staticmethod
    def validate_reshape(current_size: Int, new_shape: NDArrayShape) raises:
        """Check that `new_shape` holds exactly `current_size` elements.

        Args:
            current_size: Current total number of elements.
            new_shape: The target shape.

        Raises:
            NumojoError: If `new_shape.size()` does not equal
                `current_size`.

        Examples:
        ```mojo
        from numojo.core.indexing.validation import Validator
        from numojo.core.layout import NDArrayShape
        def main() raises:
            Validator.validate_reshape(6, NDArrayShape(2, 3))  # ok
            Validator.validate_reshape(6, NDArrayShape(4, 4))  # raises
        ```
        """
        if current_size != new_shape.size():
            raise Error(
                NumojoError(
                    category="shape",
                    message="Cannot reshape array of size "
                    + String(current_size)
                    + " into shape "
                    + String(new_shape),
                    location="Validator.validate_reshape",
                )
            )

    @staticmethod
    def validate_and_normalize_axes(
        rank: Int, axes: List[Int]
    ) raises -> List[Int]:
        """Validate and normalize a list of reduction axes.

        An empty `axes` list means "reduce over every axis," so it
        expands to `[0, 1, ..., rank - 1]`. Otherwise each axis is
        normalized (negative axes count from the end) and checked for
        being in range and not repeated.

        Args:
            rank: The rank of the array.
            axes: The input axes; empty means all axes.

        Returns:
            The normalized, non-negative axes.

        Raises:
            NumojoError: If any axis is out of range or repeated.

        Examples:
        ```mojo
        from numojo.core.indexing.validation import Validator
        def main() raises:
            print(Validator.validate_and_normalize_axes(3, [-1, 0]))  # [2, 0]
        ```
        """
        var normalized = List[Int]()
        if len(axes) == 0:
            for i in range(rank):
                normalized.append(i)
            return normalized^

        var seen = List[Bool]()
        for _ in range(rank):
            seen.append(False)

        for axis in axes:
            var a = axis if axis >= 0 else axis + rank
            if a < 0 or a >= rank:
                raise Error(
                    NumojoError(
                        category="index",
                        message="Axis " + String(axis) + " out of range",
                        location="Validator.validate_and_normalize_axes",
                    )
                )
            if seen[a]:
                raise Error(
                    NumojoError(
                        category="index",
                        message="Duplicate axis "
                        + String(axis)
                        + " in reduction",
                        location="Validator.validate_and_normalize_axes",
                    )
                )
            seen[a] = True
            normalized.append(a)

        return normalized^

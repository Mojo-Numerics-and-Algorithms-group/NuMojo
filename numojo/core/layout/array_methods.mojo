# ===----------------------------------------------------------------------=== #
# NuMojo: Array methods
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Array methods (numojo.core.layout.array_methods).
=================================================
A marker for inserting a new axis when indexing an array.

`NewAxis` plays the same role as `None`/`np.newaxis` in NumPy.

Placing a `NewAxis` in an index list adds one singleton dimension at that
position, which is how NuMojo's indexing supports `np.newaxis`-style
reshaping and broadcasting.

Exports
-------
- `NewAxis`: Insert a singleton dimension.
- `newaxis`: Default `NewAxis` instance.

Examples:
    ```mojo
    var a = NewAxis()  # Adds a single new axis when used in indexing.
    ```
"""

comptime newaxis = NewAxis()


# TODO: Let one `NewAxis` insert `num` axes instead of always just one.
struct NewAxis(Hashable, ImplicitlyCopyable, Movable, Writable):
    """
    Marks a position in an index list where a new axis should be inserted.

    Used in advanced indexing to add a singleton dimension to an array,
    the same way `None`/`np.newaxis` works in NumPy. Each `NewAxis` in an
    index list adds exactly one axis.

    Attributes:
        num (Int): Reserved for a future multi-axis `NewAxis`; not
            currently read by indexing, which always inserts one axis.
    """

    var num: Int

    def __init__(out self):
        """Create a `NewAxis` marker.

        Examples:
        ```mojo
        from numojo.core.layout.array_methods import NewAxis
        def main():
            var a = NewAxis()
        ```
        """
        self.num = 0

    def __init__(out self, num: Int):
        """Create a `NewAxis` marker, recording `num` for future use.

        `num` is stored but not yet read by indexing; every `NewAxis`
        currently inserts exactly one axis regardless of this value.

        Args:
            num: Reserved for a future multi-axis `NewAxis`.

        Examples:
        ```mojo
        from numojo.core.layout.array_methods import NewAxis
        def main():
            var a = NewAxis(3)
        ```
        """
        self.num = num

    def __repr__(self) -> String:
        """
        Returns a string representation of the `NewAxis` instance.

        Returns:
            String: The string "numojo.newaxis()".
        """
        return "numojo.newaxis()"

    def __str__(self) -> String:
        """
        Returns a string representation of the `NewAxis` instance.

        Returns:
            String: The string "numojo.newaxis()".
        """
        return "numojo.newaxis()"

    def __eq__(self, other: Self) -> Bool:
        """
        Checks equality between two `NewAxis` instances.

        Returns:
            Bool: True if the instances are considered equal.
        """
        return True

    def __ne__(self, other: Self) -> Bool:
        """
        Checks inequality between two `NewAxis` instances.

        Returns:
            Bool: False if the instances are considered equal.
        """
        return False

# ===----------------------------------------------------------------------=== #
# NuMojo: Constants
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Constants (numojo.routines.constants).
======================================
Mathematical and physical constants.

Physical and mathematical constants (pi, e, c) defined for compile-time
evaluation with indefinite precision.

Exports
-------
- `Constants`: Namespace struct holding the constants below.
- `pi`: Mathematical constant π.
- `e`: Euler's number.
- `c`: Speed of light.
"""


struct Constants(AnyType, Copyable, Movable):
    """Define constants.

    Use comptime for compile time evaluation of indefinite precision.
    ```mojo
    import numojo as nm
    def main():
        var pi: Float64 = nm.pi
        print("Float64:", pi*pi*pi*pi*pi*pi)
        print("Literal:", nm.pi*nm.pi*nm.pi*nm.pi*nm.pi*nm.pi)
    ```
    """

    comptime c = 299_792_458
    comptime pi = 3.1415926535897932384626433832795028841971693937510582097494459230781640628620899862803482534211706798214808651328230664709384460955058223172535940812848111745028410270193852110555954930381966446229489
    comptime e = 2.71828182845904523536028747135266249775724609375
    comptime hbar = 1.0545718176461563912626e-34

    def __init__(out self):
        """Create a `Constants` instance.

        There's no state to set up here; the constants themselves are
        `comptime` members, so this only exists to let `Constants` satisfy
        `AnyType`.

        Examples:
        ```mojo
        import numojo as nm
        from numojo.routines.constants import Constants
        def main():
            var c = Constants()
        ```
        """
        pass

    def __deinit__(deinit self):
        """
        Deletes the constants.
        """
        pass

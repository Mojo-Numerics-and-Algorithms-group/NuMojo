# ===----------------------------------------------------------------------=== #
# NuMojo: Error handling for Numojo library operations.
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Error Handling (numojo.core.error).
===================================
Unified error system for NuMojo operations.

Provides a simple, categorized error type for all NuMojo operations with
clear, actionable error messages.

Exports
-------
- `NumojoError`: Unified error type with categories.
- `terminate`: Abort the program with a red-colored error message.
- `RED_COLOR`, `END_COLOR`: ANSI codes used to color error output.

Categories:
    - index: Indexing errors
    - shape: Shape mismatch errors
    - broadcast: Broadcasting errors
    - memory: Memory allocation errors
    - value: Value errors
    - arithmetic: Arithmetic operation errors
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.format.tstring import TString
from std.os import abort


comptime RED_COLOR: String = "\033[31m"
comptime END_COLOR: String = "\033[0m"


struct NumojoError(Writable):
    """
    Unified error type for all Numojo operations.

    Args:
        category: Type of error (e.g., "ShapeError", "IndexError").
        message: Main error description.
        location: Optional context about where error occurred.

    Notes:
        All NumojoErrors use a single unified type with different categories for better organization.
        Error messages follow the format: "Category: Specific problem. Expected X but got Y."
    """

    comptime ErrorDict: Dict[String, String] = {
        "index": "IndexError",
        "shape": "ShapeError",
        "broadcast": "BroadcastError",
        "memory": "MemoryError",
        "value": "ValueError",
        "arithmetic": "ArithmeticError",
    }
    var category: String
    var message: String
    var location: Optional[String]

    def __init__(
        out self,
        category: StringLiteral,
        message: StringLiteral,
        location: StringLiteral,
    ):
        """Create a `NumojoError` from compile-time string literals.

        The overload to reach for when `category`, `message`, and
        `location` are all fixed text known at compile time, which
        covers most call sites that build an `Error(NumojoError(...))`.

        Args:
            category: One of `"index"`, `"shape"`, `"broadcast"`,
                `"memory"`, `"value"`, or `"arithmetic"`.
            message: The error description.
            location: Where the error occurred (e.g. a function name).

        Examples:
        ```mojo
        var err = NumojoError(
            category="shape",
            message="Arrays must have the same shape.",
            location="add",
        )
        ```
        """
        var err_dict = materialize[Self.ErrorDict]()
        try:
            self.category = err_dict[category]
        except:
            abort("NumojoError: Invalid error type provided.")
        self.message = message
        self.location = location

    def __init__(
        out self,
        category: StringLiteral,
        message: String,
        location: Optional[String] = None,
    ):
        """Create a `NumojoError` with a message built at runtime.

        Use this overload when `message` is assembled dynamically (for
        example with `String.format` or concatenation), unlike the
        literal-only overload above. `location` is optional since it is
        sometimes not known at the construction site.

        Args:
            category: One of `"index"`, `"shape"`, `"broadcast"`,
                `"memory"`, `"value"`, or `"arithmetic"`.
            message: The error description.
            location: Where the error occurred (e.g. a function name).
                Defaults to `None`.

        Examples:
        ```mojo
        var err = NumojoError(
            category="value",
            message=String("Expected a positive size, got {}.").format(size),
            location="zeros",
        )
        ```
        """
        var err_dict = materialize[Self.ErrorDict]()
        try:
            self.category = err_dict[category]
        except:
            abort("NumojoError: Invalid error type provided.")
        self.message = message
        self.location = location

    def __init__(
        out self,
        category: StringLiteral,
        message: TString,
        location: StringLiteral,
    ):
        """Create a `NumojoError` from a `TString` template literal.

        Lets call sites build `message` with Mojo's `t"..."` template
        string syntax instead of `String.format`.

        Args:
            category: One of `"index"`, `"shape"`, `"broadcast"`,
                `"memory"`, `"value"`, or `"arithmetic"`.
            message: The error description, as a `TString`.
            location: Where the error occurred (e.g. a function name).

        Examples:
        ```mojo
        var err = NumojoError(
            category="value",
            message=t"Expected a positive size, got {size}.",
            location="zeros",
        )
        ```
        """
        var err_dict = materialize[Self.ErrorDict]()
        try:
            self.category = err_dict[category]
        except:
            abort("NumojoError: Invalid error type provided.")
        self.message = String(message)
        self.location = location

    def __str__(self) -> String:
        """Return string representation of the error with formatting."""
        var result = (
            RED_COLOR + String(self.category) + String(": ") + self.message
        )
        if self.location:
            result += String(" [at ") + self.location.value() + String("]")
        result += END_COLOR
        return result

    def write_to[W: Writer](self, mut writer: W):
        """Write this error's formatted message to `writer`.

        Backs `Writable`; produces the same red-colored
        `"Category: message [at location]"` text as `__str__`.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write to.

        Examples:
        ```mojo
        print(NumojoError(category="value", message="bad size", location="zeros"))
        ```
        """
        writer.write(
            RED_COLOR + String(self.category) + String(": ") + self.message
        )
        if self.location:
            writer.write(String(" [at ") + self.location.value() + String("]"))
        writer.write(END_COLOR)


def terminate(message: String):
    """
    Abort the program with the given error message.

    Args:
        message: The error message to display before aborting.

    Notes:
        This function is used for fatal, unrecoverable errors that require immediate termination.
        The message will be displayed in red color before the program exits.

    Examples:
    ```mojo
    from numojo.core.error import terminate
    def main():
        if False:
            terminate("Unrecoverable internal state.")
    ```
    """
    abort(RED_COLOR + message + END_COLOR)

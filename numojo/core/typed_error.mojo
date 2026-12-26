# ===----------------------------------------------------------------------=== #
# NuMojo: Typed errors for NuMojo operations.
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Typed Errors (numojo.core.typed_error).
=======================================
Typed errors used by indexing validation.

Import this module's `NumojoError` to handle validation failures by kind.
The legacy `numojo.core.error.NumojoError` remains a separate type.

Exports
-------
- `ErrorKind`: Categories for matching errors.
- `NumojoError`: A typed error carrying a message and optional location.
"""


enum ErrorKind(Equatable, ImplicitlyCopyable, Writable):
    """Categories of errors that NuMojo operations can report."""

    case index
    case shape
    case broadcast
    case memory
    case value
    case arithmetic

    def write_to(self, mut writer: Some[Writer]):
        """Write the display name of this error kind.

        Args:
            writer: The writer to receive the category label.

        Examples:
        ```mojo
        from numojo.core.typed_error import ErrorKind
        print(ErrorKind.index)  # IndexError
        ```
        """
        match self:
            case .index:
                writer.write("IndexError")
            case .shape:
                writer.write("ShapeError")
            case .broadcast:
                writer.write("BroadcastError")
            case .memory:
                writer.write("MemoryError")
            case .value:
                writer.write("ValueError")
            case .arithmetic:
                writer.write("ArithmeticError")


struct NumojoError(Copyable, Movable, Writable):
    """A typed NuMojo error with an optional source location."""

    var kind: ErrorKind
    var message: String
    var location: Optional[String]

    def __init__(
        out self,
        kind: ErrorKind,
        message: Some[Writable],
        var location: Optional[String] = None,
    ):
        """Create an error with a category and message.

        Args:
            kind: The category for programmatic handling.
            message: The error description.
            location: Where the error occurred, if known.

        Examples:
        ```mojo
        from numojo.core.typed_error import ErrorKind, NumojoError
        var err = NumojoError(kind=ErrorKind.shape, message="Invalid shape")
        ```
        """
        self.kind = kind
        self.message = String(message)
        self.location = location^

    @staticmethod
    def index(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create an index error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ErrorKind.index`.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        var err = NumojoError.index("Invalid axis")
        ```
        """
        return Self(ErrorKind.index, message, location^)

    @staticmethod
    def shape(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a shape error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ErrorKind.shape`.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        var err = NumojoError.shape("Invalid shape")
        ```
        """
        return Self(ErrorKind.shape, message, location^)

    @staticmethod
    def broadcast(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a broadcast error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ErrorKind.broadcast`.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        var err = NumojoError.broadcast("Incompatible shapes")
        ```
        """
        return Self(ErrorKind.broadcast, message, location^)

    @staticmethod
    def memory(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a memory error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ErrorKind.memory`.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        var err = NumojoError.memory("Invalid memory layout")
        ```
        """
        return Self(ErrorKind.memory, message, location^)

    @staticmethod
    def value(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a value error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ErrorKind.value`.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        var err = NumojoError.value("Invalid value")
        ```
        """
        return Self(ErrorKind.value, message, location^)

    @staticmethod
    def arithmetic(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create an arithmetic error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ErrorKind.arithmetic`.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        var err = NumojoError.arithmetic("Division by zero")
        ```
        """
        return Self(ErrorKind.arithmetic, message, location^)

    def write_to(self, mut writer: Some[Writer]):
        """Write the error label, message and optional location.

        Args:
            writer: The writer to receive the error description.

        Examples:
        ```mojo
        from numojo.core.typed_error import NumojoError
        print(NumojoError.shape("Invalid shape", "reshape"))
        ```
        """
        writer.write(self.kind, ": ", self.message)
        if self.location:
            writer.write(" [at ", self.location.value(), "]")

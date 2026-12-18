# ===----------------------------------------------------------------------=== #
# NuMojo: Formatting
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Formatting (numojo.routines.io.formatting).
===========================================
Array and value formatting utilities.

Functions for formatting arrays and values for printing with options for
precision, scientific notation, and complex number formatting.

Exports
-------
- `format_array`: Format array for display.
- `format_value`: Format scalar value.
- `format_floating_precision`: Format a float or complex value with fixed decimal places.
- `format_floating_scientific`: Format a float in scientific notation.
- `set_printoptions`: Set array print options.
- `DEFAULT_COMPLEX_FORMAT`: Default complex display style (`"parentheses"`).
- `DEFAULT_EDGE_ITEMS`: Default number of items shown at each edge of a summarized dimension.
- `DEFAULT_EXPONENT_THRESHOLD`: Default exponent magnitude up to which fixed notation is kept when scientific notation is suppressed.
- `DEFAULT_FLOAT_FORMAT`: Default floating-point display style (`"fixed"`).
- `DEFAULT_FORMATTED_WIDTH`: Default width each formatted element is right-justified to.
- `DEFAULT_INF_STRING`: Default display string for infinity.
- `DEFAULT_LINE_WIDTH`: Default maximum number of characters per printed line.
- `DEFAULT_NAN_STRING`: Default display string for NaN.
- `DEFAULT_PRECISION`: Default number of decimal places for floating-point values.
- `DEFAULT_PADDING`: Default padding between the brackets and the edge elements.
- `DEFAULT_SEPARATOR`: Default separator between adjacent array elements.
- `DEFAULT_SIGN`: Default for prefixing non-negative numbers with `+`.
- `DEFAULT_SUPPRESS_SCIENTIFIC`: Default for suppressing scientific notation.
- `DEFAULT_SUPPRESS_SMALL`: Default for displaying tiny values as zero.
- `DEFAULT_THRESHOLD`: Default element count above which arrays are summarized.
- `GLOBAL_PRINT_OPTIONS`: Placeholder `PrintOptions` holding the default settings.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import pow
import std.math as mt
from std.utils.numerics import (
    isinf,
    isnan,
)

# ===----------------------------------------------------------------------=== #
# numojo
# ===----------------------------------------------------------------------=== #
from numojo.core.complex.complex_simd import ComplexSIMD
from numojo.core.dtype.complex_dtype import ComplexDType
from numojo.core.dtype.utility import (
    is_floattype,
    is_inttype,
)
from numojo.core.error import NumojoError


comptime DEFAULT_PRECISION = 4
comptime DEFAULT_SUPPRESS_SMALL = False
comptime DEFAULT_SEPARATOR = " "
comptime DEFAULT_PADDING = ""
comptime DEFAULT_EDGE_ITEMS = 2
comptime DEFAULT_THRESHOLD = 15
comptime DEFAULT_LINE_WIDTH = 75
comptime DEFAULT_SIGN = False
comptime DEFAULT_FLOAT_FORMAT = "fixed"
comptime DEFAULT_COMPLEX_FORMAT = "parentheses"
comptime DEFAULT_NAN_STRING = "nan"
comptime DEFAULT_INF_STRING = "inf"
comptime DEFAULT_FORMATTED_WIDTH = 6
comptime DEFAULT_EXPONENT_THRESHOLD = 4
comptime DEFAULT_SUPPRESS_SCIENTIFIC = False

# placeholder, we can use this global var option in future when Mojo supports global options
comptime GLOBAL_PRINT_OPTIONS = PrintOptions(
    precision=DEFAULT_PRECISION,
    suppress_small=DEFAULT_SUPPRESS_SMALL,
    separator=DEFAULT_SEPARATOR,
    padding=DEFAULT_PADDING,
    threshold=DEFAULT_THRESHOLD,
    line_width=DEFAULT_LINE_WIDTH,
    edge_items=DEFAULT_EDGE_ITEMS,
    sign=DEFAULT_SIGN,
    float_format=DEFAULT_FLOAT_FORMAT,
    complex_format=DEFAULT_COMPLEX_FORMAT,
    nan_string=DEFAULT_NAN_STRING,
    inf_string=DEFAULT_INF_STRING,
    formatted_width=DEFAULT_FORMATTED_WIDTH,
    exponent_threshold=DEFAULT_EXPONENT_THRESHOLD,
    suppress_scientific=DEFAULT_SUPPRESS_SCIENTIFIC,
)


struct PrintOptions(Copyable, ImplicitlyCopyable, Movable):
    var precision: Int
    """
    The number of decimal places to include in the formatted string.
    Defaults to 4.
    """
    var suppress_small: Bool
    var separator: String
    """
    The separator between elements in the array. Defaults to a space.
    """
    var padding: String
    """
    The padding symbol between the elements at the edge and the brackets.
    Defaults to an empty string.
    """
    var threshold: Int
    var line_width: Int
    var edge_items: Int
    """
    The number of items to display at the beginning and end of a dimension.
    Defaults to 3.
    """
    var sign: Bool
    var float_format: String
    var complex_format: String
    var nan_string: String
    var inf_string: String
    var formatted_width: Int
    """
    The width of the formatted string per element of array.
    """
    var exponent_threshold: Int
    var suppress_scientific: Bool

    def __init__(
        out self,
        precision: Int = DEFAULT_PRECISION,
        suppress_small: Bool = DEFAULT_SUPPRESS_SMALL,
        separator: String = DEFAULT_SEPARATOR,
        padding: String = DEFAULT_PADDING,
        threshold: Int = DEFAULT_THRESHOLD,
        line_width: Int = DEFAULT_LINE_WIDTH,
        edge_items: Int = DEFAULT_EDGE_ITEMS,
        sign: Bool = DEFAULT_SIGN,
        float_format: String = DEFAULT_FLOAT_FORMAT,
        complex_format: String = DEFAULT_COMPLEX_FORMAT,
        nan_string: String = DEFAULT_NAN_STRING,
        inf_string: String = DEFAULT_INF_STRING,
        formatted_width: Int = DEFAULT_FORMATTED_WIDTH,
        exponent_threshold: Int = DEFAULT_EXPONENT_THRESHOLD,
        suppress_scientific: Bool = DEFAULT_SUPPRESS_SCIENTIFIC,
    ):
        """
            Initializes a PrintOptions with the given formatting settings.

        Args:
                precision: Number of decimal places for floating-point values.
                suppress_small: Whether to display values with magnitude below 1e-10 as zero.
                separator: String placed between adjacent array elements.
                padding: String placed between the brackets and the edge elements.
                threshold: Element count above which an array is summarized instead of printed in full.
                line_width: Maximum number of characters per printed line.
                edge_items: Number of items shown at each end of a summarized dimension.
                sign: Whether to prefix non-negative numbers with `+`.
                float_format: Floating-point style, either `"fixed"` or `"scientific"`.
                complex_format: Complex style, `"parentheses"` for `(a + bj)`, or any other value for `a + bj`.
                nan_string: String used to display NaN.
                inf_string: String used to display infinity.
                formatted_width: Width each formatted element is right-justified to.
                exponent_threshold: Exponent magnitude up to which fixed notation is used when `suppress_scientific` is True.
                suppress_scientific: Whether to display values whose exponent magnitude is within `exponent_threshold` in fixed notation instead of scientific notation.

            Examples:
                ```mojo
                from numojo.routines.io.formatting import PrintOptions

                def main():
                    var options = PrintOptions(precision=2, sign=True)
                    print(options.precision, options.sign, options.float_format)
                ```
                Output:
                ```
                2 True fixed
                ```
        """
        self.precision = precision
        self.suppress_small = suppress_small
        self.separator = separator
        self.padding = padding
        self.threshold = threshold
        self.line_width = line_width
        self.edge_items = edge_items
        self.sign = sign
        self.float_format = float_format
        self.complex_format = complex_format
        self.nan_string = nan_string
        self.inf_string = inf_string
        self.formatted_width = formatted_width
        self.exponent_threshold = exponent_threshold
        self.suppress_scientific = suppress_scientific

    def set_options(
        mut self,
        precision: Int = DEFAULT_PRECISION,
        suppress_small: Bool = DEFAULT_SUPPRESS_SMALL,
        separator: String = DEFAULT_SEPARATOR,
        padding: String = DEFAULT_PADDING,
        threshold: Int = DEFAULT_THRESHOLD,
        line_width: Int = DEFAULT_LINE_WIDTH,
        edge_items: Int = DEFAULT_EDGE_ITEMS,
        sign: Bool = DEFAULT_SIGN,
        float_format: String = DEFAULT_FLOAT_FORMAT,
        complex_format: String = DEFAULT_COMPLEX_FORMAT,
        nan_string: String = DEFAULT_NAN_STRING,
        inf_string: String = DEFAULT_INF_STRING,
        formatted_width: Int = DEFAULT_FORMATTED_WIDTH,
        exponent_threshold: Int = DEFAULT_EXPONENT_THRESHOLD,
        suppress_scientific: Bool = DEFAULT_SUPPRESS_SCIENTIFIC,
    ):
        """
        Sets every formatting setting of this PrintOptions in place.

        Settings not passed explicitly take their default values, so any
        previously set value is reset.

        Args:
            precision: Number of decimal places for floating-point values.
            suppress_small: Whether to display values with magnitude below 1e-10 as zero.
            separator: String placed between adjacent array elements.
            padding: String placed between the brackets and the edge elements.
            threshold: Element count above which an array is summarized instead of printed in full.
            line_width: Maximum number of characters per printed line.
            edge_items: Number of items shown at each end of a summarized dimension.
            sign: Whether to prefix non-negative numbers with `+`.
            float_format: Floating-point style, either `"fixed"` or `"scientific"`.
            complex_format: Complex style, `"parentheses"` for `(a + bj)`, or any other value for `a + bj`.
            nan_string: String used to display NaN.
            inf_string: String used to display infinity.
            formatted_width: Width each formatted element is right-justified to.
            exponent_threshold: Exponent magnitude up to which fixed notation is used when `suppress_scientific` is True.
            suppress_scientific: Whether to display values whose exponent magnitude is within `exponent_threshold` in fixed notation instead of scientific notation.

        Examples:
            ```mojo
            from numojo.routines.io.formatting import PrintOptions

            def main():
                var options = PrintOptions()
                options.set_options(precision=6)
                print(options.precision, options.edge_items)
            ```
            Output:
            ```
            6 2
            ```
        """
        self.precision = precision
        self.suppress_small = suppress_small
        self.separator = separator
        self.padding = padding
        self.threshold = threshold
        self.line_width = line_width
        self.edge_items = edge_items
        self.sign = sign
        self.float_format = float_format
        self.complex_format = complex_format
        self.nan_string = nan_string
        self.inf_string = inf_string
        self.formatted_width = formatted_width
        self.exponent_threshold = exponent_threshold
        self.suppress_scientific = suppress_scientific

    def __enter__(mut self) -> Self:
        var default_print_options = PrintOptions()
        default_print_options.set_options(
            precision=self.precision,
            suppress_small=self.suppress_small,
            separator=self.separator,
            padding=self.padding,
            threshold=self.threshold,
            line_width=self.line_width,
            edge_items=self.edge_items,
            sign=self.sign,
            float_format=self.float_format,
            complex_format=self.complex_format,
            nan_string=self.nan_string,
            inf_string=self.inf_string,
            formatted_width=self.formatted_width,
            exponent_threshold=self.exponent_threshold,
            suppress_scientific=self.suppress_scientific,
        )
        return default_print_options

    def __exit__(mut self):
        var default_print_options = PrintOptions()
        default_print_options.set_options(
            precision=DEFAULT_PRECISION,
            suppress_small=DEFAULT_SUPPRESS_SMALL,
            separator=DEFAULT_SEPARATOR,
            padding=DEFAULT_PADDING,
            threshold=DEFAULT_THRESHOLD,
            line_width=DEFAULT_LINE_WIDTH,
            edge_items=DEFAULT_EDGE_ITEMS,
            sign=DEFAULT_SIGN,
            float_format=DEFAULT_FLOAT_FORMAT,
            complex_format=DEFAULT_COMPLEX_FORMAT,
            nan_string=DEFAULT_NAN_STRING,
            inf_string=DEFAULT_INF_STRING,
            formatted_width=DEFAULT_FORMATTED_WIDTH,
            exponent_threshold=DEFAULT_EXPONENT_THRESHOLD,
            suppress_scientific=DEFAULT_SUPPRESS_SCIENTIFIC,
        )


def set_printoptions(
    precision: Int = DEFAULT_PRECISION,
    suppress_small: Bool = DEFAULT_SUPPRESS_SMALL,
    separator: String = DEFAULT_SEPARATOR,
    padding: String = DEFAULT_PADDING,
    edge_items: Int = DEFAULT_EDGE_ITEMS,
):
    """
    Sets the array print options.

    Currently has no effect. The options are written to a local
    `PrintOptions` that is discarded, because Mojo does not yet provide a
    global option store.

    Args:
        precision: Number of decimal places for floating-point values.
        suppress_small: Whether to display values with magnitude below 1e-10 as zero.
        separator: String placed between adjacent array elements.
        padding: String placed between the brackets and the edge elements.
        edge_items: Number of items shown at each end of a summarized dimension.

    Examples:
        ```mojo
        from numojo.routines.io.formatting import PrintOptions, format_value, set_printoptions

        def main() raises:
            set_printoptions(precision=2)
            print(format_value(Float64(0.5), PrintOptions()))
        ```
        Output:
        ```
        0.5000
        ```
    """
    var default_print_options = PrintOptions()
    default_print_options.set_options(
        precision,
        suppress_small,
        separator,
        padding,
        edge_items,
    )


# TODO: Fix the problem where precision > number of digits in the mantissa results in a not so exact value.
def format_floating_scientific[
    dtype: DType = DType.float64
](
    x: Scalar[dtype],
    precision: Int = 10,
    sign: Bool = False,
    suppress_scientific: Bool = False,
    exponent_threshold: Int = 4,
    formatted_width: Int = 8,
) raises -> String:
    """
    Format a float in scientific notation.

    Notes: A scientific notation takes the form `-a.bbbbe+ii`. It will take
    `7 + precision` letters in total.

    Parameters:
        dtype: Datatype of the float.

    Args:
        x: The float to format.
        precision: The number of decimal places to include in the mantissa.
        sign: Whether to include the sign of the float in the result. Defaults to False.
        suppress_scientific: Whether to suppress scientific notation for small numbers.
            Defaults to False.
        exponent_threshold: The threshold for suppressing scientific notation.
            Defaults to 4.
        formatted_width: The width of the formatted string. Defaults to 8.

    Returns:
        A string representation of the float in scientific notation.

    Raises:
        NumojoError: If the dtype is not a floating-point type or if precision is negative.

    Examples:
        ```mojo
        from numojo.routines.io.formatting import format_floating_scientific

        def main() raises:
            print("[" + format_floating_scientific(Float64(1234.0), precision=1) + "]")
        ```
        Output:
        ```
        [ 1.2e+03]
        ```
    """

    if precision < 0:
        raise Error(
            NumojoError(
                category="value",
                message="Precision must be a non-negative integer.",
                location="format_floating_scientific",
            )
        )

    # FIXME: `constrained[dtype.is_floating_point(),...]` does not work here.
    # This is because the underlying `where dtype.is_floating_point()` in log10
    # Does not appear to recognize `constrained` properly.
    # Additionally, Using:
    # @parameter
    # if not dtype.is_floating_point():
    #     raise Error("dtype must be a floating-point type.")
    # Does not work either.
    # We could use `where dtype.is_floating_point()` in the `format_floating_scientific`
    # signature, however that has viral implications else where.
    comptime if dtype.is_floating_point():
        try:
            if x == 0:
                if sign:
                    var result: String = "+0." + "0" * precision + "e+00"
                    return result.ascii_rjust(formatted_width)
                else:
                    var result: String = " 0." + "0" * precision + "e+00"
                    return result.ascii_rjust(formatted_width)

            var power: Int = Int(mt.log10(abs(x)))
            if Scalar[dtype](0.0) < abs(x) < Scalar[dtype](1.0):
                power -= 1
            var mantissa: Scalar[dtype] = x / pow(10.0, power).cast[dtype]()
            var mantissa_without_sign_string = String(abs(mantissa))

            var result: String
            if x < 0:
                result = (
                    "-" + mantissa_without_sign_string[byte = : 2 + precision]
                )
            else:
                if sign:
                    result = (
                        "+"
                        + mantissa_without_sign_string[byte = : 2 + precision]
                    )
                else:
                    result = (
                        " "
                        + mantissa_without_sign_string[byte = : 2 + precision]
                    )

            if suppress_scientific and abs(power) <= exponent_threshold:
                return format_floating_precision(
                    x, precision, sign
                ).ascii_rjust(formatted_width)

            var exponent_string: String
            if power < 0:
                if power > -10:
                    exponent_string = String("e-0{0}").format(-power)
                else:
                    exponent_string = String("e-{0}").format(-power)
            else:
                if power < 10:
                    exponent_string = String("e+0{0}").format(power)
                else:
                    exponent_string = String("e+{0}").format(power)

            return (
                String("{0}{1}")
                .format(result, exponent_string)
                .ascii_rjust(formatted_width)
            )
        except:
            raise Error(
                NumojoError(
                    category="arithmetic",
                    message="Failed to format float in scientific notation.",
                    location="format_floating_scientific",
                )
            )
    else:
        raise Error(
            NumojoError(
                category="value",
                message="dtype must be a floating-point type.",
                location="format_floating_scientific",
            )
        )


def format_floating_precision[
    dtype: DType
](
    value: Scalar[dtype],
    precision: Int,
    sign: Bool = False,
    suppress_small: Bool = False,
) raises -> String:
    """
    Format a floating-point value to the specified precision.

    Parameters:
        dtype: The floating-point data type of `value`.

    Args:
        value: The value to format.
        precision: The number of decimal places to include.
        sign: Whether to include the sign of the float in the result.
            Defaults to False.
        suppress_small: Whether to suppress small numbers. Defaults to False.

    Returns:
        The formatted value as a string.

    Raises:
        NumojoError: If precision is negative or if the value cannot be formatted.

    Examples:
        ```mojo
        from numojo.routines.io.formatting import format_floating_precision

        def main() raises:
            print(format_floating_precision(Float64(3.14159), 2))
            print(format_floating_precision(Float64(2.5), 1, sign=True))
        ```
        Output:
        ```
        3.14
        +2.5
        ```
    """

    comptime if is_inttype[dtype]():
        raise Error(
            NumojoError(
                category="value",
                message=(
                    "Invalid type provided. dtype must be a floating-point"
                    " type."
                ),
                location="format_floating_precision",
            )
        )

    if precision < 0:
        raise Error(
            NumojoError(
                category="value",
                message="Precision must be a non-negative integer.",
                location="format_floating_precision",
            )
        )

    if suppress_small and abs(value) < 1e-10:
        var result: String = String("0.")
        for _ in range(precision):
            result += "0"
        return result

    var scaling_factor = Scalar[dtype](10**precision)
    var rounded_value = round(value * scaling_factor) / scaling_factor

    # var integer_part = Scalar[dtype](rounded_value)
    var integer_part = Int(rounded_value)
    # var result = String(integer_part)
    var fractional_part = abs(rounded_value - Scalar[dtype](integer_part))

    var result = String(integer_part)
    if Scalar[dtype](0) > rounded_value > Scalar[dtype](-1):
        var signed_value = "-" + result
        result = signed_value^

    if precision > 0:
        result += "."
        for _ in range(precision):
            fractional_part *= 10
            # var digit = Scalar[dtype](fractional_part)
            var digit = Int(fractional_part)
            result += String(digit)
            fractional_part -= Scalar[dtype](digit)

    if sign and value > 0:
        var signed_value = "+" + result
        result = signed_value^

    return result


def format_floating_precision[
    cdtype: ComplexDType
](
    value: ComplexSIMD[cdtype],
    precision: Int = 4,
    sign: Bool = False,
) raises -> String:
    """
    Format a complex floating-point value to the specified precision.

    Parameters:
        cdtype: The complex data type of `value`.

    Args:
        value: The complex value to format.
        precision: The number of decimal places to include.
        sign: Whether to include the sign of the float in the result.
            Defaults to False.

    Returns:
        The formatted value as a string.

    Raises:
        NumojoError: If the complex value cannot be formatted.

    Examples:
        ```mojo
        from numojo.core.complex.complex_simd import ComplexSIMD
        from numojo.core.dtype.complex_dtype import ComplexDType
        from numojo.routines.io.formatting import format_floating_precision

        def main() raises:
            var z = ComplexSIMD[ComplexDType.float64](re=1.5, im=2.25)
            print(format_floating_precision(z, 2))
        ```
        Output:
        ```
        (1.50 + 2.25 j)
        ```
    """
    try:
        return (
            "("
            + format_floating_precision(value.re, precision, sign)
            + " + "
            + format_floating_precision(value.im, precision, sign)
            + " j)"
        )
    except:
        raise Error(
            NumojoError(
                category="arithmetic",
                message="Failed to format complex floating-point value.",
                location="format_floating_precision",
            )
        )


def format_value[
    dtype: DType
](value: Scalar[dtype], print_options: PrintOptions) raises -> String:
    """
    Format a single value based on the print options.

    Parameters:
        dtype: The data type of `value`.

    Args:
        value: The value to format.
        print_options: The print options.

    Returns:
        The formatted value as a string.

    Examples:
        ```mojo
        from numojo.routines.io.formatting import PrintOptions, format_value

        def main() raises:
            var options = PrintOptions(precision=2)
            print("[" + format_value(Float64(3.14159), options) + "]")
            print("[" + format_value(Int32(42), PrintOptions(sign=True)) + "]")
        ```
        Output:
        ```
        [  3.14]
        [   +42]
        ```
    """
    var sign = print_options.sign
    var float_format = print_options.float_format
    var nan_string = print_options.nan_string
    var inf_string = print_options.inf_string
    var formatted_width = print_options.formatted_width
    var suppress_small = print_options.suppress_small
    var suppress_scientific = print_options.suppress_scientific
    var exponent_threshold = print_options.exponent_threshold

    comptime if is_floattype[dtype]():
        if isnan(value):
            return nan_string.ascii_rjust(formatted_width)
        if isinf(value):
            return inf_string.ascii_rjust(formatted_width)
        if float_format == "scientific":
            return format_floating_scientific(
                value,
                print_options.precision,
                sign,
                suppress_scientific,
                exponent_threshold,
                formatted_width,
            )
        else:
            return format_floating_precision(
                value,
                print_options.precision,
                sign,
                suppress_small,
            ).ascii_rjust(formatted_width)
    else:
        var formatted = String(value)
        if sign and value > 0:
            var signed_value = "+" + formatted
            formatted = signed_value^
        return formatted.ascii_rjust(formatted_width)


def format_value[
    cdtype: ComplexDType
](value: ComplexSIMD[cdtype], print_options: PrintOptions,) raises -> String:
    """
    Format a complex value based on the print options.

    Parameters:
        cdtype: The complex data type of `value`.

    Args:
        value: The complex value to format.
        print_options: The print options.

    Returns:
        The formatted value as a string.

    Examples:
        ```mojo
        from numojo.core.complex.complex_simd import ComplexSIMD
        from numojo.core.dtype.complex_dtype import ComplexDType
        from numojo.routines.io.formatting import PrintOptions, format_value

        def main() raises:
            var z = ComplexSIMD[ComplexDType.float64](re=1.5, im=-2.25)
            print(format_value(z, PrintOptions(precision=2)))
        ```
        Output:
        ```
        (1.50 - 2.25j)
        ```
    """

    var sign = print_options.sign
    var float_format = print_options.float_format
    var nan_string = print_options.nan_string
    var inf_string = print_options.inf_string
    var formatted_width = print_options.formatted_width
    var complex_format = print_options.complex_format
    var suppress_small = print_options.suppress_small
    var suppress_scientific = print_options.suppress_scientific
    var exponent_threshold = print_options.exponent_threshold

    var re_str: String
    if cdtype.is_floating_point():
        if isnan(value.re):
            re_str = nan_string
        elif isinf(value.re):
            re_str = inf_string
        else:
            if float_format == "scientific":
                re_str = format_floating_scientific(
                    value.re,
                    print_options.precision,
                    sign,
                    suppress_scientific,
                    exponent_threshold,
                    formatted_width,
                )
            else:
                re_str = format_floating_precision(
                    value.re,
                    print_options.precision,
                    sign,
                    suppress_small,
                )
    else:
        re_str = String(value.re)
        if sign and value.re >= 0:
            var signed_value = "+" + re_str
            re_str = signed_value^

    # Decide sign for imaginary component and format magnitude
    var imag_sign_char: String = "+"
    var imag_mag_str: String
    if cdtype.is_floating_point():
        if isnan(value.im):
            imag_mag_str = nan_string
            imag_sign_char = "+"
        elif isinf(value.im):
            if value.im < 0:
                imag_sign_char = "-"
            imag_mag_str = inf_string
        else:
            if value.im < 0:
                imag_sign_char = "-"
            var abs_im = value.im
            if abs_im < 0:
                abs_im = -abs_im
            if float_format == "scientific":
                imag_mag_str = format_floating_scientific(
                    abs_im,
                    print_options.precision,
                    False,
                    suppress_scientific,
                    exponent_threshold,
                    formatted_width,
                )
            else:
                imag_mag_str = format_floating_precision(
                    abs_im,
                    print_options.precision,
                    False,
                    suppress_small,
                )
    else:
        if value.im < 0:
            imag_sign_char = "-"
        var abs_im_int = value.im
        if abs_im_int < 0:
            abs_im_int = -abs_im_int
        imag_mag_str = String(abs_im_int)

    # Right justify parts
    re_str = re_str.ascii_rjust(formatted_width)
    imag_mag_str = imag_mag_str.ascii_rjust(formatted_width)

    return _trim_paranthesis_strings_cnumbers(
        complex_format, re_str, imag_mag_str, imag_sign_char
    )


def _trim_paranthesis_strings_cnumbers(
    complex_format: String,
    re_str: String,
    imag_mag_str: String,
    imag_sign_char: String,
) raises -> String:
    # (a+bj) / (a-bj)
    var trim_re: String = String("")
    var seen: Bool = False
    for ch in re_str.codepoint_slices():
        if (not seen) and ch == String(" "):
            continue
        seen = True
        trim_re += ch
    var trim_im: String = String("")
    seen = False
    for ch in imag_mag_str.codepoint_slices():
        if (not seen) and ch == String(" "):
            continue
        seen = True
        trim_im += ch

    if complex_format == "parentheses":
        return String("({0} {1} {2}j)").format(trim_re, imag_sign_char, trim_im)

    return String("{0} {1} {2}j").format(trim_re, imag_sign_char, trim_im)

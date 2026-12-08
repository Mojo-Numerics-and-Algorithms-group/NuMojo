# ===----------------------------------------------------------------------=== #
# NuMojo: Computational backend
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Backend Traits (numojo.core.traits.backend).
============================================
Computational backend trait definitions.

Defines traits for different computation backends to standardize how
array operations are implemented.

Exports
-------
- `Backend`: Base trait for computational backends.

Notes:
    No current type implements `Backend`; `HostExecutor`
    (`numojo.routines.operations.backend`) covers the same role today
    with static methods instead of a trait, since dispatch on a SIMD
    kernel function doesn't need an instance. This trait predates that
    design and is kept for a possible future multi-backend (e.g. GPU)
    dispatch.
"""

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray


trait Backend(Deinitable):
    """A trait that defines backends for calculations in the rest of the library.

    See the module-level Notes: nothing currently implements this trait.
    """

    def __init__(out self):
        """Initialize the backend.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """
        ...

    def math_func_fma[
        dtype: DType,
    ](
        self,
        array1: NDArray[dtype],
        array2: NDArray[dtype],
        array3: NDArray[dtype],
    ) raises -> NDArray[dtype]:
        """Apply a SIMD-level fused multiply-add to three NDArrays.

        Parameters:
            dtype: The element type.

        Args:
            array1: The first operand.
            array2: The second operand.
            array3: The third operand.

        Returns:
            A new NDArray equal to `array1 * array2 + array3`.

        Raises:
            If the shapes are mismatched or an access error occurs.

        Constraints:
            All three arrays must have the same shape.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """
        ...

    def math_func_fma[
        dtype: DType,
    ](
        self,
        array1: NDArray[dtype],
        array2: NDArray[dtype],
        simd: SIMD[dtype, 1],
    ) raises -> NDArray[dtype]:
        """Apply a SIMD-level fused multiply-add of two NDArrays and a scalar.

        Parameters:
            dtype: The element type.

        Args:
            array1: The first operand.
            array2: The second operand.
            simd: The scalar added after the multiply.

        Returns:
            A new NDArray equal to `array1 * array2 + simd`.

        Constraints:
            Both arrays must have the same shape.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """
        ...

    def math_func_1_array_in_one_array_out[
        dtype: DType,
        func: def[type: DType, simd_w: Int](SIMD[type, simd_w]) -> SIMD[
            type, simd_w
        ],
    ](self, array: NDArray[dtype]) raises -> NDArray[dtype]:
        """Apply a one-argument SIMD kernel element-wise to an NDArray.

        Parameters:
            dtype: The element type.
            func: The SIMD kernel to apply.

        Args:
            array: An NDArray.

        Returns:
            A new NDArray with `func` applied to every element.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """
        ...

    def math_func_2_array_in_one_array_out[
        dtype: DType,
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) -> SIMD[type, simd_w],
    ](
        self,
        array1: NDArray[dtype],
        array2: NDArray[dtype],
    ) raises -> NDArray[
        dtype
    ]:
        """Apply a two-argument SIMD kernel element-wise to two NDArrays.

        Parameters:
            dtype: The element type.
            func: The SIMD kernel to apply.

        Args:
            array1: The first operand.
            array2: The second operand.

        Returns:
            A new NDArray with `func` applied element-wise.

        Constraints:
            Both arrays must have the same shape.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """

        ...

    def math_func_1_array_1_scalar_in_one_array_out[
        dtype: DType,
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) -> SIMD[type, simd_w],
    ](
        self,
        array: NDArray[dtype],
        scalar: Scalar[dtype],
    ) raises -> NDArray[
        dtype
    ]:
        """Apply a two-argument SIMD kernel element-wise, array then scalar.

        Parameters:
            dtype: The element type.
            func: The SIMD kernel to apply.

        Args:
            array: The array operand, passed as `func`'s first argument.
            scalar: The scalar operand, passed as `func`'s second argument.

        Returns:
            A new NDArray with `func` applied element-wise.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """

        ...

    def math_func_1_scalar_1_array_in_one_array_out[
        dtype: DType,
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) -> SIMD[type, simd_w],
    ](self, scalar: Scalar[dtype], array: NDArray[dtype]) raises -> NDArray[
        dtype
    ]:
        """Apply a two-argument SIMD kernel element-wise, scalar then array.

        Parameters:
            dtype: The element type.
            func: The SIMD kernel to apply.

        Args:
            scalar: The scalar operand, passed as `func`'s first argument.
            array: The array operand, passed as `func`'s second argument.

        Returns:
            A new NDArray with `func` applied element-wise.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """

        ...

    def math_func_compare_2_arrays[
        dtype: DType,
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) -> SIMD[DType.bool, simd_w],
    ](
        self,
        array1: NDArray[dtype],
        array2: NDArray[dtype],
    ) raises -> NDArray[
        DType.bool
    ]:
        """Apply a two-argument SIMD comparison kernel to two NDArrays.

        Parameters:
            dtype: The element type.
            func: The SIMD comparison kernel to apply.

        Args:
            array1: The first operand.
            array2: The second operand.

        Returns:
            A new boolean NDArray with `func` applied element-wise.

        Constraints:
            Both arrays must have the same shape.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """
        ...

    def math_func_compare_array_and_scalar[
        dtype: DType,
        func: def[type: DType, simd_w: Int](
            SIMD[type, simd_w], SIMD[type, simd_w]
        ) -> SIMD[DType.bool, simd_w],
    ](
        self,
        array1: NDArray[dtype],
        scalar: SIMD[dtype, 1],
    ) raises -> NDArray[
        DType.bool
    ]:
        """Apply a two-argument SIMD comparison kernel, array against scalar.

        Parameters:
            dtype: The element type.
            func: The SIMD comparison kernel to apply.

        Args:
            array1: The array operand.
            scalar: The scalar operand.

        Returns:
            A new boolean NDArray with `func` applied element-wise.

        Examples:
            No type currently implements `Backend`; see the module-level
            Notes.
        """
        ...

    def math_func_is[
        dtype: DType,
        func: def[type: DType, simd_w: Int](SIMD[type, simd_w]) -> SIMD[
            DType.bool, simd_w
        ],
    ](self, array: NDArray[dtype]) raises -> NDArray[DType.bool]:
        ...

    # def math_func_simd_int[
    #     dtype: DType,
    #     func: def[type: DType, simd_w: Int] (SIMD[type, simd_w], Int) -> SIMD[
    #         type, simd_w
    #     ],
    # ](self, array1: NDArray[dtype], intval: Int) raises -> NDArray[dtype]:
    #     ...

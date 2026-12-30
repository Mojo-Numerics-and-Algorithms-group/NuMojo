# ===----------------------------------------------------------------------=== #
# NuMojo: Device struct for CPU/GPU execution
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""
Device (numojo.core.accelerator.device).
========================================
Execution device for array and matrix operations.

Defines the `Device` struct, which represents an execution device for array
and matrix operations. Supports CPU and GPU devices, with GPU backends for
NVIDIA CUDA, AMD ROCm, and Apple Metal.

Exports
-------
- `Device`: Execution device.
- `DeviceHandle`: Shared runtime handle for a GPU device.
- `DeviceSpec`: Runtime device identity.
- `shared_device_context`: Lazily shared context for a physical GPU.
- `is_accelerator_available`: Compile-time accelerator availability query.
- `cpu`, `cuda`, `rocm`, `mps`: Common compile-time device constants.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.ffi import _Global
from std.os import abort
from std.sys.info import has_accelerator

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from max.gpu.host import DeviceContext

# ===----------------------------------------------------------------------=== #
# NuMojo
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError


def _has_nvidia_gpu() -> Bool:
    comptime if has_accelerator():
        return DeviceContext[].target.is_nvidia_gpu()
    return False


def _has_amd_gpu() -> Bool:
    comptime if has_accelerator():
        return DeviceContext[].target.is_amd_gpu()
    return False


def _has_apple_gpu() -> Bool:
    comptime if has_accelerator():
        return DeviceContext[].target.is_apple_gpu()
    return False


comptime cpu = Device.CPU
comptime cuda = Device.CUDA
comptime rocm = Device.ROCM
comptime mps = Device.MPS


def _make_shared_device_context[device_id: Int]() -> DeviceContext[]:
    """Create the process-wide context for one physical accelerator.

    Parameters:
        device_id: Zero-based physical accelerator index.

    Returns:
        A newly constructed context retained by `_Global`.
    """
    try:
        return DeviceContext(device_id)
    except e:
        abort(
            "NuMojo: shared DeviceContext creation failed for device "
            + String(device_id)
            + ": "
            + String(e)
        )


def _shared_device_context_name[device_id: Int]() -> StaticString:
    """Return the `_Global` symbol for one physical accelerator.

    Parameters:
        device_id: Zero-based physical accelerator index.

    Returns:
        The unique process-wide symbol for `device_id`.
    """
    comptime if device_id == 0:
        return "numojo_shared_device_context_0"
    elif device_id == 1:
        return "numojo_shared_device_context_1"
    elif device_id == 2:
        return "numojo_shared_device_context_2"
    elif device_id == 3:
        return "numojo_shared_device_context_3"
    elif device_id == 4:
        return "numojo_shared_device_context_4"
    elif device_id == 5:
        return "numojo_shared_device_context_5"
    elif device_id == 6:
        return "numojo_shared_device_context_6"
    elif device_id == 7:
        return "numojo_shared_device_context_7"
    elif device_id == 8:
        return "numojo_shared_device_context_8"
    elif device_id == 9:
        return "numojo_shared_device_context_9"
    elif device_id == 10:
        return "numojo_shared_device_context_10"
    elif device_id == 11:
        return "numojo_shared_device_context_11"
    elif device_id == 12:
        return "numojo_shared_device_context_12"
    elif device_id == 13:
        return "numojo_shared_device_context_13"
    elif device_id == 14:
        return "numojo_shared_device_context_14"
    else:
        return "numojo_shared_device_context_15"


def shared_device_context[device: Device]() raises -> DeviceContext[]:
    """Return the lazily shared context for `device`.

    Every specialization for a physical device index owns one `_Global`
    entry. The returned `DeviceContext` is a cheap refcounted copy of that
    entry, so creating arrays does not create additional native command
    queues.

    Parameters:
        device: Compile-time GPU device descriptor.

    Returns:
        A copy of the process-wide context for `device`.

    Raises:
        NumojoError: If `device` is unavailable.

    Constraints:
        GPU devices with indices from 0 through 15 are supported.

    Examples:
        `var context = shared_device_context[Device.MPS]()`.
    """
    comptime assert (
        device.type == "gpu"
    ), "shared_device_context is only available for GPU devices"
    comptime assert (
        0 <= device.id < 16
    ), "shared_device_context currently supports device indices 0-15"
    if not device.is_available():
        raise Error(
            NumojoError(
                category="value",
                message=(
                    "Cannot create shared context for unavailable device: "
                    + device.device_name()
                ),
                location="shared_device_context",
            )
        )

    comptime context_name = _shared_device_context_name[device.id]()
    comptime context_global = _Global[
        context_name, _make_shared_device_context[device.id]
    ]
    return context_global.get_or_create_ptr()[unsafe_offset=0].copy()


struct DeviceSpec(
    Equatable,
    ImplicitlyCopyable,
    Movable,
    Writable,
):
    """Device identity.

    `DeviceSpec` only describes where data should live: CPU or a GPU backend plus device index.
    """

    var backend: String
    """Canonical backend: "cpu", "cuda", "rocm", or "mps"."""
    var id: Int
    """Zero-based device index. CPU always uses id 0."""

    def __init__(out self):
        """Initialize a CPU device spec.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main():
                var spec = DeviceSpec()
                print(spec.name(), spec.is_cpu(), spec.id)
            ```
            Output:
            ```
            cpu True 0
            ```
        """
        self.backend = "cpu"
        self.id = 0

    def __init__(out self, backend: String, id: Int) raises:
        """Initialize a device spec from a backend name and device index.

        Only "cpu", "cuda", "rocm", and "mps" are accepted. A CPU spec requires index 0.
        This constructor does not check that the hardware is present.

        Args:
            backend: Canonical backend name: "cpu", "cuda", "rocm", or "mps".
            id: Zero-based device index.

        Raises:
            NumojoError: If the backend is unsupported, the index is negative, or a CPU spec has a nonzero index.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main() raises:
                var gpu = DeviceSpec("cuda", 1)
                print(gpu.name(), gpu.backend_id())
                try:
                    _ = DeviceSpec("cpu", 2)
                except:
                    print("rejected cpu id 2")
            ```
            Output:
            ```
            cuda:1 1
            rejected cpu id 2
            ```
        """
        if backend == "cpu":
            if id != 0:
                raise Error(
                    NumojoError(
                        category="value",
                        message="CPU device id must be 0.",
                        location="DeviceSpec.__init__",
                    )
                )
            self.backend = "cpu"
            self.id = 0
            return

        if backend != "cuda" and backend != "rocm" and backend != "mps":
            raise Error(
                NumojoError(
                    category="value",
                    message="Unsupported device backend: " + backend,
                    location="DeviceSpec.__init__",
                )
            )

        if id < 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="GPU device id must be non-negative.",
                    location="DeviceSpec.__init__",
                )
            )

        self.backend = backend
        self.id = id

    @staticmethod
    def _unchecked_init(out spec: DeviceSpec, backend: String, id: Int):
        spec = DeviceSpec()
        spec.backend = backend
        spec.id = id

    def is_cpu(self) -> Bool:
        """Check whether this spec refers to the CPU backend.

        Returns:
            True if the backend is "cpu".

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main() raises:
                print(DeviceSpec().is_cpu())
                print(DeviceSpec("mps", 0).is_cpu())
            ```
            Output:
            ```
            True
            False
            ```
        """
        return self.backend == "cpu"

    def is_gpu(self) -> Bool:
        """Check whether this spec refers to a GPU backend.

        Returns:
            True if the backend is not "cpu".

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main() raises:
                print(DeviceSpec().is_gpu())
                print(DeviceSpec("mps", 0).is_gpu())
            ```
            Output:
            ```
            False
            True
            ```
        """
        return not self.is_cpu()

    def backend_id(self) -> Int:
        """Return the numeric identifier of this spec's backend.

        Returns:
            0 for CPU, 1 for CUDA, 2 for ROCm, 3 for MPS, and -1 for an unknown backend.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main() raises:
                print(DeviceSpec().backend_id(), DeviceSpec("cuda", 0).backend_id())
                print(DeviceSpec("rocm", 0).backend_id(), DeviceSpec("mps", 0).backend_id())
            ```
            Output:
            ```
            0 1
            2 3
            ```
        """
        if self.backend == "cpu":
            return 0
        if self.backend == "cuda":
            return 1
        if self.backend == "rocm":
            return 2
        if self.backend == "mps":
            return 3
        return -1

    def name(self) -> String:
        """Return the device name of this spec.

        Returns:
            "cpu" for the CPU backend, or "<backend>:<id>" for a GPU backend.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main() raises:
                print(DeviceSpec().name())
                print(DeviceSpec("cuda", 2).name())
            ```
            Output:
            ```
            cpu
            cuda:2
            ```
        """
        if self.backend == "cpu":
            return "cpu"
        return self.backend + ":" + String(self.id)

    def __str__(self) -> String:
        return self.name()

    def __repr__(self) -> String:
        return self.__str__()

    def write_to[W: Writer](self, mut writer: W):
        """Write the device name of this spec to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write to.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import DeviceSpec

            def main() raises:
                var text = String()
                DeviceSpec("cuda", 2).write_to(text)
                print(text)
            ```
            Output:
            ```
            cuda:2
            ```
        """
        writer.write(self.__str__())

    def __eq__(self, other: Self) -> Bool:
        return self.backend == other.backend and self.id == other.id

    def __ne__(self, other: Self) -> Bool:
        return not self.__eq__(other)


struct DeviceHandle[device: Device](Copyable, Movable, Writable):
    """GPU handle for a compile-time `Device`.

    This handle owns the runtime `DeviceContext` used by storage allocation and kernels.
    """

    comptime _requires_gpu = Self.device.type == "gpu"

    var context: DeviceContext[]

    def __init__(out self) raises:
        """Create a handle for the shared context of the GPU `device`.

        Raises:
            NumojoError: If `device` is not available on the current system.

        Constraints:
            `device` must be a GPU device.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    print(handle.is_gpu())
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        comptime assert (
            Self._requires_gpu
        ), "DeviceHandle is only for GPU devices."
        if not Self.device.is_available():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Cannot create runtime handle for unavailable device: "
                        + Self.device.device_name()
                    ),
                    location="DeviceHandle.__init__",
                )
            )
        self.context = shared_device_context[Self.device]()

    def __init__(out self, var context: DeviceContext[]):
        """Create a handle that takes ownership of an existing `DeviceContext`.

        Args:
            context: The runtime context to own.

        Constraints:
            `device` must be a GPU device.

        Examples:
            ```mojo
            from max.gpu.host import DeviceContext
            from numojo.core.accelerator.device import Device, DeviceHandle

            def wrap(var context: DeviceContext) -> DeviceHandle[Device.CUDA]:
                return DeviceHandle[Device.CUDA](context^)

            def main() raises:
                if not Device.CUDA.is_available():
                    print("no CUDA device")
                else:
                    var handle = wrap(DeviceContext(0))
                    print(handle.is_gpu())
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        comptime assert (
            Self._requires_gpu
        ), "DeviceHandle is only for GPU devices."
        self.context = context^

    def __init__(out self, *, copy: Self):
        """Create a handle that shares the context of another handle.

        Args:
            copy: The handle to copy.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    var copied = DeviceHandle[Device.CUDA](copy=handle)
                    print(copied.is_gpu())
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        self.context = copy.context.copy()

    def __init__(out self, *, deinit move: Self):
        """Create a handle by moving the context out of another handle.

        Args:
            move: The handle to move from. It is consumed by the move.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    var moved = handle^
                    print(moved.is_gpu())
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        self.context = move.context^

    def __str__(self) -> String:
        return "DeviceHandle(" + Self.device.device_name() + ", context=True)"

    def write_to[W: Writer](self, mut writer: W):
        """Write a text description of this handle to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write to.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    var text = String()
                    handle.write_to(text)
                    print(text)
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        writer.write(self.__str__())

    def is_cpu(self) -> Bool:
        """Check whether this handle refers to the CPU.

        Returns:
            Always False, since a `DeviceHandle` always refers to a GPU.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    print(handle.is_cpu())
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        return False

    def is_gpu(self) -> Bool:
        """Check whether this handle refers to a GPU.

        Returns:
            Always True, since a `DeviceHandle` always refers to a GPU.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    print(handle.is_gpu())
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        return True

    def device_context(self) -> DeviceContext[]:
        """Return a copy of the runtime context owned by this handle.

        Returns:
            A `DeviceContext` sharing the same underlying device context.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    _ = handle.device_context()
                    print("context obtained")
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        return self.context.copy()

    def synchronize(self) raises:
        """Block until all work queued on the device has completed.

        Raises:
            NumojoError: If synchronization with the underlying device context fails.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceHandle

            def main():
                try:
                    var handle = DeviceHandle[Device.CUDA]()
                    handle.synchronize()
                    print("synchronized")
                except:
                    print("no CUDA device")
            ```
            Output:
            ```
            no CUDA device
            ```
        """
        self.context.synchronize()


struct Device(
    Equatable,
    ImplicitlyCopyable,
    Movable,
    Writable,
):
    """Represents an execution device for array operations.

    A `Device` identifies where computation should run, analogous to
    `torch.device` in PyTorch. Each device has a type ("cpu" or "gpu"),
    an optional backend name ("cuda", "rocm", or "mps" for GPUs), and
    a zero-based device index.

    Use the predefined comptime constants for common devices:
        - `Device.CPU`  — CPU execution.
        - `Device.CUDA` — NVIDIA CUDA GPU.
        - `Device.ROCM` — AMD ROCm GPU.
        - `Device.MPS`  — Apple Metal GPU.

    Devices can also be constructed from torch-style strings:
        ```
        var dev = Device("cuda:0")
        var cpu = Device("cpu")
        ```
    """

    var spec: DeviceSpec
    """Device identity."""

    var type: String
    """Device type: "cpu" or "gpu"."""
    var name: String
    """Backend identifier: "" for CPU, "cuda" | "rocm" | "mps" for GPU."""
    var id: Int
    """Zero-based device index on the backend."""

    # ===----------------------------------------------------------------------=== #
    # Comptime device constants
    # ===----------------------------------------------------------------------=== #

    comptime CPU = Device._unchecked_init(type="cpu", name="", id=0)
    """CPU device."""
    comptime CUDA = Device._unchecked_init(type="gpu", name="cuda", id=0)
    """NVIDIA CUDA GPU device."""
    comptime ROCM = Device._unchecked_init(type="gpu", name="rocm", id=0)
    """AMD ROCm GPU device."""
    comptime MPS = Device._unchecked_init(type="gpu", name="mps", id=0)
    """Apple Metal GPU device."""

    # ===----------------------------------------------------------------------=== #
    # Constructors
    # ===----------------------------------------------------------------------=== #

    def __init__(out self):
        """Initialize a default CPU device.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                var device = Device()
                print(device)
                print(device.is_cpu())
            ```
            Output:
            ```
            Device(type='cpu', name='', id=0)
            True
            ```
        """
        self.spec = DeviceSpec()
        self.type = "cpu"
        self.name = ""
        self.id = 0

    def __init__(out self, text: String) raises:
        """Initialize a device by parsing a torch-style device string.

        Supported formats: "cpu", "cuda", "cuda:0", "rocm", "rocm:1",
        "mps", "mps:0", "gpu".

        Args:
            text: A device string to parse.

        Raises:
            NumojoError: If `text` is not a valid device string or names an unavailable GPU backend.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main() raises:
                var device = Device("cpu")
                print(device.device_name(), device.is_cpu())
            ```
            Output:
            ```
            cpu True
            ```
        """
        self = Device.parse_device_string(text)

    def __init__(out self, type: String, name: String, id: Int) raises:
        """Initialize a device with explicit type, name, and index.

        Validates the arguments and raises on invalid or unavailable devices.

        Args:
            type: Device type, must be "cpu" or "gpu".
            name: Backend name ("" for CPU; "cuda", "rocm", or "mps" for GPU).
            id: Zero-based device index (must be 0 for CPU, >= 0 for GPU).

        Raises:
            NumojoError: If the type, name, or index is invalid, or if the requested GPU backend is not available.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main() raises:
                var cpu = Device("cpu", "", 0)
                print(cpu)
                try:
                    _ = Device("cpu", "", 1)
                except:
                    print("rejected cpu id 1")
            ```
            Output:
            ```
            Device(type='cpu', name='', id=0)
            rejected cpu id 1
            ```
        """
        if type != "cpu" and type != "gpu":
            raise Error(
                NumojoError(
                    category="value",
                    message="Invalid device type: " + type,
                    location="Device.__init__",
                )
            )

        if type == "gpu" and name == "":
            raise Error(
                NumojoError(
                    category="value",
                    message="GPU device backend name cannot be empty.",
                    location="Device.__init__",
                )
            )

        if type == "cpu":
            if name != "":
                raise Error(
                    NumojoError(
                        category="value",
                        message="CPU device name must be empty.",
                        location="Device.__init__",
                    )
                )
            if id != 0:
                raise Error(
                    NumojoError(
                        category="value",
                        message="CPU device id must be 0.",
                        location="Device.__init__",
                    )
                )
            self.spec = DeviceSpec("cpu", 0)
            self.type = "cpu"
            self.name = ""
            self.id = 0
            return

        if name != "cuda" and name != "rocm" and name != "mps":
            raise Error(
                NumojoError(
                    category="value",
                    message="Invalid GPU backend: " + name,
                    location="Device.__init__",
                )
            )

        if id < 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="GPU device id must be non-negative.",
                    location="Device.__init__",
                )
            )

        if name == "cuda" and not _has_nvidia_gpu():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "CUDA device requested but no CUDA accelerator is"
                        " available."
                    ),
                    location="Device.__init__",
                )
            )
        if name == "rocm" and not _has_amd_gpu():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "ROCm device requested but no ROCm accelerator is"
                        " available."
                    ),
                    location="Device.__init__",
                )
            )
        if name == "mps" and not _has_apple_gpu():
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "MPS device requested but no MPS accelerator is"
                        " available."
                    ),
                    location="Device.__init__",
                )
            )

        self.spec = DeviceSpec(name, id)
        self.type = type
        self.name = name
        self.id = id

    @staticmethod
    def _unchecked_init(
        out device: Device, type: String, name: String, id: Int
    ):
        """Create a device without any validation. For internal/comptime use."""
        device = Device()
        device.spec = DeviceSpec._unchecked_init(
            backend="cpu" if type == "cpu" else name, id=id
        )
        device.type = type
        device.name = name
        device.id = id

    @staticmethod
    def _cpu_fallback() -> Device:
        """Return a default CPU device."""
        return Device()

    @staticmethod
    def from_spec(spec: DeviceSpec) raises -> Device:
        """Validate and construct a `Device` from a canonical spec.

        Args:
            spec: The device spec to convert.

        Returns:
            The `Device` described by `spec`.

        Raises:
            NumojoError: If `spec` names a GPU backend that is not available.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device, DeviceSpec

            def main() raises:
                var device = Device.from_spec(DeviceSpec())
                print(device)
            ```
            Output:
            ```
            Device(type='cpu', name='', id=0)
            ```
        """
        if spec.is_cpu():
            return Device.CPU
        return Device(type="gpu", name=spec.backend, id=spec.id)

    # ===----------------------------------------------------------------------=== #
    # Trait implementations
    # ===----------------------------------------------------------------------=== #

    def __str__(self) -> String:
        """Return a human-readable string representation.

        Returns:
            A string like `Device(type='cpu', name='', id=0)`.
        """
        return (
            "Device(type='"
            + self.type
            + "', name='"
            + self.name
            + "', id="
            + String(self.id)
            + ")"
        )

    def __repr__(self) -> String:
        """Return the canonical string representation.

        Returns:
            Same as `__str__`.
        """
        # TODO: `repr` is deprecated in favor of `write_repr_to`.
        return self.__str__()

    def write_repr_to[W: Writer](self, mut writer: W):
        """Write the repr-style string representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write to.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                var text = String()
                Device.CPU.write_repr_to(text)
                print(text)
            ```
            Output:
            ```
            Device(type='cpu', name='', id=0)
            ```
        """
        writer.write(self.__str__())

    def write_to[W: Writer](self, mut writer: W):
        """Write the string representation to a writer.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write to.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                var text = String()
                Device.CUDA.write_to(text)
                print(text)
            ```
            Output:
            ```
            Device(type='gpu', name='cuda', id=0)
            ```
        """
        writer.write(self.__str__())

    def __eq__(self, other: Self) -> Bool:
        """Check equality with another device.

        Args:
            other: The device to compare against.

        Returns:
            True if type, name, and id all match.
        """
        return (
            self.type == other.type
            and self.name == other.name
            and self.id == other.id
        )

    def __ne__(self, other: Self) -> Bool:
        """Check inequality with another device.

        Args:
            other: The device to compare against.

        Returns:
            True if the devices differ in any field.
        """
        return not self.__eq__(other)

    # ===----------------------------------------------------------------------=== #
    # Instance methods
    # ===----------------------------------------------------------------------=== #

    def is_cpu(self) -> Bool:
        """Check if this is a CPU device.

        Returns:
            True if the device type is "cpu".

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.is_cpu(), Device.CUDA.is_cpu())
            ```
            Output:
            ```
            True False
            ```
        """
        return self.type == "cpu"

    def is_gpu(self) -> Bool:
        """Check if this is a GPU device.

        Returns:
            True if the device type is "gpu".

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.is_gpu(), Device.MPS.is_gpu())
            ```
            Output:
            ```
            False True
            ```
        """
        return self.type == "gpu"

    def backend_id(self) -> Int:
        """Return a backend identifier.

        Returns:
            0 for CPU, 1 for CUDA, 2 for ROCm, 3 for MPS, and -1 for unknown.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.backend_id(), Device.CUDA.backend_id())
                print(Device.ROCM.backend_id(), Device.MPS.backend_id())
            ```
            Output:
            ```
            0 1
            2 3
            ```
        """
        return self.spec.backend_id()

    def device_name(self) -> String:
        """Return the device string of this device.

        Returns:
            "cpu" for CPU devices and "<backend>:<id>" for GPU devices.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.device_name())
                print(Device.MPS.device_name())
            ```
            Output:
            ```
            cpu
            mps:0
            ```
        """
        return self.spec.name()

    def same_backend(self, other: Self) -> Bool:
        """Check if two devices use the same execution backend.

        Args:
            other: The device to compare against.

        Returns:
            True if both devices use the same backend. The device index is ignored.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.same_backend(Device.CPU))
                print(Device.CPU.same_backend(Device.MPS))
            ```
            Output:
            ```
            True
            False
            ```
        """
        return self.spec.backend == other.spec.backend

    def is_default_index(self) -> Bool:
        """Check if this device uses index 0.

        Returns:
            True if the device index is 0.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.is_default_index())
            ```
            Output:
            ```
            True
            ```
        """
        return self.id == 0

    def is_available(self) -> Bool:
        """Check if this device is available on the current system.

        Returns:
            True if the device hardware is present. CPU always returns True.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.CPU.is_available())
                print(Device.CUDA.is_available())
            ```
            Output:
            ```
            True
            False
            ```
        """
        if self.type == "cpu":
            return True
        if self.type == "gpu":
            if self.name == "cuda":
                return _has_nvidia_gpu()
            elif self.name == "rocm":
                return _has_amd_gpu()
            elif self.name == "mps":
                return _has_apple_gpu()
        return False

    # ===----------------------------------------------------------------------=== #
    # Static methods
    # ===----------------------------------------------------------------------=== #

    @staticmethod
    def default_device() raises -> Device:
        """Return the best available device: GPU if present, otherwise CPU.

        Returns:
            A `Device` for the first available GPU backend, or `Device.CPU`.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main() raises:
                var device = Device.default_device()
                print(device.is_available())
            ```
            Output:
            ```
            True
            ```
        """
        var backend: String
        try:
            backend = Device.available_gpu()
        except:
            return Device.CPU

        return Device(type="gpu", name=backend, id=0)

    @staticmethod
    def available_gpu() raises -> String:
        """Return the name of the best available GPU backend.

        Checks in order: CUDA, ROCm, MPS.

        Returns:
            "cuda", "rocm", or "mps" depending on available hardware.

        Raises:
            NumojoError: If no GPU accelerator is detected.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                try:
                    print(Device.available_gpu())
                except:
                    print("no GPU accelerator")
            ```
            Output:
            ```
            mps
            ```
        """

        comptime if _has_nvidia_gpu():
            return "cuda"

        comptime if _has_amd_gpu():
            return "rocm"

        comptime if _has_apple_gpu():
            return "mps"
        else:
            raise NumojoError(
                category="value",
                message="No GPU accelerators detected.",
                location="Device.available_gpu()",
            )

    @staticmethod
    def available_devices() -> String:
        """List all available devices on the current system.

        Returns:
            A formatted multi-line string of available devices.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main():
                print(Device.available_devices())
            ```
            Output:
            ```

              • Device(type='cpu', name='', id=0) (Default CPU device)
              • Device(type='gpu', name='mps', id=0) (Apple Metal GPU)
            ```
        """
        var result: String = "\n"
        result += "  • " + String(Device.CPU) + " (Default CPU device)\n"

        comptime if _has_nvidia_gpu():
            result += "  • " + String(Device.CUDA) + " (NVIDIA CUDA GPU)\n"

        comptime if _has_amd_gpu():
            result += "  • " + String(Device.ROCM) + " (AMD ROCm GPU)\n"

        comptime if _has_apple_gpu():
            result += "  • " + String(Device.MPS) + " (Apple Metal GPU)\n"

        # TODO: Check for single funcs to detect GPU.
        comptime if not (
            _has_nvidia_gpu() or _has_amd_gpu() or _has_apple_gpu()
        ):
            result += "  (No GPU accelerators detected)"

        return result

    @staticmethod
    def parse_device_string(text: String) raises -> Device:
        """Parse a torch-style device string into a `Device`.

        Supported formats:
            - "cpu"
            - "cuda", "cuda:0", "cuda:1", ...
            - "rocm", "rocm:0", "rocm:1", ...
            - "mps", "mps:0", "mps:1", ...
            - "gpu" (resolves to best available GPU backend)

        Args:
            text: The device string to parse.

        Returns:
            The parsed and validated `Device`.

        Raises:
            NumojoError: For invalid strings, unavailable GPU backends, or invalid device indices.

        Examples:
            ```mojo
            from numojo.core.accelerator.device import Device

            def main() raises:
                print(Device.parse_device_string("cpu"))
                print(Device.parse_device_string("cpu:0").is_cpu())
                try:
                    _ = Device.parse_device_string("tpu:0")
                except:
                    print("unsupported")
            ```
            Output:
            ```
            Device(type='cpu', name='', id=0)
            True
            unsupported
            ```
        """
        if text == "cpu":
            return Device.CPU

        if text == "cpu:0":
            return Device.CPU

        var backend: String = ""
        var id: Int = 0
        var seen_colon: Bool = False
        var id_str: String = ""

        for ch in text.codepoint_slices():
            if not seen_colon and ch == ":":
                seen_colon = True
                continue
            if not seen_colon:
                backend += ch
            else:
                id_str += ch

        if backend == "":
            raise Error(
                NumojoError(
                    category="value",
                    message="Device string cannot be empty.",
                    location="Device.parse_device_string",
                )
            )

        if backend == "gpu":
            backend = Device.available_gpu()

        if seen_colon and id_str == "":
            raise Error(
                NumojoError(
                    category="value",
                    message="Device index is missing after ':'.",
                    location="Device.parse_device_string",
                )
            )

        if id_str != "":
            var sign: Int = 1
            var has_digit: Bool = False
            var bytes = id_str.as_bytes()
            for i in range(len(bytes)):
                var b = bytes[i]
                if i == 0 and Int(b) == ord("-"):
                    sign = -1
                    continue
                if Int(b) < ord("0") or Int(b) > ord("9"):
                    raise Error(
                        NumojoError(
                            category="value",
                            message="Device index must be an integer.",
                            location="Device.parse_device_string",
                        )
                    )
                has_digit = True
                id = id * 10 + (Int(b) - ord("0"))
            if not has_digit:
                raise Error(
                    NumojoError(
                        category="value",
                        message="Device index must contain at least one digit.",
                        location="Device.parse_device_string",
                    )
                )
            id = id * sign
            if id < 0:
                raise Error(
                    NumojoError(
                        category="value",
                        message="Device index must be non-negative.",
                        location="Device.parse_device_string",
                    )
                )

        if backend == "cuda" or backend == "rocm" or backend == "mps":
            return Device(type="gpu", name=backend, id=id)

        raise Error(
            NumojoError(
                category="value",
                message="Unsupported device string: " + text,
                location="Device.parse_device_string",
            )
        )


# ===----------------------------------------------------------------------=== #
# Module-level functions
# ===----------------------------------------------------------------------=== #


def is_accelerator_available[device: Device]() -> Bool:
    """Check at compile time whether the given device's GPU accelerator exists.

    Parameters:
        device: The device to check.

    Returns:
        True if the device is a GPU and its backend hardware is available.
        Always returns False for CPU or unknown backends.

    Examples:
        ```mojo
        from numojo.core.accelerator.device import Device, is_accelerator_available

        def main():
            print(is_accelerator_available[Device.CPU]())
            print(is_accelerator_available[Device.CUDA]())
        ```
        Output:
        ```
        False
        False
        ```
    """

    comptime if device.type != "gpu":
        return False

    comptime if device.name == "":
        return False

    comptime if device.name == "cuda":
        return _has_nvidia_gpu()
    elif device.name == "rocm":
        return _has_amd_gpu()
    elif device.name == "mps":
        return _has_apple_gpu()
    else:
        return False

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""NVRTC builds, cached on disk by the digest of source, headers, options and toolchain,
and CUDA driver launches with programmatic dependent launch (PDL).

On a HCU (a torch built against HIP) the same sources are built by ``hipcc --genco``
for the device's gfx target instead: ``hip_shim/`` maps the CUDA headers they include
onto HIP's, and ``hip_shim/compat.h`` carries the CUDA built-ins HIP does not name the
same way."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import NamedTuple, Optional

import torch


def driver():
    from cuda.bindings import driver

    return driver


def check(result: tuple, what: str) -> tuple:
    if int(result[0]) != 0:
        raise RuntimeError(f"{what} failed: {result[0]!r}")
    return result[1:]


def include_dirs() -> list[str]:
    candidates: list[Path] = []
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "include")
    candidates.append(Path("/usr/local/cuda/include"))
    try:
        import nvidia

        for base in nvidia.__path__:
            candidates.extend(sorted(Path(base).glob("*/include")))
    except ImportError:
        pass
    found: list[str] = []
    for directory in candidates:
        if (directory / "cuda.h").is_file() and str(directory) not in found:
            found.append(str(directory))
            if (directory / "cccl" / "cuda" / "std").is_dir():
                found.append(str(directory / "cccl"))
    return found


def nvrtc_version() -> tuple[int, int]:
    from cuda.bindings import nvrtc

    major, minor = check(nvrtc.nvrtcVersion(), "nvrtcVersion")
    return int(major), int(minor)


def cache_dir() -> Path:
    """Where compiled cubins persist: SGLang's cache directory, as SGLang's JIT kernels."""
    root = os.environ.get("SGLANG_CACHE_DIR") or "~/.cache/sglang"
    return Path(os.path.expanduser(root)) / "sgl_nvidia_mega"


def hip_shim_dir() -> Path:
    """The CUDA-header shims the HIP build compiles against (``hip_shim/``)."""
    return Path(__file__).parent / "hip_shim"


def hipcc() -> str:
    """The DTK's HIP compiler, which builds the kernels on a HCU."""
    path = os.environ.get("HIPCC") or shutil.which("hipcc") or "/opt/dtk/bin/hipcc"
    if not Path(path).is_file():
        raise RuntimeError(f"hipcc not found at {path}; source the DTK environment")
    return path


@cache
def hipcc_version() -> str:
    out = subprocess.run(
        [hipcc(), "--version"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def hip_target(arch: str) -> str:
    """The gfx target to build for: ``arch`` itself when it already names one, else the
    current device's ``gcnArchName`` (``gfx938:sramecc+:xnack-`` -> ``gfx938``)."""
    if arch.startswith("gfx"):
        tune = arch
    else:
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        tune = properties.gcnArchName
    return tune.split(":")[0]


def _compile_hip(
    source: str,
    name: str,
    arch: str,
    options: tuple[str, ...],
    headers: Optional[dict[str, str]],
) -> bytes:
    """Build ``source`` to a code object for the HCU with ``hipcc --genco``."""
    target = hip_target(arch)
    shim = hip_shim_dir()
    kept = [
        option
        for option in options
        # NVRTC-only options: hipcc rejects them, and their IEEE defaults are the
        # reference's arithmetic here anyway.
        if not option.startswith(
            (
                "--gpu-architecture=",
                "--gpu-arch=",
                "-default-device",
                "--no-cache",
                "--ftz=",
                "--prec-sqrt=",
                "--prec-div=",
                "--fmad=",
                "--extra-device-vectorization",
                "--restrict",
            )
        )
    ]
    kept = ["-ffast-math" if option == "--use_fast_math" else option for option in kept]
    command = [
        hipcc(),
        "--genco",
        "-O3",
        f"--offload-arch={target}",
        f"-I{shim}",
        "-include",
        str(shim / "compat.h"),
        *kept,
    ]
    headers = dict(headers or {})
    key = hashlib.sha256(
        "\0".join(
            [
                source,
                target,
                *options,
                *[f"{k}\0{v}" for k, v in sorted(headers.items())],
                hipcc_version(),
            ]
        ).encode()
    ).hexdigest()
    cached = cache_dir() / f"{name}-{key[:24]}.hsaco"
    if cached.is_file():
        return cached.read_bytes()
    work = Path(tempfile.mkdtemp(prefix=f"megakernel-{name}-"))
    try:
        (work / f"{name}.cu").write_text(source)
        for header, text in headers.items():
            path = work / header
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        built = work / f"{name}.hsaco"
        done = subprocess.run(
            [*command, "-o", str(built), str(work / f"{name}.cu")],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"hipcc failed to compile {name} for {target}:\n{done.stdout}{done.stderr}"
            )
        code = built.read_bytes()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    cached.parent.mkdir(parents=True, exist_ok=True)
    temporary = cached.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(code)
    temporary.replace(cached)
    return code


def compile_source(
    source: str,
    name: str,
    arch: str,
    options: tuple[str, ...],
    headers: Optional[dict[str, str]] = None,
) -> bytes:
    """Compile ``source`` to a cubin for ``arch`` with NVRTC, cached on disk by the
    hash of source, headers, options and NVRTC version. Refuses to run under CUDA-graph
    capture: every kernel compiles at build.

    Under HIP the source is built for the HCU by ``hipcc --genco`` instead, and the
    returned bytes are a code object rather than a cubin."""
    if torch.version.hip is not None:
        return _compile_hip(source, name, arch, options, headers)

    from cuda.bindings import nvrtc

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"compiling {name} inside CUDA-graph capture")

    headers = dict(headers or {})
    options = [f"--gpu-architecture={arch}", *options]
    options += [f"-I{d}" for d in include_dirs()]
    if nvrtc_version() >= (12, 9):
        options.append("--no-cache")
    header_text = [f"{k}\0{v}" for k, v in sorted(headers.items())]
    key = hashlib.sha256(
        "\0".join([source, *header_text, *options, repr(nvrtc_version())]).encode()
    ).hexdigest()
    cached = cache_dir() / f"{name}-{key[:24]}.cubin"
    if cached.is_file():
        return cached.read_bytes()
    (program,) = check(
        nvrtc.nvrtcCreateProgram(
            source.encode(),
            f"{name}.cu".encode(),
            len(headers),
            [text.encode() for text in headers.values()],
            [header.encode() for header in headers],
        ),
        "nvrtcCreateProgram",
    )
    try:
        encoded = [option.encode() for option in options]
        (status,) = nvrtc.nvrtcCompileProgram(program, len(encoded), encoded)
        if int(status) != 0:
            (size,) = check(nvrtc.nvrtcGetProgramLogSize(program), "log size")
            log = b" " * size
            check(nvrtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(
                f"NVRTC failed to compile {name}: {log.decode(errors='replace')}"
            )
        (size,) = check(nvrtc.nvrtcGetCUBINSize(program), "nvrtcGetCUBINSize")
        cubin = b" " * size
        check(nvrtc.nvrtcGetCUBIN(program, cubin), "nvrtcGetCUBIN")
    finally:
        nvrtc.nvrtcDestroyProgram(program)
    cached.parent.mkdir(parents=True, exist_ok=True)
    temporary = cached.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(cubin)
    temporary.replace(cached)
    return cubin


class Kernel(NamedTuple):
    function: object
    block: tuple[int, int, int]
    shared_memory_bytes: int
    cubin: bytes
    module: object = None  # HIP: the loaded module, kept so its code stays mapped
    scratch: object = None  # HIP: the global staging buffer a wide kernel reads


@cache
def hip():
    """The DTK's HIP runtime, or None when torch is not a HIP build."""
    if torch.version.hip is None:
        return None
    for name in ("libhiprtc.so",):
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        library.hipModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
        ]
        library.hipModuleLoadData.restype = ctypes.c_int
        library.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        library.hipModuleGetFunction.restype = ctypes.c_int
        library.hipFuncSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        library.hipFuncSetAttribute.restype = ctypes.c_int
        library.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.hipModuleLaunchKernel.restype = ctypes.c_int
        library.hipMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        library.hipMalloc.restype = ctypes.c_int
        library.hipModuleGetGlobal.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        library.hipModuleGetGlobal.restype = ctypes.c_int
        library.hipMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        library.hipMemcpy.restype = ctypes.c_int
        library.hipGetErrorString.argtypes = [ctypes.c_int]
        library.hipGetErrorString.restype = ctypes.c_char_p
        return library
    raise RuntimeError("libhiprtc not found; source the DTK environment")


def hip_check(status: int, what: str) -> None:
    if int(status) != 0:
        text = hip().hipGetErrorString(int(status)).decode(errors="replace")
        raise RuntimeError(f"{what} failed: {text}")


def _bind_scratch(module, shared: int):
    """A global buffer of ``shared`` bytes, published to the module's staging pointer.

    HIP-PORT: a workgroup cannot hold more than 64 KB here, so a kernel whose staging
    buffer is larger indexes this buffer instead of ``extern __shared__``."""
    library = hip()
    buffer = ctypes.c_void_p()
    hip_check(library.hipMalloc(ctypes.byref(buffer), shared), "hipMalloc")
    symbol = ctypes.c_void_p()
    size = ctypes.c_size_t()
    hip_check(
        library.hipModuleGetGlobal(
            ctypes.byref(symbol),
            ctypes.byref(size),
            module,
            b"__megakernel_dynamic_smem",
        ),
        "__megakernel_dynamic_smem",
    )
    published = ctypes.c_void_p(buffer.value)
    hip_check(
        library.hipMemcpy(
            symbol,
            ctypes.byref(published),
            ctypes.sizeof(ctypes.c_void_p),
            1,  # hipMemcpyHostToDevice
        ),
        "hipMemcpy(__megakernel_dynamic_smem)",
    )
    return buffer


def _load_hip(code: bytes, symbol: str, block, shared: int) -> Kernel:
    """Load a HCU code object and bind ``symbol`` to its kernel."""
    library = hip()
    module = ctypes.c_void_p()
    hip_check(
        library.hipModuleLoadData(ctypes.byref(module), ctypes.c_char_p(code)),
        "hipModuleLoadData",
    )
    function = ctypes.c_void_p()
    hip_check(
        library.hipModuleGetFunction(
            ctypes.byref(function), module, symbol.encode()
        ),
        symbol,
    )
    scratch = None
    limit = int(
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).shared_memory_per_block
    )
    if shared > limit:
        scratch = _bind_scratch(module, shared)
        shared = 0
    elif shared > 48 * 1024:
        # hipFuncAttributeMaxDynamicSharedMemorySize
        hip_check(
            library.hipFuncSetAttribute(function, 8, shared), "hipFuncSetAttribute"
        )
    return Kernel(function, tuple(block), shared, code, module, scratch)


def load(cubin: bytes, symbol: str, block, shared: int) -> Kernel:
    if torch.version.hip is not None:
        return _load_hip(cubin, symbol, block, shared)
    cu = driver()
    (module,) = check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
    (function,) = check(cu.cuModuleGetFunction(module, symbol.encode()), symbol)
    if shared > 48 * 1024:
        check(
            cu.cuFuncSetAttribute(
                function,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared,
            ),
            "cuFuncSetAttribute",
        )
    return Kernel(function, tuple(block), shared, cubin)


def pointer(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def null_or_pointer(tensor: Optional[torch.Tensor]) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if tensor is None else pointer(tensor)


def launch(
    kernel: Kernel,
    grid: tuple[int, int, int],
    arguments: list,
    stream: int,
    cluster: Optional[tuple[int, int, int]] = None,
) -> None:
    """Launch with programmatic stream serialization (PDL), in thread-block clusters
    of ``cluster`` blocks when given; graph-capturable.

    On a HCU the HIP runtime launches the code object's kernel; the PDL and cluster
    attributes have no HIP counterpart here, and the kernels' instructions that would
    need them are disabled."""
    if torch.version.hip is not None:
        addresses = [ctypes.addressof(argument) for argument in arguments]
        pointer_array = (ctypes.c_void_p * len(addresses))(*addresses)
        hip_check(
            hip().hipModuleLaunchKernel(
                kernel.function,
                grid[0],
                grid[1],
                grid[2],
                kernel.block[0],
                kernel.block[1],
                kernel.block[2],
                0 if kernel.scratch is not None else kernel.shared_memory_bytes,
                ctypes.c_void_p(stream),
                pointer_array,
                None,
            ),
            "hipModuleLaunchKernel",
        )
        return
    cu = driver()
    addresses = [
        argument.getPtr()
        if isinstance(argument, cu.CUtensorMap)
        else ctypes.addressof(argument)
        for argument in arguments
    ]
    pointer_array = (ctypes.c_void_p * len(addresses))(*addresses)
    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = grid
    config.blockDimX, config.blockDimY, config.blockDimZ = kernel.block
    config.sharedMemBytes = kernel.shared_memory_bytes
    config.hStream = cu.CUstream(stream)
    attribute = cu.CUlaunchAttribute()
    attribute.id = (
        cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    )
    attribute.value.programmaticStreamSerializationAllowed = 1
    attributes = [attribute]
    if cluster is not None:
        dims = cu.CUlaunchAttribute()
        dims.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        dims.value.clusterDim.x, dims.value.clusterDim.y, dims.value.clusterDim.z = (
            cluster
        )
        attributes.append(dims)
    config.attrs = attributes
    config.numAttrs = len(attributes)
    check(
        cu.cuLaunchKernelEx(
            config, kernel.function, ctypes.addressof(pointer_array), 0
        ),
        "cuLaunchKernelEx",
    )

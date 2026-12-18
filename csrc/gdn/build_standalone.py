# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the optional sm_80 GDN RecoverSSM verify library without rebuilding vLLM.

The record verify (gdn_recover_verify.cu) is the fused CUDA spec-decode kernel
that RecoverSSM runs instead of keeping one recurrent state per draft position.
vllm/models/qwen4_exp/ampere/ops/gdn/recover.py soft-loads it as
_gdn_recover_C from its own package directory; absent, RecoverSSM stays off.

Requires a CUDA-enabled PyTorch, a matching CUDA toolkit (12.8 or newer), a
C++20 compiler and Ninja. No visible GPU is needed. The output directory is
explicit. The library is built with --use_fast_math, as the core build compiles
fused_gdn_decode_kernel.cu, so the verify rounds exactly like the fused op.
"""

import argparse
import os
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CSRC = HERE.parent
ROOT = CSRC.parent
NAME = "_gdn_recover_C"


def _apply_parallel_build(cuda_flags: list[str], cuda_version: str | None) -> list[str]:
    """Honor MAX_JOBS / NVCC_THREADS the way setup.py's compute_num_jobs does.

    MAX_JOBS is the total core budget; NVCC_THREADS the threads each nvcc call
    uses (CUDA 11.2+).  torch.utils.cpp_extension reads MAX_JOBS for `ninja -j`,
    so rewrite it to MAX_JOBS // NVCC_THREADS and add --threads to the CUDA
    flags; the two multiply back to ~MAX_JOBS.  A single target arch
    (TORCH_CUDA_ARCH_LIST=8.0 here) leaves nvcc threads little to split, so set
    NVCC_THREADS=1 for the widest compile fan-out.
    """
    try:
        max_jobs = int(os.environ.get("MAX_JOBS", ""))
    except ValueError:
        max_jobs = os.cpu_count() or 1
    try:
        nvcc_threads = int(os.environ.get("NVCC_THREADS", ""))
    except ValueError:
        nvcc_threads = 1
    nvcc_threads = max(1, nvcc_threads)
    parts = tuple(int(p) for p in (cuda_version or "").split(".")[:2] if p.isdigit())
    if nvcc_threads > 1 and parts >= (11, 2):
        cuda_flags = [*cuda_flags, f"--threads={nvcc_threads}"]
    else:
        nvcc_threads = 1
    os.environ["MAX_JOBS"] = str(max(1, max_jobs // nvcc_threads))
    return cuda_flags


def build(out: Path, build_dir: Path, verbose: bool) -> None:
    # Never infer architectures from visible devices or initialise CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get(
        "PATH", ""
    )
    import torch
    from torch.utils import cpp_extension

    if torch.version.cuda is None or cpp_extension.CUDA_HOME is None:
        raise RuntimeError("A CUDA-enabled PyTorch and matching CUDA toolkit are required")
    build_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    # Keep compiler diagnostics and __FILE__ strings relocatable.
    maps = [
        f"-ffile-prefix-map={ROOT}=vllm",
        f"-ffile-prefix-map={build_dir}=build",
        f"-ffile-prefix-map={Path.home()}=source",
        f"-ffile-prefix-map={Path(torch.__file__).resolve().parent}=torch",
    ]
    flags = ["-O3", "-std=c++20", "-DUSE_CUDA"]
    # --use_fast_math as the engine builds fused_gdn_decode_kernel.cu
    # (CMakeLists.txt): the verify must round as the fused op does.
    cuda_flags = [
        *flags, "--use_fast_math", "--expt-relaxed-constexpr",
        "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
        *[f"-Xcompiler={flag}" for flag in maps],
    ]
    cuda_flags = _apply_parallel_build(cuda_flags, torch.version.cuda)
    cpp_extension.load(
        name=NAME,
        sources=[str(HERE / "gdn_recover_verify.cu")],
        extra_include_paths=[str(CSRC)],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=[*flags, *maps],
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=verbose,
    )
    source = build_dir / f"{NAME}.so"
    # Match the source-build install path; tagged files outrank plain .so imports.
    destination = out / f"{NAME}.abi3.so"
    with tempfile.NamedTemporaryFile(dir=out, prefix=NAME, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    for suffix in EXTENSION_SUFFIXES:
        obsolete = out / (NAME + suffix)
        if obsolete != destination:
            obsolete.unlink(missing_ok=True)
    print(f"{destination} ({destination.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory for _gdn_recover_C.abi3.so")
    parser.add_argument("--build-dir", type=Path,
                        help="persistent build directory (default: temporary)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.build_dir is None:
        with tempfile.TemporaryDirectory(prefix="gdn_recover_") as directory:
            build(args.out.resolve(), Path(directory), args.verbose)
    else:
        build(args.out.resolve(), args.build_dir.resolve(), args.verbose)
    return 0


if __name__ == "__main__":
    sys.exit(main())

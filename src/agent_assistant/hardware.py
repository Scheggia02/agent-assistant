"""Select Whisper independently of Ollama and Pocket's CPU-only PyTorch."""

import os
import sys
import sysconfig
from pathlib import Path

import psutil

PHYSICAL_CORES = psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 1) // 2)
CPU_THREADS = min(8, PHYSICAL_CORES)
ROCM_LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "rocm.sh"
_DLL_HANDLES = []


def _windows_cuda_paths():
    # Keep directory handles alive for DLLs loaded on the first transcription.
    root = Path(sysconfig.get_path("platlib")) / "nvidia"
    bins = sorted(path for path in root.glob("*/bin") if path.is_dir())
    register = getattr(os, "add_dll_directory", None)
    if bins and register is not None:
        for directory in bins:
            _DLL_HANDLES.append(register(str(directory)))
        os.environ["PATH"] = os.pathsep.join([*map(str, bins), os.environ.get("PATH", "")])


def cuda_available() -> bool:
    try:
        import ctranslate2 as ct

        if not ct.get_cuda_device_count() or "float16" not in ct.get_supported_compute_types(
            "cuda"
        ):
            return False
        if sys.platform == "win32":
            from ctypes import WinDLL

            WinDLL("cublas64_12.dll")
        return True
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Whisper CUDA unavailable ({error}).")
        return False


def whisper_backend() -> str:
    # WHISPER_ROCM=1 is set by the Linux launcher after probing its isolated build.
    mode = os.getenv("WHISPER_ROCM", "auto")
    if mode == "0":
        return "CPU"
    if sys.platform == "linux" and mode == "1":
        return "ROCm"
    return "CUDA" if cuda_available() else "CPU"


def prepare_runtime(*args: str) -> None:
    """Run before importing faster-whisper or the audio engines."""
    if sys.platform == "win32":
        _windows_cuda_paths()
    elif (
        sys.platform == "linux"
        and os.getenv("WHISPER_ROCM", "auto") == "auto"
        and ROCM_LAUNCHER.is_file()
        and Path("/bin/bash").is_file()
        and not cuda_available()
    ):
        os.execv("/bin/bash", ["bash", str(ROCM_LAUNCHER), "auto", *args])

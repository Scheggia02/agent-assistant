import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import ctranslate2 as ct

from agent_assistant import hardware
from agent_assistant.__main__ import launch
from agent_assistant.interfaces.terminal import Terminal


class HardwareTests(unittest.TestCase):
    @patch.dict(os.environ, WHISPER_ROCM="auto")
    @patch.object(sys, "platform", "win32")
    @patch("os.execv")
    def test_windows_uses_cuda_without_bash(self, execv):
        with (
            patch.object(hardware, "_windows_cuda_paths") as setup,
            patch.object(ct, "get_cuda_device_count", return_value=1),
            patch.object(ct, "get_supported_compute_types", return_value={"float16"}),
            patch("ctypes.WinDLL", create=True) as load,
            patch("agent_assistant.application.OllamaClient"),
            patch("agent_assistant.application.AudioRecorder"),
            patch("agent_assistant.application.SpeechRecognizer") as recognizer,
            patch("agent_assistant.application.SpeechSynthesizer"),
            patch("agent_assistant.__main__.PREFERENCES_PATH", None),
            patch("agent_assistant.__main__.signal.SIGHUP", None, create=True),
        ):
            hardware.prepare_runtime()
            console = Mock()
            launch(console, Terminal())
            _ = console.call_args.args[0].speech_recognizer

        execv.assert_not_called()
        setup.assert_called_once()
        load.assert_called_once_with("cublas64_12.dll")
        options = recognizer.call_args.kwargs
        self.assertEqual(options["device"], "cuda")
        self.assertEqual(options["compute_type"], "float16")
        self.assertTrue(options["cpu_fallback"])

    @patch.dict(os.environ, WHISPER_ROCM="auto")
    @patch.object(ct, "get_cuda_device_count", return_value=1)
    def test_missing_fp16_or_driver_uses_cpu(self, count):
        with patch.object(ct, "get_supported_compute_types", return_value={"float32"}):
            self.assertEqual(hardware.whisper_backend(), "CPU")

        count.side_effect = RuntimeError("no driver")
        self.assertEqual(hardware.whisper_backend(), "CPU")

    @patch.dict(os.environ, WHISPER_ROCM="auto")
    @patch.object(sys, "platform", "win32")
    def test_windows_missing_cuda_library_falls_back(self):
        with (
            patch.object(ct, "get_cuda_device_count", return_value=1),
            patch.object(ct, "get_supported_compute_types", return_value={"float16"}),
            patch("ctypes.WinDLL", side_effect=OSError("missing cuBLAS"), create=True),
        ):
            self.assertEqual(hardware.whisper_backend(), "CPU")

    @patch.dict(os.environ, WHISPER_ROCM="0")
    @patch.object(hardware, "cuda_available")
    def test_force_cpu_skips_gpu_probe(self, probe):
        self.assertEqual(hardware.whisper_backend(), "CPU")
        probe.assert_not_called()

    @patch.object(sys, "platform", "linux")
    @patch.dict(os.environ, WHISPER_ROCM="auto")
    @patch("os.execv")
    @patch("pathlib.Path.is_file", return_value=True)
    def test_linux_rocm_launcher_only_without_cuda(self, exists, launch):
        with patch.object(hardware, "cuda_available", side_effect=[True, False]):
            hardware.prepare_runtime()
            launch.assert_not_called()
            hardware.prepare_runtime()
            launch.assert_called_once_with(
                "/bin/bash", ["bash", str(hardware.ROCM_LAUNCHER), "auto"]
            )

    def test_windows_registers_venv_dll_paths(self):
        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, PATH="original"),
            patch("sysconfig.get_path", return_value=root),
            patch("os.add_dll_directory", create=True) as register,
            patch.object(hardware, "_DLL_HANDLES", []),
        ):
            folder = Path(root) / "nvidia" / "cublas" / "bin"
            folder.mkdir(parents=True)
            hardware._windows_cuda_paths()
            register.assert_called_once_with(str(folder))
            self.assertEqual(os.environ["PATH"].split(os.pathsep), [str(folder), "original"])
            self.assertIn(register.return_value, hardware._DLL_HANDLES)

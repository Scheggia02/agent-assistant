import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from ollama import ChatResponse, ProcessResponse

from scripts import benchmark_gpu as gpu


class GPUComparisonTests(unittest.TestCase):
    def test_thermal_stop_saves_partial_report_and_ends_series(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(gpu, "Client") as client,
            patch.object(gpu, "Temperatures") as temperatures,
            patch.object(gpu, "run", side_effect=gpu.ThermalStop("CPU limit")) as run,
            patch.object(gpu.sys, "argv", ["benchmark_gpu.py", "--thermal"]),
            patch.object(gpu, "Path", return_value=Path(folder) / "report.json"),
        ):
            client.return_value.__enter__.return_value.ps.return_value.models = []
            temperatures.return_value.summary.return_value = {
                "samples": 1,
                "cpu": {"avg": 90, "peak": 90},
            }
            self.assertEqual(gpu.main(), 1)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[-1], 4)
            (row,) = json.loads((Path(folder) / "report.json").read_text())
            self.assertTrue(row["aborted"])
            self.assertEqual(row["temperatures_c"]["cpu"]["peak"], 90)

    def test_detects_fallback_and_missing_evidence(self):
        log = (
            "offloaded 33/33 layers to GPU\nflash_attn = disabled\nK (f16): 32 MiB, V (f16): 32 MiB"
        )
        self.assertFalse(gpu.inspect_run(log, False, "f16", -1)["issues"])
        self.assertEqual(len(gpu.inspect_run(log, True, "q8_0", 24)["issues"]), 3)
        self.assertEqual(len(gpu.inspect_run("", False, "f16", -1)["issues"]), 3)

    def test_hybrid_requires_exact_split(self):
        self.assertEqual([r[3] for r in gpu.HYBRID_RUNS], [-1, 30, 28, 24, 20])
        self.assertTrue(all(r[1:3] == (True, "q8_0") for r in gpu.HYBRID_RUNS))
        log = (
            "offloaded 24/33 layers to GPU\nflash_attn = "
            "enabled\nK (q8_0): 32 MiB, V (q8_0): 32 MiB"
        )
        self.assertEqual(
            gpu.inspect_run(log, True, "q8_0", 28)["issues"],
            ["unexpected layer placement"],
        )

    def test_compare_same_prompts_and_report_memory(self):
        for label, flash, cache, layers in gpu.RUNS + gpu.HYBRID_RUNS:
            with (
                self.subTest(label=label),
                tempfile.TemporaryFile() as log,
                patch.object(gpu, "server") as server,
            ):
                client = Mock()
                server.return_value.__enter__.return_value = client, log
                log.write(
                    (
                        f"offloaded {33 if layers == -1 else layers}/33 layers to GPU\n"
                        f"flash_attn = {'enabled' if flash else 'disabled'}\n"
                        f"K ({cache}): 32 MiB, V ({cache}): 32 MiB"
                    ).encode()
                )
                log.flush()
                client.ps.return_value = ProcessResponse(
                    models=[{"size": 500 * 2**20, "size_vram": 400 * 2**20}]
                )
                reply = ChatResponse(
                    message={"role": "assistant", "content": "Hi. Done."},
                    eval_count=10,
                    eval_duration=500_000_000,
                )
                client.chat.side_effect = [reply, *([reply] for _ in gpu.PROMPTS)]
                result = gpu.run(label, flash, cache, layers, False, Mock(), 4)
                self.assertEqual(result["tokens_s"], 20)
                self.assertEqual(result["model_mib"], 500)
                self.assertEqual(result["gpu_mib"], 400)
                self.assertFalse(result["actual"]["issues"])
                self.assertEqual([r["prompt"] for r in result["results"]], gpu.PROMPTS)
                for call in client.chat.call_args_list:
                    self.assertEqual(call.kwargs["options"]["num_gpu"], layers)
                    self.assertEqual(call.kwargs["options"]["num_ctx"], 4096)
                    self.assertFalse(call.kwargs["think"])

    @patch.object(gpu, "Client")
    @patch.object(gpu.subprocess, "Popen")
    @patch.object(gpu.socket, "socket")
    def test_cleanup_on_interrupt(self, socket, popen, client):
        socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 12345)
        process = popen.return_value
        process.poll.return_value = None
        client.return_value.__enter__.return_value.list.return_value.models = [
            Mock(model=gpu.MODEL)
        ]
        with (
            self.assertRaises(KeyboardInterrupt),
            gpu.server(True, "q8_0", True, MagicMock()),
        ):
            raise KeyboardInterrupt
        process.terminate.assert_called_once()
        process.wait.assert_called_once()
        command = popen.call_args.args[0]
        self.assertEqual(command[:4], ["sudo", "-H", "-u", "ollama"])
        self.assertIn("OLLAMA_KV_CACHE_TYPE=q8_0", command)
        self.assertIn("OLLAMA_FLASH_ATTENTION=1", command)

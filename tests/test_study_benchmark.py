import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from ollama import ChatResponse, ListResponse

from scripts import benchmark_models as bench
from scripts import benchmark_study as study


class StudyTests(unittest.TestCase):
    def test_scoring(self):
        cases = list(study.cases())
        counts = Counter(category for category, _, key in cases if key is not None)
        self.assertEqual(len(counts), 7)
        self.assertEqual(set(counts.values()), {10})
        self.assertEqual(len({prompt for _, prompt, _ in cases}), 73)
        self.assertTrue(study.correct("calculus", "1.333333", "4/3"))
        self.assertTrue(study.correct("statistics", "3/10", 0.3))
        self.assertFalse(study.correct("instructions", "42", "00042"))
        self.assertFalse(study.correct("architecture", "49", 139))
        self.assertFalse(study.correct("calculus", "1/0", 3))

    def test_tool_call_requires_exact_arguments(self):
        client = Mock()
        case = next(c for c in study.cases() if c[0] == "tools")
        for minutes in (25, 30):
            call = {
                "function": {"name": "start_timer", "arguments": {"minutes": minutes}}
            }
            client.chat.return_value = ChatResponse(
                message={"role": "assistant", "tool_calls": [call]}
            )
            self.assertEqual(
                study.evaluate(client, "test", {}, case)["passed"], minutes == 25
            )

    def test_light_comparison(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        heavy = folder / "qwen-study.json"
        heavy.write_text("existing checkpoint")
        self.enterContext(patch.object(study, "REPORT", heavy))
        self.enterContext(
            patch("sys.argv", ["benchmark_models.py", "--qwen", "study-light"])
        )
        monitor = self.enterContext(patch.object(study, "StudyMonitor"))
        output = self.enterContext(patch("builtins.print"))
        client = self.enterContext(patch.object(bench, "Client")).return_value
        client.list.return_value = ListResponse(
            models=[
                {"model": bench.QWEN_9B, "details": {"quantization_level": "Q4_K_M"}},
                {"model": bench.QWEN_Q6, "details": {"quantization_level": "Q6_K"}},
            ]
        )
        client.chat.return_value = ChatResponse(
            message={"role": "assistant", "content": "12"}
        )
        self.assertEqual(bench.main(), 0)
        monitor.assert_called_once_with(light=True)
        rows = json.loads((folder / "qwen-study-light.json").read_text())["results"]
        self.assertEqual(heavy.read_text(), "existing checkpoint")
        self.assertEqual(len(rows), 76)
        self.assertEqual(
            [r["prompt"] for r in rows[:38]], [r["prompt"] for r in rows[38:]]
        )
        self.assertEqual(
            Counter(r["category"] for r in rows[:38]),
            dict.fromkeys([*study.QUESTIONS, "tools"], 5) | {"conversation": 3},
        )
        self.assertEqual(bench.main(), 0)
        self.assertEqual(client.chat.call_count, 76)
        output.assert_any_call(
            "Correct on the same trials: Q6 only 0 | Q4 only 0 | Q6 net +0"
        )

    def test_resume_and_reverse_order(self):
        folder = self.enterContext(TemporaryDirectory())
        report = Path(folder) / "qwen-study.json"
        self.enterContext(patch.object(study, "REPORT", report))
        monitor = self.enterContext(patch.object(study, "StudyMonitor")).return_value
        monitor.before_question.side_effect = [None, study.ThermalStop("hot")]
        self.enterContext(
            patch("sys.argv", ["benchmark_models.py", "--qwen", "study-heavy"])
        )
        self.enterContext(patch("builtins.print"))
        client = self.enterContext(patch.object(bench, "Client")).return_value
        client.list.return_value = ListResponse(
            models=[
                {"model": bench.QWEN_9B, "details": {"quantization_level": "Q4_K_M"}},
                {"model": bench.QWEN_Q6, "details": {"quantization_level": "Q6_K"}},
            ]
        )
        client.chat.return_value = ChatResponse(
            message={"role": "assistant", "content": "12"}
        )
        self.assertEqual(bench.main(), 1)
        (Path(folder) / "qwen-study-heavy.json").rename(
            report
        )  # Simulate an older checkpoint.
        self.assertEqual(len(json.loads(report.read_text())["results"]), 1)
        client.generate.assert_called_once_with(model=bench.QWEN_9B, keep_alive=0)
        self.assertEqual(
            monitor.before_question.call_args_list, [call(rest=False), call(rest=True)]
        )
        monitor.before_question.side_effect = None
        self.assertEqual(bench.main(), 0)
        rows = json.loads(report.read_text())["results"]
        self.assertEqual(len(rows), 292)
        self.assertEqual(len({(r["model"], r["seed"], r["prompt"]) for r in rows}), 292)
        self.assertEqual(
            [r["model"] for r in rows[::73]],
            [bench.QWEN_9B, bench.QWEN_Q6, bench.QWEN_Q6, bench.QWEN_9B],
        )
        self.assertEqual(client.chat.call_count, 292)

    def test_custom_models_and_thinking_resume_separately(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(study, "REPORT", folder / "qwen-study.json"))
        self.enterContext(patch.object(study, "StudyMonitor"))
        self.enterContext(patch("builtins.print"))
        client = self.enterContext(patch.object(bench, "Client")).return_value
        dynamic = "hf.co/unsloth/Qwen3.5-9B-GGUF:UD-Q6_K_XL"
        tags = [bench.QWEN_9B, dynamic, "gemma4:12b-it-qat"]
        client.list.return_value = ListResponse(models=[{"model": tag} for tag in tags])
        reply = ChatResponse(
            message={"role": "assistant", "content": "12", "thinking": "ignored"}
        )
        client.chat.side_effect = [reply, ConnectionError("interrupted")]
        command = ["benchmark_models.py", "--study", "light", "--models", tags[0]]
        with patch("sys.argv", command + ["--think"]):
            self.assertEqual(bench.main(), 1)
            client.chat.side_effect = None
            client.chat.return_value = reply
            self.assertEqual(bench.main(), 0)
            self.assertEqual(bench.main(), 0)
        self.assertEqual(client.chat.call_count, 39)
        for c in client.chat.call_args_list:
            self.assertTrue(c.kwargs["think"])
            self.assertEqual(c.kwargs["options"]["num_predict"], 2048)
            self.assertEqual(c.kwargs["options"]["num_ctx"], 8192)
        with patch("sys.argv", command):
            self.assertEqual(bench.main(), 0)
        self.assertFalse(client.chat.call_args.kwargs["think"])
        with patch("sys.argv", command + [dynamic.lower(), tags[2]]):
            self.assertEqual(bench.main(), 0)
        self.assertEqual(client.chat.call_count, 39 + 38 + 114)
        self.assertEqual(len(list(folder.glob("*.json"))), 3)
        self.assertEqual(
            [c.kwargs["model"] for c in client.chat.call_args_list[-114::38]], tags
        )

    def test_uncapped_study(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(study, "REPORT", folder / "qwen-study.json"))
        self.enterContext(patch.object(study, "StudyMonitor"))
        self.enterContext(
            patch.object(study, "cases", return_value=[("calculus", "test", 12)])
        )
        output = self.enterContext(patch("builtins.print"))
        client = self.enterContext(patch.object(bench, "Client")).return_value
        client.list.return_value = ListResponse(models=[{"model": "test:latest"}])
        command = ["benchmark_models.py", "--study", "light", "--models", "test"]
        client.chat.return_value = ChatResponse(
            message={"role": "assistant", "content": "12"}
        )
        with patch("sys.argv", command):
            self.assertEqual(bench.main(), 0)

        def reply():
            yield ChatResponse(
                message={"role": "assistant", "content": "Explanation.\n"}
            )
            yield ChatResponse(
                message={"role": "assistant", "content": "12"},
                done=True,
                eval_count=220,
            )

        client.chat.return_value = reply()
        with patch("sys.argv", command + ["--uncapped"]):
            self.assertEqual(bench.main(), 0)
            self.assertEqual(bench.main(), 0)
        self.assertEqual(client.chat.call_count, 2)
        self.assertTrue(client.chat.call_args.kwargs["stream"])
        self.assertEqual(client.chat.call_args.kwargs["options"]["num_predict"], -1)
        self.assertEqual(len(list(folder.glob("*.json"))), 2)
        row = json.loads(next(folder.glob("*uncapped*.json")).read_text())["results"][0]
        self.assertEqual(row["tokens"], 220)
        self.assertFalse(row["passed"])
        self.assertFalse(row["truncated"])
        output.assert_any_call(
            "Correct numeric final lines (explanations allowed): 1/1"
        )

    def test_thermal_stop_closes_stream(self):
        monitor = Mock()
        monitor.check.side_effect = study.ThermalStop("hot")
        stream = (chunk for chunk in [None])
        with self.assertRaises(study.ThermalStop):
            study.collect_reply(stream, monitor)
        self.assertIsNone(stream.gi_frame)

    def test_unsupported_tools_count_as_failed(self):
        client = Mock()
        client.chat.side_effect = study.ResponseError("model does not support tools")
        case = next(c for c in study.cases() if c[0] == "tools")
        self.assertFalse(study.evaluate(client, "test", {}, case)["passed"])
        client.chat.side_effect = study.ResponseError("server failed")
        with self.assertRaises(study.ResponseError):
            study.evaluate(client, "test", {}, case)

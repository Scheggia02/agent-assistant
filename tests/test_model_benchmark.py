import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ollama import ChatResponse, ListResponse

from scripts import benchmark_models as bench
from scripts.benchmark_models import CASES, MODELS, benchmark, timer_check


class BenchmarkTests(unittest.TestCase):
    def test_identical_vanilla_prompts_and_scoring(self):
        prompts = []
        for model in MODELS:
            client = Mock()
            replies = [ChatResponse(message={"role": "assistant", "content": "OK"})]
            for _, _, answer in CASES:
                replies.append(
                    iter(
                        [
                            ChatResponse(
                                message={
                                    "role": "assistant",
                                    "content": answer or "First. Second.",
                                },
                                eval_count=10,
                                eval_duration=500_000_000,
                            )
                        ]
                    )
                )
            replies.append(
                ChatResponse(
                    message={
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "start_timer",
                                    "arguments": {"minutes": 25},
                                }
                            }
                        ],
                    }
                )
            )
            client.chat.side_effect = replies
            result = benchmark(client, model)
            self.assertEqual(result["passed"], 5)
            self.assertEqual(result["tokens_s"], 20)
            requests = [call.kwargs for call in client.chat.call_args_list]
            for request in requests:
                self.assertEqual(request.pop("model"), model)
                self.assertFalse(request["think"])
                self.assertNotIn("system", [m["role"] for m in request["messages"]])
            prompts.append(requests)
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[1], prompts[2])

    def test_qwen_comparison_uses_matching_options_and_unloads_each_model(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(bench, "REPORT", Path(folder) / "report.json"),
            patch.object(bench, "Client") as factory,
            patch("sys.argv", ["benchmark_models.py", "--qwen", "think"]),
            patch("builtins.print"),
        ):
            client = factory.return_value
            client.list.return_value = ListResponse(
                models=[
                    {
                        "model": bench.QWEN_9B,
                        "details": {"quantization_level": "Q4_K_M"},
                    },
                    {
                        "model": bench.QWEN_Q6.lower(),
                        "details": {"quantization_level": "Q6_K"},
                    },
                ]
            )
            reply = ChatResponse(message={"role": "assistant", "content": "OK"})
            client.chat.side_effect = lambda **kw: (
                iter([reply]) if kw.get("stream") else reply
            )
            self.assertEqual(bench.main(), 0)
            self.assertTrue((Path(folder) / "qwen-think.json").exists())
            calls = [c.kwargs for c in client.chat.call_args_list]
            self.assertTrue(
                all(c["think"] and c["options"]["num_ctx"] == 8192 for c in calls)
            )
            self.assertTrue(all(c["options"] == calls[0]["options"] for c in calls))
            self.assertEqual(
                [c.kwargs for c in client.generate.call_args_list],
                [
                    {"model": bench.QWEN_9B, "keep_alive": 0},
                    {"model": bench.QWEN_Q6.lower(), "keep_alive": 0},
                ],
            )

    def test_qwen_rejects_wrong_quantization_before_loading(self):
        with (
            patch.object(bench, "Client") as factory,
            patch("sys.argv", ["benchmark_models.py", "--qwen", "chat"]),
            patch("builtins.print") as output,
        ):
            client = factory.return_value
            client.list.return_value = ListResponse(
                models=[
                    {
                        "model": bench.QWEN_Q4,
                        "details": {"quantization_level": "Q4_K_M"},
                    },
                    {"model": bench.QWEN_Q6, "details": {"quantization_level": "Q8_0"}},
                ]
            )
            self.assertEqual(bench.main(), 1)
            output.assert_called_once_with(f"{bench.QWEN_Q6}: expected Q6_K, got Q8_0.")
            client.chat.assert_not_called()

    def test_claiming_an_action_does_not_count_as_calling_a_tool(self):
        client = Mock()
        client.chat.return_value = ChatResponse(
            message={"role": "assistant", "content": "Timer started."}
        )
        self.assertFalse(timer_check(client, "test")["passed"])

import unittest
from unittest.mock import Mock

from ollama import ChatResponse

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

    def test_claiming_an_action_does_not_count_as_calling_a_tool(self):
        client = Mock()
        client.chat.return_value = ChatResponse(
            message={"role": "assistant", "content": "Timer started."}
        )
        self.assertFalse(timer_check(client, "test")["passed"])

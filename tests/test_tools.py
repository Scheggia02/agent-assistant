import unittest
from threading import Event
from unittest.mock import patch

from ollama import ChatResponse

from agent_assistant.llm import ReplyInterrupted
from agent_assistant.llm.conversation import Conversation, UserQueryData
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.tools import execute
from agent_assistant.tools.calculator import calculate


def tool_chunk(name, **kwargs):
    call = {"function": {"name": name, "arguments": kwargs}}
    return ChatResponse(message={"role": "assistant", "tool_calls": [call]})


class CalculatorTests(unittest.TestCase):
    def test_exact_arithmetic(self):
        for expression, expected in {
            "2 + 3 * 4": "14",
            "2^3^2": "512",
            "-2^2": "-4",
            "(15 + 5) ÷ 4": "5",
            "0.1 + 0.2": "0.3",
            "3 × 2**-1": "1.5",
            "17 % 5": "2",
            "1/3*3": "1",
            "−3 + .5": "-2.5",
        }.items():
            self.assertEqual(calculate(expression), f"{expression} = {expected}")
        self.assertIn("≈", calculate("1/3"))

    def test_invalid_or_expensive(self):
        for expression in (
            "",
            "(",
            "1/0",
            "0^-1",
            "9^0.5",
            "2^101",
            "1e90",
            "1//2",
            "2 # comment",
            "1;2",
            "True",
            "print(2)",
            "2(3)",
            "9" * 257,
            "-" * 40 + "2",
            "(100^100)^100",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate(expression)

    def test_tool_allowlist(self):
        for name, args in [
            ("local_time", {"zone": "UTC"}),
            ("calculate", {"expression": True}),
            ("calculate", {"expression": "1", "foo": "bar"}),
            ("shell", {}),
        ]:
            with self.assertRaises(ValueError):
                execute(name, args)


class ToolFlowTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(
            patch("agent_assistant.llm.ollama_client.Client")
        ).return_value
        self.client.show.return_value.capabilities = ["completion", "tools", "thinking"]
        self.llm = OllamaClient("local")
        self.chat = Conversation(self.llm, "system")

    def test_calculation_from_native_stream(self):
        chunks = []
        self.client.chat.return_value = iter(
            [
                ChatResponse(message={"role": "assistant", "thinking": "hidden"}),
                tool_chunk("calculate", expression="3*7"),
                ChatResponse(message={"role": "assistant"}, done=True),
            ]
        )
        result = self.chat.ask(UserQueryData("Three times seven?", chunks.append))
        self.assertEqual(result, "3*7 = 21")
        self.assertEqual(chunks, [result])
        self.assertEqual([m["content"] for m in self.chat.history], ["Three times seven?", result])
        self.client.chat.assert_called_once()
        schemas = self.client.chat.call_args.kwargs["tools"]
        self.assertEqual([s.function.name for s in schemas], ["calculate", "local_time"])

    def test_unknown_tool_fails_closed(self):
        self.client.chat.return_value = tool_chunk("run_shell", command="anything")
        self.assertIn("Unknown tool", self.chat.ask(UserQueryData("test")))

    def test_direct_without_model(self):
        self.llm.set_model("")
        self.assertEqual(self.chat.ask(UserQueryData("/calc 8/2")), "8/2 = 4")
        with patch("agent_assistant.tools.datetime") as clock:
            clock.now.return_value.astimezone.return_value.strftime.return_value = "Monday at 09:00"
            self.assertEqual(self.chat.ask(UserQueryData("/time")), "Monday at 09:00")
        self.client.chat.assert_not_called()

    def test_thinking_preference_survives_switch(self):
        self.llm.set_thinking_enabled(True)
        self.client.show.return_value.capabilities = ["completion"]
        self.llm.set_model("simple")
        self.assertFalse(self.llm.thinking_enabled)
        self.client.chat.return_value = ChatResponse(message={"role": "assistant", "content": "Hi"})
        self.chat.ask(UserQueryData("Hello"))
        self.assertIsNone(self.client.chat.call_args.kwargs["think"])
        self.assertIsNone(self.client.chat.call_args.kwargs["tools"])
        self.client.show.return_value.capabilities = ["completion", "thinking"]
        self.llm.set_model("local")
        self.assertTrue(self.llm.thinking_enabled)
        self.assertEqual(self.client.show.call_count, 3)

    def test_failed_switch_does_not_unload(self):
        self.client.show.return_value.capabilities = ["embedding"]
        with patch.object(self.llm, "_unload") as unload:
            for name in ("embed", "remote:cloud", "remote-cloud:latest"):
                with self.assertRaises(ValueError):
                    self.llm.set_model(name)
            unload.assert_not_called()
        self.assertEqual(self.llm.model, "local")
        self.assertTrue(self.llm.supports_tools)

    def test_cancel_during_thinking_closes_stream(self):
        stop, closed = Event(), Event()

        def chunks():
            try:
                stop.set()
                yield ChatResponse(message={"role": "assistant", "thinking": "hidden"})
                self.fail("continued after cancellation")
            finally:
                closed.set()

        self.client.chat.return_value = chunks()
        with self.assertRaises(ReplyInterrupted):
            self.chat.ask(UserQueryData("Question", self.fail, stop))
        self.assertTrue(closed.is_set())
        self.assertEqual(self.chat.history, [])

    def test_cancel_before_request_and_before_dispatch(self):
        stop = Event()
        stop.set()
        with self.assertRaises(ReplyInterrupted):
            self.chat.ask(UserQueryData("Question", stop=stop))
        self.client.chat.assert_not_called()
        stop.clear()

        def cancelled(query):
            stop.set()
            return tool_chunk("local_time").message

        with (
            patch.object(self.llm, "chat", cancelled),
            patch("agent_assistant.llm.conversation.execute") as run,
            self.assertRaises(ReplyInterrupted),
        ):
            self.chat.ask(UserQueryData("Time?", stop=stop))
        run.assert_not_called()
        self.assertEqual(self.chat.history, [])

import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from ollama import ChatResponse, Message

from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.tools import TOOLS_SCHEMA, execute_tool
from agent_assistant.tools.time_tool import clock_answer
from scripts.benchmark_tools import CASES, evaluate


def request(name, **args):
    return Message(role="assistant", tool_calls=[{"function": {"name": name, "arguments": args}}])


def tool_reply(name, **args):
    message = request(name, **args)
    return {"tool_calls": message.tool_calls, "assistant_message": message.model_dump()}


class ToolFlowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("agent_assistant.tools.file_operations_tool.WORKSPACE", self.root))
        self.llm = Mock(model="test", thinking_enabled=False)
        self.output = Mock()
        self.chat = Conversation(self.llm, "system", output=self.output)

    def test_clock_only_routes_standalone_questions(self):
        self.assertIn("Today", self.chat.ask("What's today’s date?"))
        self.assertIn(":", self.chat.ask("Can you tell me what time it is right now?"))
        self.llm.chat.assert_not_called()
        for question in (
            "What time is it in Tokyo?",
            "What time is it and read notes.txt",
            "Explain time zones",
            "What day is it tomorrow?",
        ):
            self.assertIsNone(clock_answer(question))

    def test_streamed_tool_messages_stay_in_turn(self):
        client = self.enterContext(patch("agent_assistant.llm.ollama_client.Client")).return_value
        client.show.return_value.capabilities = ["completion", "tools"]
        chat = Conversation(OllamaClient("test"), "system")
        client.chat.side_effect = [
            iter([ChatResponse(message=request("create_file", path="test.txt"))]),
            iter([ChatResponse(message={"role": "assistant", "content": "Done."})]),
        ]
        self.assertEqual(chat.ask("Make test.txt", on_text=lambda _: None), "Done.")
        self.assertEqual((self.root / "test.txt").read_text(), "")
        self.assertEqual(client.chat.call_args.kwargs["tools"], TOOLS_SCHEMA)
        self.assertEqual(client.chat.call_args.kwargs["messages"][-1]["role"], "tool")
        self.assertEqual([m["content"] for m in chat.history], ["Make test.txt", "Done."])

    def test_protected_actions_require_exact_typed_approval(self):
        path = self.root / "a.txt"
        path.write_text("before")
        for name, args in (
            ("write_file", dict(path="a.txt", content="after")),
            ("move_file", dict(source="a.txt", destination="b.txt")),
            ("delete_file", dict(path="b.txt")),
        ):
            with self.assertRaises(PermissionError):
                execute_tool(name, {**args, "confirmed": True})
            self.llm.chat.return_value = tool_reply(name, **args)
            before = {p.name: p.read_text() for p in self.root.iterdir()}
            self.chat.ask("please do it")
            self.assertEqual(before, {p.name: p.read_text() for p in self.root.iterdir()})
            command = self.output.confirmation.call_args.args[0]
            self.assertIn("Successfully", self.chat.ask(command, typed=True))
            self.assertIn("No action", self.chat.ask(command, typed=True))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_terminal_shows_code_but_only_streams_the_question(self):
        path = self.root / "notes.txt"
        path.write_text("before")
        chat = Conversation(self.llm, "system", output=Terminal())
        self.llm.chat.return_value = tool_reply("write_file", path=path.name, content="private")
        spoken = []
        with patch("sys.stdout", new_callable=StringIO) as screen:
            chat.ask("replace notes", on_text=spoken.append)
            command = chat.pending_user_command
            self.assertIn(command, screen.getvalue())
            self.assertIn("private", screen.getvalue())
            self.assertNotIn(command, "".join(spoken))
            self.assertNotIn("private", "".join(spoken))
            chat.ask(command, typed=True)
            self.assertIn("Write file", screen.getvalue())
        self.assertNotIn(command, str(chat.history))
        self.assertEqual(path.read_text(), "private")

    def test_expired_or_spoken_approval_cannot_delete(self):
        path = self.root / "a.txt"
        path.touch()
        self.llm.chat.return_value = tool_reply("delete_file", path="a.txt")
        for other in ("/cancel", "/confirm wrong", "time", "reset", "voice"):
            self.chat.ask("delete it")
            command = self.output.confirmation.call_args.args[0]
            if other == "reset":
                self.chat.reset()
            elif other == "voice":
                self.chat.ask(command, typed=False)
            else:
                self.chat.ask(other, typed=True)
            self.chat.ask(command, typed=True)
            self.assertTrue(path.exists())

    def test_benchmark_scores_without_executing_tools(self):
        self.llm.chat.side_effect = [
            tool_reply(name) if name and not clock_answer(question) else {"tool_calls": []}
            for question, name in CASES
        ]
        with patch("builtins.print"), patch("agent_assistant.tools.execute_tool") as execute:
            self.assertEqual(evaluate(self.llm), (len(CASES) - 3, len(CASES)))
            execute.assert_not_called()

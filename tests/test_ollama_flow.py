import os
import signal
import unittest
from io import StringIO
from runpy import run_path
from threading import Event
from unittest.mock import patch

from httpx import ReadTimeout
from ollama import ChatResponse, ListResponse, ResponseError

from agent_assistant import config
from agent_assistant.__main__ import launch
from agent_assistant.application import Application
from agent_assistant.interfaces.cli import run_console
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm import ReplyInterrupted
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient


class OllamaFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("agent_assistant.__main__.PREFERENCES_PATH", None))
        self.enterContext(patch("agent_assistant.application.AudioRecorder"))
        self.client = self.enterContext(patch("agent_assistant.llm.ollama_client.Client"))
        self.client.return_value.show.return_value.capabilities = ["completion", "thinking"]
        self.llm = OllamaClient("test-model")
        self.chat = self.llm.client.chat
        self.conversation = Conversation(self.llm, "Be concise.")

    def test_thinking_preference_survives_switch(self):
        self.llm.set_thinking_enabled(True)
        self.client.return_value.show.return_value.capabilities = ["completion"]
        self.llm.set_model("simple")
        self.assertFalse(self.llm.thinking_enabled)
        self.chat.return_value = ChatResponse(message={"role": "assistant", "content": "Hi"})
        self.conversation.ask("Hello")
        self.assertIsNone(self.chat.call_args.kwargs["think"])
        self.client.return_value.show.return_value.capabilities = ["completion", "thinking"]
        self.llm.set_model("local")
        self.assertTrue(self.llm.thinking_enabled)
        self.assertEqual(self.client.return_value.show.call_count, 3)

    def test_failed_switch_does_not_unload(self):
        self.client.return_value.show.return_value.capabilities = ["embedding"]
        with patch.object(self.llm, "_unload") as unload:
            for name in ("embed", "remote:cloud", "remote-cloud:latest"):
                with self.assertRaises(ValueError):
                    self.llm.set_model(name)

            unload.assert_not_called()

        self.assertEqual(self.llm.model, "test-model")

    def test_cancel_during_thinking_closes_stream(self):
        stop, closed = Event(), Event()

        def chunks():
            try:
                stop.set()
                yield ChatResponse(message={"role": "assistant", "thinking": "hidden"})
                self.fail("continued after cancellation")
            finally:
                closed.set()

        self.chat.return_value = chunks()
        with self.assertRaises(ReplyInterrupted):
            self.conversation.ask("Question", on_text=self.fail, stop=stop)

        self.assertTrue(closed.is_set())
        self.assertEqual(self.conversation.history, [])

    def test_cancel_before_request(self):
        stop = Event()
        stop.set()
        with self.assertRaises(ReplyInterrupted):
            self.conversation.ask("Question", stop=stop)

        self.chat.assert_not_called()

    def test_host_default_and_override(self):
        with patch.dict(os.environ, clear=True):
            defaults = run_path(config.__file__)
            self.assertEqual(defaults["OLLAMA_HOST"], "http://127.0.0.1:11434")
            self.assertTrue(defaults["DEFAULT_MODEL"].strip())
            os.environ["OLLAMA_HOST"] = "http://localhost:12345"
            custom = run_path(config.__file__)
            self.assertEqual(custom["OLLAMA_HOST"], "http://localhost:12345")

    def test_shared_rules_with_only_the_selected_style(self):
        for key, persona in config.PERSONAS.items():
            prompt = config.system_prompt(key)
            self.assertEqual(prompt.count(config.SHARED_PROMPT), 1)
            self.assertEqual(prompt.count(persona.style), 1)
            for other in config.PERSONAS.values():
                if other != persona:
                    self.assertNotIn(other.style, prompt)

    def run_commands(self, *commands):
        app = Application()
        self.addCleanup(app.stop)
        app.conversation = self.conversation
        with (
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            session.return_value.prompt.side_effect = [*commands, "/q"]
            run_console(app)

        return output.getvalue()

    def test_stalled_stream_returns_to_prompt_without_saving_partial_text(self):
        def stalled():
            yield ChatResponse(message={"role": "assistant", "content": "Partial"})
            raise ReadTimeout("stalled")

        self.client.assert_called_once_with(
            host=self.llm.host, timeout=config.OLLAMA_TIMEOUT_SECONDS
        )
        reply = ChatResponse(message={"role": "assistant", "content": "OK"})
        self.chat.side_effect = [stalled(), iter([reply])]
        output = self.run_commands("Hello", "Retry")
        self.assertIn("No data from test-model", output)
        self.assertIn("/model", output)
        self.assertEqual([m["content"] for m in self.conversation.history], ["Retry", "OK"])

    def test_switch_model_keeps_chat_and_unloads_previous_model(self):
        self.llm.client.list.return_value = ListResponse(
            models=[
                {"model": "test-model:latest"},
                {"model": "bonsai-2:latest"},
            ]
        )
        reply = ChatResponse(message={"role": "assistant", "content": "OK"})
        self.chat.side_effect = [iter([reply]), iter([reply])]
        output = self.run_commands(
            "Hello",
            "/model",
            "/think on",
            "/model bonsai-2",
            "Next",
            "/model bonsai-2:latest",
            "/help",
        )
        self.assertIn("*/model test-model:latest", output)
        self.assertIn("Ollama model: bonsai-2:latest Host:", output)
        request = self.chat.call_args.kwargs
        self.assertEqual(request["model"], "bonsai-2:latest")
        self.assertEqual(request["options"], config.model_options("bonsai-2"))
        self.assertTrue(request["think"])
        self.assertTrue(request["messages"][0]["content"].startswith("Be concise.\n\nCurrent date"))
        self.assertEqual([m["content"] for m in request["messages"][1:]], ["Hello", "OK", "Next"])
        self.client.return_value.__enter__.return_value.generate.assert_called_once_with(
            model="test-model", keep_alive=0, stream=False
        )

    def test_unavailable_model_keeps_current_selection(self):
        self.llm.client.list.side_effect = [
            ListResponse(models=[{"model": "test-model:latest"}]),
            ConnectionError("Offline"),
            ListResponse(models=[]),
        ]
        output = self.run_commands("/model unknown", "/model another", "/model")
        self.assertIn("Keeping test-model", output)
        self.assertIn("Offline", output)
        self.assertIn("No models installed", output)
        self.assertEqual(self.llm.model, "test-model")
        self.chat.assert_not_called()

    def test_embedding_model_is_not_selected_and_manual_choice_recovers(self):
        self.llm.client.list.return_value = ListResponse(models=[{"model": "embed"}])
        self.llm.client.show.return_value.capabilities = ["embedding"]
        app = Application()
        self.addCleanup(app.stop)
        self.llm.set_model("")
        app.conversation = self.conversation
        app._select_startup_model()
        with self.assertRaisesRegex(ValueError, "/model"):
            self.llm.chat(messages=[])

        self.chat.assert_not_called()
        self.llm.client.list.return_value = ListResponse(models=[{"model": "chat:latest"}])
        self.llm.client.show.return_value.capabilities = ["completion", "thinking"]
        self.run_commands("/model chat")
        self.assertEqual(self.llm.model, "chat:latest")

    def test_model_options(self):
        for model, overrides in config.MODEL_OVERRIDES.items():
            with self.subTest(model=model):
                self.assertEqual(config.model_options(model), config.OLLAMA_OPTIONS | overrides)

        self.assertEqual(config.model_options("unlisted"), config.OLLAMA_OPTIONS)
        self.assertEqual(config.model_options("bonsai-2"), config.model_options("bonsai-2:latest"))

    def test_qwen_chat_and_thinking_profiles(self):
        self.chat.return_value = ChatResponse(message={"role": "assistant", "content": "OK"})
        for tag in (config.QWEN_4B, config.QWEN_9B, config.QWEN_Q4, config.QWEN_Q6):
            self.llm.model = tag
            for thinking, temp, top_p in [(False, 0.7, 0.8), (True, 1.0, 0.95)]:
                self.llm.set_thinking_enabled(thinking)
                self.llm.chat([])
                request = self.chat.call_args.kwargs
                self.assertEqual(request["think"], thinking)
                self.assertEqual(
                    request["options"],
                    {
                        **config.OLLAMA_OPTIONS,
                        "num_ctx": 8192,
                        "temperature": temp,
                        "top_p": top_p,
                        "top_k": 20,
                        "min_p": 0.0,
                        "presence_penalty": 1.5,
                        "repeat_penalty": 1.0,
                    },
                )

    def test_qwen_history_uses_the_active_context(self):
        self.llm.model = config.QWEN_Q6
        self.chat.return_value = ChatResponse(message={"role": "assistant", "content": "OK"})
        for thinking in (False, True):
            chat = Conversation(self.llm, "system")
            self.llm.set_thinking_enabled(thinking)
            chat.ask("word " * 7000)
            chat.ask("next")
            self.assertEqual(len(self.chat.call_args.kwargs["messages"]), 2)

    def test_streaming_and_thinking_options(self):
        self.llm.model = "gemma4:e4b"
        reply = ChatResponse(message={"role": "assistant", "content": "OK"})
        chunks = []
        self.chat.return_value = iter([reply])
        self.llm.chat([], on_text=chunks.append)
        self.assertEqual(chunks, ["OK"])
        self.assertFalse(self.chat.call_args.kwargs["think"])
        self.assertTrue(self.chat.call_args.kwargs["stream"])

        self.llm.set_thinking_enabled(True)
        self.chat.return_value = reply
        self.assertEqual(
            self.llm.chat([]),
            {
                "content": "OK",
                "thinking": "",
                "tool_calls": [],
                "assistant_message": {"role": "assistant", "content": "OK"},
            },
        )
        self.chat.assert_called_with(
            model=self.llm.model,
            messages=[],
            tools=None,
            think=True,
            stream=False,
            options=config.model_options(self.llm.model),
            keep_alive=config.OLLAMA_KEEP_ALIVE_TIME,
        )

    def test_failed_turn_preserves_error_and_prior_history_on_retry(self):
        error = ResponseError("Model missing", 404)
        self.chat.side_effect = [
            ChatResponse(message={"role": "assistant", "content": " First answer "}),
            error,
            ChatResponse(message={"role": "assistant", "content": "Second answer"}),
        ]
        self.assertEqual(self.conversation.ask("First"), "First answer")
        history = self.conversation.history.copy()
        with self.assertRaises(ResponseError) as caught:
            self.conversation.ask("Failed")

        self.assertIs(caught.exception, error)
        self.assertEqual(self.conversation.history, history)
        self.assertEqual(self.conversation.ask("Retry"), "Second answer")
        messages = self.chat.call_args.kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(messages[0]["content"].startswith("Be concise.\n\nCurrent date"))
        self.assertEqual(
            messages[1:],
            [
                *history,
                {"role": "user", "content": "Retry"},
            ],
        )

    def test_close_only_unloads_a_used_model_once(self):
        unload = self.client.return_value.__enter__.return_value.generate
        OllamaClient("unused").close()
        unload.assert_not_called()

        self.chat.return_value = ChatResponse(message={"role": "assistant", "content": "OK"})
        self.llm.chat([])
        self.llm.close()
        self.llm.close()
        self.client.assert_called_with(host=self.llm.host, timeout=3.0)
        unload.assert_called_once_with(model="test-model", keep_alive=0, stream=False)

    def test_unload_error_does_not_break_shutdown(self):
        self.chat.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.llm.chat([])

        self.client.return_value.__enter__.return_value.generate.side_effect = ConnectionError()
        with patch("sys.stderr", new_callable=StringIO) as errors:
            self.llm.close()

        self.llm.client.close.assert_called_once()
        self.assertIn("Could not unload", errors.getvalue())

    def test_cli_cleanup_on_quit_eof_interrupt_and_failure(self):
        for event in (
            "/quit",
            "/q",
            "/exit",
            EOFError(),
            KeyboardInterrupt(),
            RuntimeError(),
        ):
            with (
                self.subTest(event=event),
                patch("agent_assistant.application.SpeechRecognizer"),
                patch("agent_assistant.application.SpeechSynthesizer"),
                patch("agent_assistant.application.OllamaClient") as factory,
                patch("agent_assistant.interfaces.cli.Terminal.session") as session,
                patch("sys.stdout", new_callable=StringIO),
            ):
                session.return_value.prompt.side_effect = [event]
                if isinstance(event, RuntimeError):
                    with self.assertRaises(RuntimeError):
                        launch(run_console, Terminal())
                else:
                    launch(run_console, Terminal())

                factory.return_value.close.assert_called_once()

    def test_termination_signals_unwind_and_restore_handlers(self):
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is None:
                continue

            previous = signal.getsignal(sig)
            with (
                patch("agent_assistant.application.OllamaClient") as factory,
                patch(
                    "agent_assistant.application.SpeechSynthesizer",
                    side_effect=lambda sig=sig, **kwargs: signal.raise_signal(sig),
                ),
                self.assertRaises(SystemExit) as exit_status,
            ):
                launch(run_console, Terminal())

            self.assertEqual(exit_status.exception.code, 128 + sig)
            factory.return_value.close.assert_called_once()
            self.assertEqual(signal.getsignal(sig), previous)

    def test_empty_replies_do_not_enter_history(self):
        history = self.conversation.history.copy()
        for content in (None, "", "   "):
            with self.subTest(content=content):
                self.chat.return_value = ChatResponse(
                    message={"role": "assistant", "content": content}
                )
                with self.assertRaisesRegex(ValueError, "empty"):
                    self.conversation.ask("Hello")

                self.assertEqual(self.conversation.history, history)

    def test_cli_reports_failure_and_accepts_retry(self):
        with (
            patch("agent_assistant.application.SpeechRecognizer"),
            patch("agent_assistant.application.SpeechSynthesizer"),
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch.object(
                OllamaClient,
                "chat",
                side_effect=[ConnectionError("Offline"), {"content": "OK", "tool_calls": []}],
            ),
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            session.return_value.prompt.side_effect = ["Hello", "Retry", "/quit"]
            launch(run_console, Terminal())

        self.assertNotIn("Connected", output.getvalue())
        self.assertIn("Offline", output.getvalue())
        self.assertIn("OK", output.getvalue())

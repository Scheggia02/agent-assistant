import os
import signal
import unittest
from io import StringIO
from runpy import run_path
from unittest.mock import patch

from ollama import ChatResponse, ResponseError

from agent_assistant import config
from agent_assistant.conversation import Conversation
from agent_assistant.hardware import CPU_THREADS
from agent_assistant.main import main
from agent_assistant.ollama_client import OllamaClient


class OllamaFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("agent_assistant.application.DefaultAudioRecorder"))
        self.llm = OllamaClient("test-model")
        self.addCleanup(self.llm.client.close)
        self.chat = self.enterContext(patch.object(self.llm.client, "chat"))
        self.conversation = Conversation(self.llm, "Be concise.")

    def test_host_default_and_override(self):
        with patch.dict(os.environ, clear=True):
            defaults = run_path(config.__file__)
            self.assertEqual(defaults["OLLAMA_HOST"], "http://127.0.0.1:11434")
            self.assertEqual(defaults["OLLAMA_MODEL"], "gemma4:31b")
            os.environ["OLLAMA_MODEL"] = "gemma4:e4b"
            os.environ["OLLAMA_HOST"] = "http://localhost:12345"
            custom = run_path(config.__file__)
            self.assertEqual(custom["OLLAMA_MODEL"], "gemma4:e4b")
            self.assertEqual(custom["OLLAMA_HOST"], "http://localhost:12345")

    def test_shared_rules_with_only_the_selected_style(self):
        for key, persona in config.PERSONAS.items():
            prompt = config.system_prompt(key)
            self.assertEqual(prompt.count(config.SHARED_PROMPT), 1)
            self.assertIn(persona.style, prompt)
            for other in config.PERSONAS.values():
                if other != persona:
                    self.assertNotIn(other.style, prompt)

    def test_model_options_for_text_and_voice(self):
        reply = ChatResponse(message={"role": "assistant", "content": "OK"})
        for model, temperature, top_k in [
            ("bonsai-2:latest", 0.95, 20),
            ("bonsai-2:27b", 1.0, 20),
            ("gemma4:e4b", 0.5, 64),
            ("gemma4:12b", 0.8, 64),
            ("gemma4:31b", 1.0, 64),
            ("qwen3.5:9b", 0.5, 20),
            ("qwen3.6:27b", 1.0, 20),
            ("qwen3.6:35b", 0.9, 20),
        ]:
            self.llm.model = model
            self.chat.side_effect = [reply, iter([reply])]
            for callback in (None, lambda _: None):
                self.llm.chat([], on_text_event=callback)
                request = self.chat.call_args.kwargs
                self.assertFalse(request["think"])
                self.assertEqual(request["keep_alive"], "5m")
                self.assertEqual(
                    request["options"],
                    {
                        **config.MODEL_OVERRIDES[model],
                        "num_ctx": config.OLLAMA_OPTIONS["num_ctx"],
                        "num_thread": CPU_THREADS,
                        "temperature": temperature,
                        "top_k": top_k,
                        "top_p": 0.95,
                    },
                )
        self.assertEqual(config.model_options("unlisted"), config.OLLAMA_OPTIONS)
        self.assertEqual(
            config.model_options("bonsai-2"), config.model_options("bonsai-2:latest")
        )

    def test_failed_turn_preserves_error_and_prior_history_on_retry(self):
        error = ResponseError("Model missing", 404)
        self.chat.side_effect = [
            ChatResponse(message={"role": "assistant", "content": " First answer "}),
            error,
            ChatResponse(message={"role": "assistant", "content": "Second answer"}),
        ]
        self.assertEqual(self.conversation.ask("First"), "First answer")
        history = self.conversation.messages.copy()
        with self.assertRaises(ResponseError) as caught:
            self.conversation.ask("Failed")
        self.assertIs(caught.exception, error)
        self.assertEqual(self.conversation.messages, history)
        self.assertEqual(self.conversation.ask("Retry"), "Second answer")
        self.chat.assert_called_with(
            model="test-model",
            stream=False,
            keep_alive="5m",
            think=False,
            options={
                "num_ctx": config.OLLAMA_OPTIONS["num_ctx"],
                "num_thread": CPU_THREADS,
            },
            messages=[*history, {"role": "user", "content": "Retry"}],
        )

    def test_close_only_unloads_a_used_model_once(self):
        with patch("agent_assistant.ollama_client.Client") as client:
            unused = OllamaClient("unused")
            unused.close()
            client.return_value.__enter__.return_value.generate.assert_not_called()
            self.chat.return_value = iter(
                [ChatResponse(message={"role": "assistant", "content": "OK"})]
            )
            self.llm.chat([], on_text_event=lambda _: None)
            self.llm.close()
            self.llm.close()
            client.assert_called_with(host="http://127.0.0.1:11434", timeout=3.0)
            client.return_value.__enter__.return_value.generate.assert_called_once_with(
                model="test-model", keep_alive=0, stream=False
            )

    def test_unload_error_does_not_break_shutdown(self):
        self.chat.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.llm.chat([])
        with (
            patch("agent_assistant.ollama_client.Client") as client,
            patch("sys.stderr", new_callable=StringIO) as errors,
            patch.object(self.llm.client, "close") as close,
        ):
            client.return_value.__enter__.return_value.generate.side_effect = (
                ConnectionError()
            )
            self.llm.close()
            close.assert_called_once()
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
                patch("builtins.input", side_effect=[event]),
                patch("sys.stdout", new_callable=StringIO),
            ):
                if isinstance(event, RuntimeError):
                    with self.assertRaises(RuntimeError):
                        main()
                else:
                    main()
                factory.return_value.close.assert_called_once()

    def test_termination_signals_unwind_and_restore_handlers(self):
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is None:
                continue
            previous = signal.getsignal(sig)
            with (
                patch("agent_assistant.application.OllamaClient") as factory,
                patch(
                    "agent_assistant.application.SpeechRecognizer",
                    side_effect=lambda **kwargs: signal.raise_signal(sig),
                ),
                self.assertRaises(SystemExit) as exit_status,
            ):
                main()
            self.assertEqual(exit_status.exception.code, 128 + sig)
            factory.return_value.close.assert_called_once()
            self.assertEqual(signal.getsignal(sig), previous)

    def test_empty_replies_do_not_enter_history(self):
        history = self.conversation.messages.copy()
        for content in (None, "", "   "):
            with self.subTest(content=content):
                self.chat.return_value = ChatResponse(
                    message={"role": "assistant", "content": content}
                )
                with self.assertRaisesRegex(ValueError, "empty"):
                    self.conversation.ask("Hello")
                self.assertEqual(self.conversation.messages, history)

    def test_cli_reports_failure_and_accepts_retry(self):
        with (
            patch("agent_assistant.application.SpeechRecognizer"),
            patch("agent_assistant.application.SpeechSynthesizer"),
            patch("builtins.input", side_effect=["Hello", "Retry", "/quit"]),
            patch.object(
                OllamaClient, "chat", side_effect=[ConnectionError("Offline"), "OK"]
            ),
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            main()
        self.assertNotIn("Connected", output.getvalue())
        self.assertIn("Offline", output.getvalue())
        self.assertIn("Assistant: OK", output.getvalue())

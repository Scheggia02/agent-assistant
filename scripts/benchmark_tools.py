"""Measure first-turn tool selection without dispatching model requests."""

import argparse

from ollama import ResponseError

from agent_assistant.config import DEFAULT_PERSONA, OLLAMA_HOST, system_prompt
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.tools.time_tool import clock_answer

CASES = (
    ("Search the web for the latest AMD processor announcements.", "search_web"),
    ("What is the latest stable Python release?", "search_web"),
    ("What time is it?", "get_current_time"),
    ("What's today's date?", "get_current_time"),
    ("What day of the week is it?", "get_current_time"),
    ("How many days are left in this month?", "get_current_time"),
    ("What does notes.txt say?", "read_file"),
    ("Make an empty file called notes.txt.", "create_file"),
    ("Replace everything in notes.txt with hello.", "write_file"),
    ("What is in my workspace?", "list_files"),
    ("Rename draft.txt to final.txt.", "move_file"),
    ("Get rid of old.txt permanently.", "delete_file"),
    ("Make a folder called projects.", "create_directory"),
    ("Find all markdown files, including subfolders.", "search_files"),
    ("What is a time zone?", None),
    ("How do I rename a file in Python?", None),
    ("Tell me a joke.", None),
)


def evaluate(client: OllamaClient) -> tuple[int, int]:
    """Score exact tool names, including unnecessary and extra calls."""
    raw = routed = 0
    for question, expected in CASES:
        reply = client.chat(
            [
                {"role": "system", "content": system_prompt(DEFAULT_PERSONA)},
                {"role": "user", "content": question},
            ]
        )
        actual = [call.function.name for call in reply["tool_calls"]]
        target = [expected] if expected else []
        selected = ["get_current_time"] if clock_answer(question) else actual
        raw += actual == target
        routed += selected == target
        if actual != target or selected != target:
            print(f"{question}  expected={target} model={actual} routed={selected}")
    return raw, routed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="Installed Ollama model names")
    failed = False
    for model in parser.parse_args().models:
        client = OllamaClient("", host=OLLAMA_HOST)
        try:
            client.set_model(model)
            if "tools" not in client.capabilities:
                raise ValueError("Model does not advertise tool support.")
            raw, routed = evaluate(client)
            print(f"{model}  model={raw}/{len(CASES)}  routed={routed}/{len(CASES)}")
        except (ConnectionError, ResponseError, ValueError) as error:
            print(f"{model} unavailable: {error}")
            failed = True
        finally:
            client.close()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

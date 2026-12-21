"""Read-only local tools shared by direct commands and native Ollama calls."""

from collections.abc import Mapping
from datetime import datetime

from ollama import Tool

from agent_assistant.tools.calculator import calculate


def _schema(name: str, description: str, properties: dict) -> Tool:
    return Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                },
            },
        }
    )


TOOLS = [
    _schema(
        "calculate",
        "Calculate arithmetic. Use decimal numbers, + - * / % ^ and parentheses.",
        {"expression": {"type": "string"}},
    ),
    _schema("local_time", "Get the current date and time on this computer.", {}),
]
COMMANDS = {"/calc": "calculate", "/time": "local_time"}


def execute(name: str, arguments: Mapping[str, object]) -> str:
    """Accept only the exact arguments of a known function."""
    if name == "local_time":
        if arguments:
            raise ValueError("Local time takes no arguments.")
        return datetime.now().astimezone().strftime("%A, %d %B %Y at %H:%M %Z")
    if name == "calculate":
        expression = arguments.get("expression")
        if set(arguments) != {"expression"} or not isinstance(expression, str):
            raise ValueError("Provide one arithmetic expression.")
        return calculate(expression)
    raise ValueError("Unknown tool.")

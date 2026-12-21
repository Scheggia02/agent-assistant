import json
from typing import Any

from agent_assistant.tools.file_operations_tool import create_file, read_file, write_file
from agent_assistant.tools.time_tool import get_current_time

TOOLS_DISPATCH = {
    "get_current_time": get_current_time,
    "read_file": read_file,
    "write_file": write_file,
    "create_file": create_file,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Get the current local date and time.",
                "Use when the user asks about the current time, date, or day.",
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read an existing file.",
                "Use when the user asks to read, inspect, or retrieve information from a file.",
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": ("File path relative to the Jarvis workspace. "),
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": (
                "Create a NEW file inside the Jarvis workspace. "
                "Use whenever the user asks to create, make, or save "
                "a file. If the user only provides a filename and "
                "no content, create an empty file. "
                "Never overwrite existing files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": ("Filename or relative path inside the workspace."),
                    },
                    "content": {
                        "type": "string",
                        "description": (
                            "Content to write. Leave empty when the user requests an empty file."
                        ),
                        "default": "",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Replace the contents of an EXISTING file.",
                "Use when the user asks to modify, update, or rewrite an existing file. ",
                "Never use to create new files.",
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "File path relative to the Jarvis workspace. "
                            "Use only the filename when saving in the current workspace. "
                        ),
                    },
                    "content": {"type": "string", "description": "Complete replacement content."},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def execute_tool(func_name: str, func_args: dict[str, Any]) -> str:
    function = TOOLS_DISPATCH.get(func_name)

    if function is None:
        raise ValueError(f"Unknown tool: {func_name}")

    if not isinstance(func_args, dict):
        raise TypeError("Tool arguments must be a dictionary.")

    result = function(**func_args)

    if isinstance(result, str):
        return result

    # Serialize non-string results as JSON.
    # Useful for structured data.
    return json.dumps(result, ensure_ascii=False, default=str)

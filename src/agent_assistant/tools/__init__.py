import json
from typing import Any

from agent_assistant.tools.file_operations_tool import (
    create_directory,
    create_file,
    delete_file,
    list_files,
    move_file,
    read_file,
    search_files,
    write_file,
)
from agent_assistant.tools.time_tool import get_current_time
from agent_assistant.tools.web_search_tool import MAX_QUERY, search_web

TOOLS_DISPATCH = {
    "search_web": search_web,
    "get_current_time": get_current_time,
    "read_file": read_file,
    "write_file": write_file,
    "create_file": create_file,
    "list_files": list_files,
    "move_file": move_file,
    "delete_file": delete_file,
    "create_directory": create_directory,
    "search_files": search_files,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the public web for current facts, news or explicit online lookups. "
                "Send only a short public query. Never include secrets or local file contents."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Read the live Europe/Rome clock and calendar. "
                "Use for today's date, weekday, time now, or a reference for relative dates."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the text of one existing file. "
                "Use when the user asks to read, inspect, or retrieve information from a file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": ("File path relative to the workspace. "),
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
                "Create a NEW file inside the workspace. "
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
                "Replace the contents of an EXISTING file after application confirmation. "
                "Use when the user asks to modify, update, or rewrite an existing file. "
                "Never use to create new files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "File path relative to the workspace. "
                            "Use only the filename when saving in the current workspace. "
                        ),
                    },
                    "content": {"type": "string", "description": "Complete replacement content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files and directories in a workspace folder. "
                "Use when the user asks what files exist, wants to "
                "browse a folder, or inspect workspace contents. "
                "Defaults to the workspace root."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path. Defaults to '.'.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_file",
            "description": (
                "Move or rename an existing file to another location "
                "inside the workspace after confirmation. Never overwrite existing files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Relative path of the existing file.",
                    },
                    "destination": {"type": "string", "description": "New relative file path."},
                },
                "required": ["source", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": (
                "Permanently delete an existing file from the workspace. "
                "Requires an explicit deletion request and application confirmation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to delete.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_directory",
            "description": (
                "Create a new directory inside the workspace. "
                "Use when the user asks to create a folder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the new directory."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Search recursively for files by filename pattern "
                "inside a workspace directory. Supports patterns "
                "such as '*.md' or '*.py'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to search. Defaults to '.'.",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Filename pattern, e.g. '*.md'. Defaults to '*'.",
                    },
                },
            },
        },
    },
]


PROTECTED_TOOLS = frozenset({"delete_file", "write_file", "move_file"})


def execute_tool(func_name: str, func_args: dict[str, Any], *, confirmed: bool = False) -> str:
    """Keep application approval separate from model-supplied arguments."""
    if func_name in PROTECTED_TOOLS and not confirmed:
        raise PermissionError("Application confirmation required.")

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

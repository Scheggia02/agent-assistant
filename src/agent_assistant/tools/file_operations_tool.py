from pathlib import Path

WORKSPACE = (Path(__file__).resolve().parent.parent.parent.parent / "workspace").resolve()

BLOCKED_EXTENSIONS = {".exe", ".dll", ".so", ".bat", ".sh"}


def ensure_safe_path(path: str) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("A valid file path is required.")

    requested = Path(path)

    if requested.is_absolute():
        raise PermissionError("Absolute paths are not allowed.")

    target = (WORKSPACE / requested).resolve()

    if not target.is_relative_to(WORKSPACE):
        raise PermissionError("Access denied: outside the Jarvis workspace.")

    if target == WORKSPACE:
        raise PermissionError("A file path is required.")

    return target


def validate_file(path: Path):
    if path.suffix.lower() in BLOCKED_EXTENSIONS:
        raise PermissionError("File extension is not allowed.")


def read_file(path: str) -> str:
    target = ensure_safe_path(path)

    if not target.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return target.read_text(encoding="utf-8")


def create_file(path: str, content: str) -> str:
    target = ensure_safe_path(path)

    validate_file(target)

    if not target.parent.is_dir():
        raise FileNotFoundError("Parent directory does not exist.")

    # Exclusive creation: never overwrite an existing file.
    with target.open("x", encoding="utf-8") as f:
        f.write(content)

    return f"Successfully created: {target}"


def write_file(path: str, content: str) -> str:
    target = ensure_safe_path(path)

    validate_file(target)

    if not target.is_file():
        raise FileNotFoundError("File does not exist. Use create_file first.")

    target.write_text(content, encoding="utf-8")

    return f"Successfully updated: {target}"

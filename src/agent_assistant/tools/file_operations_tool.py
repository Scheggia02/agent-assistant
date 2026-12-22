from pathlib import Path

WORKSPACE = (Path(__file__).resolve().parent.parent.parent.parent / ".workspace").resolve()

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


def validate_file(path: Path) -> None:
    if path.suffix.lower() in BLOCKED_EXTENSIONS:
        raise PermissionError("File extension is not allowed.")


def read_file(path: str) -> str:
    target = ensure_safe_path(path)

    if not target.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return target.read_text(encoding="utf-8")


def create_file(path: str, content: str = "") -> str:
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


def list_files(path: str = ".") -> str:
    """List files and directories inside a workspace folder."""

    target = WORKSPACE if path == "." else ensure_safe_path(path)

    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    entries = []

    for item in sorted(target.iterdir()):
        kind = "DIR " if item.is_dir() else "FILE"
        entries.append(f"[{kind}] {item.name}")

    return "\n".join(entries) if entries else "Directory is empty."


def move_file(source: str, destination: str) -> str:
    """Move or rename an existing file."""

    src = ensure_safe_path(source)
    dst = ensure_safe_path(destination)

    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {source}")

    if dst.exists():
        raise FileExistsError(f"Destination already exists: {destination}")

    if dst.suffix.lower() in BLOCKED_EXTENSIONS:
        raise PermissionError("Destination extension is not allowed.")

    if not dst.parent.is_dir():
        raise FileNotFoundError("Destination directory does not exist.")

    src.rename(dst)

    return f"Successfully moved {source} to {destination}"


def delete_file(path: str) -> str:
    """Delete an existing file."""

    target = ensure_safe_path(path)

    if not target.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    target.unlink()

    return f"Successfully deleted: {path}"


def create_directory(path: str) -> str:
    """Create a directory inside the workspace."""

    target = ensure_safe_path(path)

    if target.exists():
        raise FileExistsError(f"Path already exists: {path}")

    target.mkdir(parents=True)

    return f"Successfully created directory: {path}"


def search_files(path: str = ".", pattern: str = "*") -> str:
    """Search for files recursively by filename pattern."""

    target = WORKSPACE if path == "." else ensure_safe_path(path)

    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    results = []

    for item in target.rglob(pattern):
        # Resolve and verify every result remains inside workspace.
        resolved = item.resolve()

        if not resolved.is_relative_to(WORKSPACE):
            continue

        if item.is_file():
            results.append(str(item.relative_to(WORKSPACE)))

    return "\n".join(results) if results else "No matching files found."

# Agent Assistant

1. User is the main developer. Work only on the user's requested changes to this assistant. Read `README.md` and the relevant code first.
2. Only edit project files when precise approval is given for each change. Preserve unrelated work. Ask before destructive or irreversible actions.
3. Explain each proposed idea and change so that the user can review and decide whether to implement them themselves or with agents.
4. Keep the voice pipeline local. Reuse the conversation manager and Ollama client for both voice and text.
5. Keep model weights, recordings, transcripts, and local settings out of version control.
6. Run relevant tests, update the README when usage changes, and report what changed and what you could not verify.

## Python standards

- Follow PEP 8 and use Ruff for formatting and imports. Use four spaces and a 100-character line limit.
- Use `snake_case` for functions, modules and variables, `PascalCase` for classes and enums, and `UPPER_CASE` for constants and enum members. Prefix internal helpers with `_`.
- Annotate public functions and methods in `src/`, including return values. Use Python 3.11 syntax and run Pyright in standard mode.
- Follow PEP 257 for docstrings. Explain non-obvious behavior, especially thread ownership, cancellation and audio units.
- Prefer small functions and explicit dependencies. Use dataclasses for related data and named constants for tuning values.
- Catch specific exceptions where recovery is possible. Keep tests offline and independent of real hardware.
- Before handing off, run the development checks in the README.

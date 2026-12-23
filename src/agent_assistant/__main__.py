"""Select the interface before loading audio engines or importing Qt."""

import argparse
import signal
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from agent_assistant.application import Application
from agent_assistant.hardware import prepare_runtime
from agent_assistant.interfaces.output import Output
from agent_assistant.preferences import PREFERENCES_PATH


def _terminate(signum, _):
    raise SystemExit(128 + signum)

def launch(
    preferences_path: Path | None = PREFERENCES_PATH,
    *,
    run: Callable[[Application], None] | None = None,
    output: Output | None = None,
) -> None:
    print("Starting local robot assistant...")
    app = Application(preferences_path, output=output)
    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                previous = signal.signal(sig, _terminate)
                cleanup.callback(signal.signal, sig, previous)

        cleanup.callback(app.stop)
        try:
            app.start()
            run(app)
        except (KeyboardInterrupt, EOFError):
            pass

def main() -> None:
    parser = argparse.ArgumentParser(description="Local assistant (default: terminal)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--overlay", action="store_true", help="compact voice window")
    modes.add_argument("--gui", action="store_true", help="desktop chat")
    args = parser.parse_args()
    prepare_runtime(*sys.argv[1:])


    if not (args.overlay or args.gui):  # CLI MODE
        from agent_assistant.interfaces.cli import run_console
        from agent_assistant.interfaces.terminal import Terminal
        
        launch(run=run_console, output=Terminal(sounds=True))
        return

    try:
        from agent_assistant.interfaces.desktop import Desktop, DesktopOutput
    except ImportError as error:
        parser.error(f"Install desktop support with uv sync --extra desktop. {error}")

    # DESKTOP AND OVERLAY
    output = DesktopOutput()
    desktop = Desktop(output, compact=args.overlay)
    launch(run=desktop.run, output=output)


if __name__ == "__main__":
    main()

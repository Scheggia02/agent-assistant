"""Select the interface before loading audio engines or importing Qt."""

import argparse
import sys

from agent_assistant.hardware import prepare_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="Local assistant (default: terminal)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--overlay", action="store_true", help="compact voice window")
    modes.add_argument("--gui", action="store_true", help="desktop chat")
    args = parser.parse_args()
    prepare_runtime(*sys.argv[1:])

    from agent_assistant.interfaces.cli import main as launch
    from agent_assistant.interfaces.terminal import Terminal

    if not (args.overlay or args.gui):  # CLI MODE
        launch(output=Terminal(sounds=True))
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

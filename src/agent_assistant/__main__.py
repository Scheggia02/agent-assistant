import os
from pathlib import Path


if __name__ == "__main__":
    # Select the native libraries before importing faster-whisper or CTranslate2.
    launcher = Path(__file__).resolve().parents[2] / "scripts" / "rocm.sh"
    if os.getenv("WHISPER_ROCM", "auto") == "auto" and launcher.is_file():
        os.execv("/bin/bash", ["bash", str(launcher), "auto"])

    from agent_assistant.main import main

    main()

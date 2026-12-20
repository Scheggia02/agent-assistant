from agent_assistant.hardware import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()

    from agent_assistant.interfaces.cli import main

    main()

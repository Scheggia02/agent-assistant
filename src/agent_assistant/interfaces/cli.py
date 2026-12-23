"""Console entry point for the local assistant."""


from agent_assistant.application import Application
from agent_assistant.interfaces.cli_resolver import ConsoleInputResolver
from agent_assistant.interfaces.terminal import Terminal


def run_console(app: Application) -> None:
    input_resolver = ConsoleInputResolver() 
    prompt_session = Terminal.session("\n- You: ")
    while True:
        text = prompt_session.prompt()
        print()

        if not text:
            app.skip_audio()
            continue

        loop_on = input_resolver.handle_user_input(text, app)
        if not loop_on:
            return

if __name__ == "__main__":
    main()

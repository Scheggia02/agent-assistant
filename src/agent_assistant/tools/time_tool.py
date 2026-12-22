from datetime import datetime
from zoneinfo import ZoneInfo

APP_TIMEZONE = ZoneInfo("Europe/Rome")


def get_current_time() -> str:
    now = datetime.now(APP_TIMEZONE)

    return (
        f"Current date: {now.strftime('%A, %d %B %Y')}\n"
        f"Current time: {now.strftime('%H:%M:%S')}\n"
        f"Timezone: {now.tzname()}\n"
        f"UTC offset: {now.strftime('%z')}\n"
        f"ISO timestamp: {now.isoformat(timespec='seconds')}"
    )


def clock_answer(text: str) -> str | None:
    """Match only standalone local questions, leaving compound requests to Ollama."""
    question = text.casefold().strip().rstrip("?.! ").replace("’", "'")
    question = " ".join(question.split()).removeprefix("please ").removesuffix(" please")
    question = question.removeprefix("can you tell me ").removeprefix("could you tell me ")
    question = question.removesuffix(" right now").removesuffix(" now")
    question = question.removeprefix("what is ").removeprefix("what's ")
    if question in {
        "what time is it",
        "what time it is",
        "the current time",
        "tell me the time",
        "the time",
        "current time",
        "time",
    }:
        return datetime.now(APP_TIMEZONE).strftime("It's %H:%M %Z.")
    if question in {
        "the date today",
        "what day is it",
        "what day is it today",
        "what day of the week is it",
        "what date is it",
        "today's date",
        "the date",
        "date",
    }:
        return datetime.now(APP_TIMEZONE).strftime("Today is %A, %d %B %Y.")
    return None

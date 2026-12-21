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

"""Look up public questions without sending the chat history to the search provider."""

import os
import re
from urllib.parse import urlsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from agent_assistant.config import SEARCH_BACKEND, SEARCH_MAX_RESULTS, SEARCH_TIMEOUT

MAX_QUERY = 300
MAX_SNIPPET = 500

_FRESHNESS = re.compile(r"\b(latest|newest|current|currently|recent|today|now)\b", re.I)
_YEAR = re.compile(r"(?<![\w.-])(?:19|20)\d{2}(?![\w.-])")


def search_query(question: str, query: str) -> str:
    """Remove unrequested year filters from current-information searches."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A search query is required.")
    if _FRESHNESS.search(question) and not _YEAR.search(question):
        query = _YEAR.sub("", query)
    return " ".join(query.split())


def search_web(query: str) -> dict[str, int | list[dict[str, str]]]:
    """Return titles, links and short snippets from the configured DDGS provider."""
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY:
        raise ValueError(f"Provide a search query of 1 to {MAX_QUERY} characters.")

    if os.getenv("WEB_SEARCH_ENABLED") == "0":
        raise ValueError("Web search is disabled.")

    # Use one provider so the same question isn't sent to multiple search engines.
    try:
        matches = DDGS(timeout=SEARCH_TIMEOUT).text(
            query.strip(), backend=SEARCH_BACKEND, max_results=SEARCH_MAX_RESULTS
        )
    except TimeoutException:
        raise ValueError("Web search timed out. Try again later.") from None
    except RatelimitException:
        raise ValueError(
            "The search provider is rate limiting requests. Try again later."
        ) from None
    except DDGSException as error:
        # DDGS also uses this message for some non-200 and unparseable responses.
        if str(error) != "No results found.":
            raise ValueError("Web search is unavailable. Try again later.") from None
        matches = []

    results = []
    for item in matches[:SEARCH_MAX_RESULTS]:
        url = (item.get("href") or "").strip()
        if url.startswith("//"):
            url = "https:" + url
        if not url.isprintable() or " " in url:
            continue
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            continue

        snippet = " ".join((item.get("body") or "").split())[:MAX_SNIPPET]
        if snippet:
            title = " ".join((item.get("title") or parsed.hostname).split())[:120]
            results.append({"title": title, "url": url, "snippet": snippet})
    return {"raw_count": len(matches), "results": results}

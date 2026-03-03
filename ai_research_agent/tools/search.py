"""DuckDuckGo web search tool with rate limiting and error handling."""

import logging
import time

from ddgs import DDGS

logger = logging.getLogger(__name__)


def search_web(
    query: str,
    max_results: int = 5,
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> list[dict]:
    """Search the web using DuckDuckGo.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return.
        max_retries: Number of retry attempts on failure.
        retry_delay: Base delay between retries (exponential backoff).

    Returns:
        List of search result dicts with keys: title, href, body.
    """
    for attempt in range(max_retries):
        try:
            logger.info(f"Searching: '{query}' (attempt {attempt + 1})")
            results = DDGS().text(query, max_results=max_results)
            logger.info(f"Found {len(results)} results for '{query}'")
            return results

        except Exception as e:
            logger.warning(f"Search failed (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                wait = retry_delay * (2 ** attempt)
                logger.info(f"Retrying in {wait:.1f}s...")
                time.sleep(wait)
            else:
                logger.error(f"Search failed after {max_retries} attempts: {e}")
                return []

    return []

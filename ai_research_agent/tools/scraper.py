"""Web scraper tool for extracting content from URLs."""

import logging
import time

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Tags that typically contain main content
CONTENT_TAGS = ["article", "main", "section", "div"]
# Tags to remove (navigation, ads, etc.)
REMOVE_TAGS = ["nav", "header", "footer", "aside", "script", "style", "noscript", "iframe"]


def scrape_url(
    url: str,
    max_retries: int = 2,
    retry_delay: float = 1.0,
    timeout: float = 10.0,
    max_content_length: int = 5000,
) -> str:
    """Scrape and extract main text content from a URL.

    Args:
        url: The URL to scrape.
        max_retries: Number of retry attempts.
        retry_delay: Base delay between retries.
        timeout: HTTP request timeout in seconds.
        max_content_length: Maximum characters to return.

    Returns:
        Extracted text content, or empty string on failure.
    """
    for attempt in range(max_retries):
        try:
            logger.info(f"Scraping: {url} (attempt {attempt + 1})")

            with httpx.Client(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (research-agent)"},
            ) as client:
                response = client.get(url)
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # Remove unwanted elements
            for tag in REMOVE_TAGS:
                for element in soup.find_all(tag):
                    element.decompose()

            # Try to find main content area
            content = ""
            for tag in CONTENT_TAGS:
                elements = soup.find_all(tag)
                if elements:
                    # Use the largest content block
                    largest = max(elements, key=lambda e: len(e.get_text()))
                    content = largest.get_text(separator="\n", strip=True)
                    if len(content) > 200:
                        break

            # Fallback to body text
            if len(content) < 200:
                body = soup.find("body")
                if body:
                    content = body.get_text(separator="\n", strip=True)

            # Clean up whitespace
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            content = "\n".join(lines)

            # Truncate if needed
            if len(content) > max_content_length:
                content = content[:max_content_length] + "\n... [truncated]"

            logger.info(f"Extracted {len(content)} chars from {url}")
            return content

        except httpx.HTTPStatusError as e:
            logger.warning(f"HTTP {e.response.status_code} for {url}")
            return ""

        except (httpx.RequestError, Exception) as e:
            logger.warning(f"Scrape failed (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (2 ** attempt))
            else:
                logger.error(f"Scrape failed after {max_retries} attempts: {url}")
                return ""

    return ""

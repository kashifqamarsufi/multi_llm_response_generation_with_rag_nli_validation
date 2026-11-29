"""
DuckDuckGo Retriever

Retrieves web pages related to the user query.

"""

import re

try:
    import httpx
    from bs4 import BeautifulSoup
    from ddgs import DDGS
    RETRIEVAL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    httpx = None
    BeautifulSoup = None
    DDGS = None
    RETRIEVAL_AVAILABLE = False


class DuckDuckGoRetriever:

    def __init__(self):

        self.timeout = 15

        self.max_chars = 4000

    # --------------------------------------------------
    # Clean HTML Text
    # --------------------------------------------------

    def clean_text(self, html):
        if BeautifulSoup is None:
            return ""

        soup = BeautifulSoup(html, "lxml")

        for tag in soup(

            [
                "script",
                "style",
                "header",
                "footer",
                "nav",
                "aside"
            ]

        ):

            tag.decompose()

        text = soup.get_text(" ")

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    # --------------------------------------------------
    # Download Webpage
    # --------------------------------------------------

    def fetch_page(self, url):
        if httpx is None or BeautifulSoup is None:
            return ""

        try:

            headers = {

                "User-Agent":
                "Mozilla/5.0"

            }

            response = httpx.get(

                url,

                headers=headers,

                timeout=self.timeout,

                follow_redirects=True

            )

            if response.status_code != 200:

                return ""

            text = self.clean_text(

                response.text

            )

            return text[:self.max_chars]

        except Exception:

            return ""

    # --------------------------------------------------
    # Search DuckDuckGo
    # --------------------------------------------------

    def search(

        self,

        query,

        max_results=5

    ):

        documents = []

        if DDGS is None:
            return documents

        with DDGS() as ddgs:

            results = ddgs.text(

                query,

                max_results=max_results

            )

            for result in results:

                url = result.get(

                    "href",

                    ""

                )

                title = result.get(

                    "title",

                    "Untitled"

                )

                body = result.get(

                    "body",

                    ""

                )

                page_text = self.fetch_page(

                    url

                )

                documents.append(

                    {

                        "title": title,

                        "url": url,

                        "snippet": body,

                        "content": page_text

                    }

                )

        return documents
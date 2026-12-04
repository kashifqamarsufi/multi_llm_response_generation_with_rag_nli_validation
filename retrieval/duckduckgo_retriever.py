"""
DuckDuckGo Retriever

Retrieves web pages related to the user query.

"""

import re
import ssl
import tempfile
from pathlib import Path
from urllib.parse import quote

try:
    import httpx
    from bs4 import BeautifulSoup
    RETRIEVAL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    httpx = None
    BeautifulSoup = None
    RETRIEVAL_AVAILABLE = False

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None


class DuckDuckGoRetriever:

    def __init__(self):

        self.tls = ssl.create_default_context()
        self.timeout = 12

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
                verify=self.tls,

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

    def _ddgs(self, query, max_results):
        if DDGS is None:
            raise RuntimeError("DDGS dependency unavailable")
        # DDGS/primp accepts a CA bundle path, while HTTPX accepts the SSL context.
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder) / "trusted-ca.pem"
            bundle.write_text("".join(ssl.DER_cert_to_PEM_cert(cert)
                                      for cert in self.tls.get_ca_certs(binary_form=True)), encoding="ascii")
            with DDGS(timeout=self.timeout, verify=str(bundle)) as client:
                hits = client.text(query, max_results=max_results)
        documents = []
        seen = set()
        for hit in hits:
            url = hit.get("href", "")
            if not url.startswith(("https://", "http://")) or url in seen:
                continue
            seen.add(url)
            content = self.fetch_page(url)
            snippet = hit.get("body") or ""
            if content.strip() or snippet.strip():
                documents.append({"url": url, "title": hit.get("title"), "snippet": snippet, "content": content})
        return documents

    def _wikipedia(self, query, max_results):
        response = httpx.get("https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": query,
                    "srlimit": max_results, "format": "json"},
            headers={"User-Agent": "RAG-NLI-research-review/1.0 (public evidence retrieval)"},
            timeout=self.timeout, follow_redirects=True, verify=self.tls)
        response.raise_for_status()
        documents = []
        for hit in response.json()["query"]["search"]:
            snippet = self.clean_text(hit["snippet"])
            if snippet:
                documents.append({"title": hit["title"], "snippet": snippet, "content": "",
                                  "url": "https://en.wikipedia.org/wiki/" + quote(hit["title"].replace(" ", "_"))})
        return documents

    def snapshot(self, query, max_results=5, *, cached=None):
        attempts = []
        for name, fetch in (("ddgs", self._ddgs), ("wikipedia", self._wikipedia)):
            try:
                docs = fetch(query, max_results)
            except Exception as exc:
                attempts.append({"provider": name, "status": "error", "error_type": type(exc).__name__,
                                 "error": str(exc)})
                continue
            attempts.append({"provider": name, "status": "ok" if docs else "empty"})
            if docs:
                return {"question": query, "documents": docs, "provider": name, "status": "live", "attempts": attempts}
        if cached and cached.get(query):
            return {"question": query, "documents": cached[query], "provider": "frozen_snapshot",
                    "status": "cached", "attempts": attempts}
        return {"question": query, "documents": [], "provider": None, "status": "retrieval_failure", "attempts": attempts}

    def search(self, query, max_results=5):
        return self.snapshot(query, max_results)["documents"]

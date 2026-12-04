"""
Low level Ollama client.

Only responsible for talking to Ollama.
"""

import asyncio
import json
import os
import urllib.request

try:
    from ollama import AsyncClient
    OLLAMA_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    AsyncClient = None
    OLLAMA_AVAILABLE = False


class OllamaClient:

    def __init__(self):
        self.base_url = (os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if "://" not in self.base_url:
            self.base_url = "http://" + self.base_url
        self.client = AsyncClient(host=self.base_url) if OLLAMA_AVAILABLE else None

    @staticmethod
    def _normalize_model_name(model):
        if not model:
            return model
        normalized = str(model).strip().lower()
        aliases = {
            "tinyllama": "tinyllama",
            "tiny-llama": "tinyllama",
            "phi": "phi3",
            "phi3": "phi3",
            "mistral": "mistral",
        }
        return aliases.get(normalized, normalized)

    @staticmethod
    def _options(temperature):
        options = {"temperature": temperature}
        budget = os.environ.get("RAG_NLI_DASHBOARD_NUM_PREDICT")
        if budget is not None:
            limit = int(budget)
            if limit < 1:
                raise ValueError("Dashboard token budget must be positive")
            options["num_predict"] = limit
        return options

    def _generate_via_http(self, model, prompt, temperature=0.8, timeout=300):
        normalized_model = self._normalize_model_name(model)
        payload = {
            "model": normalized_model,
            "prompt": prompt,
            "stream": False,
            "options": self._options(temperature),
        }
        request_data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=request_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            data = json.loads(body)
            if data.get("error") or data.get("done") is False:
                raise RuntimeError("Incomplete Ollama generation")
            return self._require_text(data.get("response"))

    @staticmethod
    def _require_text(text):
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Empty Ollama response")
        return text

    async def generate(
        self,
        model,
        prompt,
        temperature=0.8,
        timeout=300
    ):
        if self.client is not None:
            try:
                response = await asyncio.wait_for(
                    self.client.chat(
                        model=self._normalize_model_name(model),
                        messages=[{"role": "user", "content": prompt}],
                        options=self._options(temperature),
                    ),
                    timeout=timeout,
                )
                return self._require_text(response["message"]["content"])
            except Exception as e:
                raise RuntimeError(f"Ollama inference failed for {model}: {e}") from e

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._generate_via_http, model, prompt, temperature=temperature, timeout=timeout),
                timeout=timeout,
            )
        except Exception as e:
            raise RuntimeError(f"Ollama inference failed for {model}: {e}") from e
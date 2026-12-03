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
        self.client = AsyncClient() if OLLAMA_AVAILABLE else None
        self.base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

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

    async def _generate_via_http(self, model, prompt, temperature=0.8, timeout=300):
        normalized_model = self._normalize_model_name(model)
        payload = {
            "model": normalized_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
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
            return data.get("response", "")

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
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        options={"temperature": temperature},
                    ),
                    timeout=timeout,
                )
                return response["message"]["content"]
            except Exception as e:
                raise RuntimeError(f"Ollama inference failed for {model}: {e}") from e

        try:
            return await asyncio.wait_for(
                self._generate_via_http(model, prompt, temperature=temperature, timeout=timeout),
                timeout=timeout,
            )
        except Exception as e:
            raise RuntimeError(f"Ollama inference failed for {model}: {e}") from e
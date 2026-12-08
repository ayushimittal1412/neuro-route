"""
Ollama provider for local lightweight LLM inference.
Uses Ollama's HTTP API directly (no SDK dependency).
Provider is gracefully disabled when Ollama is unreachable.
"""
import time
import json
from typing import Optional, AsyncIterator

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.ai.providers.base import BaseProvider, ModelResponse, ProviderHealth
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

OLLAMA_TIMEOUT = 30


class OllamaProvider(BaseProvider):
    provider_name = "ollama"

    # Local inference has no API cost
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0

    def __init__(self, model_name: Optional[str] = None, base_url: Optional[str] = None):
        self.model_name = model_name or settings.ollama_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._available: Optional[bool] = None

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type(httpx.ConnectError),
        reraise=True,
    )
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> ModelResponse:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        start = time.monotonic()
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            try:
                resp = await client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
                latency_ms = int((time.monotonic() - start) * 1000)

                text = data.get("response", "")
                # Ollama reports eval_count (output tokens) and prompt_eval_count (input tokens)
                input_tokens = data.get("prompt_eval_count", 0) or 0
                output_tokens = data.get("eval_count", 0) or 0

                self._available = True
                return ModelResponse(
                    text=text,
                    model=self.model_name,
                    provider=self.provider_name,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                    latency_ms=latency_ms,
                    cost_estimated=0.0,
                    cost_is_estimate=False,  # Local — cost is genuinely zero
                )
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                self._available = False
                logger.warning("Ollama unreachable", error=str(e))
                raise
            except Exception as e:
                self._available = False
                logger.error("Ollama generation failed", error=str(e))
                raise

    async def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        if system_prompt:
            payload["system"] = system_prompt

        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            async with client.stream("POST", f"{self.base_url}/api/generate", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        try:
                            chunk = json.loads(line)
                            if chunk.get("response"):
                                yield chunk["response"]
                        except json.JSONDecodeError:
                            continue

    async def health_check(self) -> ProviderHealth:
        try:
            start = time.monotonic()
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
            latency_ms = int((time.monotonic() - start) * 1000)

            # Check that our configured model is available
            models = resp.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            model_available = any(
                self.model_name in name or name.startswith(self.model_name.split(":")[0])
                for name in model_names
            )

            if not model_available:
                return ProviderHealth(
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    status="unavailable",
                    latency_ms=latency_ms,
                    error=f"Model '{self.model_name}' not found in Ollama. "
                          f"Run: ollama pull {self.model_name}",
                )

            self._available = True
            return ProviderHealth(
                provider_name=self.provider_name,
                model_name=self.model_name,
                status="available",
                latency_ms=latency_ms,
                error=None,
            )
        except Exception as e:
            self._available = False
            return ProviderHealth(
                provider_name=self.provider_name,
                model_name=self.model_name,
                status="unavailable",
                latency_ms=None,
                error=str(e),
            )

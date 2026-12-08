"""
Google Gemini provider.
Uses the google-genai SDK (v3+).
Provider is marked unavailable gracefully when the API key is missing.
"""
import time
from typing import Optional, AsyncIterator
from datetime import datetime, timezone

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.ai.providers.base import BaseProvider, ModelResponse, ProviderHealth
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class GeminiProvider(BaseProvider):
    provider_name = "gemini"

    # Gemini 1.5 Flash pricing (USD per 1K tokens — illustrative; marked as estimate)
    input_cost_per_1k: float = 0.00015
    output_cost_per_1k: float = 0.00060

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.gemini_model
        self._available: Optional[bool] = None
        self._client = None

        if settings.is_gemini_available:
            try:
                from google import genai
                self._client = genai.Client(api_key=settings.gemini_api_key)
                logger.info("Gemini provider initialized", model=self.model_name)
            except Exception as e:
                logger.warning("Gemini client init failed", error=str(e))
                self._available = False
        else:
            self._available = False
            logger.warning("Gemini API key not configured — provider disabled.")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> ModelResponse:
        if not self._client:
            raise RuntimeError("Gemini provider is not configured (missing API key).")

        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        start = time.monotonic()

        try:
            from google.genai import types as genai_types
            response = await self._client.aio.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=genai_types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                ),
            )
            latency_ms = int((time.monotonic() - start) * 1000)

            text = response.text or ""

            # Extract token usage if available
            usage = getattr(response, "usage_metadata", None)
            input_tokens = getattr(usage, "prompt_token_count", 0) or 0
            output_tokens = getattr(usage, "candidates_token_count", 0) or 0
            cost = self.estimate_cost(input_tokens, output_tokens)

            self._available = True
            return ModelResponse(
                text=text,
                model=self.model_name,
                provider=self.provider_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                latency_ms=latency_ms,
                cost_estimated=cost,
                cost_is_estimate=True,
            )
        except Exception as e:
            self._available = False
            logger.error("Gemini generation failed", error=str(e))
            raise

    async def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        if not self._client:
            raise RuntimeError("Gemini provider is not configured.")

        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        from google.genai import types as genai_types
        async for chunk in await self._client.aio.models.generate_content_stream(
            model=self.model_name,
            contents=full_prompt,
            config=genai_types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        ):
            if chunk.text:
                yield chunk.text

    async def health_check(self) -> ProviderHealth:
        if not self._client:
            return ProviderHealth(
                provider_name=self.provider_name,
                model_name=self.model_name,
                status="unavailable",
                latency_ms=None,
                error="API key not configured",
            )
        try:
            from google.genai import types as genai_types
            start = time.monotonic()
            await self._client.aio.models.generate_content(
                model=self.model_name,
                contents="Hello",
                config=genai_types.GenerateContentConfig(max_output_tokens=5),
            )
            latency_ms = int((time.monotonic() - start) * 1000)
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

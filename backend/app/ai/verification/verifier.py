"""
Verification module.
Uses an independent model call to check whether the original response is
consistent, accurate, and complete relative to the question.

Returns (agreement_score: float, verification_text: str)
  agreement_score: 0.0 (completely disagrees) → 1.0 (fully agrees)
"""
from app.ai.providers.registry import select_provider_with_fallback
from app.core.logging import get_logger

logger = get_logger(__name__)

VERIFICATION_SYSTEM_PROMPT = """You are a critical reviewer. Your job is to evaluate whether an AI response
is accurate, complete, and appropriate for the given question.

Respond ONLY in this exact format:
AGREEMENT: <number between 0.0 and 1.0>
NOTES: <brief explanation>

Where 1.0 means the response is fully accurate and appropriate, and 0.0 means it is completely wrong."""


async def verify_response(question: str, original_response: str) -> tuple[float, str]:
    """
    Returns (agreement_score, verification_notes).
    Falls back gracefully if no provider is available.
    """
    provider = select_provider_with_fallback("gemini", ["ollama"])
    if provider is None:
        logger.warning("Verification skipped — no providers available")
        return 0.5, "Verification skipped: no providers available."

    prompt = (
        f"QUESTION: {question}\n\n"
        f"RESPONSE TO EVALUATE:\n{original_response}\n\n"
        "Evaluate this response."
    )

    try:
        result = await provider.generate(
            prompt=prompt,
            system_prompt=VERIFICATION_SYSTEM_PROMPT,
            max_tokens=200,
            temperature=0.1,
        )
        text = result.text.strip()

        # Parse AGREEMENT score
        agreement = 0.5
        notes = text
        for line in text.splitlines():
            if line.startswith("AGREEMENT:"):
                try:
                    agreement = float(line.split(":")[1].strip())
                    agreement = max(0.0, min(1.0, agreement))
                except ValueError:
                    pass
            elif line.startswith("NOTES:"):
                notes = line[6:].strip()

        return agreement, notes

    except Exception as e:
        logger.warning("Verification failed", error=str(e))
        return 0.5, f"Verification failed: {str(e)}"

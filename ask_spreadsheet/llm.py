"""Thin Anthropic / OpenAI provider switch (no LangChain)."""

from __future__ import annotations

PROVIDERS = {
    "Anthropic": {"models": ["claude-sonnet-5-5", "claude-haiku-5-5"], "default": "claude-sonnet-5-5"},
    "OpenAI": {"models": ["gpt-6-luna", "gpt-6.2-sol"], "default": "gpt-6-luna"},
}


class LLMError(Exception):
    """Readable provider error (bad key, rate limit, network)."""


class LLMClient:
    def __init__(
        self, provider: str, api_key: str, model: str | None = None, client=None, timeout: float = 60.0
    ):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}")
        if not api_key and client is None:
            raise LLMError("No API key set. Paste one in the sidebar.")
        self.provider = provider
        self.model = model or PROVIDERS[provider]["default"]
        self._client = client
        if client is None:
            if provider == "Anthropic":
                import anthropic

                self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
            else:
                import openai

                self._client = openai.OpenAI(api_key=api_key, timeout=timeout)

    def complete(self, system: str, messages: list[dict], max_tokens: int = 1500) -> str:
        """messages: [{'role': 'user'|'assistant', 'content': str}]. Returns the reply text."""
        try:
            if self.provider == "Anthropic":
                r = self._client.messages.create(
                    model=self.model, max_tokens=max_tokens, system=system, messages=messages
                )
                return "".join(getattr(b, "text", "") for b in r.content).strip()
            r = self._client.chat.completions.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, *messages],
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # SDK errors vary by provider; surface a short message
            if getattr(e, "status_code", None) == 404 or type(e).__name__ == "NotFoundError":
                tips = ", ".join(PROVIDERS[self.provider]["models"])
                raise LLMError(
                    f"Model '{self.model}' is not available to your {self.provider} key. Try one of: {tips}."
                ) from e
            raise LLMError(f"{self.provider} request failed: {type(e).__name__}: {str(e)[:300]}") from e

"""Model providers.

`MockProvider` returns deterministic canned outputs so tests never touch a network
or need an API key. `OpenAIProvider` is a thin real client used only when you
explicitly select it and export OPENAI_API_KEY; it is imported lazily so the
package works without the `openai` dependency installed.
"""

from __future__ import annotations

import os
from typing import Dict, Optional


class Provider:
    """Minimal completion interface every provider implements."""

    def complete(self, prompt: str, **kwargs) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class MockProvider(Provider):
    """Deterministic provider for offline runs.

    `responses` maps a substring -> canned output. The first substring found in
    the prompt wins; if none match, the prompt is echoed back with a marker.
    """

    def __init__(self, responses: Optional[Dict[str, str]] = None):
        self.responses = responses or {}
        self.calls = 0

    def complete(self, prompt: str, **kwargs) -> str:
        self.calls += 1
        for needle, canned in self.responses.items():
            if needle.lower() in prompt.lower():
                return canned
        return f"[mock] {prompt.strip()[:60]}"


class OpenAIProvider(Provider):  # pragma: no cover - requires network + key
    """Real OpenAI client. Only used when explicitly selected."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Use the 'mock' provider for offline runs."
            )
        from openai import OpenAI  # lazy import

        self._client = OpenAI(api_key=key)

    def complete(self, prompt: str, **kwargs) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return resp.choices[0].message.content or ""


def get_provider(name: str = "mock", **kwargs) -> Provider:
    name = (name or "mock").lower()
    if name == "mock":
        return MockProvider(**kwargs)
    if name == "openai":
        return OpenAIProvider(**kwargs)
    raise ValueError(f"unknown provider: {name!r}")

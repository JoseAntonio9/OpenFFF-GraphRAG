"""Unified provider-agnostic LLM client supporting Gemini, Groq, Ollama, and Mock."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


class LLMClient(Protocol):
    """Minimal structured JSON generation interface for OpenFFF agents."""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
    ) -> TModel:
        ...


def extract_json_dict(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw LLM text, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return dict(json.loads(cleaned))


class MockLLMClient:
    """Deterministic offline LLM client for CI tests and dry runs."""

    def __init__(self, responses: Sequence[dict[str, Any] | str]) -> None:
        if not responses:
            raise ValueError("MockLLMClient requires at least one response.")
        self._responses = list(responses)
        self._cursor = 0
        self.prompts_seen: list[tuple[str, str]] = []

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
    ) -> TModel:
        self.prompts_seen.append((system_prompt, user_prompt))
        idx = min(self._cursor, len(self._responses) - 1)
        self._cursor += 1
        item = self._responses[idx]
        if isinstance(item, str):
            data = extract_json_dict(item)
        else:
            data = item
        return schema.model_validate(data)


class GeminiLLMClient:
    """Google Gemini API client using google-genai SDK (Free Tier compatible)."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        from google import genai
        from google.genai import types

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set.")
        self._client = genai.Client(api_key=key)
        self._types = types
        self._model = model

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
    ) -> TModel:
        cfg = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
        )
        resp = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=cfg,
        )
        return schema.model_validate(extract_json_dict(resp.text or "{}"))


class OpenAICompatibleClient:
    """Client for Groq, OpenRouter, Ollama (local), and OpenAI endpoints."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        from openai import OpenAI

        self._model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key or "ollama")

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
    ) -> TModel:
        schema_hint = json.dumps(schema.model_json_schema(), indent=2)
        full_system = (
            f"{system_prompt}\n\n"
            "Return ONLY a valid JSON object matching this JSON Schema:\n"
            f"{schema_hint}"
        )
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content or "{}"
        return schema.model_validate(extract_json_dict(text))


def build_llm_client_from_env() -> LLMClient:
    """Instantiate an LLMClient based on .env / environment variables."""
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()

    if provider == "gemini":
        return GeminiLLMClient(model=model)
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY is not set.")
        return OpenAICompatibleClient(
            model=model,
            base_url="https://api.groq.com/openai/v1",
            api_key=key,
        )
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAICompatibleClient(model=model, base_url=base_url, api_key="ollama")
    if provider == "openai":
        return OpenAICompatibleClient(model=model, api_key=os.getenv("OPENAI_API_KEY"))

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")

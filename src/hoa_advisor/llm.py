"""Provider-agnostic LLM access.

Two providers, one surface. Every model call in the app goes through
:func:`complete`, :func:`stream` or :func:`vision` so that swapping providers
is a config change rather than a code change.

Anthropic is the configured default (``claude-opus-5``); OpenAI is used
automatically when no Anthropic API key is resolvable, so the app is never
dead in the water because of a missing credential.
"""

from __future__ import annotations

import base64
import threading
from collections.abc import Iterator
from dataclasses import dataclass

from . import secrets


class LLMError(RuntimeError):
    """Raised when no provider can service a request."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


# Rough USD per million tokens, for the cost estimate printed after ingest.
_PRICES = {
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "gpt-5": (1.25, 10.0),
    "text-embedding-3-large": (0.13, 0.0),
    "text-embedding-3-small": (0.02, 0.0),
}


def estimate_cost(model: str, usage: Usage) -> float:
    """Best-effort USD estimate for a model's token usage."""
    price_in, price_out = _PRICES.get(model, (0.0, 0.0))
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


def _anthropic_client():
    key = secrets.get_api_key("anthropic")
    if not key:
        raise LLMError(secrets.key_status("anthropic")[1])
    import anthropic

    return anthropic.Anthropic(api_key=key)


def _openai_client():
    key = secrets.get_api_key("openai")
    if not key:
        raise LLMError(secrets.key_status("openai")[1])
    from openai import OpenAI

    return OpenAI(api_key=key)


# Anthropic's effort ladder has two rungs above OpenAI's.
_OPENAI_EFFORT = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


def _openai_extra(model: str, effort: str) -> dict:
    """Reasoning-effort kwargs for OpenAI, dropped for non-reasoning models.

    Sending ``reasoning_effort`` to a model that has no reasoning stage is a
    400, so it is gated on the model name rather than always sent — a user who
    points the config at gpt-4o should not get an error for it.
    """
    reasoning = model.startswith(("gpt-5", "o1", "o3"))
    mapped = _OPENAI_EFFORT.get(effort)
    return {"reasoning_effort": mapped} if reasoning and mapped else {}


class LLM:
    """A configured chat model."""

    def __init__(self, provider: str, model: str, *, effort: str = "high", max_tokens: int = 8000):
        self.provider = provider
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.usage = Usage()
        # OCR fans pages out across threads onto one LLM instance, and
        # `usage += ...` is a read-modify-write.
        self._usage_lock = threading.Lock()

    # -- text in, text out -------------------------------------------------

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> str:
        """Single-shot completion. Used for query expansion.

        ``effort`` overrides the instance setting for one call. This matters:
        on a reasoning model the thinking tokens are drawn from the same
        ``max_tokens`` allowance as the visible answer, so a short-output task
        run at the chat model's high effort spends the entire budget thinking
        and returns an empty string. Rewriting a query is not a reasoning
        task — run it low.
        """
        limit = max_tokens or self.max_tokens
        level = effort or self.effort

        if self.provider == "anthropic":
            client = _anthropic_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=limit,
                system=system,
                output_config={"effort": level},
                messages=[{"role": "user", "content": user}],
            )
            self._record_anthropic_usage(response)
            return _anthropic_text(response)

        client = _openai_client()
        response = client.chat.completions.create(
            model=self.model,
            max_completion_tokens=limit,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **_openai_extra(self.model, level),
        )
        self._record_openai_usage(response)
        return response.choices[0].message.content or ""

    # -- streaming ---------------------------------------------------------

    def stream(
        self,
        system: str,
        messages: list[dict],
        *,
        cache_system: bool = True,
    ) -> Iterator[str]:
        """Yield answer text incrementally.

        ``cache_system`` marks the system prompt as a prompt-cache breakpoint.
        The system prompt here carries the full retrieved-excerpt block, so on
        follow-up questions about the same documents this is the difference
        between re-billing the whole context and reading it back at ~10%.
        """
        if self.provider == "anthropic":
            system_blocks = [{"type": "text", "text": system}]
            if cache_system:
                system_blocks[0]["cache_control"] = {"type": "ephemeral"}
            client = _anthropic_client()
            with client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_blocks,
                output_config={"effort": self.effort},
                messages=messages,
            ) as stream:
                for text in stream.text_stream:
                    yield text
                final = stream.get_final_message()
            if final.stop_reason == "refusal":
                yield "\n\n_The model declined to answer this request._"
            self._record_anthropic_usage(final)
            return

        client = _openai_client()
        stream = client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, *messages],
            stream=True,
            stream_options={"include_usage": True},
            **_openai_extra(self.model, self.effort),
        )
        for chunk in stream:
            if chunk.usage:
                self._add_usage(
                    Usage(chunk.usage.prompt_tokens or 0, chunk.usage.completion_tokens or 0)
                )
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    # -- vision ------------------------------------------------------------

    def vision(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        media_type: str = "image/png",
        max_tokens: int | None = None,
    ) -> str:
        """Read an image and return text.

        Used both for OCR of scanned PDF pages (rendered PNGs) and for reading
        a notice the user photographed, which arrives as JPEG or WebP — hence
        the explicit ``media_type`` rather than assuming PNG.

        The budget defaults to the instance's ``max_tokens`` rather than a
        smaller literal: on a reasoning model the thinking tokens come out of
        the same allowance, so a tight cap silently truncates a dense page's
        transcription rather than failing.
        """
        max_tokens = max_tokens or self.max_tokens
        encoded = base64.standard_b64encode(image_bytes).decode("ascii")

        if self.provider == "anthropic":
            client = _anthropic_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                output_config={"effort": self.effort},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": encoded,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
            self._record_anthropic_usage(response)
            return _anthropic_text(response)

        client = _openai_client()
        response = client.chat.completions.create(
            model=self.model,
            max_completion_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            **_openai_extra(self.model, self.effort),
        )
        self._record_openai_usage(response)
        return response.choices[0].message.content or ""

    # -- bookkeeping -------------------------------------------------------

    def _add_usage(self, usage: Usage) -> None:
        with self._usage_lock:
            self.usage += usage

    def _record_anthropic_usage(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage:
            self._add_usage(
                Usage(
                    getattr(usage, "input_tokens", 0) or 0,
                    getattr(usage, "output_tokens", 0) or 0,
                )
            )

    def _record_openai_usage(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage:
            self._add_usage(Usage(usage.prompt_tokens or 0, usage.completion_tokens or 0))

    @property
    def cost(self) -> float:
        return estimate_cost(self.model, self.usage)


def _anthropic_text(response) -> str:
    """Concatenate the text blocks of an Anthropic response.

    ``content`` is a list of blocks and may lead with thinking blocks, so
    indexing ``content[0].text`` is not safe.
    """
    if getattr(response, "stop_reason", None) == "refusal":
        return ""
    return "".join(block.text for block in response.content if block.type == "text")


def build_chat_llm(cfg) -> LLM:
    return LLM(
        cfg.chat.provider,
        cfg.chat.model,
        effort=cfg.chat.effort,
        max_tokens=cfg.chat.max_tokens,
    )


def build_ocr_llm(cfg) -> LLM:
    return LLM(cfg.ocr.provider, cfg.ocr.model, effort=cfg.ocr.effort, max_tokens=8000)

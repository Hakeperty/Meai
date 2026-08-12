"""Chat templating.

We call ``/completion`` with a raw prompt string rather than the chat endpoint,
because the whole caching strategy depends on knowing exactly which byte prefix
is shared between turns. That means formatting the chat template ourselves.

The templates here are prefix-stable: adding a turn only ever appends. If you
add a format, keep that property or the prompt cache silently stops working.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    role: str
    content: str


class ChatTemplate:
    stop: tuple[str, ...] = ()

    def render(self, messages: list[Message], add_generation_prompt: bool = True) -> str:
        raise NotImplementedError

    def render_prefix(self, messages: list[Message]) -> str:
        """Render without opening an assistant turn — used for the cached part."""
        return self.render(messages, add_generation_prompt=False)


class ChatML(ChatTemplate):
    stop = ("<|im_end|>", "<|im_start|>")

    def __init__(self, suppress_reasoning: bool = False) -> None:
        self.suppress_reasoning = suppress_reasoning

    def render(self, messages: list[Message], add_generation_prompt: bool = True) -> str:
        parts = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if self.suppress_reasoning:
                # What Qwen3's own template emits for enable_thinking=False.
                parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)


class Llama3(ChatTemplate):
    stop = ("<|eot_id|>", "<|end_of_text|>")

    def render(self, messages: list[Message], add_generation_prompt: bool = True) -> str:
        parts = ["<|begin_of_text|>"]
        for m in messages:
            parts.append(
                f"<|start_header_id|>{m.role}<|end_header_id|>\n\n{m.content}<|eot_id|>"
            )
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)


def get_template(chat_format: str, enable_thinking: bool = False) -> ChatTemplate:
    fmt = (chat_format or "chatml").lower()
    if fmt == "qwen3":
        return ChatML(suppress_reasoning=not enable_thinking)
    if fmt == "chatml":
        return ChatML(suppress_reasoning=False)
    if fmt in ("llama3", "llama-3", "llama3.1"):
        return Llama3()
    raise ValueError(
        f"Unknown chat_format {chat_format!r}. Supported: qwen3, chatml, llama3."
    )

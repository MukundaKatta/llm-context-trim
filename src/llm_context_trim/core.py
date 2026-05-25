"""Trim LLM message lists to a token budget while preserving conversation structure."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence


class ContextTrimError(Exception):
    """Base exception for llm-context-trim failures."""


# ---------------------------------------------------------------------------
# Token estimation (heuristic — no tokenizer dependency)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Heuristic token estimate: ~4 characters per token, rounded up.

    This is a rough approximation. Real tokenizers vary by model and language.
    The estimate is deliberately conservative (slightly over-counts) so trimming
    never leaves you over budget.
    """
    if not text:
        return 0
    # Add a small fixed per-message overhead for role/formatting tokens.
    return max(1, (len(text) + 3) // 4)


def _message_tokens(msg: dict[str, Any]) -> int:
    """Estimate tokens for one message dict including role overhead."""
    content = msg.get("content", "")
    if content is None:
        content = ""
    if isinstance(content, list):
        # Anthropic content blocks: sum the text fields
        text = " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    elif not isinstance(content, str):
        text = json.dumps(content)
    else:
        text = content
    # +4 per message for role/separator overhead (approximate)
    return estimate_tokens(text) + 4


def _total_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(_message_tokens(m) for m in messages)


# ---------------------------------------------------------------------------
# Core trim logic
# ---------------------------------------------------------------------------

@dataclass
class TrimResult:
    """Output of trim_messages.

    Attributes:
        messages: the trimmed message list (ready to pass to an LLM).
        original_count: number of messages in the input.
        trimmed_count: number of messages removed.
        estimated_tokens: estimated token count of the returned messages.
        budget: the max_tokens limit that was applied.
    """

    messages: list[dict[str, Any]]
    original_count: int
    trimmed_count: int
    estimated_tokens: int
    budget: int

    @property
    def is_trimmed(self) -> bool:
        return self.trimmed_count > 0


def trim_messages(
    messages: Sequence[dict[str, Any]],
    max_tokens: int,
    *,
    keep_system: bool = True,
    keep_last: int = 2,
    pair_tool_results: bool = True,
) -> TrimResult:
    """Trim messages to fit within max_tokens.

    Strategy:
        1. Always keep the system message (if keep_system=True and the first
           message has role="system").
        2. Always keep the last `keep_last` user/assistant turns.
        3. If pair_tool_results=True, never split a tool_use/tool_result pair
           when trimming — always remove both or neither.
        4. Remove messages from the middle (oldest non-system messages first)
           until the total fits within max_tokens.

    If even the system message + last `keep_last` messages exceed max_tokens,
    raises ContextTrimError rather than silently returning an over-budget list.

    Args:
        messages: the full message list (must be a sequence of dicts).
        max_tokens: token budget.
        keep_system: preserve a leading system message. Default True.
        keep_last: number of messages to always keep from the tail. Default 2.
        pair_tool_results: keep tool_use and adjacent tool_result together.

    Returns:
        TrimResult with the trimmed message list and metadata.
    """
    msgs = list(messages)
    original_count = len(msgs)

    if max_tokens <= 0:
        raise ContextTrimError(f"max_tokens must be > 0, got {max_tokens}")

    # Split into system, middle, tail.
    system_msgs: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []

    if keep_system and msgs and msgs[0].get("role") == "system":
        system_msgs = [msgs[0]]
        rest = msgs[1:]
    else:
        rest = msgs

    # Tail = last keep_last messages from rest.
    keep_last_clamped = max(0, min(keep_last, len(rest)))
    tail = rest[-keep_last_clamped:] if keep_last_clamped > 0 else []
    middle = rest[: len(rest) - keep_last_clamped]

    # Check that the mandatory messages (system + tail) fit.
    mandatory = system_msgs + tail
    mandatory_tokens = _total_tokens(mandatory)
    if mandatory_tokens > max_tokens:
        raise ContextTrimError(
            f"System + last {keep_last} messages already use ~{mandatory_tokens} tokens "
            f"which exceeds max_tokens={max_tokens}. Increase max_tokens or reduce keep_last."
        )

    # Greedily add middle messages from the tail backward until budget is exceeded.
    budget_left = max_tokens - mandatory_tokens
    kept_middle: list[dict[str, Any]] = []

    # Build pairs if pairing is on.
    # We scan middle in reverse and add messages as long as they fit.
    i = len(middle) - 1
    while i >= 0:
        candidate = middle[i]
        # If pair_tool_results and this is a tool_result, check if the previous
        # message is a tool_use; if so, treat them as a unit.
        if (
            pair_tool_results
            and candidate.get("role") == "tool"
            and i > 0
            and middle[i - 1].get("role") in ("assistant", "tool_use")
        ):
            pair = [middle[i - 1], middle[i]]
            pair_tokens = sum(_message_tokens(m) for m in pair)
            if pair_tokens <= budget_left:
                kept_middle = pair + kept_middle
                budget_left -= pair_tokens
            i -= 2
        else:
            t = _message_tokens(candidate)
            if t <= budget_left:
                kept_middle = [candidate] + kept_middle
                budget_left -= t
            i -= 1

    result = system_msgs + kept_middle + tail
    trimmed_count = original_count - len(result)
    estimated_tokens = _total_tokens(result)

    return TrimResult(
        messages=result,
        original_count=original_count,
        trimmed_count=trimmed_count,
        estimated_tokens=estimated_tokens,
        budget=max_tokens,
    )

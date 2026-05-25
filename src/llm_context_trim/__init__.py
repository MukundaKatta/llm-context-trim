"""llm-context-trim: trim LLM message lists to a token budget.

Public API:
    trim_messages(messages, max_tokens, *, keep_system=True, keep_last=2) -> TrimResult
    estimate_tokens(text) -> int
    TrimResult         — messages, original_count, trimmed_count, estimated_tokens, budget
    ContextTrimError   — raised when mandatory messages already exceed budget
"""

from .core import ContextTrimError, TrimResult, estimate_tokens, trim_messages

__all__ = ["trim_messages", "estimate_tokens", "TrimResult", "ContextTrimError"]
__version__ = "0.1.0"

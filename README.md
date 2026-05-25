# llm-context-trim

Trim LLM message lists to a token budget — always keeps the system prompt and your last N turns. Zero runtime dependencies.

```bash
pip install llm-context-trim
```

## Why

Long Hermes agent loops accumulate messages. Eventually the full conversation exceeds the model's context window. You need to trim it before the next call. `llm-context-trim` does that in one function while guaranteeing the system prompt and most recent turns are never dropped.

## Usage

```python
from llm_context_trim import trim_messages

messages = [
    {"role": "system", "content": "You are a research agent."},
    # ... hundreds of older turns ...
    {"role": "user", "content": "current question"},
]

result = trim_messages(messages, max_tokens=4096)

print(f"Trimmed {result.trimmed_count} messages")
print(f"Estimated tokens: {result.estimated_tokens}")

# Pass result.messages to your next LLM call
response = client.messages.create(
    model="claude-sonnet-4-6",
    messages=result.messages,
    max_tokens=1024,
)
```

## What gets kept

1. **System message** — always kept (disable with `keep_system=False`)
2. **Last N messages** — always kept (default `keep_last=2`)
3. **Middle messages** — kept if they fit in the remaining budget, newest first

## API

```python
result = trim_messages(
    messages,          # list of role/content dicts
    max_tokens=4096,   # token budget
    keep_system=True,  # preserve leading system message
    keep_last=2,       # always keep this many messages from the tail
    pair_tool_results=True,  # never split tool_use/tool_result pairs
)

result.messages          # trimmed list (ready for LLM)
result.original_count    # len(messages) before trim
result.trimmed_count     # messages removed
result.estimated_tokens  # heuristic token count of result.messages
result.is_trimmed        # True if any messages were removed
```

## Token estimation

Uses a simple heuristic (chars / 4 + per-message overhead). No tokenizer dependency. Deliberately conservative — it may over-estimate slightly to avoid going over budget.

For precise token counts, measure with your model's tokenizer and pass the result as `max_tokens`.

## Error handling

Raises `ContextTrimError` if the system prompt + last `keep_last` messages already exceed `max_tokens`. This means there is no valid trim — you must either increase the budget or reduce `keep_last`.

## Handles Anthropic content blocks

Messages with `"content": [{"type": "text", "text": "..."}]` are handled — the text fields are concatenated for token estimation.

## Testing

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
# 19 passed
```

Zero runtime dependencies. Python 3.10+. MIT license.

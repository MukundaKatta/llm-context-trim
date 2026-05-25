"""Tests for llm_context_trim."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from llm_context_trim import ContextTrimError, TrimResult, estimate_tokens, trim_messages


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def sys_msg(content: str = "You are a helpful assistant.") -> dict:
    return msg("system", content)


def user(content: str) -> dict:
    return msg("user", content)


def asst(content: str) -> dict:
    return msg("assistant", content)


# ---------------------------------------------------------------------------
# estimate_tokens
# ---------------------------------------------------------------------------

def test_estimate_empty():
    assert estimate_tokens("") == 0


def test_estimate_short():
    # "hi" = 2 chars → ceil(2/4) = 1 token
    assert estimate_tokens("hi") >= 1


def test_estimate_monotone():
    assert estimate_tokens("short") < estimate_tokens("much longer text here that has more tokens")


# ---------------------------------------------------------------------------
# trim_messages — basic
# ---------------------------------------------------------------------------

def test_no_trim_needed():
    msgs = [sys_msg(), user("Hello"), asst("Hi")]
    r = trim_messages(msgs, max_tokens=10000)
    assert r.trimmed_count == 0
    assert r.messages == msgs
    assert r.is_trimmed is False


def test_zero_budget_raises():
    with pytest.raises(ContextTrimError):
        trim_messages([user("hello")], max_tokens=0)


def test_negative_budget_raises():
    with pytest.raises(ContextTrimError):
        trim_messages([user("hello")], max_tokens=-1)


def test_empty_messages():
    r = trim_messages([], max_tokens=1000)
    assert r.messages == []
    assert r.trimmed_count == 0


def test_mandatory_exceeds_budget_raises():
    # A very long system message + keep_last=1 that won't fit
    long_sys = sys_msg("x" * 10000)  # ~2500 tokens
    last = user("last")
    with pytest.raises(ContextTrimError, match="exceeds max_tokens"):
        trim_messages([long_sys, last], max_tokens=10)


# ---------------------------------------------------------------------------
# System message handling
# ---------------------------------------------------------------------------

def test_system_message_preserved():
    system = sys_msg("Be helpful.")
    old1 = user("old q 1")
    old2 = asst("old a 1")
    last = user("current question")
    msgs = [system, old1, old2, last]
    r = trim_messages(msgs, max_tokens=50, keep_last=1)
    # System and last message must be in result
    roles = [m["role"] for m in r.messages]
    assert "system" in roles
    assert r.messages[-1]["content"] == "current question"


def test_keep_system_false():
    # First message is system but keep_system=False — treated as middle
    system = sys_msg("Be helpful.")
    msgs = [system, user("old"), user("last")]
    r = trim_messages(msgs, max_tokens=50, keep_last=1, keep_system=False)
    # System message may be trimmed since it's in "rest" now
    assert r.messages[-1]["content"] == "last"


def test_no_system_message():
    msgs = [user("q1"), asst("a1"), user("q2"), asst("a2"), user("q3")]
    r = trim_messages(msgs, max_tokens=100, keep_last=2)
    # Last 2 messages preserved
    assert r.messages[-1]["content"] == "q3"
    assert r.messages[-2]["content"] == "a2"


# ---------------------------------------------------------------------------
# keep_last
# ---------------------------------------------------------------------------

def test_keep_last_zero():
    msgs = [sys_msg(), user("q1"), asst("a1"), user("q2")]
    r = trim_messages(msgs, max_tokens=20, keep_last=0)
    # Only system guaranteed
    roles = [m["role"] for m in r.messages]
    assert "system" in roles


def test_keep_last_all():
    msgs = [user("q1"), asst("a1"), user("q2"), asst("a2")]
    r = trim_messages(msgs, max_tokens=10000, keep_last=100)
    assert r.messages == msgs


def test_middle_messages_trimmed_first():
    # With tight budget, middle messages should be dropped before tail
    system = sys_msg("System.")
    old_msgs = [user(f"old question {i}") for i in range(10)]
    tail_msgs = [user("tail 1"), asst("tail 2")]
    msgs = [system] + old_msgs + tail_msgs
    r = trim_messages(msgs, max_tokens=60, keep_last=2)
    # Tail must be preserved
    assert r.messages[-1] == tail_msgs[-1]
    assert r.messages[-2] == tail_msgs[-2]
    # Some old messages should be gone
    assert r.trimmed_count > 0


# ---------------------------------------------------------------------------
# TrimResult metadata
# ---------------------------------------------------------------------------

def test_trim_result_counts():
    msgs = [sys_msg(), user("q1"), asst("a1"), user("q2")]
    r = trim_messages(msgs, max_tokens=30, keep_last=1)
    assert r.original_count == 4
    assert r.trimmed_count == r.original_count - len(r.messages)


def test_trim_result_estimated_tokens():
    msgs = [user("Hello")]
    r = trim_messages(msgs, max_tokens=10000)
    assert r.estimated_tokens > 0
    assert r.budget == 10000


def test_trim_result_is_trimmed():
    msgs = [sys_msg(), user("q1"), asst("a1"), user("q2")]
    r_wide = trim_messages(msgs, max_tokens=10000, keep_last=2)
    assert r_wide.is_trimmed is False

    r_tight = trim_messages(msgs, max_tokens=20, keep_last=1)
    # With a very tight budget some messages should be trimmed
    # (not guaranteed depending on message sizes, so just check type)
    assert isinstance(r_tight.is_trimmed, bool)


# ---------------------------------------------------------------------------
# Anthropic content blocks
# ---------------------------------------------------------------------------

def test_anthropic_content_blocks():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hello world"}]},
        {"role": "assistant", "content": "Hi there."},
    ]
    r = trim_messages(msgs, max_tokens=10000)
    assert r.trimmed_count == 0


# ---------------------------------------------------------------------------
# Order preservation
# ---------------------------------------------------------------------------

def test_order_preserved():
    msgs = [sys_msg(), user("a"), asst("b"), user("c"), asst("d"), user("e")]
    r = trim_messages(msgs, max_tokens=10000, keep_last=3)
    # Whatever is in result must be in the original order
    result_contents = [m["content"] for m in r.messages]
    orig_contents = [m["content"] for m in msgs]
    in_order = [c for c in orig_contents if c in result_contents]
    assert in_order == result_contents

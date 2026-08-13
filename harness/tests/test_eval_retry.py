"""
Tests for the evaluator's transient-error retry wrapper.

Gemini's OpenAI-compat endpoint intermittently returns HTTP 200 with an error BODY
("status": "UNAVAILABLE" / "high demand" / RESOURCE_EXHAUSTED) instead of a >=400 status,
which bypasses GA's status-code retry and is scored as a wrong answer (the 503 noise that
swamped the drift smoke). `_ask_with_retry` catches these in our wrapper and retries; a real
answer must pass through untouched so determinism is preserved.
"""
from __future__ import annotations

import sys
from pathlib import Path

MODULES = Path(__file__).resolve().parents[1] / "modules"
sys.path.insert(0, str(MODULES))

import evaluator  # noqa: E402
from evaluator import _looks_transient, _ask_with_retry, _looks_truncated  # noqa: E402

# The real error body observed in logs/e5_run_20260713_162707.json.
_REAL_503 = (
    '[\n  {\n    "error": {\n      "code": 503,\n'
    '      "message": "This model is currently experiencing high demand. '
    'Spikes in demand are usually temporary. Please try again later.",\n'
    '      "status": "UNAVAILABLE"\n    }\n  }\n]'
)


def test_classifies_error_body_as_transient():
    assert _looks_transient(_REAL_503)
    assert _looks_transient("")  # empty stream from an upstream error
    assert _looks_transient("!!!Error: HTTP 503: upstream unavailable")
    assert _looks_transient("Server overloaded, please try again later")


def test_real_answer_is_not_transient():
    assert not _looks_transient("@mean_fare[34.65]")
    assert not _looks_transient("@correlation_coefficient[0.21]")
    # A code block is a legitimate first-turn reply, not an error.
    assert not _looks_transient("```python\nimport pandas as pd\nprint(df['Fare'].mean())\n```")


def test_retry_recovers_after_transient(monkeypatch):
    monkeypatch.setattr(evaluator._t if hasattr(evaluator, "_t") else __import__("time"),
                        "sleep", lambda s: None, raising=False)
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: None)

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        return _REAL_503 if calls["n"] < 3 else "@answer[1.0]"

    out = _ask_with_retry(flaky, max_attempts=6, base_delay=0.01)
    assert out == "@answer[1.0]"
    assert calls["n"] == 3  # failed twice, succeeded on the third


def test_retry_exhausts_and_returns_last(monkeypatch):
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: None)

    def always_bad():
        return _REAL_503

    out = _ask_with_retry(always_bad, max_attempts=3, base_delay=0.01)
    # Exhausted: returns the (still-transient) reply so the task scores wrong, no crash.
    assert _looks_transient(out)


def test_truncation_detection():
    mt = 2048
    # A short answer with an @answer token is NOT truncated.
    assert not _looks_truncated("@mean_fare[34.65]", mt)
    # A long reply with NO @answer token = a runaway capped mid-generation.
    assert _looks_truncated("x" * 8000, mt)
    # Long but carrying an @answer token -> not a cut-off.
    assert not _looks_truncated("@a[1]" + "x" * 8000, mt)
    # Empty / medium replies are not truncations.
    assert not _looks_truncated("", mt)
    assert not _looks_truncated("y" * 500, mt)


def test_exception_mid_stream_is_retried(monkeypatch):
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: None)

    calls = {"n": 0}

    def raises_then_ok():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("stream reset")
        return "@answer[2.0]"

    out = _ask_with_retry(raises_then_ok, max_attempts=4, base_delay=0.01)
    assert out == "@answer[2.0]"
    assert calls["n"] == 2

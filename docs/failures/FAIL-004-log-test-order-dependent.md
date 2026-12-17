# FAIL-004: Logging test passed alone and failed in the full suite

- **Date:** 2026-12-17
- **Category:** bug (test isolation)
- **Severity:** cosmetic (test only), but it would have made CI flaky

## Symptom

`test_json_logs_carry_run_id` passed with `pytest tests/test_decision_logs_tracking.py` and
failed under `pytest` for the whole suite: the captured stderr did not contain the JSON line.

## How it was detected

The first full coverage run.

## Root cause

`configure_logging()` is idempotent: it attaches one `StreamHandler(sys.stderr)` the first time
it is called. An earlier test (the CLI tests) called it first, while pytest's capture had
swapped `sys.stderr` for a different object. The later test's `capsys` never saw that
handler's output.

## Fix

The test attaches its own `StringIO` handler with the same `JsonFormatter` and asserts the
idempotence separately (exactly one gutteil handler after two calls).

## Prevention

Tests that inspect logs never rely on a global handler created elsewhere.

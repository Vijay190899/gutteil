# FAIL-006: Results would have recorded the commit current at the end of a two-hour run

- **Date:** 2026-12-17
- **Category:** bug (provenance)
- **Severity:** would have produced wrongly labelled results

## Symptom

`run_metadata()` called `git rev-parse HEAD` when the results file was written. EXP-001 runs
for about two hours while documentation is committed in parallel, so the recorded SHA would
have pointed at a later commit (or carried `-dirty`) than the code that produced the numbers.

## How it was detected

Review of the provenance block before launching the long run.

## Root cause

Provenance was collected at write time rather than at start time.

## Fix

The runners capture `git_sha()` when they start and pass it as `code_version`
(commit `44b03e9`). The same SHA is the MLflow tag of every run.

## Prevention

`run_metadata` documents the rule; EXP records quote the SHA from the results file.

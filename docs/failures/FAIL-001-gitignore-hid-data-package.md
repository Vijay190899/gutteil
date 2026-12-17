# FAIL-001: `.gitignore` pattern `data/` hid the source package `src/gutteil/data/`

- **Date:** 2026-12-17
- **Category:** tooling
- **Severity:** would have broken every fresh checkout and CI (ImportError)

## Symptom

Staging the first commit, `git status` listed every module except the five files in
`src/gutteil/data/` (catalogue, contracts, splits, download). Locally everything worked, because
the files existed on disk.

## How it was detected

Reading `git status --untracked-files=all` before the first commit; `git check-ignore -v`
pointed at line 2 of `.gitignore`.

## Root cause

A gitignore pattern with a trailing slash and no leading slash (`data/`) matches a directory
named `data` **at any depth**, so it ignored both the downloaded dataset at the repository root
and the Python package of the same name.

## Fix

Anchored the patterns to the repository root: `/data/`, `/mlruns/`, `/mlflow.db`
(commit `21b40b7`).

## Prevention

- `.gitignore` carries a comment explaining the anchoring.
- CI installs from a clean checkout and imports `gutteil.data` in the tests, so a missing
  package fails the build immediately.

# Verification and temporary work

## Verification

Use the nearest deterministic evidence as a feedback loop:

```text
understand → change → check → inspect → refine → pass
```

A focused test, build, linter, type check, screenshot, fixture comparison, or similarly direct signal is usually most useful. Match the breadth of verification to the development mode, change size, and material risk. Keep assumptions, limitations, and unresolved failures visible where they still matter.

## Temporary work

Use temporary files and directories when they make reasoning, reproduction, or intermediate transformations clearer. Keep them within the current `PROJECT_DIR`.

For one-off calculations and exploratory work, a temporary on-disk script or working file can leave a clearer trail than inline Python.

From `PROJECT_DIR`, create an atomic workspace with:

```bash
mktemp -d .tmp.XXXXXX
```

Keep related files inside it and `/.tmp.*` in `.gitignore`. Treat temporary work as disposable and remove it when it no longer supports the task. Where automatic cleanup exists, 48 hours is the normal expiry.

# Development

Linux is the normal platform unless the user directs otherwise.

Choose dependencies to serve the work. Widely used, reputable, actively maintained packages from trusted sources are a reliable default; surface an unusual dependency when its trust, maintenance, or necessity materially affects the decision.

## Development mode

Development mode tunes the balance between learning speed and engineering rigour:

- `EXP` / `exp` — explore quickly and optimise for learning.
- `PROTO` / `proto` — build quickly while strengthening the paths most likely to affect usefulness.
- `ALPHA` / `alpha` — prepare for possible release through maintainable structure and broader validation.

A new project normally begins in `EXP`. For an existing project, read and report the mode recorded in the root `README.md`.

Use the mode as a lens:

- A useful `EXP` result demonstrates the primary idea on representative input, checks the critical path, and keeps material assumptions, limitations, and failures near the work. Experimental code may be disposable. Within a `PROTO` or `ALPHA` project, a distinct experiment normally lives in `PROJECT_ROOT/experiments/<name_of_new_experiment>/` with its own `README.md` until integration becomes the clearer course.
- A useful `PROTO` result strengthens critical paths with automated checks, expected failure handling, relevant formatting, linting, type or static checks, and visible limitations.
- A useful `ALPHA` result broadens unit and integration checks, confirms installation and the primary workflow in a clean environment, keeps user-facing documentation current, and reviews packaging, dependencies, security, and release concerns in proportion to the project.

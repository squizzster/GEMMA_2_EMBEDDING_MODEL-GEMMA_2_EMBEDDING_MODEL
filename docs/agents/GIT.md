# Git

Each `PROJECT_DIR` carries its own Git repository.

Commit source, configuration, and durable project knowledge. Keep generated output, runtime state, caches, and local data within the project and outside version control.

Use `gh` for the usual GitHub workflow. For a new project, confirm authentication with `gh auth status`, create the repository named `PROJECT_DIR-PROJECT_NAME`, and connect it as `origin`.

A common route is:

```text
main → feature branch → commits → tests → pull request → review → merge → main
```

Within this vocabulary, an unqualified user instruction to push, such as `push` points to completing that review-and-merge route.
Where a user `push only without merge` names a literal direct push; clearer wording from the user sets the route.

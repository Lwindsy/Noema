# Repository workflow

- Keep `main` as the publishable branch. Write all source comments and docstrings in English on `main` and in any changes intended for a remote.
- Keep `CN_learn` local for study and development. Chinese source comments and docstrings are allowed on this branch. Do not push it or merge its comment translations into a publishable branch.
- Keep executable code identical between `main` and its corresponding `CN_learn` snapshot. When moving functional changes from `CN_learn` to `main`, use English comments and docstrings.
- Treat prompts, API schemas, user-facing strings, and data as runtime content. Do not translate them as source comments.
- Before publishing, verify that the outgoing source comments and docstrings are English. Preserve this workflow when making future changes.

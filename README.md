# sysrev-search

Reproducible, exhaustive search phase for systematic reviews: query building, multi-source search, dedup, citation chasing, PRISMA-S log.

## Setup

```bash
uv sync
uv run pre-commit install
```

### First push to GitHub: protect `main`

CI only reports failures; branch protection is what blocks broken code from `main`.
On GitHub: **Settings → Branches → Add branch ruleset** (or "Add rule") for `main`:

- Require a pull request before merging
- Require status checks to pass: `quality`, `security`
- Block force pushes

Or with the GitHub CLI (after the first CI run, so the checks exist):

```bash
gh api -X PUT repos/{owner}/{repo}/branches/main/protection \
  -F required_status_checks[strict]=true \
  -f "required_status_checks[contexts][]=quality" \
  -f "required_status_checks[contexts][]=security" \
  -F enforce_admins=false -F required_pull_request_reviews=null \
  -F restrictions=null -F allow_force_pushes=false
```

## Development

```bash
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
uv run pyright           # type check
uv run lint-imports      # architecture contracts
```

## Release

```bash
uv version --bump minor              # or patch / major
git commit -am "chore: release v$(uv version --short)"
git tag "v$(uv version --short)" && git push && git push --tags
```

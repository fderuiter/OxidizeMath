# Architectural Decision Records (ADRs)

This directory stores accepted Architectural Decision Records for OxidizeMath (see the [Documentation Index](../README.md) and [Contributing Guide](../../CONTRIBUTING.md) for full repository contribution rules).

## Automatic Discovery & Conflict-Free Workflow

`docs/adr/README.md` is intentionally **static in git**. Do **not** append per-ADR links to `docs/adr/README.md` or `docs/README.md`:

- Parallel pull requests adding distinct `docs/adr/YYYYMMDD-<slug>.md` files touch disjoint paths and merge cleanly on GitHub without custom `.gitattributes` merge drivers or post-merge commits to `main`.
- `cargo run -p unified_verification -- verify-records` (invoked automatically by `batch-static`, `lint-staged`, and `lint-push`) discovers and validates every `docs/adr/*.md` file directly from the directory and git diff.
- GitHub Pages (`deploy-pages`) renders a browsable static HTML catalog at `adr/index.html` inside the deployed Pages artifact without committing generated index files to git.

## Authoring Rules

When a commit or pull request adds `> 5` non-comment, non-blank Rust lines across core workspace crates (`crates/`, `oxidizemath/`, `math_explorer/`, or `apps/math_explorer_gui/`), include a new ADR file `docs/adr/YYYYMMDD-<slug>.md` satisfying:

1. **Filename convention**: `YYYYMMDD-<kebab-case-slug>.md` using a valid Gregorian calendar date (`>= 19700101`) and a unique lowercase ASCII kebab-case `<slug>` (`[a-z0-9]+(-[a-z0-9]+)*`) across all dated ADRs. Legacy 4-digit `0001`–`0046` prefixes are frozen; new 4-digit ADR filenames are rejected.
2. **Required headings**: Every ADR must contain a top-level `# <Title>` heading and a non-empty `## Status` section outside fenced code blocks (typically followed by `## Context`, `## Decision`, and `## Consequences`). Optional YAML frontmatter (`--- ... ---`), if used, must be properly closed and non-empty.
3. **Browsing local records**: List all records chronologically with `ls -1 docs/adr/` or inspect recent architectural history with `git log --stat -- docs/adr/`.

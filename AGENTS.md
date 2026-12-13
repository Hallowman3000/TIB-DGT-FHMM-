# Working agreements

Use the existing checkout in this isolated cloud task. Create a worktree only if explicitly requested. Run commands from the repository root with the interpreter described in README.md.

Read docs/research.md and the supplied sources before changing model assumptions. Map changes to a source section or state the derivation and restrictions explicitly. Do not carry over previous HHMM assumptions. Keep research, ingestion, implementation, validation, testing and independent review notes separate. Each should list evidence, assumptions, tests executed and unresolved questions.

Run `python -m pytest -q` and `python -m fhmm.experiment` after relevant changes. Never tune against the evaluation path. Record seeds, partitions, stopping criteria, failed starts, numerical diagnostics and ambiguity in reports/experiments.md. Keep synthetic results separate from historical checks.

Keep new raw files and databases outside Git. Never delete existing user data. Validate the complete input before publishing a count or fitting. On failure use fhmm.issues.record_failure, review diagnostics for sensitive data and update reports/failures.md. Keep unrelated checks running. Mark unavailable inputs BLOCKED and untested claims UNVERIFIED. Retain each issue and link evidence before closing it.

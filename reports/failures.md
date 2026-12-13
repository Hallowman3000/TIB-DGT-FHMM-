# Failure register

Every JSON file in [issues](issues/) is a separate register entry. Inspect the entire directory for new runs. Retain the identifier and original observation when adding a resolution and evidence from a successful rerun.

| Component | Status | Evidence and next action |
|---|---|---|
| Local tick observations | BLOCKED | [FHMM-f2e07ed777ca4d8bb3e588fa31ed5d7f](issues/FHMM-f2e07ed777ca4d8bb3e588fa31ed5d7f.json). Supply a locally mounted file and confirm time convention, schema and uniqueness before rerunning. |

Invalid fixtures deliberately passed to negative tests exercise error handling in temporary directories. They make no claim about external data.

## Resolved review findings

[REV-001](review.md) affected expected transition counts at extreme scales. The estimator now aborts on lost normalization. This safeguard records a numerical failure when encountered by the experiment CLI. It does not recover an estimate for that input.

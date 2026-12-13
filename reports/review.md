# Independent research and code review

Reviewed the supplied texts against the traceability document. Martin K §§2.1–3.2 supports the product transition law, Gaussian limit and forward likelihood. Common noise and the least-squares update are explicit restrictions. The absorption recurrence in Chen et al. §2.2 concerns a different process. The companion's p. 2 warning about the loss of tick order applies to the bar inventory.

The model uses row transitions and joint posterior counts. The synthetic experiment selects on training likelihood before simulating a separate evaluation path. Replaying `python -m fhmm.experiment` reproduced start index 2 and mean log density −1.657994 to six decimals. The chain orientation assumes ordered, distinct binary contrasts. One well-separated simulation leaves weak identification, alternative noise laws and real-data performance **UNVERIFIED**.

With temporary CSVs and one row per batch, both Arrow and DuckDB rejected a repeated timestamp, two timezone representations of one instant and a missing numeric value in the second batch. These checks assume a single series with strictly increasing times. Real ticks are **BLOCKED**. No source results or tick-level claims were independently replicated.

## REV-001

| Field | Finding |
|---|---|
| Affected component | Joint transition posterior in FHMM.infer |
| Severity | High |
| Expected behaviour | A sequence of length two contributes one transition. Report numerical loss if that invariant fails. |
| Observed behaviour | With uniform initial states, effects 0 and 1, zero intercept, unit sigma, both rows transitioning to state zero and observations [0.5, 1e10], the returned transition mass was 2. Huge log densities erased small normalizing terms. |
| Error message | Originally silent. The corrected implementation raises FloatingPointError with “lost transition posterior normalization”. |
| Tests attempted | Repeated with final observations 1e5, 1e8 and 1e10 in tests/test_extreme.py. All three now raise. The ordinary control with final observation 1 retained unit mass to rounding. |
| Required manual intervention | None for detection. Investigate observation scale and parameters before rerunning an affected experiment. |
| Current resolution status | RESOLVED for detection, verified by independent rerun. Extreme inputs can still exceed floating-point precision. |

The test suite passed locally with `/workspace/fhmm-env/bin/python -m pytest -q`. This covers software behaviour, with no inference about general statistical validity.

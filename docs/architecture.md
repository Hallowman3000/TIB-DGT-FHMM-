# Architecture and evidence boundaries

The project has two independent entry points. No historical series enters the synthetic experiment.

1. **Local validation** uses `fhmm.data.batches` to read one ordered series. CSV parsing uses Arrow blocks, Parquet reads selected columns in batches. Each batch yields a timestamp and requested numeric fields. The last timestamp carries across boundaries. Enforcing strict increase detects adjacent repeats and rejects any later recurrence as disorder. A gap can be a legitimate closure. No calendar or expected cadence is assumed.
2. **Synthetic research** uses `fhmm.experiment` to draw training observations, initialize several fits and select on training likelihood. It then draws an independent evaluation path. The experiment knows the generator and evaluates estimated parameters and filtered state probabilities. The estimator receives only observations. See [model assumptions](research.md).

`fhmm.model.FHMM` expands independent finite chains into a joint state space. An additive observation mean ties emission parameters across joint states. Estimation returns a new fitted model and likelihood history. Dense inference is intended for small experiments and materializes sequence-dependent arrays. Streaming validation does not bound inference memory. Passing chunks independently to the estimator would reset state probabilities.

`fhmm.issues` writes a separate JSON issue for each CLI failure. Library consumers must catch exceptions at their own experiment boundary. A stream can fail after yielding an initial prefix, so publish results only after exhaustion. For optional DuckDB counts, the validated Arrow stream feeds an in-memory connection.

A historical experiment would require explicit sampling rules, timezone provenance, a documented observation transform, and a time-ordered split before learning any preprocessing parameters. Simultaneous ticks need a documented ordering policy before ingestion. No historical model experiment is registered.

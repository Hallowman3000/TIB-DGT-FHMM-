# Factorial hidden Markov models for time series

This independent Python framework fits small factorial hidden Markov models to synthetic sequences. Each latent chain evolves independently. Their state effects add to the mean of a scalar Gaussian observation with shared variance. A separate reader validates local time series.

## Run the research workflow

From the repository root in the prepared cloud environment, activate the Python 3.12 environment and run the tests and experiment.

```bash
source /workspace/fhmm-env/bin/activate
python -m pytest -q
python -m fhmm.experiment
```

For a fresh local installation with Python 3.12, run `python -m venv .venv`, then `source .venv/bin/activate` and `python -m pip install -r requirements-dev.txt`. The smaller `requirements.txt` omits pytest and the optional DuckDB integration. No server or credentials are required.

SYN-001 prints JSON with the seeds, training likelihoods, convergence diagnostics and independent evaluation metrics. The example has two binary chains with well-separated means. See the [experiment register](reports/experiments.md) for the protocol and limits on interpretation. Exact inference costs quadratic time per observation in the number of joint states. The implementation caps this number at 1,024.

## Validate one local series

```bash
python -m fhmm.data "DATA/m5 Dukascopy Bars/EURUSD_M5_ASK_5years.csv" --values open high low close volume
```

For an external file, set `FHMM_DATA_PATH` to its local path and run `python -m fhmm.data --timestamp time --values close`, adapting the fields to the source. CSV and Parquet share the same validation rules. Use `--delimiter tab` for tab-separated CSV or `--duckdb` for an in-memory SQL count. The [validation report](reports/data.md) describes timestamp rules, projections and reproduction commands for both bar sources.

Keep new raw data outside the checkout. Ignore rules exclude common raw and database formats. The original checkout already tracks M5 bars and metadata. Those files remain unchanged. Full tick validation is **BLOCKED** pending a local source and a confirmed timestamp policy. Check [open failures](reports/failures.md) before relying on an input.

## Evidence

- [Research traceability](docs/research.md) and [architecture](docs/architecture.md)
- [Model implementation](reports/model.md) and [software testing](reports/testing.md)
- [Independent review](reports/review.md) and [working agreements](AGENTS.md)

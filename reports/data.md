# Local data validation

## Scope and evidence

The ingestion agent checked all 24 existing five-minute bar files in the checkout at 492f00c. All 7,585,004 rows passed **structural validation** of the fields selected below. Counts are observations per file, including each side separately. These checks establish neither provenance nor predictive value.

| Instrument | Dukascopy ASK | Dukascopy BID | MetaTrader |
|---|---:|---:|---:|
| EURUSD | 372919 | 372919 | 218851 |
| GBPUSD | 374258 | 374258 | 218846 |
| USDCAD | 374172 | 374172 | 218842 |
| USDCHF | 373864 | 373864 | 218838 |
| USDJPY | 374329 | 374329 | 218827 |
| USOIL | 354428 | 354428 | 207875 |
| XAGUSD | 354580 | 354580 | 208048 |
| XAUUSD | 354853 | 354853 | 208071 |

Reproduce from the repository root with the environment active.

```bash
for path in DATA/m5\ Dukascopy\ Bars/*.csv; do
    python -m fhmm.data "$path" --values open high low close volume
done
for path in DATA/m5\ MetaTrader\ Bars/*.csv; do
    python -m fhmm.data "$path" --timestamp timestamp_utc --delimiter tab \
      --values '<OPEN>' '<HIGH>' '<LOW>' '<CLOSE>' '<TICKVOL>' '<VOL>' '<SPREAD>' utc_offset_hours
done
```

The optional in-memory DuckDB count via `--duckdb` independently exercised the reader integration on MetaTrader EURUSD (218851 rows). DuckDB counts already validated Arrow batches. It does not check data quality independently.

**Full tick validation remains BLOCKED**. No tick files or configured tick path were found. See the failure register. Bars were never substituted for ticks. No real Parquet file was available for validation.

## Contract and limitations

- Pass a local CSV or Parquet file by path or set `FHMM_DATA_PATH` for the CLI. Default projection is `time,close`. Use one series per file. Schema checks cover requested fields and duplicate headers. Extra columns are excluded, including MetaTrader's local date and time.
- Supply ISO timestamps or native Parquet timestamps. Text years are restricted to 1678–2261 to avoid overflow at nanosecond resolution. Offset-aware timestamps normalize to UTC. Dukascopy timestamps remain naive and cannot safely be aligned with UTC without independent timezone evidence.
- Timestamps must strictly increase. Adjacent ties fail as duplicates. Any nonadjacent repeat entails a decrease and also fails validation. Distinct events sharing a timestamp require a separate sequencing policy before tick research. Gaps, calendar completeness, cross-file alignment, OHLC inequalities and source authenticity remain unverified.
- Selected numeric fields must convert to finite float64. Missing values cause rejection without interpolation. Streaming memory scales with the input block, output batch and reader metadata. CSV uses Arrow's default block size. Exceptionally long records may require preprocessing.
- `fhmm.data.batches` yields Arrow record batches. Errors can arise after earlier batches have been yielded. Exhaust `validate` against the same immutable input before committing downstream results. The CLI writes a unique issue under `reports/issues/` on failure and returns nonzero. Library callers must catch failures and record them in their experiment context.

## Synthetic checks

`python -m pytest -q tests/test_data.py` passed 15 cases with DuckDB installed. Temporary CSV and Parquet fixtures cover valid projection, missing fields and values, duplicate headers, malformed and out-of-range dates, mixed timezone conventions, ordering, cross-batch ties, nonfinite numbers, empty input, DuckDB and CLI failure recording. These fixtures do not establish tick-data availability.

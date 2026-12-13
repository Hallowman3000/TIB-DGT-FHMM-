"""Read a single strictly time-ordered local series. Exhaust streams before use."""
import argparse
from itertools import chain
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq


def _read(path, fields, delimiter, batch_size):
    if path.suffix.lower() == ".csv":
        with csv.open_csv(
            path,
            parse_options=csv.ParseOptions(delimiter=delimiter, ignore_empty_lines=False),
            convert_options=csv.ConvertOptions(
                column_types=dict.fromkeys(fields, pa.string()),
                strings_can_be_null=True,
            ),
        ) as reader:
            _check_schema(reader.schema.names, fields)
            for block in reader:
                for start in range(0, len(block), batch_size):
                    yield block.slice(start, batch_size)
    elif path.suffix.lower() == ".parquet":
        with pq.ParquetFile(path) as reader:
            _check_schema(reader.schema_arrow.names, fields)
            yield from reader.iter_batches(batch_size=batch_size, columns=fields)
    else:
        raise ValueError("expected a local .csv or .parquet file")


def _check_schema(names, fields):
    if len(set(names)) != len(names):
        raise ValueError("duplicate column names")
    missing = set(fields).difference(names)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")


def _times(column):
    if pa.types.is_timestamp(column.type):
        return column.cast(pa.timestamp("ns", "UTC" if column.type.tz else None))
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        raise ValueError("timestamps must be ISO strings or native timestamps")
    # Arrow parses out-of-range nanosecond strings with integer wraparound.
    years = pc.utf8_slice_codeunits(column, 0, 4).cast(pa.int32())
    bounds = pc.min_max(years).as_py()
    if bounds["min"] < 1678 or bounds["max"] > 2261:
        raise ValueError("timestamp outside supported years 1678–2261")
    try:
        return column.cast(pa.timestamp("ns"))
    except pa.ArrowInvalid:
        return column.cast(pa.timestamp("ns", "UTC"))


def batches(path, *, timestamp="time", values=("close",), delimiter=",", batch_size=65536):
    """Yield projected timestamp[ns] and finite float64 fields in input order."""
    fields = [timestamp, *values]
    if isinstance(values, str) or len(fields) < 2 or len(set(fields)) != len(fields):
        raise ValueError("supply distinct timestamp and numeric fields")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    last = None
    time_type = None
    for block in _read(Path(path).expanduser(), fields, delimiter, batch_size):
        if not len(block):
            continue
        for name in fields:
            if block[name].null_count:
                raise ValueError(f"missing values in {name}")
        times = _times(block[timestamp])
        if time_type is not None and time_type != times.type:
            raise ValueError("mixed timezone-aware and naive timestamps")
        time_type = times.type
        ticks = times.cast(pa.int64()).to_numpy()
        if last == ticks[0] or (ticks[1:] == ticks[:-1]).any():
            raise ValueError("duplicate timestamp")
        if (last is not None and last > ticks[0]) or (ticks[1:] < ticks[:-1]).any():
            raise ValueError("out-of-order timestamp")
        last = ticks[-1]
        arrays = [times]
        for field in fields[1:]:
            value = block[field]
            if pa.types.is_boolean(value.type):
                raise ValueError(f"boolean field {field} is not numeric")
            numbers = value.cast(pa.float64())
            if not pc.all(pc.is_finite(numbers)).as_py():
                raise ValueError(f"non-finite values in {field}")
            arrays.append(numbers)
        yield pa.record_batch(arrays, names=fields)
    if last is None:
        raise ValueError("empty series")


def validate(path, *, duckdb=False, **options):
    """Return row count only after all batches pass validation."""
    stream = batches(path, **options)
    if not duckdb:
        return sum(map(len, stream))

    import duckdb as db

    first = next(stream)
    with pa.RecordBatchReader.from_batches(first.schema, chain([first], stream)) as reader:
        with db.connect(":memory:") as connection:
            connection.register("series", reader)
            return connection.execute("select count(*) from series").fetchone()[0]


def main(argv=None):
    from .issues import record_failure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=os.getenv("FHMM_DATA_PATH"))
    parser.add_argument("--timestamp", default="time")
    parser.add_argument("--values", nargs="+", default=["close"])
    parser.add_argument("--delimiter", default=",", help="single character or tab")
    parser.add_argument("--duckdb", action="store_true")
    args = parser.parse_args(argv)
    if args.delimiter == "tab":
        args.delimiter = "\t"
    try:
        if not args.path:
            raise ValueError("no path supplied and FHMM_DATA_PATH unset")
        count = validate(**vars(args))
    except Exception as exc:
        # Parser exceptions can include raw observations. Keep them out of reports.
        detail = str(exc) if type(exc) is ValueError else "input or reader unavailable or invalid"
        report = record_failure(
            "local series ingestion",
            "Readable, strictly ordered series with complete numeric fields",
            f"Validation stopped for {Path(args.path).name if args.path else 'unconfigured input'}",
            f"{type(exc).__name__}: {detail}",
            [f"Read {args.timestamp} and {args.values}, check schema, order, duplicates and values"],
            "Check local path, reader dependencies, delimiter, schema and source records. Rerun validation.",
        )
        parser.exit(1, f"Validation blocked. See {report}\n")
    print(f"Validated {count} rows")


if __name__ == "__main__":
    main()

"""Synthetic fixtures only. No external paths or market observations required."""
from datetime import datetime, timezone
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fhmm.data import batches, main, validate


@pytest.fixture
def local(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("time,close\n2025-01-01,3\n2025-01-02,5\n")
    return path


def test_projection(local):
    first, second = batches(local, batch_size=1)
    assert first["close"].to_pylist() == [3.0]
    assert second["time"].to_pylist() == [datetime(2025, 1, 2)]


@pytest.mark.parametrize(("content", "reason"), [
    ("time,price\n2025-01-01,1", "missing columns"),
    ("time,close,close\n2025-01-01,1,1", "duplicate column"),
    ("time,close\n", "empty series"),
    ("time,close\n2025-01-01,\n", "missing values"),
    ("time,close\n,1", "missing values"),
    ("time,close\n2025-02-30,1", "parse"),
    ("time,close\n3025-01-01,1", "outside"),
    ("time,close\n2025-01-01,inf", "non-finite"),
    ("time,close\n2025-01-01,1\n2025-01-01,2", "duplicate timestamp"),
    ("time,close\n2025-01-02,1\n2025-01-01,2", "out-of-order"),
    ("time,close\n2025-01-02,1\n2025-01-03T00:00:00Z,2", "mixed timezone"),
])
def test_rejections(local, content, reason):
    local.write_text(content)
    with pytest.raises(ValueError, match=reason):
        validate(local, batch_size=1)


def test_parquet(tmp_path):
    path = tmp_path / "sample.parquet"
    t = datetime(2025, 1, 1, tzinfo=timezone.utc)
    pq.write_table(pa.table({"ts": [t], "v": [2]}), path)
    assert validate(path, timestamp="ts", values=["v"]) == 1
    pq.write_table(pa.table({"time": [t, t], "close": [1, 2]}), path, row_group_size=1)
    with pytest.raises(ValueError, match="duplicate"):
        validate(path, batch_size=1)


def test_duckdb(local):
    pytest.importorskip("duckdb")
    assert validate(local, duckdb=True, batch_size=1) == 2


def test_cli(local, monkeypatch, capsys):
    monkeypatch.chdir(local.parent)
    monkeypatch.setenv("FHMM_DATA_PATH", str(local))
    main([])
    assert "2 rows" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["absent.csv"])
    assert error.value.code == 1
    issue, = local.parent.glob("reports/issues/*.json")
    assert json.loads(issue.read_text())["resolution_status"] == "BLOCKED"

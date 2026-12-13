import json

from fhmm.issues import record_failure


def test_repeated_failure_preserves_both_records(tmp_path):
    args = ("input", "readable", "missing", FileNotFoundError("missing"),
            ["open"], "mount file")
    paths = {record_failure(*args, directory=tmp_path) for _ in range(2)}
    assert len(paths) == 2
    for path in paths:
        issue = json.loads(path.read_text())
        assert issue["issue_id"] == path.stem
        assert issue["resolution_status"] == "BLOCKED"
        assert issue["error_message"] == "missing"
        assert len(issue) == 10 and all(issue.values())

"""Append one independent, machine-readable report per failed check."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def record_failure(component, expected, observed, error, tests, intervention, *,
                   severity="high", status="BLOCKED", directory="reports/issues"):
    issue = {
        "issue_id": f"FHMM-{uuid4().hex}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "affected_component": component,
        "severity": severity,
        "expected_behaviour": expected,
        "observed_behaviour": observed,
        "error_message": str(error),
        "tests_attempted": tests,
        "required_manual_intervention": intervention,
        "resolution_status": status,
    }
    path = Path(directory) / (issue["issue_id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(issue, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")
    return path

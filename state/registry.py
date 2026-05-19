"""
Pipeline status registry backed by SQLite.

JSON files (case_status.json, pipeline_metadata.json) remain authoritative
for taskmanager compatibility.  This module is a fast queryable index over
those files, plus path tracking for archived / multi-drive data.

Typical usage
-------------
    from state.registry import open_registry, upsert_case, get_cases, export_csv

    conn = open_registry()
    upsert_case(conn, "case_00001_...", mesh_status="DONE", results_fetched=True)
    pending = get_cases(conn, results_fetched=True, postprocessed=False)
    conn.close()
"""

import csv
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

DEFAULT_DB = Path(__file__).parent / "pipeline.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_name             TEXT PRIMARY KEY,
    terrain_id            TEXT,
    rotation_deg          REAL,

    -- status fields (mirrors case_status.json; JSON remains authoritative)
    mesh_status           TEXT,
    mesh_ok               INTEGER,
    copied_to_hpc         INTEGER,
    submitted             INTEGER,
    job_id                TEXT,
    job_status            TEXT,
    results_fetched       INTEGER,
    last_fetched_timestep INTEGER,
    last_checked          TEXT,

    -- path tracking
    case_dir              TEXT,   -- local stub directory (always present if case known)
    solution_dir          TEXT,   -- where timestep data lives; NULL if deleted
    npz_path              TEXT,   -- fields.npz output path; NULL if not post-processed

    -- archive tracking
    archived              INTEGER DEFAULT 0,
    archive_root          TEXT,   -- e.g. /mnt/d/CFD_dataset for cases moved to ext drive

    -- post-processing tracking (separate from results_fetched)
    postprocessed         INTEGER DEFAULT 0,

    -- audit
    registry_updated      TEXT
);
"""


def open_registry(path: Path = DEFAULT_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def upsert_case(conn: sqlite3.Connection, case_name: str, **fields: Any) -> None:
    """Insert or update one case row.  Only the provided fields are written."""
    fields["case_name"] = case_name
    fields["registry_updated"] = datetime.now().isoformat()
    cols = list(fields.keys())
    placeholders = [f":{c}" for c in cols]
    updates = [f"{c} = :{c}" for c in cols if c != "case_name"]
    conn.execute(
        f"INSERT INTO cases ({', '.join(cols)}) VALUES ({', '.join(placeholders)}) "
        f"ON CONFLICT(case_name) DO UPDATE SET {', '.join(updates)}",
        fields,
    )
    conn.commit()


def get_cases(
    conn: sqlite3.Connection,
    *,
    postprocessed: Optional[bool] = None,
    results_fetched: Optional[bool] = None,
    archived: Optional[bool] = None,
    job_status: Optional[str] = None,
) -> list[dict]:
    """Return rows matching all supplied filters (AND semantics)."""
    clauses: list[str] = []
    params: dict[str, Any] = {}

    if postprocessed is not None:
        clauses.append("postprocessed = :postprocessed")
        params["postprocessed"] = int(postprocessed)
    if results_fetched is not None:
        clauses.append("results_fetched = :results_fetched")
        params["results_fetched"] = int(results_fetched)
    if archived is not None:
        clauses.append("archived = :archived")
        params["archived"] = int(archived)
    if job_status is not None:
        clauses.append("UPPER(job_status) = UPPER(:job_status)")
        params["job_status"] = job_status

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return [
        dict(r)
        for r in conn.execute(
            f"SELECT * FROM cases {where} ORDER BY case_name", params
        )
    ]


def export_csv(conn: sqlite3.Connection, path: Path) -> None:
    """Write all rows to a CSV file for easy inspection."""
    rows = conn.execute("SELECT * FROM cases ORDER BY case_name").fetchall()
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows([dict(r) for r in rows])

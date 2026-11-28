"""Persistence for portfolios and evaluation snapshots.

SQLite is used through the standard library only.  An evaluation is stored as
an immutable JSON snapshot together with a hash of the input portfolio, so a
later correction yields a *new* evaluation and the original result remains
intact and auditable.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .calc import Portfolio

_SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolios (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    id             TEXT PRIMARY KEY,
    portfolio_id   TEXT NOT NULL REFERENCES portfolios(id),
    portfolio_hash TEXT NOT NULL,
    root           TEXT NOT NULL,
    issuer         TEXT NOT NULL,
    issuer_key     TEXT NOT NULL,
    limit_bp       INTEGER NOT NULL,
    conclusion     TEXT NOT NULL,
    known_ratio    TEXT NOT NULL,
    unknown_ratio  TEXT NOT NULL,
    worst_ratio    TEXT NOT NULL,
    previous_id    TEXT,
    input_json     TEXT NOT NULL,
    result_json    TEXT NOT NULL,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_portfolio
    ON evaluations(portfolio_id, created_at DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def portfolio_payload(portfolio: Portfolio) -> dict[str, Any]:
    return {
        "name": portfolio.name,
        "funds": [
            {
                "name": f.name,
                "disclosed": f.disclosed,
                "holdings": [
                    {"kind": h.kind, "name": h.name, "weight_bp": h.weight_bp}
                    for h in f.holdings
                ],
            }
            for f in portfolio.funds
        ],
    }


def portfolio_hash(portfolio: Portfolio) -> str:
    canonical = json.dumps(
        portfolio_payload(portfolio), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # -- portfolios ---------------------------------------------------------
    def save_portfolio(self, portfolio: Portfolio, pid: str | None = None) -> tuple[str, str]:
        """Insert a new portfolio or update the one identified by ``pid``.

        Returns ``(id, content hash)``.  ``ValueError`` is raised when creating a
        portfolio whose name already exists (case-insensitive), so two different
        portfolios can never be silently merged.
        """
        payload = json.dumps(portfolio_payload(portfolio), ensure_ascii=False)
        digest = portfolio_hash(portfolio)
        now = _now()
        with self._lock, self._connect() as conn:
            if pid is not None:
                row = conn.execute("SELECT id FROM portfolios WHERE id = ?", (pid,)).fetchone()
                if row is None:
                    raise KeyError(pid)
            else:
                row = conn.execute(
                    "SELECT id FROM portfolios WHERE lower(name) = lower(?)",
                    (portfolio.name,),
                ).fetchone()
                if row is not None:
                    raise ValueError("duplicate portfolio name")
            if row:
                pid = row["id"]
                conn.execute(
                    "UPDATE portfolios SET name = ?, payload_json = ?, updated_at = ?"
                    " WHERE id = ?",
                    (portfolio.name, payload, now, pid),
                )
            else:
                pid = uuid.uuid4().hex
                conn.execute(
                    "INSERT INTO portfolios(id, name, payload_json, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (pid, portfolio.name, payload, now, now),
                )
            return pid, digest

    def get_portfolio(self, pid: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM portfolios WHERE id = ?", (pid,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def find_portfolio_by_name(self, name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name FROM portfolios WHERE lower(name) = lower(?)", (name,)
            ).fetchone()
        return dict(row) if row else None

    def portfolio_name_taken(self, name: str, pid: str) -> bool:
        """True when another portfolio already uses this name (case-insensitive)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM portfolios WHERE lower(name) = lower(?) AND id != ?",
                (name, pid),
            ).fetchone()
        return row is not None

    def list_portfolios(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, updated_at FROM portfolios ORDER BY updated_at DESC, name"
            ).fetchall()
        return [dict(row) for row in rows]

    # -- evaluations --------------------------------------------------------
    def save_evaluation(
        self,
        *,
        portfolio_id: str,
        digest: str,
        result: dict[str, Any],
        previous_id: str | None = None,
    ) -> str:
        with self._lock, self._connect() as conn:
            return self._insert_evaluation(
                conn,
                portfolio_id=portfolio_id,
                digest=digest,
                result=result,
                previous_id=previous_id,
            )

    def record_recalculation(
        self,
        *,
        portfolio: Portfolio,
        pid: str,
        result: dict[str, Any],
        previous_id: str,
    ) -> str:
        """Atomically update the portfolio and append the new evaluation.

        If anything fails the transaction rolls back, so the portfolio and the
        original evaluation are left untouched.
        """
        payload = json.dumps(portfolio_payload(portfolio), ensure_ascii=False)
        digest = portfolio_hash(portfolio)
        now = _now()
        with self._lock, self._connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE portfolios SET name = ?, payload_json = ?, updated_at = ?"
                    " WHERE id = ?",
                    (portfolio.name, payload, now, pid),
                )
                return self._insert_evaluation(
                    conn,
                    portfolio_id=pid,
                    digest=digest,
                    result=result,
                    previous_id=previous_id,
                )
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def _insert_evaluation(
        conn: sqlite3.Connection,
        *,
        portfolio_id: str,
        digest: str,
        result: dict[str, Any],
        previous_id: str | None,
    ) -> str:
        eid = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO evaluations(id, portfolio_id, portfolio_hash, root, issuer,"
            " issuer_key, limit_bp, conclusion, known_ratio, unknown_ratio,"
            " worst_ratio, previous_id, input_json, result_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                eid,
                portfolio_id,
                digest,
                result["root"],
                result["issuer"],
                result["issuer_key"],
                result["limit_bp"],
                result["conclusion"],
                result["known"]["ratio"],
                result["unknown_total"]["ratio"],
                result["worst_case"]["ratio"],
                previous_id,
                json.dumps(result["portfolio_input"], ensure_ascii=False),
                json.dumps(result, ensure_ascii=False),
                _now(),
            ),
        )
        return eid

    def get_evaluation(self, eid: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM evaluations WHERE id = ?", (eid,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "portfolio_id": row["portfolio_id"],
            "portfolio_hash": row["portfolio_hash"],
            "previous_id": row["previous_id"],
            "issuer": row["issuer"],
            "issuer_key": row["issuer_key"],
            "limit_bp": row["limit_bp"],
            "conclusion": row["conclusion"],
            "created_at": row["created_at"],
            "input": json.loads(row["input_json"]),
            "result": json.loads(row["result_json"]),
        }

    def list_evaluations(
        self, *, portfolio_id: str | None = None, issuer_key: str | None = None
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, portfolio_id, root, issuer, issuer_key, limit_bp, conclusion,"
            " known_ratio, unknown_ratio, worst_ratio, created_at FROM evaluations"
        )
        clauses: list[str] = []
        params: list[Any] = []
        if portfolio_id:
            clauses.append("portfolio_id = ?")
            params.append(portfolio_id)
        if issuer_key:
            clauses.append("issuer_key = ?")
            params.append(issuer_key)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, rowid DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]


def default_db_path() -> str:
    return os.environ.get("PORTFOLIO_DB", str(Path(__file__).resolve().parent.parent / "data" / "app.db"))

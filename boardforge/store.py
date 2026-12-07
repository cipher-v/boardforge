from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from boardforge.matching import hard_violations, job_text
from boardforge.models import CandidateProfile, FeedbackRequest, Job, Preferences, SyncSummary
from boardforge.quarantine import is_quarantined_source
from boardforge.usage_budget import spending_window


SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS beta_daily_usage (
  day TEXT NOT NULL,
  profile_id TEXT NOT NULL,
  operation TEXT NOT NULL,
  count INTEGER NOT NULL,
  PRIMARY KEY (day, profile_id, operation)
);

CREATE TABLE IF NOT EXISTS jobs (
  stable_id TEXT PRIMARY KEY,
  source_kind TEXT NOT NULL,
  source_key TEXT NOT NULL,
  external_id TEXT NOT NULL,
  payload TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  first_seen TEXT NOT NULL,
  last_seen TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  missing_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source_kind, source_key);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

CREATE TABLE IF NOT EXISTS job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  stable_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  previous_payload TEXT,
  current_payload TEXT,
  sync_run_id INTEGER
);

CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(stable_id, observed_at);

CREATE TABLE IF NOT EXISTS sync_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_kind TEXT NOT NULL,
  source_key TEXT NOT NULL,
  started_at TEXT NOT NULL,
  completed_at TEXT,
  status TEXT NOT NULL,
  fetched INTEGER NOT NULL DEFAULT 0,
  inserted INTEGER NOT NULL DEFAULT 0,
  updated INTEGER NOT NULL DEFAULT 0,
  unchanged INTEGER NOT NULL DEFAULT 0,
  missing INTEGER NOT NULL DEFAULT 0,
  closed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS job_embeddings (
  stable_id TEXT NOT NULL,
  model TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  vector TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(stable_id, model)
);

CREATE TABLE IF NOT EXISTS query_embeddings (
  cache_key TEXT PRIMARY KEY,
  normalized_query TEXT NOT NULL,
  model TEXT NOT NULL,
  config_hash TEXT NOT NULL,
  vector TEXT NOT NULL,
  created_at TEXT NOT NULL,
  last_used_at TEXT NOT NULL,
  hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS relevance_verifications (
  cache_key TEXT PRIMARY KEY,
  judgment TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_usage_reservations (
  reservation_id TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  reserved_tokens INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  thinking_tokens INTEGER NOT NULL DEFAULT 0,
  total_tokens INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL,
  reserved_cost_usd REAL NOT NULL DEFAULT 0,
  estimated_cost_usd REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_llm_usage_provider_model_created
  ON llm_usage_reservations(provider, model, created_at);

CREATE TABLE IF NOT EXISTS profiles (
  profile_id TEXT PRIMARY KEY,
  preferences TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_profiles (
  profile_id TEXT PRIMARY KEY,
  profile TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  profile_id TEXT NOT NULL,
  job_id TEXT NOT NULL,
  verdict TEXT NOT NULL,
  note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_profile ON feedback(profile_id, created_at);

CREATE TABLE IF NOT EXISTS discovery_requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  profile_id TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  query TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL,
  report TEXT,
  requested_at TEXT NOT NULL,
  started_at TEXT,
  completed_at TEXT,
  attempt_count INTEGER NOT NULL DEFAULT 0,
  next_attempt_at TEXT,
  last_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_discovery_fingerprint
  ON discovery_requests(fingerprint, requested_at);

CREATE TABLE IF NOT EXISTS discovered_sources (
  source_kind TEXT NOT NULL,
  source_key TEXT NOT NULL,
  board_url TEXT NOT NULL,
  discovery_query TEXT NOT NULL DEFAULT '',
  first_discovered TEXT NOT NULL,
  last_discovered TEXT NOT NULL,
  last_synced TEXT,
  last_status TEXT NOT NULL DEFAULT 'discovered',
  PRIMARY KEY(source_kind, source_key)
);

CREATE TABLE IF NOT EXISTS telemetry_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  event_kind TEXT NOT NULL,
  payload TEXT NOT NULL
);
"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def stale_job_cutoff(now: datetime | None = None) -> datetime | None:
    """Return the UTC last_seen cutoff below which unrefreshed active jobs are hidden.

    Configured via BOARDFORGE_STALE_JOB_MAX_AGE_DAYS (default 30 days). Setting <= 0
    disables age-based hiding. Jobs are never deleted from storage due to age.
    """
    raw = os.getenv("BOARDFORGE_STALE_JOB_MAX_AGE_DAYS", "30").strip()
    try:
        max_age_days = float(raw)
    except ValueError:
        max_age_days = 30.0
    if max_age_days <= 0:
        return None
    ref = (
        now.astimezone(timezone.utc)
        if (now is not None and now.tzinfo is not None)
        else (now.replace(tzinfo=timezone.utc) if now is not None else datetime.now(timezone.utc))
    )
    return ref - timedelta(days=max_age_days)


def _digest(job: Job) -> str:
    raw = job.model_dump_json(exclude_none=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, path: str | None = None):
        self.path = path or os.getenv("BOARDFORGE_DB_PATH", "./boardforge.db")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
            if "missing_count" not in columns:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN missing_count INTEGER NOT NULL DEFAULT 0"
                )
            discovery_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(discovery_requests)")
            }
            if "started_at" not in discovery_columns:
                connection.execute(
                    "ALTER TABLE discovery_requests ADD COLUMN started_at TEXT"
                )
            for statement in (
                "ALTER TABLE discovery_requests ADD COLUMN attempt_count INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE discovery_requests ADD COLUMN next_attempt_at TEXT",
                "ALTER TABLE discovery_requests ADD COLUMN last_error TEXT",
            ):
                column = statement.split("ADD COLUMN ", 1)[1].split()[0]
                if column not in discovery_columns:
                    connection.execute(statement)
            usage_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(llm_usage_reservations)")
            }
            if "reserved_cost_usd" not in usage_columns:
                connection.execute(
                    "ALTER TABLE llm_usage_reservations ADD COLUMN "
                    "reserved_cost_usd REAL NOT NULL DEFAULT 0"
                )

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def ping(self) -> bool:
        with self.connect() as connection:
            return connection.execute("SELECT 1").fetchone()[0] == 1

    @staticmethod
    def _record_event(
        connection: sqlite3.Connection,
        stable_id: str,
        event_type: str,
        observed_at: str,
        run_id: int,
        previous_payload: str | None = None,
        current_payload: str | None = None,
    ) -> None:
        connection.execute(
            """INSERT INTO job_events
               (stable_id,event_type,observed_at,previous_payload,current_payload,sync_run_id)
               VALUES(?,?,?,?,?,?)""",
            (stable_id, event_type, observed_at, previous_payload, current_payload, run_id),
        )

    def upsert_source_jobs(
        self,
        source_kind: str,
        source_key: str,
        jobs: list[Job],
        *,
        allow_verified_empty: bool = False,
    ) -> SyncSummary:
        now = _utcnow()
        inserted = updated = unchanged = missing = closed = 0
        seen = {job.stable_id for job in jobs}

        with self.connect() as connection:
            existing = {
                row["stable_id"]: row
                for row in connection.execute(
                    """SELECT stable_id,content_hash,status,payload,missing_count
                       FROM jobs WHERE source_kind=? AND source_key=?""",
                    (source_kind, source_key),
                )
            }
            active_count = sum(row["status"] == "active" for row in existing.values())
            if active_count and not jobs and not allow_verified_empty:
                raise ValueError("refusing to treat an empty fetch as a successful source sync")
            if active_count >= 10 and 0 < len(jobs) < max(1, int(active_count * 0.25)):
                raise ValueError(
                    f"refusing abnormal source shrink: fetched {len(jobs)} from {active_count} active jobs"
                )
            # Require multi-cycle confirmation before closing jobs; larger boards require 3
            # consecutive verified-empty syncs to close on an empty response.
            close_threshold = 3 if (not jobs and active_count >= 10) else 2

            cursor = connection.execute(
                """INSERT INTO sync_runs(source_kind,source_key,started_at,status,fetched)
                   VALUES(?,?,?,'running',?)""",
                (source_kind, source_key, now, len(jobs)),
            )
            run_id = int(cursor.lastrowid)

            for job in jobs:
                digest = _digest(job)
                payload = job.model_dump_json(exclude_none=True)
                row = existing.get(job.stable_id)
                if row is None:
                    connection.execute(
                        """INSERT INTO jobs
                           (stable_id,source_kind,source_key,external_id,payload,content_hash,
                            first_seen,last_seen,status,missing_count)
                           VALUES(?,?,?,?,?,?,?,?, 'active',0)""",
                        (
                            job.stable_id, source_kind, source_key, job.external_id,
                            payload, digest, now, now,
                        ),
                    )
                    inserted += 1
                    self._record_event(connection, job.stable_id, "discovered", now, run_id, current_payload=payload)
                elif row["content_hash"] != digest or row["status"] != "active":
                    event_type = "reopened" if row["status"] != "active" else "updated"
                    connection.execute(
                        """UPDATE jobs SET payload=?,content_hash=?,last_seen=?,status='active',missing_count=0
                           WHERE stable_id=?""",
                        (payload, digest, now, job.stable_id),
                    )
                    updated += 1
                    self._record_event(
                        connection, job.stable_id, event_type, now, run_id,
                        previous_payload=row["payload"], current_payload=payload,
                    )
                else:
                    connection.execute(
                        "UPDATE jobs SET last_seen=?,missing_count=0 WHERE stable_id=?",
                        (now, job.stable_id),
                    )
                    unchanged += 1

            for stable_id, row in existing.items():
                if stable_id in seen or row["status"] != "active":
                    continue
                missing += 1
                new_missing_count = int(row["missing_count"]) + 1
                if new_missing_count >= close_threshold:
                    connection.execute(
                        "UPDATE jobs SET status='closed',missing_count=? WHERE stable_id=?",
                        (new_missing_count, stable_id),
                    )
                    closed += 1
                    self._record_event(
                        connection, stable_id, "closed", now, run_id,
                        previous_payload=row["payload"],
                    )
                else:
                    connection.execute(
                        "UPDATE jobs SET missing_count=? WHERE stable_id=?",
                        (new_missing_count, stable_id),
                    )

            connection.execute(
                """UPDATE sync_runs SET completed_at=?,status='succeeded',inserted=?,updated=?,
                   unchanged=?,missing=?,closed=? WHERE id=?""",
                (now, inserted, updated, unchanged, missing, closed, run_id),
            )

        return SyncSummary(
            source_kind=source_kind,
            source_key=source_key,
            fetched=len(jobs),
            inserted=inserted,
            updated=updated,
            unchanged=unchanged,
            missing=missing,
            closed=closed,
            run_id=run_id,
        )

    @staticmethod
    def _as_utc(raw: str) -> datetime:
        parsed = datetime.fromisoformat(raw)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)

    def active_jobs(
        self,
        *,
        include_stale: bool = False,
        include_quarantined: bool = False,
    ) -> list[Job]:
        cutoff = None if include_stale else stale_job_cutoff()
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT source_kind,source_key,payload,first_seen,last_seen FROM jobs WHERE status='active'"
            ).fetchall()
        jobs: list[Job] = []
        for row in rows:
            if not include_quarantined and is_quarantined_source(
                row["source_kind"], row["source_key"]
            ):
                continue
            first_seen_dt = self._as_utc(row["first_seen"])
            last_seen_dt = self._as_utc(row["last_seen"])
            if cutoff is not None and last_seen_dt < cutoff:
                continue
            jobs.append(
                Job.model_validate_json(row["payload"]).model_copy(update={
                    "first_seen_at": first_seen_dt,
                    "last_seen_at": last_seen_dt,
                })
            )
        return jobs

    def candidate_jobs(
        self,
        query: str,
        *,
        limit: int = 250,
        query_vector: list[float] | None = None,
        embedding_model: str = "",
        preferences: Preferences | None = None,
    ) -> list[Job]:
        """SQLite fallback keeps exact behavior for local demos and tests.

        PostgreSQL overrides this with indexed full-text/vector retrieval.
        """
        del query, query_vector, embedding_model
        jobs = self.active_jobs()
        if preferences is not None:
            jobs = [job for job in jobs if not hard_violations(job, preferences)]
        return jobs[:max(1, limit)]

    def embedding_candidates(
        self,
        model: str,
        *,
        limit: int = 100,
        countries: list[str] | None = None,
    ) -> list[Job]:
        cutoff = stale_job_cutoff()
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT j.source_kind,j.source_key,j.payload,j.first_seen,j.last_seen,
                          e.content_hash AS embedded_hash
                   FROM jobs j LEFT JOIN job_embeddings e
                     ON e.stable_id=j.stable_id AND e.model=?
                   WHERE j.status='active' ORDER BY j.last_seen DESC""",
                (model,),
            ).fetchall()
        jobs: list[Job] = []
        for row in rows:
            if is_quarantined_source(row["source_kind"], row["source_key"]):
                continue
            first_seen_dt = self._as_utc(row["first_seen"])
            last_seen_dt = self._as_utc(row["last_seen"])
            if cutoff is not None and last_seen_dt < cutoff:
                continue
            job = Job.model_validate_json(row["payload"]).model_copy(update={
                "first_seen_at": first_seen_dt,
                "last_seen_at": last_seen_dt,
            })
            digest = hashlib.sha256(job_text(job)[:6000].encode("utf-8")).hexdigest()
            if row["embedded_hash"] != digest:
                jobs.append(job)
        if countries:
            allowed = {country.casefold() for country in countries}
            jobs = [job for job in jobs if job.country.casefold() in allowed]
        return jobs[:max(1, limit)]

    def job_status(self, stable_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute("SELECT status FROM jobs WHERE stable_id=?", (stable_id,)).fetchone()
        return row["status"] if row else None

    def job_events(self, stable_id: str) -> list[str]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT event_type FROM job_events WHERE stable_id=? ORDER BY id",
                (stable_id,),
            ).fetchall()
        return [row["event_type"] for row in rows]

    def load_embedding(self, stable_id: str, model: str, content_hash: str) -> list[float] | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT vector FROM job_embeddings
                   WHERE stable_id=? AND model=? AND content_hash=?""",
                (stable_id, model, content_hash),
            ).fetchone()
        if row is None:
            return None
        import json
        return [float(value) for value in json.loads(row["vector"])]

    def save_embedding(
        self,
        stable_id: str,
        model: str,
        content_hash: str,
        vector: list[float],
    ) -> None:
        import json
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO job_embeddings(stable_id,model,content_hash,vector,updated_at)
                   VALUES(?,?,?,?,?)
                   ON CONFLICT(stable_id,model) DO UPDATE SET
                     content_hash=excluded.content_hash,
                     vector=excluded.vector,
                     updated_at=excluded.updated_at""",
                (stable_id, model, content_hash, json.dumps(vector), _utcnow()),
            )

    def load_query_embedding(self, cache_key: str) -> list[float] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT vector FROM query_embeddings WHERE cache_key=?", (cache_key,)
            ).fetchone()
            if row is not None:
                connection.execute(
                    """UPDATE query_embeddings SET last_used_at=?,hit_count=hit_count+1
                       WHERE cache_key=?""",
                    (_utcnow(), cache_key),
                )
        return [float(value) for value in json.loads(row["vector"])] if row else None

    def save_query_embedding(
        self, cache_key: str, normalized_query: str, model: str,
        config_hash: str, vector: list[float],
    ) -> None:
        now = _utcnow()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO query_embeddings
                   (cache_key,normalized_query,model,config_hash,vector,created_at,last_used_at)
                   VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(cache_key) DO UPDATE SET vector=excluded.vector,
                   last_used_at=excluded.last_used_at""",
                (cache_key, normalized_query, model, config_hash,
                 json.dumps(vector), now, now),
            )

    def load_relevance_verification(self, cache_key: str) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT judgment FROM relevance_verifications WHERE cache_key=?",
                (cache_key,),
            ).fetchone()
        return json.loads(row["judgment"]) if row else None

    def save_relevance_verification(self, cache_key: str, judgment: dict) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO relevance_verifications(cache_key,judgment,created_at)
                   VALUES(?,?,?) ON CONFLICT(cache_key) DO UPDATE SET
                   judgment=excluded.judgment,created_at=excluded.created_at""",
                (cache_key, json.dumps(judgment), _utcnow()),
            )

    def consume_beta_usage(self, profile_id: str, operation: str, limit: int,
                           global_limit: int | None = None) -> bool:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            day = _utcnow()[:10]
            if global_limit is not None:
                total = connection.execute(
                    """SELECT COALESCE(SUM(count), 0) FROM beta_daily_usage
                       WHERE day=? AND operation=?""",
                    (day, operation),
                ).fetchone()[0]
                if total >= global_limit:
                    return False
            row = connection.execute(
                """INSERT INTO beta_daily_usage(day,profile_id,operation,count)
                   VALUES(?,?,?,1)
                   ON CONFLICT(day,profile_id,operation) DO UPDATE
                   SET count=beta_daily_usage.count+1
                   WHERE beta_daily_usage.count < ? RETURNING count""",
                (day, profile_id, operation, limit),
            ).fetchone()
            return row is not None

    def reserve_llm_usage(
        self, provider: str, model: str, reservation_id: str,
        reserved_tokens: int, *, tpm_limit: int, tpd_limit: int,
        reserved_cost_usd: float = 0.0,
        cumulative_cost_limit_usd: float = 1000000.0,
    ) -> dict:
        """Atomically reserve quota before a paid call across local processes."""
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = datetime.fromisoformat(_utcnow())
            month_start, cost_limit, cost_reason, cost_retry = spending_window(
                now, cumulative_cost_limit_usd
            )
            cutoff = month_start.isoformat() if month_start else None
            minute_start = (now - timedelta(seconds=60)).isoformat()
            day_start = (now - timedelta(hours=24)).isoformat()
            rows = connection.execute(
                """SELECT reserved_tokens,total_tokens,status,created_at,
                          reserved_cost_usd,estimated_cost_usd
                   FROM llm_usage_reservations
                   WHERE provider=? AND model=? AND created_at>=?""",
                (provider, model, day_start),
            ).fetchall()
            effective = lambda row: (
                row["total_tokens"] if row["status"] == "completed"
                else row["reserved_tokens"]
            )
            daily = sum(effective(row) for row in rows)
            cumulative_cost = connection.execute(
                """SELECT COALESCE(SUM(CASE WHEN status='completed' THEN estimated_cost_usd
                                           ELSE reserved_cost_usd END), 0) AS cost
                   FROM llm_usage_reservations
                   WHERE ? IS NULL OR status='reserved' OR COALESCE(completed_at,created_at)>=?""",
                (cutoff, cutoff),
            ).fetchone()["cost"]
            minute_rows = [row for row in rows if row["created_at"] >= minute_start]
            minute = sum(effective(row) for row in minute_rows)
            if daily + reserved_tokens > tpd_limit:
                return {"allowed": False, "reason": "daily_token_limit",
                        "used_tokens": daily, "retry_after_seconds": 86400}
            if round(cumulative_cost + reserved_cost_usd, 12) > cost_limit:
                return {"allowed": False, "reason": cost_reason,
                        "used_tokens": daily, "used_cost_usd": cumulative_cost,
                        "retry_after_seconds": cost_retry}
            if minute + reserved_tokens > tpm_limit:
                retry_after = 60
                if minute_rows:
                    oldest = min(datetime.fromisoformat(row["created_at"]) for row in minute_rows)
                    retry_after = max(1, math.ceil(60 - (now - oldest).total_seconds()))
                return {"allowed": False, "reason": "minute_token_limit",
                        "used_tokens": minute, "retry_after_seconds": retry_after}
            connection.execute(
                """INSERT INTO llm_usage_reservations(
                     reservation_id,provider,model,reserved_tokens,reserved_cost_usd,
                     status,created_at) VALUES(?,?,?,?,?,?,?)""",
                (reservation_id, provider, model, reserved_tokens, reserved_cost_usd,
                 "reserved", now.isoformat()),
            )
        return {"allowed": True, "used_tokens": minute, "daily_tokens": daily,
                "cumulative_cost_usd": cumulative_cost}

    def finalize_llm_usage(
        self, reservation_id: str, *, status: str, input_tokens: int = 0,
        output_tokens: int = 0, thinking_tokens: int = 0, total_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """UPDATE llm_usage_reservations SET status=?,input_tokens=?,
                     output_tokens=?,thinking_tokens=?,total_tokens=?,
                     estimated_cost_usd=?,completed_at=?
                     WHERE reservation_id=? AND status='reserved'""",
                (status, input_tokens, output_tokens, thinking_tokens, total_tokens,
                 estimated_cost_usd, _utcnow(), reservation_id),
            )

    def embedding_status(self, model: str) -> dict:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT j.source_kind,j.source_key,j.payload,e.content_hash AS embedded_hash
                   FROM jobs j LEFT JOIN job_embeddings e
                     ON e.stable_id=j.stable_id AND e.model=?
                   WHERE j.status='active'""",
                (model,),
            ).fetchall()
        visible = [
            row
            for row in rows
            if not is_quarantined_source(row["source_kind"], row["source_key"])
        ]
        total = len(visible)
        embedded = sum(
            row["embedded_hash"]
            == hashlib.sha256(
                job_text(Job.model_validate_json(row["payload"]))[:6000].encode("utf-8")
            ).hexdigest()
            for row in visible
        )
        return {
            "model": model,
            "active_jobs": total,
            "embedded_jobs": embedded,
            "backlog": max(0, total - embedded),
            "coverage": round(embedded / total, 4) if total else 1.0,
        }

    def save_preferences(self, profile_id: str, preferences: Preferences) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO profiles(profile_id,preferences,updated_at) VALUES(?,?,?)
                   ON CONFLICT(profile_id) DO UPDATE SET preferences=excluded.preferences,
                   updated_at=excluded.updated_at""",
                (profile_id, preferences.model_dump_json(), _utcnow()),
            )

    def load_preferences(self, profile_id: str) -> Preferences:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT preferences FROM profiles WHERE profile_id=?", (profile_id,)
            ).fetchone()
        return Preferences.model_validate_json(row["preferences"]) if row else Preferences()

    def reset_preferences(self, profile_id: str) -> None:
        """Clear saved preferences for a profile without deleting its resume or feedback."""
        with self.connect() as connection:
            connection.execute("DELETE FROM profiles WHERE profile_id=?", (profile_id,))

    def save_candidate_profile(self, profile_id: str, profile: CandidateProfile) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO candidate_profiles(profile_id,profile,updated_at) VALUES(?,?,?)
                   ON CONFLICT(profile_id) DO UPDATE SET profile=excluded.profile,
                   updated_at=excluded.updated_at""",
                (profile_id, profile.model_dump_json(), _utcnow()),
            )

    def load_candidate_profile(self, profile_id: str) -> CandidateProfile | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT profile FROM candidate_profiles WHERE profile_id=?", (profile_id,)
            ).fetchone()
        return CandidateProfile.model_validate_json(row["profile"]) if row else None

    def delete_profile(self, profile_id: str) -> None:
        """Delete candidate-owned state. The shared public job index is retained."""
        with self.connect() as connection:
            connection.execute("DELETE FROM candidate_profiles WHERE profile_id=?", (profile_id,))
            connection.execute("DELETE FROM profiles WHERE profile_id=?", (profile_id,))
            connection.execute("DELETE FROM feedback WHERE profile_id=?", (profile_id,))
            connection.execute("DELETE FROM discovery_requests WHERE profile_id=?", (profile_id,))

    def queue_discovery(
        self,
        profile_id: str,
        fingerprint: str,
        query: str,
        *,
        ttl_seconds: int = 900,
    ) -> dict:
        now = datetime.now(timezone.utc)
        with self.connect() as connection:
            row = connection.execute(
                """SELECT * FROM discovery_requests WHERE fingerprint=?
                   ORDER BY id DESC LIMIT 1""",
                (fingerprint,),
            ).fetchone()
            if row is not None:
                age = (now - datetime.fromisoformat(row["requested_at"])).total_seconds()
                if row["status"] in {"queued", "running"} or (
                    row["status"] == "completed" and age < ttl_seconds
                ):
                    return self._discovery_row(row, cached=True)
            cursor = connection.execute(
                """INSERT INTO discovery_requests
                   (profile_id,fingerprint,query,status,requested_at)
                   VALUES(?,?,?,'queued',?)""",
                (profile_id, fingerprint, query, now.isoformat()),
            )
            request_id = int(cursor.lastrowid)
        return {
            "request_id": request_id,
            "profile_id": profile_id,
            "status": "queued",
            "cached": False,
            "report": None,
        }

    @staticmethod
    def _discovery_row(row: sqlite3.Row, *, cached: bool = False) -> dict:
        return {
            "request_id": int(row["id"]),
            "profile_id": row["profile_id"],
            "status": row["status"],
            "cached": cached,
            "report": json.loads(row["report"]) if row["report"] else None,
            "attempt_count": int(row["attempt_count"]),
            "last_error": row["last_error"],
        }

    def discovery_request(self, request_id: int) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_requests WHERE id=?", (request_id,)
            ).fetchone()
        return self._discovery_row(row) if row else None

    def start_discovery(self, request_id: int) -> bool:
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE discovery_requests SET status='running',started_at=?,
                   attempt_count=attempt_count+1,next_attempt_at=NULL
                   WHERE id=? AND status='queued'""",
                (_utcnow(), request_id),
            )
        return cursor.rowcount == 1

    def pending_discoveries(self, limit: int = 10) -> list[dict]:
        now = _utcnow()
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT id,profile_id,query FROM discovery_requests
                   WHERE status='queued' AND (next_attempt_at IS NULL OR next_attempt_at<=?)
                   ORDER BY id LIMIT ?""",
                (now, max(1, min(limit, 100))),
            ).fetchall()
        return [dict(row) for row in rows]

    def claim_discoveries(self, limit: int = 10) -> list[dict]:
        now = _utcnow()
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT id,profile_id,query FROM discovery_requests
                   WHERE status='queued' AND (next_attempt_at IS NULL OR next_attempt_at<=?)
                   ORDER BY id LIMIT ?""",
                (now, max(1, min(limit, 100))),
            ).fetchall()
            for row in rows:
                connection.execute(
                    """UPDATE discovery_requests SET status='running',started_at=?,
                       attempt_count=attempt_count+1,next_attempt_at=NULL
                       WHERE id=? AND status='queued'""",
                    (now, row["id"]),
                )
        return [dict(row) for row in rows]

    def requeue_stale_discoveries(self, stale_seconds: int = 900) -> int:
        cutoff = datetime.now(timezone.utc).timestamp() - max(60, stale_seconds)
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id,started_at FROM discovery_requests WHERE status='running'"
            ).fetchall()
            stale_ids = [
                row["id"] for row in rows
                if row["started_at"] is not None
                and datetime.fromisoformat(row["started_at"]).timestamp() < cutoff
            ]
            if stale_ids:
                connection.executemany(
                    """UPDATE discovery_requests SET status='queued',started_at=NULL
                       WHERE id=?""",
                    [(request_id,) for request_id in stale_ids],
                )
        return len(stale_ids)

    def finish_discovery(self, request_id: int, report: dict, *, failed: bool = False) -> None:
        with self.connect() as connection:
            connection.execute(
                """UPDATE discovery_requests SET status=?,report=?,completed_at=? WHERE id=?""",
                ("failed" if failed else "completed", json.dumps(report), _utcnow(), request_id),
            )

    def retry_discovery(self, request_id: int, error: str, *, max_attempts: int = 3) -> str:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT attempt_count FROM discovery_requests WHERE id=?", (request_id,)
            ).fetchone()
            if row is None:
                return "missing"
            attempts = int(row["attempt_count"])
            if attempts >= max_attempts:
                connection.execute(
                    """UPDATE discovery_requests SET status='failed',last_error=?,completed_at=?
                       WHERE id=?""",
                    (error[:1000], _utcnow(), request_id),
                )
                return "failed"
            delay = min(300, 5 * (2 ** max(0, attempts - 1)))
            next_attempt = datetime.now(timezone.utc) + timedelta(seconds=delay)
            connection.execute(
                """UPDATE discovery_requests SET status='queued',started_at=NULL,
                   next_attempt_at=?,last_error=? WHERE id=?""",
                (next_attempt.isoformat(), error[:1000], request_id),
            )
        return "queued"

    def record_discovered_source(
        self,
        source_kind: str,
        source_key: str,
        board_url: str,
        query: str,
        *,
        synced: bool = False,
        status: str = "discovered",
        synced_at: datetime | None = None,
        discovered_at: datetime | None = None,
    ) -> None:
        def _iso_utc(val: datetime) -> str:
            dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()

        now_iso = _utcnow()
        disc_iso = _iso_utc(discovered_at) if discovered_at is not None else now_iso
        sync_iso = (
            _iso_utc(synced_at)
            if synced_at is not None
            else (now_iso if synced else None)
        )
        last_disc_iso = (
            _iso_utc(synced_at)
            if (discovered_at is not None and synced_at is not None and synced_at > discovered_at)
            else disc_iso
        )
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO discovered_sources
                   (source_kind,source_key,board_url,discovery_query,first_discovered,
                    last_discovered,last_synced,last_status)
                   VALUES(?,?,?,?,?,?,?,?)
                   ON CONFLICT(source_kind,source_key) DO UPDATE SET
                     board_url=excluded.board_url,
                     discovery_query=excluded.discovery_query,
                     first_discovered=MIN(excluded.first_discovered,discovered_sources.first_discovered),
                     last_discovered=MAX(excluded.last_discovered,discovered_sources.last_discovered),
                     last_synced=CASE
                       WHEN excluded.last_synced IS NOT NULL AND discovered_sources.last_synced IS NOT NULL
                         THEN MAX(excluded.last_synced,discovered_sources.last_synced)
                       ELSE COALESCE(excluded.last_synced,discovered_sources.last_synced)
                     END,
                     last_status=excluded.last_status""",
                (
                    source_kind, source_key, board_url, query, disc_iso, last_disc_iso,
                    sync_iso, status,
                ),
            )

    def usage_cost_summary(self) -> dict:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*) AS reservations,
                          COALESCE(SUM(CASE WHEN status='completed'
                            THEN estimated_cost_usd ELSE reserved_cost_usd END),0) AS cost,
                          COALESCE(SUM(total_tokens),0) AS tokens
                   FROM llm_usage_reservations"""
            ).fetchone()
        return {
            "reservations": int(row["reservations"]),
            "estimated_cost_usd": float(row["cost"]),
            "total_tokens": int(row["tokens"]),
        }

    def discovered_sources(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT source_kind,source_key,board_url,discovery_query,
                          first_discovered,last_discovered,last_synced,last_status
                   FROM discovered_sources ORDER BY source_kind,source_key"""
            ).fetchall()
        return [dict(row) for row in rows]

    def sources_due(self, *, interval_seconds: int = 3600, limit: int = 25) -> list[dict]:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max(60, interval_seconds))
        cutoff_iso = cutoff.isoformat()
        bounded = max(1, min(limit, 500))
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT source_kind,source_key,board_url,last_synced,last_status
                   FROM discovered_sources
                   WHERE (last_status != 'failed' AND (last_synced IS NULL OR last_synced<=?))
                      OR (last_status = 'failed' AND last_discovered<=?)
                   ORDER BY CASE
                     WHEN last_status = 'failed'
                       THEN MAX(COALESCE(last_synced,first_discovered), last_discovered)
                     ELSE COALESCE(last_synced,first_discovered)
                   END ASC,
                   source_kind ASC, source_key ASC""",
                (cutoff_iso, cutoff_iso),
            ).fetchall()
        return [
            dict(row)
            for row in rows
            if not is_quarantined_source(row["source_kind"], row["source_key"])
        ][:bounded]

    def record_telemetry_event(self, event_kind: str, payload: dict) -> None:
        raw = json.dumps(payload, default=str)
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO telemetry_events(created_at,event_kind,payload) VALUES(?,?,?)",
                (_utcnow(), event_kind, raw),
            )
            connection.execute(
                """DELETE FROM telemetry_events
                   WHERE id NOT IN (
                     SELECT id FROM telemetry_events ORDER BY id DESC LIMIT 500
                   )"""
            )

    def record_feedback(self, request: FeedbackRequest) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO feedback(profile_id,job_id,verdict,note,created_at)
                   VALUES(?,?,?,?,?)""",
                (request.profile_id, request.job_id, request.verdict, request.note, _utcnow()),
            )

    def rejected_job_ids(self, profile_id: str) -> set[str]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT DISTINCT job_id FROM feedback
                   WHERE profile_id=? AND verdict IN ('reject','ignore')""",
                (profile_id,),
            ).fetchall()
        return {row["job_id"] for row in rows}

    def feedback_history(self, profile_id: str, *, limit: int = 20) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT job_id,verdict,note,created_at FROM feedback
                   WHERE profile_id=? ORDER BY id DESC LIMIT ?""",
                (profile_id, max(1, min(limit, 100))),
            ).fetchall()
        return [dict(row) for row in rows]

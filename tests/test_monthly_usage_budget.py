from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from threading import Barrier
from urllib.parse import urlsplit

import pytest

from boardforge import store as sqlite_store
from boardforge.postgres_store import PostgresStore
from boardforge.usage_budget import MONTHLY_LIMIT_ENV


def utc(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


@pytest.fixture(params=("sqlite", "postgres"))
def ledger(request, monkeypatch, tmp_path):
    clock = [utc("2026-12-31T23:59:59")]
    if request.param == "sqlite":
        monkeypatch.setattr(sqlite_store, "_utcnow", lambda: clock[0].isoformat())
        yield sqlite_store.Store(str(tmp_path / "budget.db")), clock
        return

    dsn = os.getenv("BOARDFORGE_TEST_POSTGRES_URL")
    if not dsn:
        pytest.skip("set BOARDFORGE_TEST_POSTGRES_URL for monthly budget integration")
    url = urlsplit(dsn)
    assert url.scheme in {"postgres", "postgresql"}
    assert url.hostname in {"localhost", "127.0.0.1", "::1"}
    assert url.path == "/boardforge_test" and not url.query and not url.fragment
    store = PostgresStore(dsn, max_size=4)
    try:
        with store.connect() as conn:
            assert conn.execute("SELECT current_database() AS name").fetchone()["name"] == "boardforge_test"
            conn.execute("TRUNCATE llm_usage_reservations")

        lock_ledger = store._lock_usage_ledger

        def lock_with_test_clock(conn):
            lock_ledger(conn)
            return clock[0]

        monkeypatch.setattr(store, "_lock_usage_ledger", lock_with_test_clock)
        yield store, clock
    finally:
        store.close()


def reserve(store, identifier, cost, provider="vertex-gemini", *, tokens=1, tpd=1000):
    return store.reserve_llm_usage(
        provider, "model", identifier, tokens, tpm_limit=1000, tpd_limit=tpd,
        reserved_cost_usd=cost, cumulative_cost_limit_usd=0.01,
    )


def test_month_rollover_keeps_history_and_carries_outstanding_reservations(ledger, monkeypatch):
    store, clock = ledger
    monkeypatch.setenv(MONTHLY_LIMIT_ENV, "0.90")
    assert reserve(store, "dec-completed", 0.60)["allowed"]
    store.finalize_llm_usage("dec-completed", status="completed", estimated_cost_usd=0.55)
    assert reserve(store, "dec-failed", 0.10)["allowed"]
    store.finalize_llm_usage("dec-failed", status="failed")
    assert reserve(store, "crossing", 0.25)["allowed"]
    before_midnight = reserve(store, "denied-dec", 0.01)
    assert before_midnight["reason"] == "monthly_cost_limit"
    assert before_midnight["retry_after_seconds"] == 1

    clock[0] = utc("2027-01-01T00:00:00")
    denial = reserve(store, "denied-jan", 0.66)
    assert denial["used_cost_usd"] == pytest.approx(0.25)
    assert denial["retry_after_seconds"] == 31 * 86400
    store.finalize_llm_usage("crossing", status="completed", estimated_cost_usd=0.20)
    assert reserve(store, "at-jan-cap", 0.70)["allowed"]
    assert not reserve(store, "over-jan-cap", 0.001)["allowed"]

    with store.connect() as conn:
        rows = conn.execute(
            "SELECT reservation_id,status FROM llm_usage_reservations ORDER BY reservation_id"
        ).fetchall()
    assert [(r["reservation_id"], r["status"]) for r in rows] == [
        ("at-jan-cap", "reserved"), ("crossing", "completed"),
        ("dec-completed", "completed"), ("dec-failed", "failed"),
    ]


def test_late_failure_retains_reservation_in_settlement_month(ledger, monkeypatch):
    store, clock = ledger
    monkeypatch.setenv(MONTHLY_LIMIT_ENV, "0.90")
    assert reserve(store, "crossing", 0.40)["allowed"]
    clock[0] = utc("2027-01-01T00:00:00")
    store.finalize_llm_usage("crossing", status="failed")
    store.finalize_llm_usage("crossing", status="completed", estimated_cost_usd=0.01)
    denial = reserve(store, "too-much", 0.51, provider="vertex-embedding")
    assert denial["used_cost_usd"] == pytest.approx(0.40)
    assert denial["reason"] == "monthly_cost_limit"

    clock[0] = utc("2027-02-01T00:00:00")
    assert reserve(store, "february", 0.90)["allowed"]


def test_worker_threshold_and_api_cap_share_all_provider_spend(ledger, monkeypatch):
    store, _ = ledger
    monkeypatch.setenv(MONTHLY_LIMIT_ENV, "0.65")
    assert reserve(store, "worker-embedding", 0.65, provider="vertex-embedding")["allowed"]
    assert reserve(store, "worker-tavily", 0.01, provider="tavily")["reason"] == "monthly_cost_limit"
    monkeypatch.setenv(MONTHLY_LIMIT_ENV, "0.90")
    assert reserve(store, "api-verification", 0.25)["allowed"]
    assert reserve(store, "api-embedding", 0.001, provider="vertex-embedding")["reason"] == "monthly_cost_limit"


def test_monthly_budget_admission_is_atomic_across_threads_and_providers(ledger, monkeypatch):
    store, _ = ledger
    monkeypatch.setenv(MONTHLY_LIMIT_ENV, "0.90")
    assert reserve(store, "initial", 0.50)["allowed"]
    barrier = Barrier(2, timeout=10)

    def concurrent_reservation(provider):
        barrier.wait()
        return reserve(store, provider, 0.30, provider=provider)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(concurrent_reservation, ("vertex-gemini", "vertex-embedding")))
    assert sum(result["allowed"] for result in results) == 1
    denial = next(result for result in results if not result["allowed"])
    assert denial["reason"] == "monthly_cost_limit"
    assert denial["used_cost_usd"] == pytest.approx(0.80)


def test_monthly_rollover_does_not_reset_rolling_token_quota(ledger, monkeypatch):
    store, clock = ledger
    monkeypatch.setenv(MONTHLY_LIMIT_ENV, "0.90")
    assert reserve(store, "dec-tokens", 0.10, tokens=100, tpd=100)["allowed"]
    store.finalize_llm_usage("dec-tokens", status="completed", total_tokens=100, estimated_cost_usd=0.10)
    clock[0] = utc("2027-01-01T00:00:00")
    denial = reserve(store, "jan-tokens", 0.10, tpd=100)
    assert denial["reason"] == "daily_token_limit"


def test_unset_monthly_limit_preserves_legacy_guard(ledger):
    store, clock = ledger
    assert reserve(store, "legacy", 0.01)["allowed"]
    store.finalize_llm_usage("legacy", status="completed", estimated_cost_usd=0.01)
    clock[0] = utc("2027-01-01T00:00:00")
    assert reserve(store, "over-legacy-limit", 0.01)["reason"] == "cumulative_cost_limit"

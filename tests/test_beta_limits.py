from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from boardforge import beta
from boardforge.store import Store


class FakeStore:
    def __init__(self):
        self.counts = {}
        self.lock = threading.Lock()

    def consume_beta_usage(self, profile, operation, limit, global_limit):
        with self.lock:
            key = (profile, operation)
            if self.counts.get(key, 0) >= limit:
                return False
            if global_limit is not None and sum(v for (p, op), v in self.counts.items() if op == operation) >= global_limit:
                return False
            self.counts[key] = self.counts.get(key, 0) + 1
            return True


def test_disabled_does_not_touch_store(monkeypatch):
    monkeypatch.delenv("BOARDFORGE_BETA_LIMITS", raising=False)
    assert beta.admit(None, "search")


def test_independent_limits_and_profiles(monkeypatch):
    monkeypatch.setenv("BOARDFORGE_BETA_LIMITS", "1")
    store = FakeStore()
    token = beta.current_profile.set("tester-1")
    try:
        assert all(beta.admit(store, "verification") for _ in range(10))
        assert not beta.admit(store, "verification")
        assert beta.admit(store, "search")
        assert beta.admit(store, "verification", "tester-2")
    finally:
        beta.current_profile.reset(token)
    assert not beta.admit(store, "search")


def test_global_discovery_limit(monkeypatch):
    monkeypatch.setenv("BOARDFORGE_BETA_LIMITS", "1")
    store = FakeStore()
    assert all(beta.admit(store, "discovery", str(i)) for i in range(15))
    assert not beta.admit(store, "discovery", "sixteenth")


@pytest.mark.parametrize(("operation", "limit"), [
    ("search", 40), ("verification", 10), ("reasoning", 10), ("resume", 5),
    ("discovery", 5), ("preferences", 40), ("profile_update", 40),
])
def test_persistent_user_quota_resets_at_utc_midnight(tmp_path, monkeypatch, operation, limit):
    monkeypatch.setenv("BOARDFORGE_BETA_LIMITS", "1")
    monkeypatch.setattr("boardforge.store._utcnow", lambda: "2026-12-02T23:59:59+00:00")
    path = str(tmp_path / "quota.db")
    store = Store(path)
    assert all(beta.admit(store, operation, "tester") for _ in range(limit))
    assert not beta.admit(Store(path), operation, "tester")
    monkeypatch.setattr("boardforge.store._utcnow", lambda: "2026-12-03T00:00:00+00:00")
    assert beta.admit(store, operation, "tester")


def test_concurrent_discovery_enforces_global_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("BOARDFORGE_BETA_LIMITS", "1")
    store = Store(str(tmp_path / "quota.db"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        decisions = list(pool.map(lambda i: beta.admit(store, "discovery", str(i)), range(24)))
    assert sum(decisions) == 15


def test_completion_counts_separate(monkeypatch):
    monkeypatch.setenv("BOARDFORGE_BETA_LIMITS", "1")
    store = FakeStore()
    beta.record(store, "search_completed", "tester")
    assert store.counts == {("tester", "search_completed"): 1}

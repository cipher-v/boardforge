import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pytest import MonkeyPatch


def pytest_configure(config):
    # API constructs its store and providers at import time, before fixtures run.
    environment = MonkeyPatch()
    scratch = TemporaryDirectory(prefix="boardforge-tests-")
    config.add_cleanup(scratch.cleanup)
    config.add_cleanup(environment.undo)
    for name in tuple(os.environ):
        if name.startswith("BOARDFORGE_") and name != "BOARDFORGE_TEST_POSTGRES_URL":
            environment.delenv(name)
    for name in ("DATABASE_URL", "K_SERVICE", "TAVILY_API_KEY", "OPENAI_API_KEY",
                 "GROQ_API_KEY", "GOOGLE_CLOUD_PROJECT"):
        environment.delenv(name, raising=False)
    environment.setenv("BOARDFORGE_DB_PATH", str(Path(scratch.name) / "api.db"))
    environment.setenv("BOARDFORGE_SEARCH_PROVIDER", "none")

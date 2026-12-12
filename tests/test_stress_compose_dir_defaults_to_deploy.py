"""The stress suite finds the Compose stack by default (#31).

``StressConfig.compose_dir`` is the working directory of every ``docker compose``
call the stress helpers make. It defaulted to ``<repo>/deploy``, which does not
exist (the stack lives in ``src/lasagna/deploy``), so each stress test that
manages the stack failed before it started unless ``STRESS_COMPOSE_DIR`` was
set by hand.
"""

from pathlib import Path

from tests._paths import DEPLOY_DIR
from tests.stress.config import StressConfig


def test_default_compose_dir_holds_the_compose_file(monkeypatch):
    monkeypatch.delenv("STRESS_COMPOSE_DIR", raising=False)

    compose_dir = Path(StressConfig.from_env().compose_dir)

    assert compose_dir == DEPLOY_DIR
    assert (compose_dir / "docker-compose.yml").is_file()


def test_every_backend_config_keeps_that_directory(monkeypatch):
    monkeypatch.delenv("STRESS_COMPOSE_DIR", raising=False)
    base = StressConfig.from_env()

    for backend in ("milvus", "qdrant", "pgvector"):
        assert base.for_backend(backend).compose_dir == str(DEPLOY_DIR)


def test_the_environment_still_overrides_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv("STRESS_COMPOSE_DIR", str(tmp_path))

    assert StressConfig.from_env().compose_dir == str(tmp_path)

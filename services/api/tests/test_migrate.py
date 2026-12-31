"""Start-up migrations: forward to this release's schema, and no failure on a database that is ahead of it."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic.config import Config
from minerva_api.db import make_engine
from minerva_api.migrate import migrate, newer_revisions
from minerva_api.settings import get_settings
from sqlalchemy import inspect, text

INI = str(Path(__file__).parents[1] / "alembic.ini")


@pytest.fixture
def url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    value = f"sqlite+pysqlite:///{tmp_path / 'scratch.sqlite'}"
    monkeypatch.setenv("MINERVA_DATABASE_URL", value)
    monkeypatch.setenv("MINERVA_ENV", "development")
    get_settings.cache_clear()
    yield value
    get_settings.cache_clear()


def test_an_empty_database_gets_the_schema_and_a_second_start_changes_nothing(url: str) -> None:
    assert migrate(INI)
    assert "running_turns" in inspect(make_engine(url)).get_table_names()
    assert migrate(INI)


def test_an_older_release_starts_on_a_newer_database(
    url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    migrate(INI)
    engine = make_engine(url)
    with engine.begin() as db:
        db.execute(text("UPDATE alembic_version SET version_num = '9999'"))
    assert newer_revisions(Config(INI), url) == ["9999"]
    assert not migrate(INI)
    assert "9999" in capsys.readouterr().err
    with engine.connect() as db:
        assert db.scalar(text("SELECT version_num FROM alembic_version")) == "9999"

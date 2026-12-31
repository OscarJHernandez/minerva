"""Bring the database to this release's schema: `python -m minerva_api.migrate services/api/alembic.ini`.

`alembic upgrade head`, with one difference: a database that a newer release has already migrated is left alone.
That is what a rollback finds. Plain Alembic ends with "Can't locate revision", so the older image would never
start; it can, because a migration only adds what the release before it does not need (db-migration skill).
"""

from __future__ import annotations

import sys

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from .db import make_engine
from .settings import get_settings


def newer_revisions(config: Config, database_url: str) -> list[str]:
    """The revisions the database is at that this release does not know."""
    known = {script.revision for script in ScriptDirectory.from_config(config).walk_revisions()}
    engine = make_engine(database_url)
    try:
        with engine.connect() as connection:
            heads = MigrationContext.configure(connection).get_current_heads()
    finally:
        engine.dispose()
    return [head for head in heads if head not in known]


def migrate(ini: str) -> bool:
    """True if this release's migrations were applied, False if the database is ahead of it."""
    config = Config(ini)
    if newer := newer_revisions(config, get_settings().database_url):
        print(
            f"The database is at revision {', '.join(newer)}, which is newer than this release: left as it is.",
            file=sys.stderr,
        )
        return False
    command.upgrade(config, "head")
    return True


if __name__ == "__main__":
    migrate(sys.argv[1])

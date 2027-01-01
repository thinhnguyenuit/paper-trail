from logging.config import fileConfig
from os import getenv

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import Connection

from paper_trail.db.migrations import normalize_alembic_url
from paper_trail.db.schema import metadata

config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = metadata


def _resolve_database_url() -> str:
    raw_url = (
        config.attributes.get("database_url")
        or config.get_main_option("sqlalchemy.url")
        or getenv("DATABASE_URL_UNPOOLED")
        or getenv("DATABASE_URL")
    )
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise RuntimeError(
            "Database URL is required for Alembic migrations. Set DATABASE_URL_UNPOOLED (preferred) or DATABASE_URL."
        )
    return normalize_alembic_url(raw_url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    context.configure(
        url=_resolve_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_migrations_with_connection(connection: Connection) -> None:
    # Omit version_table_schema so Postgres places alembic_version in the active search_path schema.
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    existing_connection = config.attributes.get("connection")
    if isinstance(existing_connection, Connection):
        _run_migrations_with_connection(existing_connection)
        return

    connectable = create_engine(_resolve_database_url(), poolclass=pool.NullPool)
    try:
        with connectable.connect() as connection:
            _run_migrations_with_connection(connection)
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

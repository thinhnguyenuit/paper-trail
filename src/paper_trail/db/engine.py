from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

_POSTGRES_PREFIXES = ("postgres://", "postgresql://")
_PASSTHROUGH_PREFIXES = ("postgresql+psycopg://", "sqlite://")
_CONNINFO_IDENTITY_KEYS = frozenset({"dbname", "host", "user", "service"})


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def normalize_database_url(url: str) -> str:
    """Normalize a Postgres URL, libpq conninfo string, or SQLite URL for SQLAlchemy/Alembic."""
    stripped = url.strip()
    if not stripped:
        raise ValueError("Database URL must not be blank.")

    for prefix in _POSTGRES_PREFIXES:
        if stripped.startswith(prefix):
            remainder = stripped.removeprefix(prefix)
            if not remainder:
                raise ValueError("Database URL is missing connection target.")
            return f"postgresql+psycopg://{remainder}"

    for prefix in _PASSTHROUGH_PREFIXES:
        if stripped.startswith(prefix):
            remainder = stripped.removeprefix(prefix)
            if not remainder:
                raise ValueError("Database URL is missing connection target.")
            return stripped

    if "://" not in stripped and "=" in stripped:
        try:
            params = conninfo_to_dict(stripped)
        except ProgrammingError as exc:
            raise ValueError("Unsupported or invalid database URL.") from exc
        if _CONNINFO_IDENTITY_KEYS.isdisjoint(params):
            raise ValueError("Unsupported or invalid database URL.")
        port_raw = params.pop("port", None)
        try:
            port = int(str(port_raw)) if port_raw is not None else None
        except ValueError as exc:
            raise ValueError("Database URL contains an invalid port.") from exc
        query = {
            key: str(value)
            for key, value in params.items()
            if key not in {"user", "password", "host", "dbname"} and value is not None
        }
        host = _optional_str(params.get("host"))
        if host and host.startswith("/"):
            # Unix socket directories belong in the query, outside the URL authority.
            query["host"] = host
            host = None
            if port is not None:
                query["port"] = str(port)
                port = None
        built = URL.create(
            drivername="postgresql+psycopg",
            username=_optional_str(params.get("user")),
            password=_optional_str(params.get("password")),
            host=host,
            port=port,
            database=_optional_str(params.get("dbname")),
            query=query,
        )
        return built.render_as_string(hide_password=False)

    raise ValueError("Unsupported or invalid database URL.")


class Database:
    """One engine and session factory per app lifespan, with isolated transactions per task."""

    def __init__(self, database_url: str) -> None:
        url = normalize_database_url(database_url)
        if url.startswith("sqlite://"):
            url = url.replace("sqlite://", "sqlite+aiosqlite://", 1)
        # Neon already pools connections. Release each connection when its session closes.
        self.engine = create_async_engine(url, poolclass=NullPool, hide_parameters=True)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

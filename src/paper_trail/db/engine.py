from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

_DATABASE_DRIVERS = {
    "postgres": "postgresql+psycopg",
    "postgresql": "postgresql+psycopg",
    "postgresql+psycopg": "postgresql+psycopg",
    "sqlite": "sqlite",
}
_CONNINFO_IDENTITY_KEYS = frozenset({"dbname", "host", "user", "service"})


def normalize_database_url(url: str) -> str:
    """Normalize a Postgres URL, libpq conninfo string, or SQLite URL for SQLAlchemy/Alembic."""
    stripped = url.strip()
    if not stripped:
        raise ValueError("Database URL must not be blank.")

    scheme, separator, target = stripped.partition("://")
    if not separator and "=" in stripped:
        return _normalize_conninfo(stripped)

    driver = _DATABASE_DRIVERS.get(scheme)
    if not separator or driver is None:
        raise ValueError("Unsupported or invalid database URL.")
    if not target:
        raise ValueError("Database URL is missing connection target.")
    return f"{driver}://{target}"


def _normalize_conninfo(conninfo: str) -> str:
    try:
        params = conninfo_to_dict(conninfo)
    except ProgrammingError as exc:
        raise ValueError("Unsupported or invalid database URL.") from exc
    if _CONNINFO_IDENTITY_KEYS.isdisjoint(params):
        raise ValueError("Unsupported or invalid database URL.")

    query = {key: str(value) for key, value in params.items() if value is not None}
    username = query.pop("user", None)
    password = query.pop("password", None)
    database = query.pop("dbname", None)
    host = query.pop("host", None)
    raw_port = query.pop("port", None)
    try:
        port = int(raw_port) if raw_port is not None else None
    except ValueError as exc:
        raise ValueError("Database URL contains an invalid port.") from exc

    if host and host.startswith("/"):
        query["host"] = host
        host = None
        if port is not None:
            query["port"] = str(port)
            port = None

    url = URL.create(
        drivername="postgresql+psycopg",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
        query=query,
    )
    return url.render_as_string(hide_password=False)


class Database:
    """One engine and session factory per app lifespan, with isolated transactions per task."""

    def __init__(self, database_url: str) -> None:
        url = normalize_database_url(database_url)
        if url.startswith("sqlite://"):
            url = url.replace("sqlite://", "sqlite+aiosqlite://", 1)
        self.engine = create_async_engine(url, poolclass=NullPool, hide_parameters=True)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

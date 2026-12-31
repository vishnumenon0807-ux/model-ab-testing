"""Event log: one row per exposure (a recommendation shown) and one per click.

SQLite by default so it runs anywhere; set DATABASE_URL to use Postgres, e.g.
postgresql+psycopg://abtest:abtest@localhost:5432/abtest
"""

import os
import time

from sqlalchemy import (Boolean, Column, Float, Integer, MetaData, String, Table,
                        create_engine, event, func, insert, select)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

metadata = MetaData()

exposures = Table(
    "exposures", metadata,
    Column("request_id", String(36), primary_key=True),
    Column("experiment_id", String(100), nullable=False, index=True),
    Column("user_id", Integer, nullable=False),
    Column("arm", String(50), nullable=False),
    Column("model", String(100), nullable=False),
    Column("item_id", Integer, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("error", Boolean, nullable=False),
    Column("ts", Float, nullable=False),
)

clicks = Table(
    "clicks", metadata,
    # Primary key on request_id makes click logging idempotent: a retried or
    # double-fired click event can't be counted twice.
    Column("request_id", String(36), primary_key=True),
    Column("ts", Float, nullable=False),
)


def make_engine(url: str | None = None) -> Engine:
    url = url or os.environ.get("DATABASE_URL", "sqlite:///abtest.db")
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _wal(conn, _):
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
    else:
        engine = create_engine(url, pool_size=10, max_overflow=20)
    metadata.create_all(engine)
    return engine


def log_exposure(engine: Engine, **row) -> None:
    with engine.begin() as conn:
        conn.execute(insert(exposures).values(ts=time.time(), **row))


def log_click(engine: Engine, request_id: str) -> bool:
    """Returns False if the request_id was never exposed. Duplicate clicks are ignored."""
    with engine.begin() as conn:
        known = conn.execute(
            select(func.count()).select_from(exposures).where(exposures.c.request_id == request_id)
        ).scalar()
        if not known:
            return False
        values = {"request_id": request_id, "ts": time.time()}
        if engine.dialect.name == "postgresql":
            conn.execute(pg_insert(clicks).values(**values).on_conflict_do_nothing())
        else:
            conn.execute(insert(clicks).values(**values).prefix_with("OR IGNORE"))
    return True


def load_events(engine: Engine, experiment_id: str) -> list[tuple]:
    """(user_id, arm, latency_ms, error, clicked, ts) for every exposure, oldest first."""
    query = (
        select(exposures.c.user_id, exposures.c.arm, exposures.c.latency_ms,
               exposures.c.error, (clicks.c.request_id.is_not(None)).label("clicked"),
               exposures.c.ts)
        .select_from(exposures.outerjoin(clicks, exposures.c.request_id == clicks.c.request_id))
        .where(exposures.c.experiment_id == experiment_id)
        .order_by(exposures.c.ts)
    )
    with engine.connect() as conn:
        return conn.execute(query).all()

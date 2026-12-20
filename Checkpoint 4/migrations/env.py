from alembic import context
from sqlalchemy import create_engine, pool

from app.config import postgres_url
from app.database import Base


database_url = context.config.attributes.get("database_url") or postgres_url()
engine = create_engine(database_url, poolclass=pool.NullPool)
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()

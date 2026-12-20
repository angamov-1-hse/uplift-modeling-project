from collections.abc import Iterator, Sequence
from datetime import UTC, datetime

from fastapi import Request
from sqlalchemy import DateTime, Float, Index, String, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .config import MODEL_VERSION
from .schemas import Score


class Base(DeclarativeBase):
    pass


class PredictionRow(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    model_version: Mapped[str] = mapped_column(String(32))
    p_with_treatment: Mapped[float] = mapped_column(Float)
    p_without_treatment: Mapped[float] = mapped_column(Float)
    uplift: Mapped[float] = mapped_column(Float)

    __table_args__ = (Index("ix_predictions_created_at_id", "created_at", "id"),)


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


def save_predictions(session: Session, scores: Sequence[Score]) -> list[PredictionRow]:
    now = datetime.now(UTC)
    rows = [
        PredictionRow(created_at=now, model_version=MODEL_VERSION, **score.model_dump())
        for score in scores
    ]
    with session.begin():
        session.add_all(rows)
    return rows


def list_predictions(
    session: Session,
    created_from: datetime | None,
    created_to: datetime | None,
    limit: int,
    offset: int,
) -> Sequence[PredictionRow]:
    query = select(PredictionRow)
    if created_from is not None:
        query = query.where(PredictionRow.created_at >= created_from.astimezone(UTC))
    if created_to is not None:
        query = query.where(PredictionRow.created_at <= created_to.astimezone(UTC))
    query = query.order_by(PredictionRow.created_at.desc(), PredictionRow.id.desc())
    return session.scalars(query.offset(offset).limit(limit)).all()


def remove_prediction(session: Session, prediction_id: int) -> bool:
    with session.begin():
        statement = delete(PredictionRow).where(PredictionRow.id == prediction_id)
        removed = session.scalar(statement.returning(PredictionRow.id))
    return removed is not None

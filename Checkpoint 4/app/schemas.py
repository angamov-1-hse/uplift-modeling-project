from datetime import UTC, datetime
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Flag = Annotated[int, Field(strict=True, ge=0, le=1)]
ClientId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: Number
    gender_code: Annotated[int, Field(strict=True, ge=-1, le=1)]
    has_redeemed: Flag
    total_spend: Number
    visits: Number
    total_items: Number
    avg_unique_products: Number
    reg_points_received: Number
    reg_points_spent: Number
    exp_points_spent: Number
    average_check: Number
    recency_days: Number
    active_span_days: Number
    points_spent_ratio: Number
    card_tenure_days: Number
    has_purchases: Flag


class ClientFeatures(Features):
    client_id: ClientId


class BatchForward(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clients: Annotated[list[ClientFeatures], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_clients(self) -> "BatchForward":
        if len({client.client_id for client in self.clients}) != len(self.clients):
            raise ValueError("client_id must be unique within the batch")
        return self


class Score(BaseModel):
    p_with_treatment: float
    p_without_treatment: float
    uplift: float


class Prediction(Score):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    model_version: str

    @field_validator("created_at")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        # В тестах SQLite возвращает время без часового пояса, а приложение хранит его в UTC
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class ClientPrediction(Prediction):
    client_id: str


class BatchPredictions(BaseModel):
    predictions: list[ClientPrediction]


class PredictionHistory(BaseModel):
    items: list[Prediction]
    limit: int
    offset: int


class Recommendation(BaseModel):
    client_id: str
    uplift: float


class Recommendations(BaseModel):
    model_version: str
    recommendations: list[Recommendation]


class ServiceInfo(BaseModel):
    description: str
    model: str
    model_version: str
    features: list[str]


class Health(BaseModel):
    status: str


class AccessToken(BaseModel):
    access_token: str
    token_type: str = "bearer"

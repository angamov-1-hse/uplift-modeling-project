from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import AwareDatetime
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .auth import issue_token, require_admin
from .config import MODEL_VERSION
from .database import get_session, list_predictions, remove_prediction, save_predictions
from .inference import Predictor
from .recommendations import InvalidRecommendationInput, recommend
from .schemas import (
    AccessToken,
    BatchForward,
    BatchPredictions,
    ClientPrediction,
    Features,
    Health,
    Prediction,
    PredictionHistory,
    Recommendations,
    ServiceInfo,
)


router = APIRouter()
DbSession = Annotated[Session, Depends(get_session)]
MAX_INT64 = 2**63 - 1
MAX_PREDICTION_ID = 2**31 - 1


def get_predictor(request: Request) -> Predictor:
    return request.app.state.predictor


Model = Annotated[Predictor, Depends(get_predictor)]


@router.get("/info")
def info(predictor: Model) -> ServiceInfo:
    """Возвращает описание модели uplift и список её входных признаков"""
    return ServiceInfo(
        description="Estimates how contacting a customer changes their purchase probability.",
        model=predictor.name,
        model_version=MODEL_VERSION,
        features=predictor.features,
    )


@router.get("/health", responses={503: {"description": "Database unavailable"}})
def health(session: DbSession) -> Health:
    """Проверяет доступность базы после загрузки модели"""
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable") from exc
    return Health(status="ok")


@router.post("/forward")
def forward(
    payload: Features | BatchForward, predictor: Model, session: DbSession
) -> Prediction | BatchPredictions:
    """Сохраняет прогнозы uplift для одного клиента или пакета и возвращает их в порядке запроса"""
    if isinstance(payload, BatchForward):
        scores = predictor.predict(payload.clients)
        rows = save_predictions(session, scores)
        return BatchPredictions(
            predictions=[
                ClientPrediction(
                    client_id=client.client_id, **Prediction.model_validate(row).model_dump()
                )
                for client, row in zip(payload.clients, rows, strict=True)
            ]
        )

    scores = predictor.predict([payload])
    return Prediction.model_validate(save_predictions(session, scores)[0])


@router.post("/recommendations")
def recommendations(
    file: Annotated[UploadFile, File(description="UTF-8 CSV with client_id and all 16 features")],
    top_n: Annotated[int, Form(ge=1, le=MAX_INT64, description="Exact number of clients to return")],
    predictor: Model,
) -> Recommendations:
    """Ранжирует клиентов из CSV по убыванию uplift, сохраняя порядок строк при равных оценках"""
    try:
        selected = recommend(file.file, top_n, predictor)
    except InvalidRecommendationInput as exc:
        raise HTTPException(
            422, detail=[{"type": "value_error", "loc": ["body", *exc.location], "msg": str(exc)}]
        ) from exc
    return Recommendations(model_version=MODEL_VERSION, recommendations=selected)


@router.get("/history", responses={400: {"description": "Dates are out of order"}})
def history(
    session: DbSession,
    created_from: AwareDatetime | None = None,
    created_to: AwareDatetime | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=MAX_INT64)] = 0,
) -> PredictionHistory:
    """Возвращает прогнозы от новых к старым с фильтрацией по времени, включая границы диапазона"""
    if created_from is not None and created_to is not None and created_from > created_to:
        raise HTTPException(400, "created_from must be before or equal to created_to")
    rows = list_predictions(session, created_from, created_to, limit, offset)
    return PredictionHistory(
        items=[Prediction.model_validate(row) for row in rows], limit=limit, offset=offset
    )


@router.post("/token", responses={401: {"description": "Invalid credentials"}})
def token(
    request: Request, credentials: Annotated[OAuth2PasswordRequestForm, Depends()]
) -> AccessToken:
    """Выдаёт администратору JWT со сроком действия один час"""
    return AccessToken(
        access_token=issue_token(request.app.state.settings, credentials.username, credentials.password)
    )


@router.delete(
    "/history/{id}",
    status_code=204,
    dependencies=[Depends(require_admin)],
    responses={401: {"description": "Invalid bearer token"}, 404: {"description": "Prediction absent"}},
)
def delete_history(id: Annotated[int, Path(ge=1, le=MAX_PREDICTION_ID)], session: DbSession) -> Response:
    """Удаляет один прогноз по ID"""
    if not remove_prediction(session, id):
        raise HTTPException(404, "Prediction not found")
    return Response(status_code=204)

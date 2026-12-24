from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .config import ARTIFACTS_DIR, Settings
from .inference import Predictor
from .routes import router


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings if settings is not None else Settings.from_env()
        app.state.predictor = Predictor(ARTIFACTS_DIR)
        engine = create_engine(app.state.settings.database_url, pool_pre_ping=True)
        app.state.session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        try:
            yield
        finally:
            engine.dispose()

    api = FastAPI(title="X5 RetailHero Uplift API", version="1.0", lifespan=lifespan)
    api.include_router(router)
    return api


app = create_app()

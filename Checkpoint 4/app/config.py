import os
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import URL


ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_VERSION = "s-catboost-v1"


def postgres_url() -> URL:
    return URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.environ.get("POSTGRES_HOST", "db"),
        port=5432,
        database=os.environ["POSTGRES_DB"],
        query={"connect_timeout": "3"},
    )


@dataclass(frozen=True)
class Settings:
    database_url: URL | str
    jwt_secret: str
    admin_username: str
    admin_password: str

    @classmethod
    def from_env(cls) -> "Settings":
        jwt_secret = os.environ["JWT_SECRET"]
        admin_username = os.environ["ADMIN_USERNAME"]
        admin_password = os.environ["ADMIN_PASSWORD"]
        if len(jwt_secret.encode()) < 32 or not admin_username or not admin_password:
            raise ValueError("Set admin credentials and a JWT_SECRET of at least 32 bytes")
        return cls(postgres_url(), jwt_secret, admin_username, admin_password)

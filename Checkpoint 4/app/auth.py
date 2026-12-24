from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from jwt import InvalidTokenError

from .config import Settings


TOKEN_ALGORITHM = "HS256"
TOKEN_LIFETIME = timedelta(minutes=60)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token", auto_error=False)


def unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Invalid credentials or bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def issue_token(settings: Settings, username: str, password: str) -> str:
    username_matches = compare_digest(settings.admin_username.encode(), username.encode())
    password_matches = compare_digest(settings.admin_password.encode(), password.encode())
    if not (username_matches and password_matches):
        raise unauthorized()

    return jwt.encode(
        {"sub": username, "exp": datetime.now(UTC) + TOKEN_LIFETIME},
        settings.jwt_secret,
        algorithm=TOKEN_ALGORITHM,
    )


def require_admin(request: Request, token: Annotated[str | None, Depends(oauth2_scheme)]) -> None:
    if token is None:
        raise unauthorized()

    settings: Settings = request.app.state.settings
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[TOKEN_ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
    except InvalidTokenError as exc:
        raise unauthorized() from exc
    if claims["sub"] != settings.admin_username:
        raise unauthorized()

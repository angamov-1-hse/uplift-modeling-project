import csv
import json
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.config import Settings
from app.main import create_app
from app.schemas import ClientFeatures


ROOT = Path(__file__).resolve().parents[1]
FEATURES = json.loads((ROOT / "examples/client.json").read_text())
BATCH = json.loads((ROOT / "examples/batch.json").read_text())


@pytest.fixture
def api(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'test.db'}"
    migration = Config(str(ROOT / "alembic.ini"))
    migration.attributes["database_url"] = database_url
    command.upgrade(migration, "head")
    settings = Settings(database_url, "test-secret-" * 4, "admin", "local-test-password")
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client, settings


def send_csv(client, rows, top_n, fields=None):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return client.post(
        "/recommendations",
        data={"top_n": top_n},
        files={"file": ("clients.csv", stream.getvalue().encode("utf-8-sig"), "text/csv")},
    )


def test_info_and_health(api):
    client, _ = api
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["model"] == "S-CatBoost"
    assert response.json()["features"] == list(FEATURES)
    assert client.get("/health").json() == {"status": "ok"}


def test_forward_batch_and_history(api):
    client, _ = api
    single = client.post("/forward", json=FEATURES)
    assert single.status_code == 200
    prediction = single.json()
    assert prediction["uplift"] == pytest.approx(
        prediction["p_with_treatment"] - prediction["p_without_treatment"]
    )

    batch = client.post("/forward", json=BATCH)
    assert batch.status_code == 200
    predictions = batch.json()["predictions"]
    assert [item["client_id"] for item in predictions] == [
        row["client_id"] for row in BATCH["clients"]
    ]
    assert predictions[0]["uplift"] == pytest.approx(prediction["uplift"])
    ids = [row["id"] for row in reversed(predictions)] + [prediction["id"]]

    page = client.get("/history", params={"limit": 1, "offset": 1}).json()
    assert (page["limit"], page["offset"]) == (1, 1)
    assert [item["id"] for item in page["items"]] == ids[1:2]
    assert "client_id" not in page["items"][0]
    start = datetime.fromisoformat(prediction["created_at"])
    filtered = client.get(
        "/history", params={"created_from": start.isoformat(), "created_to": start.isoformat()}
    )
    assert [item["id"] for item in filtered.json()["items"]] == [prediction["id"]]
    assert client.get(
        "/history",
        params={"created_from": start.isoformat(), "created_to": (start - timedelta(days=1)).isoformat()},
    ).status_code == 400
    assert client.get("/history", params={"limit": 0}).status_code == 422
    assert client.get("/history", params={"offset": 2**63}).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"clients": [BATCH["clients"][0], BATCH["clients"][0]]},
        {"clients": [BATCH["clients"][0], {**BATCH["clients"][1], "age": "invalid"}]},
    ],
)
def test_invalid_forward_leaves_history_empty(api, payload):
    client, _ = api
    assert client.post("/forward", json=payload).status_code == 422
    assert client.get("/history").json()["items"] == []


def test_batch_rolls_back_if_database_rejects_a_row(api):
    client, settings = api
    engine = create_engine(settings.database_url)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TRIGGER reject_second BEFORE INSERT ON predictions "
            "WHEN (SELECT count(*) FROM predictions) > 0 "
            "BEGIN SELECT RAISE(ABORT, 'test rejection'); END"
        )
    engine.dispose()
    assert client.post("/forward", json=BATCH).status_code == 500
    assert client.get("/history").json()["items"] == []


def test_jwt_delete(api):
    client, settings = api
    prediction_id = client.post("/forward", json=FEATURES).json()["id"]
    url = f"/history/{prediction_id}"
    assert client.delete(url).status_code == 401
    assert client.delete(url, headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.post("/token", data={"username": settings.admin_username, "password": "wrong"}).status_code == 401
    response = client.post(
        "/token", data={"username": settings.admin_username, "password": settings.admin_password}
    )
    assert response.status_code == 200
    headers = {"Authorization": f"Bearer {response.json()['access_token']}"}
    assert client.delete(f"/history/{2**31}", headers=headers).status_code == 422
    assert client.delete(url, headers=headers).status_code == 204
    assert client.delete(url, headers=headers).status_code == 404
    assert client.get("/history").json()["items"] == []


def test_recommendations_rank_real_scores_exactly(api):
    client, _ = api
    source = ROOT / "examples/clients.csv"
    with source.open(newline="") as stream:
        clients = [
            ClientFeatures.model_validate_strings(row).model_dump()
            for row in csv.DictReader(stream)
        ]
    predictions = client.post("/forward", json={"clients": clients}).json()["predictions"]
    expected = sorted(predictions, key=lambda row: row["uplift"], reverse=True)
    assert expected[-1]["uplift"] < 0
    for top_n in (2, len(clients)):
        response = client.post(
            "/recommendations",
            data={"top_n": top_n},
            files={"file": (source.name, source.read_bytes(), "text/csv")},
        )
        assert response.status_code == 200
        result = response.json()["recommendations"]
        assert [row["client_id"] for row in result] == [
            row["client_id"] for row in expected[:top_n]
        ]
        assert [row["uplift"] for row in result] == pytest.approx(
            [row["uplift"] for row in expected[:top_n]]
        )
    assert len(client.get("/history").json()["items"]) == len(clients)


def test_recommendations_keep_csv_order_for_ties(api):
    client, _ = api
    rows = [{"client_id": name, **FEATURES} for name in ("third", "first", "second")]
    response = send_csv(client, rows, 2, fields=list(reversed(rows[0])))
    assert response.status_code == 200
    assert [row["client_id"] for row in response.json()["recommendations"]] == ["third", "first"]


@pytest.mark.parametrize(
    ("case", "top_n", "location"),
    [
        ("invalid_number", 1, ["file", 3, "age"]),
        ("duplicate", 1, ["file", 3, "client_id"]),
        ("missing_column", 1, ["file", 1, "age"]),
        ("valid", 3, ["top_n"]),
        ("valid", 2**63, ["top_n"]),
    ],
)
def test_recommendations_reject_bad_inputs(api, case, top_n, location):
    client, _ = api
    rows = [{"client_id": name, **FEATURES} for name in ("a", "b")]
    if case == "invalid_number":
        rows[1]["age"] = "NaN"
    elif case == "duplicate":
        rows[1]["client_id"] = "a"
    elif case == "missing_column":
        for row in rows:
            row.pop("age")
    response = send_csv(client, rows, top_n)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", *location]

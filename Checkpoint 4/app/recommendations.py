import csv
from collections.abc import Iterator
from heapq import nlargest
from io import TextIOWrapper
from itertools import batched
from typing import BinaryIO

from pydantic import ValidationError

from .inference import Predictor
from .schemas import ClientFeatures, Recommendation


class InvalidRecommendationInput(ValueError):
    def __init__(self, message: str, *location: str | int):
        super().__init__(message)
        self.location = location


def read_clients(source: TextIOWrapper) -> Iterator[ClientFeatures]:
    reader = csv.reader(source, strict=True)
    seen = set()
    try:
        columns = next(reader, None)
        expected = set(ClientFeatures.model_fields)
        if columns is None:
            raise InvalidRecommendationInput("CSV is empty", "file")
        if len(set(columns)) != len(columns):
            raise InvalidRecommendationInput("Duplicate CSV column", "file", 1)
        for column in ClientFeatures.model_fields:
            if column not in columns:
                raise InvalidRecommendationInput("Missing CSV column", "file", 1, column)
        unexpected = next((column for column in columns if column not in expected), None)
        if unexpected is not None:
            raise InvalidRecommendationInput("Unexpected CSV column", "file", 1, unexpected)

        for values in reader:
            line = reader.line_num
            if len(values) != len(columns):
                position = ("file", line)
                if len(values) < len(columns):
                    position += (columns[len(values)],)
                raise InvalidRecommendationInput("Unexpected number of CSV values", *position)
            try:
                client = ClientFeatures.model_validate_strings(dict(zip(columns, values, strict=True)))
            except ValidationError as exc:
                error = exc.errors()[0]
                raise InvalidRecommendationInput(
                    error["msg"], "file", line, *error["loc"]
                ) from exc
            if client.client_id in seen:
                raise InvalidRecommendationInput("Duplicate client_id", "file", line, "client_id")
            seen.add(client.client_id)
            yield client
    except UnicodeDecodeError as exc:
        raise InvalidRecommendationInput("CSV must be encoded as UTF-8", "file") from exc
    except csv.Error as exc:
        raise InvalidRecommendationInput("Malformed CSV", "file", reader.line_num) from exc


def score_clients(source: TextIOWrapper, predictor: Predictor) -> Iterator[Recommendation]:
    for batch in batched(read_clients(source), 1024):
        for client, score in zip(batch, predictor.predict(batch), strict=True):
            yield Recommendation(client_id=client.client_id, uplift=score.uplift)


def recommend(file: BinaryIO, top_n: int, predictor: Predictor) -> list[Recommendation]:
    source = TextIOWrapper(file, encoding="utf-8-sig", newline="")
    try:
        # При равных оценках nlargest сохраняет порядок строк даже на границе top_n
        selected = nlargest(top_n, score_clients(source, predictor), key=lambda item: item.uplift)
    finally:
        source.detach()
    if not selected:
        raise InvalidRecommendationInput("CSV must contain at least one client", "file")
    if len(selected) < top_n:
        raise InvalidRecommendationInput("top_n exceeds the number of CSV clients", "top_n")
    return selected

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from .schemas import Features, Score


class Predictor:
    def __init__(self, artifacts_dir: Path):
        metadata = json.loads((artifacts_dir / "metadata.json").read_text())
        self.name: str = metadata["model"]
        self.features: list[str] = metadata["features"]
        self.model = CatBoostClassifier()
        self.model.load_model(str(artifacts_dir / "s_catboost.cbm"))
        if (
            self.features != list(Features.model_fields)
            or self.model.feature_names_ != [*self.features, metadata["treatment_feature"]]
            or metadata["treatment_feature"] != "treatment"
            or self.model.classes_.tolist() != [0, 1]
        ):
            raise ValueError("Model features or classes do not match the API schema")

    def predict(self, clients: Sequence[Features]) -> list[Score]:
        values = np.asarray(
            [[getattr(client, feature) for feature in self.features] for client in clients],
            dtype=np.float64,
        )
        count = len(clients)
        scenarios = np.zeros((2 * count, len(self.features) + 1), dtype=np.float64)
        scenarios[:count, :-1] = values
        scenarios[count:, :-1] = values
        scenarios[:count, -1] = 1
        probabilities = self.model.predict_proba(scenarios, thread_count=2)[:, 1].tolist()
        return [
            Score(
                p_with_treatment=with_contact,
                p_without_treatment=without_contact,
                uplift=with_contact - without_contact,
            )
            for with_contact, without_contact in zip(
                probabilities[:count], probabilities[count:], strict=True
            )
        ]

"""Scores the models on held-out designs and against published experiments."""

import numpy as np
import pandas as pd

from .dataset import INPUTS, TARGETS
from .design import CALIBRATION_STUDY
from .metrics import log_rmse, regression_metrics
from .models import BaseModel

SYNTHETIC_TEST = "synthetic held-out designs"
PUBLISHED_TEST = "published experiments"
INDEPENDENT_TEST = "independent experiments"
POROSITY_BANDS = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
FEATURE_LABELS = {
    "porosity": "Porosity",
    "pore_size_um": "Pore size",
    "strut_thickness_um": "Strut thickness",
    "unit_cell": "Unit cell",
    "material": "Material",
}


def published_predictions(check: pd.DataFrame) -> pd.DataFrame:
    """Return the predicted columns under their usual names."""
    return check[[f"predicted_{t}" for t in TARGETS]].set_axis(TARGETS, axis=1)


class ModelEvaluator:
    """Holds the data splits and runs every check on them."""

    def __init__(self, data: pd.DataFrame):
        """Separate the dataset into its four splits."""
        self.published = data[data.split == "published"]
        self.train = data[data.split == "train"]
        self.validation = data[data.split == "validation"]
        self.test = data[data.split == "test"]

    def fit(
        self, model_class: type[BaseModel], leave_out: str | None = None
    ) -> BaseModel:
        """Train on all training data, optionally without one study.

        Measurements marked as unreliable in the data file are never used for
        training, but they still count in the published check.
        """
        published = self.published[
            (self.published.source_id != leave_out)
            & (self.published.use_in_training == "yes")
        ]
        return model_class().train(
            pd.concat([self.train, published]), self.validation
        )

    def validation_error(self, model: BaseModel) -> float:
        """Used only to choose between models; the test set stays untouched."""
        return log_rmse(
            self.validation[TARGETS], model.predict(self.validation)
        )

    def published_check(self, model_class: type[BaseModel]) -> pd.DataFrame:
        """Predict each study with a model that never saw it."""
        parts = []
        for study, rows in self.published.groupby("source_id"):
            predicted = self.fit(model_class, leave_out=study).predict(rows)
            parts.append(
                rows[["source_id", *INPUTS, *TARGETS]].join(
                    predicted.add_prefix("predicted_")
                )
            )
        return pd.concat(parts)

    def score(self, model: BaseModel, check: pd.DataFrame) -> list[dict]:
        """Return the metrics of one model on each of the three tests.

        The independent test leaves out the study whose measurements were
        used to set the constants behind the synthetic data.
        """
        independent = check[check.source_id != CALIBRATION_STUDY]
        results = {SYNTHETIC_TEST: model.evaluate(self.test)}
        for test, rows in (
            (PUBLISHED_TEST, check),
            (INDEPENDENT_TEST, independent),
        ):
            results[test] = {
                t: regression_metrics(rows[t], rows[f"predicted_{t}"])
                for t in TARGETS
            }
        return [
            {"model": model.name, "tested_on": test, "target": t, **metrics}
            for test, targets in results.items()
            for t, metrics in targets.items()
        ]

    def error_by_porosity(
        self, model: BaseModel, check: pd.DataFrame
    ) -> pd.DataFrame:
        """Report the error for each porosity band."""
        rows = []
        for label, data, predicted in (
            (SYNTHETIC_TEST, self.test, model.predict(self.test)),
            (PUBLISHED_TEST, check, published_predictions(check)),
        ):
            bands = pd.cut(data.porosity, POROSITY_BANDS, include_lowest=True)
            for band, index in data.groupby(
                bands, observed=True
            ).groups.items():
                low, high = max(band.left, POROSITY_BANDS[0]), band.right
                for t in TARGETS:
                    scores = regression_metrics(
                        data.loc[index, t], predicted.loc[index, t]
                    )
                    rows.append(
                        {
                            "tested_on": label,
                            "porosity": f"{low:.0%}-{high:.0%}",
                            "target": t,
                            **scores,
                        }
                    )
        return pd.DataFrame(rows)

    def feature_importance(
        self, model: BaseModel, repeats: int = 10
    ) -> pd.DataFrame:
        """Shuffle one input at a time and measure how much the error grows."""
        rng = np.random.default_rng(0)
        base = model.predict(self.test)
        rows = []
        for feature, label in FEATURE_LABELS.items():
            increases = {t: [] for t in TARGETS}
            for _ in range(repeats):
                shuffled = self.test.copy()
                # Shuffling breaks the link between this input and the result.
                shuffled[feature] = rng.permutation(
                    shuffled[feature].to_numpy()
                )
                predicted = model.predict(shuffled)
                for t in TARGETS:
                    increases[t].append(
                        log_rmse(self.test[t], predicted[t])
                        - log_rmse(self.test[t], base[t])
                    )
            rows += [
                {
                    "feature": label,
                    "target": t,
                    "importance": float(np.mean(v)),
                }
                for t, v in increases.items()
            ]
        table = pd.DataFrame(rows)
        totals = table.groupby("target").importance.transform(
            lambda v: v.clip(lower=0).sum()
        )
        table["share_pct"] = 100 * table.importance.clip(lower=0) / totals
        return table

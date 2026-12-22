"""The shared interface that every model inherits."""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..dataset import TARGETS
from ..design import MATERIALS, UNIT_CELLS
from ..metrics import regression_metrics

# Published measurements are few but real, so each counts as much as several
# synthetic samples.
PUBLISHED_WEIGHT = 5.0


def encode(designs: pd.DataFrame) -> np.ndarray:
    """Turn designs into scaled numbers and category columns."""
    columns = [
        (designs.porosity - 0.65) / 0.15,
        (designs.pore_size_um - 850) / 375,
        (designs.strut_thickness_um - 475) / 190,
    ]
    columns += [designs.material == name for name in MATERIALS]
    columns += [designs.unit_cell == name for name in UNIT_CELLS]
    return np.column_stack([np.asarray(c, dtype=float) for c in columns])


class BaseModel(ABC):
    """Predicts elastic modulus and compressive strength of scaffolds."""

    name: str

    @abstractmethod
    def train(self, data, validation) -> "BaseModel":
        """Learn from the data and return the model itself."""

    @abstractmethod
    def predict(self, designs: pd.DataFrame) -> pd.DataFrame:
        """Return the predicted modulus (GPa) and strength (MPa)."""

    def evaluate(self, data: pd.DataFrame) -> dict[str, dict]:
        """Return the metrics for each target."""
        predicted = self.predict(data)
        return {t: regression_metrics(data[t], predicted[t]) for t in TARGETS}


class LearnedModel(BaseModel):
    """A model that learns from data; subclasses add _fit and _predict.

    Both targets span several orders of magnitude between polymers and
    titanium, so the models learn log10 values. Predictions are converted
    back to GPa and MPa.
    """

    def train(self, data, validation) -> "LearnedModel":
        """Encode the data, then fit the model on log10 targets."""
        weights = np.where(data.origin == "published", PUBLISHED_WEIGHT, 1.0)
        self._fit(
            encode(data),
            np.log10(data[TARGETS].to_numpy()),
            weights,
            encode(validation),
            np.log10(validation[TARGETS].to_numpy()),
        )
        return self

    def predict(self, designs: pd.DataFrame) -> pd.DataFrame:
        """Return the predicted modulus (GPa) and strength (MPa)."""
        return pd.DataFrame(
            10 ** self._predict(encode(designs)),
            columns=TARGETS,
            index=designs.index,
        )

    @abstractmethod
    def _fit(self, x, y, weights, x_val, y_val) -> None:
        """Learn from encoded designs x and log10 targets y."""

    @abstractmethod
    def _predict(self, x) -> np.ndarray:
        """Return log10 predictions, one column per target."""

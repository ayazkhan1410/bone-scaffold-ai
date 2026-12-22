"""Regression models, and the plain Gibson-Ashby formula as a reference."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures

from ..dataset import TARGETS
from ..design import MATERIALS, UNIT_CELLS, gibson_ashby
from .base import BaseModel, LearnedModel


class LinearRegressionModel(LearnedModel):
    """Weighted least squares: the simplest baseline."""

    name = "Linear regression"

    def _fit(self, x, y, weights, x_val, y_val):
        """Fit a straight-line relation on the log scale."""
        self.model = LinearRegression().fit(x, y, sample_weight=weights)

    def _predict(self, x):
        """Return log10 predictions from the fitted model."""
        return self.model.predict(x)


class PolynomialRegressionModel(LearnedModel):
    """Squares and products of the inputs, with light regularisation."""

    name = "Polynomial regression"

    def _fit(self, x, y, weights, x_val, y_val):
        """Expand the inputs, then fit a ridge regression."""
        # Ridge keeps the many product terms from overfitting.
        self.features = PolynomialFeatures(degree=2, include_bias=False)
        self.model = Ridge(alpha=1.0).fit(
            self.features.fit_transform(x), y, sample_weight=weights
        )

    def _predict(self, x):
        """Return log10 predictions from the fitted model."""
        return self.model.predict(self.features.transform(x))


class RandomForestModel(LearnedModel):
    """Average of 200 decision trees: the tree-based comparison."""

    name = "Random forest"

    def _fit(self, x, y, weights, x_val, y_val):
        """Grow the trees with a fixed seed, so results repeat."""
        self.model = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1
        )
        self.model.fit(x, y, sample_weight=weights)
        # Several cores help training but slow down small predictions.
        self.model.n_jobs = 1

    def _predict(self, x):
        """Return log10 predictions from the fitted model."""
        return self.model.predict(x)


class GibsonAshbyReference(BaseModel):
    """The formula with no learning, as a benchmark for the models."""

    name = "Gibson-Ashby formula"

    def train(self, data, validation):
        """Return unchanged: the formula has nothing to learn."""
        return self

    def predict(self, designs):
        """Apply the formula to each material and unit cell group."""
        result = pd.DataFrame(
            index=designs.index, columns=TARGETS, dtype=float
        )
        for (material, cell), rows in designs.groupby(
            ["material", "unit_cell"]
        ).groups.items():
            values = gibson_ashby(
                MATERIALS[material], UNIT_CELLS[cell], designs.porosity[rows]
            )
            result.loc[rows] = np.column_stack(values)
        return result

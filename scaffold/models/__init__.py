"""Prediction models. Every model shares the BaseModel interface."""

from .base import BaseModel
from .neural_net import NeuralNetworkModel
from .regression import (
    GibsonAshbyReference,
    LinearRegressionModel,
    PolynomialRegressionModel,
    RandomForestModel,
)

# The models that learn from data, in the order they are reported.
LEARNED_MODELS = [
    LinearRegressionModel,
    PolynomialRegressionModel,
    RandomForestModel,
    NeuralNetworkModel,
]

__all__ = [
    "BaseModel",
    "GibsonAshbyReference",
    "LEARNED_MODELS",
    "LinearRegressionModel",
    "NeuralNetworkModel",
    "PolynomialRegressionModel",
    "RandomForestModel",
]

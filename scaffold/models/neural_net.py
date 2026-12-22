"""Multilayer perceptron built with PyTorch."""

import copy

import torch
from torch import nn

from .base import LearnedModel


class NeuralNetworkModel(LearnedModel):
    """Two hidden layers, trained with Adam and early stopping."""

    name = "Neural network (MLP)"
    HIDDEN = 64
    MAX_EPOCHS = 400
    PATIENCE = 40
    BATCH_SIZE = 128
    LEARNING_RATE = 3e-3

    def _fit(self, x, y, weights, x_val, y_val):
        """Train in batches and keep the best validation weights."""
        torch.manual_seed(0)
        x, y, x_val, y_val = (
            torch.tensor(a, dtype=torch.float32) for a in (x, y, x_val, y_val)
        )
        weights = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)
        # Scale both targets to a similar size, so neither dominates the loss.
        self.mean, self.std = y.mean(0), y.std(0)
        y, y_val = (y - self.mean) / self.std, (y_val - self.mean) / self.std

        self.network = nn.Sequential(
            nn.Linear(x.shape[1], self.HIDDEN),
            nn.SiLU(),
            nn.Linear(self.HIDDEN, self.HIDDEN),
            nn.SiLU(),
            nn.Linear(self.HIDDEN, y.shape[1]),
        )
        optimiser = torch.optim.Adam(
            self.network.parameters(), lr=self.LEARNING_RATE, weight_decay=1e-5
        )
        best_loss, waited = float("inf"), 0
        best_state = copy.deepcopy(self.network.state_dict())
        for _ in range(self.MAX_EPOCHS):
            self.network.train()
            for batch in torch.randperm(len(x)).split(self.BATCH_SIZE):
                error = (self.network(x[batch]) - y[batch]) ** 2
                loss = (weights[batch] * error).sum() / weights[batch].sum()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            self.network.eval()
            with torch.no_grad():
                val_loss = nn.functional.mse_loss(
                    self.network(x_val), y_val
                ).item()
            if val_loss < best_loss:
                best_loss, waited = val_loss, 0
                # Copied, because training keeps changing the live weights.
                best_state = copy.deepcopy(self.network.state_dict())
            else:
                # Early stopping: give up once the loss has stopped improving.
                waited += 1
                if waited >= self.PATIENCE:
                    break
        self.network.load_state_dict(best_state)

    def _predict(self, x):
        """Run the network and undo the target scaling."""
        self.network.eval()
        with torch.no_grad():
            scaled = self.network(torch.tensor(x, dtype=torch.float32))
        return (scaled * self.std + self.mean).numpy().astype(float)

"""Neural network surrogate for cantilever tip deflection and peak stress."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from .._validation import require_positive, require_positive_integer
from ..dataset import features_and_targets


class NeuralNetwork(nn.Module):
    """Map beam features to the two surrogate targets."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_sizes: tuple[int, ...],
    ) -> None:
        super().__init__()

        require_positive_integer("input_size", input_size)
        require_positive_integer("output_size", output_size)
        for width in hidden_sizes:
            require_positive_integer("hidden width", width)
        sizes = (input_size, *hidden_sizes)
        self.linear_relu_stack = nn.Sequential()

        for i in range(1, len(sizes)):
            self.linear_relu_stack.extend(
                [nn.Linear(sizes[i - 1], sizes[i]), nn.ReLU()]
            )

        # A positive deflection or stress below its training mean has a negative
        # standardized value, so the output layer must allow negative predictions.
        self.linear_relu_stack.append(nn.Linear(sizes[-1], output_size))

    def forward(self, features: Tensor) -> Tensor:
        """Map a batch of input features to a batch of predictions."""
        return self.linear_relu_stack(features)


@dataclass
class FittedNeuralNetwork:
    """Trained model, preprocessing statistics, and epoch loss histories."""

    model: NeuralNetwork
    feature_means: pd.Series
    feature_stds: pd.Series
    target_means: pd.Series
    target_stds: pd.Series
    training_losses: list[float]
    validation_losses: list[float]
    best_epoch: int | None = None


@dataclass
class EarlyStopping:
    patience: int
    min_delta: float = 0.0
    best_loss: float = float("inf")
    best_epoch: int = 0
    patience_reference: float = float("inf")
    epochs_without_improvement: int = 0

    def update(self, epoch: int, validation_loss: float) -> bool:
        """Update early stopping state and return whether training should stop."""
        if validation_loss < self.best_loss:
            self.best_loss = validation_loss
            self.best_epoch = epoch

        # Compare with the last reset so small gains can accumulate across epochs.
        if self.patience_reference - validation_loss > self.min_delta:
            self.epochs_without_improvement = 0
            self.patience_reference = validation_loss
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience


def _training_scales(data: pd.DataFrame) -> pd.Series:
    scales = data.std(ddof=0)
    # Rounding can give a constant column such as 0.3 a tiny nonzero deviation.
    valid = (data.nunique() > 1) & np.isfinite(scales) & (scales > 0)
    if not valid.all():
        raise ValueError(
            f"Expected varying, finite training values for {scales.index[~valid].tolist()}."
        )
    return scales


def _standardize(
    data: pd.DataFrame, means: pd.Series, scales: pd.Series
) -> pd.DataFrame:
    """Apply training statistics in the column order used to fit the model."""
    if data.empty or not data.columns.is_unique:
        raise ValueError("Expected nonempty data with unique columns.")
    missing = means.index.difference(data.columns)
    extra = data.columns.difference(means.index)
    if len(missing) or len(extra):
        raise ValueError(
            f"Missing columns: {missing.tolist()}. Unexpected columns: {extra.tolist()}."
        )
    # PyTorch uses column positions once pandas labels are removed.
    standardized = ((data.loc[:, means.index] - means) / scales).astype(np.float32)
    if not np.isfinite(standardized.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Standardized values must be finite.")
    return standardized


def _make_dataset(features: pd.DataFrame, targets: pd.DataFrame) -> TensorDataset:
    """Convert standardized rows into paired float32 tensors."""
    return TensorDataset(
        torch.tensor(features.to_numpy(), dtype=torch.float32),
        torch.tensor(targets.to_numpy(), dtype=torch.float32),
    )


def _batch_loss(model: NeuralNetwork, features: Tensor, targets: Tensor) -> Tensor:
    predictions = model(features)
    if predictions.shape != targets.shape:
        raise ValueError("Network predictions and targets must have identical shapes.")
    loss = nn.functional.mse_loss(predictions, targets)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss. Check the inputs and learning rate.")
    return loss


def fit(
    model: NeuralNetwork,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    feature_columns: list[str] | None = None,
    target_columns: list[str] | None = None,
    patience: int | None = None,
    min_delta: float = 0.0,
    on_epoch_end: Callable[[int, FittedNeuralNetwork], None] | None = None,
) -> FittedNeuralNetwork:
    """Train for up to epochs passes, observing the live fit after each 1-based epoch.

    With patience=None, keep the final weights. Otherwise stop after patience
    epochs without a validation MSE drop greater than min_delta relative to
    the last patience reset. Restore the lowest-loss weights even if training
    reaches the epoch limit. Histories include every completed epoch.
    """
    require_positive_integer("epochs", epochs)
    require_positive_integer("batch_size", batch_size)
    require_positive("learning_rate", learning_rate)
    if patience is not None:
        require_positive_integer("patience", patience)
    if not isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    if feature_columns is None and any(
        "is_distributed" in frame for frame in (training, validation)
    ):
        raise ValueError(
            "Set feature_columns explicitly for load data to include or omit is_distributed."
        )
    training_features, training_targets = features_and_targets(
        training, feature_columns=feature_columns, target_columns=target_columns
    )
    validation_features, validation_targets = features_and_targets(
        validation, feature_columns=feature_columns, target_columns=target_columns
    )
    if model.linear_relu_stack[0].in_features != training_features.shape[1]:
        raise ValueError("Network input size must match the selected features.")
    if model.linear_relu_stack[-1].out_features != training_targets.shape[1]:
        raise ValueError("Network output size must match the selected targets.")

    # Use training statistics for both splits so validation data cannot affect scaling.
    feature_means = training_features.mean()
    feature_stds = _training_scales(training_features)
    target_means = training_targets.mean()
    target_stds = _training_scales(training_targets)

    training_dataset = _make_dataset(
        _standardize(training_features, feature_means, feature_stds),
        _standardize(training_targets, target_means, target_stds),
    )
    validation_dataset = _make_dataset(
        _standardize(validation_features, feature_means, feature_stds),
        _standardize(validation_targets, target_means, target_stds),
    )

    training_dataloader = DataLoader(
        training_dataset, batch_size=batch_size, shuffle=True
    )
    validation_dataloader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    training_losses: list[float] = []
    validation_losses: list[float] = []

    fitted = FittedNeuralNetwork(
        model=model,
        feature_means=feature_means,
        feature_stds=feature_stds,
        target_means=target_means,
        target_stds=target_stds,
        training_losses=training_losses,
        validation_losses=validation_losses,
    )

    best_weights = None
    early_stopping = (
        EarlyStopping(patience=patience, min_delta=min_delta)
        if patience is not None
        else None
    )

    for epoch in range(1, epochs + 1):
        model.train()
        training_loss_sum = 0.0

        for batch_feature, batch_target in training_dataloader:
            loss = _batch_loss(model, batch_feature, batch_target)

            # Gradients accumulate by default. Clear them before computing this batch's
            # gradients and updating the weights once for the batch.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Weight each batch mean by its size so every beam counts equally,
            # even when the last batch is smaller.
            training_loss_sum += batch_feature.shape[0] * loss.item()

        training_losses.append(training_loss_sum / len(training_dataset))

        # Training loss spans several weight updates. Validation measures the
        # fixed model at the end of the epoch.
        model.eval()
        validation_loss_sum = 0.0

        with torch.no_grad():
            for batch_feature, batch_target in validation_dataloader:
                loss = _batch_loss(model, batch_feature, batch_target)
                validation_loss_sum += batch_feature.shape[0] * loss.item()

        validation_loss = validation_loss_sum / len(validation_dataset)
        validation_losses.append(validation_loss)

        should_stop = False

        if early_stopping is not None:
            should_stop = early_stopping.update(epoch, validation_loss)
            if epoch == early_stopping.best_epoch:
                # state_dict() shares tensor storage with the model until copied.
                best_weights = deepcopy(model.state_dict())
                fitted.best_epoch = epoch

        if on_epoch_end is not None:
            on_epoch_end(epoch, fitted)

        if should_stop:
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return fitted


def predict(features: pd.DataFrame, fitted: FittedNeuralNetwork) -> pd.DataFrame:
    """Return predictions in physical units with the original row index."""
    features_standardized = _standardize(
        features, fitted.feature_means, fitted.feature_stds
    )
    features_tensor = torch.tensor(
        features_standardized.to_numpy(), dtype=torch.float32
    )

    model = fitted.model
    model.eval()
    with torch.no_grad():
        predictions = model(features_tensor)

    # Restore row and target labels so pandas aligns the scaling statistics
    # with the correct output columns (deflection and stress).
    predictions = pd.DataFrame(
        predictions.numpy(),
        index=features.index,
        columns=fitted.target_means.index,
    )
    # Invert target standardization (y = z * std + mean) to recover m and Pa.
    predictions = (predictions * fitted.target_stds) + fitted.target_means

    return predictions

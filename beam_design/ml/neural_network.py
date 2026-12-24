"""Neural network surrogate for cantilever tip deflection and peak stress."""

from dataclasses import dataclass

import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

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


def _make_dataset(features: pd.DataFrame, targets: pd.DataFrame) -> TensorDataset:
    """Convert standardized rows into paired float32 tensors."""
    return TensorDataset(
        torch.tensor(features.to_numpy(), dtype=torch.float32),
        torch.tensor(targets.to_numpy(), dtype=torch.float32),
    )


def fit(
    model: NeuralNetwork,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> FittedNeuralNetwork:
    """Train a model using training rows and evaluate it on validation rows."""
    training_features, training_targets = features_and_targets(training)
    validation_features, validation_targets = features_and_targets(validation)

    # Use training statistics for both splits so validation data cannot affect scaling.
    feature_means = training_features.mean()
    feature_stds = training_features.std(ddof=0)
    target_means = training_targets.mean()
    target_stds = training_targets.std(ddof=0)

    # Scale each target separately so stress in Pa doesn't dominate deflection in m
    # when averaging squared errors.
    training_features_standardized = (training_features - feature_means) / feature_stds
    training_targets_standardized = (training_targets - target_means) / target_stds

    validation_features_standardized = (
        validation_features - feature_means
    ) / feature_stds
    validation_targets_standardized = (validation_targets - target_means) / target_stds

    training_dataset = _make_dataset(
        training_features_standardized, training_targets_standardized
    )
    validation_dataset = _make_dataset(
        validation_features_standardized, validation_targets_standardized
    )

    training_dataloader = DataLoader(
        training_dataset, batch_size=batch_size, shuffle=True
    )
    validation_dataloader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    training_losses = []
    validation_losses = []

    for _ in range(epochs):
        model.train()
        training_loss_sum = 0.0

        for batch_feature, batch_target in training_dataloader:
            predictions = model(batch_feature)
            loss = criterion(predictions, batch_target)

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
                predictions = model(batch_feature)
                loss = criterion(predictions, batch_target)
                validation_loss_sum += batch_feature.shape[0] * loss.item()

        validation_losses.append(validation_loss_sum / len(validation_dataset))

    return FittedNeuralNetwork(
        model=model,
        feature_means=feature_means,
        feature_stds=feature_stds,
        target_means=target_means,
        target_stds=target_stds,
        training_losses=training_losses,
        validation_losses=validation_losses,
    )


def predict(features: pd.DataFrame, fitted: FittedNeuralNetwork) -> pd.DataFrame:
    """Return predictions in physical units with the original row index."""
    # Reuse the training feature statistics so inputs are in the coordinate
    # system the model learned. Feature columns must follow the training order.
    features_standardized = (features - fitted.feature_means) / fitted.feature_stds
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

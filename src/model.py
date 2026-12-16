"""
MLP (Multi-Layer Perceptron) architecture definition for binary classification.

The model takes standardized tabular features as input and outputs a single raw
logit per sample. Using raw logits with BCEWithLogitsLoss is numerically more
stable than applying sigmoid followed by BCELoss.
"""

from typing import Sequence
import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Configurable Multi-Layer Perceptron for binary tabular classification.

    Architecture:
        Input -> [Linear -> ReLU -> Dropout] * len(hidden_dims) -> Linear(1)

    Args:
        input_dim (int): Number of input features (e.g., 30 for Breast Cancer).
        hidden_dims (Sequence[int], optional): Sizes of hidden layers.
            Defaults to (64, 32).
        dropout (float, optional): Dropout probability applied after each hidden
            activation. Set to 0.0 to disable dropout. Defaults to 0.2.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev_dim = input_dim

        # Build hidden layers dynamically based on hidden_dims
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev_dim = hidden_dim

        # Final output layer: 1 logit for binary classification
        layers.append(nn.Linear(prev_dim, 1))

        # Wrap all layers in nn.Sequential for clean forward pass
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Raw logits of shape (batch_size, 1).
        """
        return self.network(x)


def build_model(
    input_dim: int,
    hidden_dims: Sequence[int] = (64, 32),
    dropout: float = 0.2,
) -> MLP:
    """
    Factory function to create an MLP instance.

    Args:
        input_dim (int): Number of input features.
        hidden_dims (Sequence[int], optional): Hidden layer sizes.
        dropout (float, optional): Dropout probability.

    Returns:
        MLP: Instantiated PyTorch model.
    """
    return MLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)


if __name__ == "__main__":
    """
    Quick sanity check:
    - Build a model with input_dim=30
    - Pass a dummy batch of shape (8, 30)
    - Verify output shape is (8, 1)
    - Print total number of trainable parameters
    """
    model = build_model(input_dim=30)

    # Dummy batch: 8 samples, 30 features
    dummy_input = torch.randn(8, 30)
    output = model(dummy_input)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(model)
    print(f"\nInput shape:  {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Trainable parameters: {num_params:,}")
"""
CS-FFN: Compressed Sensing FFN Module

Core module that replaces standard FFN layers with compressed sensing
based compression and recovery.

Standard FFN: FFN(x) = W2 · σ(W1 · x + b1) + b2
CS-FFN:
    h = σ(W1 · x + b1)           # Intermediate activation
    y = Φ · h                     # Compress
    h_rec = Decoder(y)            # Recover
    out = W2 · h_rec + b2         # Output projection
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal, Union

from .measurement import (
    BaseMeasurement,
    GaussianMeasurement,
    BinaryMeasurement,
    LearnedMeasurement,
    StructuredMeasurement,
    create_measurement,
)
from ..algorithms.learned_decoder import (
    LearnedDecoder,
    LinearDecoder,
    MLPDecoder,
    HybridDecoder,
)
from ..algorithms.omp import OMP, BatchOMP
from ..algorithms.ista import ISTA, FISTA, LearnedISTA


class CSFFN(nn.Module):
    """
    Compressed Sensing FFN Module

    Compresses the intermediate activation of FFN using compressed sensing
    and recovers it using either learned or algorithmic methods.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: Optional[int] = None,
        compression_ratio: float = 0.3,
        measurement_type: str = "learned",
        recovery_type: str = "learned",
        activation: str = "gelu",
        dropout: float = 0.0,
        bias: bool = True,
        # Recovery-specific parameters
        decoder_hidden_dims: Optional[list] = None,
        num_ista_iterations: int = 10,
        ista_lambda: float = 0.1,
    ):
        """
        Args:
            in_features: Input dimension d
            hidden_features: FFN hidden dimension d_ff
            out_features: Output dimension (default: same as in_features)
            compression_ratio: m/d_ff, ratio of compressed to hidden dimension
            measurement_type: Type of measurement matrix
                ("gaussian", "binary", "learned", "structured")
            recovery_type: Type of recovery algorithm
                ("learned", "linear", "mlp", "ista", "fista", "omp", "lista")
            activation: Activation function ("gelu", "relu", "silu")
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
            decoder_hidden_dims: Hidden dimensions for MLP decoder
            num_ista_iterations: Number of iterations for ISTA/FISTA
            ista_lambda: Regularization parameter for ISTA/FISTA
        """
        super().__init__()

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features or in_features
        self.compression_ratio = compression_ratio
        self.measurement_type = measurement_type
        self.recovery_type = recovery_type

        # Compressed dimension
        self.compressed_dim = max(1, int(hidden_features * compression_ratio))

        # First linear layer: d -> d_ff
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)

        # Activation
        activations = {
            "gelu": nn.GELU(),
            "relu": nn.ReLU(),
            "silu": nn.SiLU(),
            "leaky_relu": nn.LeakyReLU(),
        }
        self.activation = activations.get(activation, nn.GELU())

        # Measurement matrix: d_ff -> m
        self.measurement = create_measurement(
            measurement_type=measurement_type,
            input_dim=hidden_features,
            compressed_dim=self.compressed_dim,
        )

        # Recovery/Decoder: m -> d_ff
        self.recovery = self._create_recovery(
            recovery_type=recovery_type,
            decoder_hidden_dims=decoder_hidden_dims,
            num_ista_iterations=num_ista_iterations,
            ista_lambda=ista_lambda,
        )

        # Second linear layer: d_ff -> d
        self.fc2 = nn.Linear(hidden_features, self.out_features, bias=bias)

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # For analysis
        self._last_hidden = None
        self._last_compressed = None
        self._last_recovered = None

    def _create_recovery(
        self,
        recovery_type: str,
        decoder_hidden_dims: Optional[list],
        num_ista_iterations: int,
        ista_lambda: float,
    ) -> nn.Module:
        """Create recovery module based on type"""

        if recovery_type == "learned":
            return LearnedDecoder(
                input_dim=self.compressed_dim,
                output_dim=self.hidden_features,
                decoder_type="mlp",
                hidden_dims=decoder_hidden_dims,
            )
        elif recovery_type == "linear":
            return LinearDecoder(
                input_dim=self.compressed_dim,
                output_dim=self.hidden_features,
            )
        elif recovery_type == "mlp":
            return MLPDecoder(
                input_dim=self.compressed_dim,
                output_dim=self.hidden_features,
                hidden_dims=decoder_hidden_dims,
            )
        elif recovery_type == "lista":
            return LearnedISTA(
                input_dim=self.compressed_dim,
                output_dim=self.hidden_features,
                num_iterations=num_ista_iterations,
            )
        elif recovery_type in ["ista", "fista", "omp"]:
            # These require the measurement matrix, will be set later
            return _DeferredRecovery(
                recovery_type=recovery_type,
                input_dim=self.compressed_dim,
                output_dim=self.hidden_features,
                num_iterations=num_ista_iterations,
                lambda_param=ista_lambda,
            )
        else:
            raise ValueError(f"Unknown recovery_type: {recovery_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CS-FFN

        Args:
            x: Input tensor of shape (batch, seq_len, in_features)

        Returns:
            Output tensor of shape (batch, seq_len, out_features)
        """
        # First projection and activation
        h = self.fc1(x)
        h = self.activation(h)

        # Store for analysis
        self._last_hidden = h.detach()

        # Compress
        y = self.measurement(h)
        self._last_compressed = y.detach()

        # Recover
        if isinstance(self.recovery, _DeferredRecovery):
            # Initialize deferred recovery with measurement matrix
            self.recovery.initialize(self.measurement.measurement_matrix)

        h_rec = self.recovery(y)
        self._last_recovered = h_rec.detach()

        # Output projection
        out = self.fc2(h_rec)
        out = self.dropout(out)

        return out

    def get_compression_stats(self) -> dict:
        """Get compression statistics"""
        return {
            "compression_ratio": self.compression_ratio,
            "input_dim": self.in_features,
            "hidden_dim": self.hidden_features,
            "compressed_dim": self.compressed_dim,
            "output_dim": self.out_features,
            "param_reduction": 1 - (self.compressed_dim / self.hidden_features),
        }

    def get_reconstruction_error(self) -> Optional[dict]:
        """Compute reconstruction error from last forward pass"""
        if self._last_hidden is None or self._last_recovered is None:
            return None

        h = self._last_hidden
        h_rec = self._last_recovered

        mse = F.mse_loss(h_rec, h).item()
        cosine = F.cosine_similarity(
            h.flatten(0, -2), h_rec.flatten(0, -2), dim=-1
        ).mean().item()

        return {
            "mse": mse,
            "cosine_similarity": cosine,
            "relative_error": (h - h_rec).norm() / (h.norm() + 1e-8),
        }


class _DeferredRecovery(nn.Module):
    """
    Wrapper for recovery algorithms that need the measurement matrix

    Initialized lazily when measurement matrix is available.
    """

    def __init__(
        self,
        recovery_type: str,
        input_dim: int,
        output_dim: int,
        num_iterations: int,
        lambda_param: float,
    ):
        super().__init__()
        self.recovery_type = recovery_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_iterations = num_iterations
        self.lambda_param = lambda_param
        self._recovery = None
        self._initialized = False

    def initialize(self, measurement_matrix: torch.Tensor):
        """Initialize with measurement matrix"""
        if self._initialized:
            return

        if self.recovery_type == "ista":
            self._recovery = ISTA(
                measurement_matrix=measurement_matrix,
                lambda_param=self.lambda_param,
                max_iterations=self.num_iterations,
            )
        elif self.recovery_type == "fista":
            self._recovery = FISTA(
                measurement_matrix=measurement_matrix,
                lambda_param=self.lambda_param,
                max_iterations=self.num_iterations,
            )
        elif self.recovery_type == "omp":
            self._recovery = OMP(
                measurement_matrix=measurement_matrix,
                max_iterations=self.num_iterations,
            )

        self._initialized = True

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if not self._initialized:
            raise RuntimeError("DeferredRecovery not initialized. Call initialize() first.")
        return self._recovery(y)


class CSFFNConfig:
    """Configuration class for CS-FFN"""

    def __init__(
        self,
        compression_ratio: float = 0.3,
        measurement_type: str = "learned",
        recovery_type: str = "learned",
        activation: str = "gelu",
        dropout: float = 0.0,
        decoder_hidden_dims: Optional[list] = None,
        num_ista_iterations: int = 10,
        ista_lambda: float = 0.1,
    ):
        self.compression_ratio = compression_ratio
        self.measurement_type = measurement_type
        self.recovery_type = recovery_type
        self.activation = activation
        self.dropout = dropout
        self.decoder_hidden_dims = decoder_hidden_dims
        self.num_ista_iterations = num_ista_iterations
        self.ista_lambda = ista_lambda

    def to_dict(self) -> dict:
        return {
            "compression_ratio": self.compression_ratio,
            "measurement_type": self.measurement_type,
            "recovery_type": self.recovery_type,
            "activation": self.activation,
            "dropout": self.dropout,
            "decoder_hidden_dims": self.decoder_hidden_dims,
            "num_ista_iterations": self.num_ista_iterations,
            "ista_lambda": self.ista_lambda,
        }


def replace_ffn_with_csffn(
    module: nn.Module,
    config: CSFFNConfig,
    layer_indices: Optional[list] = None,
) -> nn.Module:
    """
    Replace FFN layers in a model with CS-FFN

    Args:
        module: PyTorch module (e.g., ViT)
        config: CS-FFN configuration
        layer_indices: Which layers to replace (None = all)

    Returns:
        Modified module with CS-FFN layers
    """
    # This will be implemented in vit.py for ViT-specific replacement
    raise NotImplementedError("Use model-specific replacement functions")


class StandardFFN(nn.Module):
    """
    Standard FFN for comparison baseline

    FFN(x) = W2 · GELU(W1 · x + b1) + b2
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: Optional[int] = None,
        activation: str = "gelu",
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)

        activations = {
            "gelu": nn.GELU(),
            "relu": nn.ReLU(),
            "silu": nn.SiLU(),
        }
        self.activation = activations.get(activation, nn.GELU())
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

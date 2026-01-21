"""
Learned Decoders for Sparse Recovery

Neural network-based decoders that learn to recover sparse signals
from compressed measurements. Fully differentiable for end-to-end training.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class LinearDecoder(nn.Module):
    """
    Simple linear decoder: x_hat = W @ y

    Learns a pseudo-inverse of the measurement matrix.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        bias: bool = False,
    ):
        """
        Args:
            input_dim: Compressed dimension m
            output_dim: Original dimension n (d_ff)
            bias: Whether to include bias
        """
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)

        # Initialize close to pseudo-inverse scale
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Decode compressed measurements

        Args:
            y: Compressed tensor of shape (batch, ..., input_dim)

        Returns:
            Reconstructed tensor of shape (batch, ..., output_dim)
        """
        return self.linear(y)


class MLPDecoder(nn.Module):
    """
    Multi-layer perceptron decoder

    Deeper network for more complex recovery mappings.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Optional[List[int]] = None,
        activation: str = "relu",
        dropout: float = 0.0,
        residual: bool = False,
    ):
        """
        Args:
            input_dim: Compressed dimension m
            output_dim: Original dimension n
            hidden_dims: List of hidden layer dimensions
            activation: Activation function ("relu", "gelu", "silu")
            dropout: Dropout probability
            residual: Whether to add residual connections
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.residual = residual

        if hidden_dims is None:
            # Default: expand then contract
            hidden_dims = [
                min(input_dim * 2, output_dim),
                min(input_dim * 4, output_dim),
            ]

        # Activation function
        activations = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "leaky_relu": nn.LeakyReLU,
        }
        act_fn = activations.get(activation, nn.ReLU)

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                act_fn(),
            ])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Residual projection if dimensions don't match
        if residual and input_dim != output_dim:
            self.residual_proj = nn.Linear(input_dim, output_dim, bias=False)
        else:
            self.residual_proj = None

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Decode compressed measurements through MLP

        Args:
            y: Compressed tensor of shape (batch, ..., input_dim)

        Returns:
            Reconstructed tensor of shape (batch, ..., output_dim)
        """
        out = self.network(y)

        if self.residual:
            if self.residual_proj is not None:
                out = out + self.residual_proj(y)
            else:
                out = out + y

        return out


class TransformerDecoder(nn.Module):
    """
    Transformer-based decoder

    Uses self-attention to model dependencies in the compressed representation.
    Suitable for sequence data where tokens are compressed independently.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: Compressed dimension m
            output_dim: Original dimension n
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            ff_dim: Feedforward dimension (default: 4 * input_dim)
            dropout: Dropout probability
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        if ff_dim is None:
            ff_dim = 4 * input_dim

        # Input projection
        self.input_proj = nn.Linear(input_dim, input_dim)

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # Output projection
        self.output_proj = nn.Linear(input_dim, output_dim)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Decode through transformer

        Args:
            y: Compressed tensor of shape (batch, seq_len, input_dim)

        Returns:
            Reconstructed tensor of shape (batch, seq_len, output_dim)
        """
        # Handle 2D input
        if y.dim() == 2:
            y = y.unsqueeze(1)  # (batch, 1, input_dim)
            squeeze_output = True
        else:
            squeeze_output = False

        # Forward through transformer
        x = self.input_proj(y)
        x = self.transformer(x)
        x = self.output_proj(x)

        if squeeze_output:
            x = x.squeeze(1)

        return x


class LearnedDecoder(nn.Module):
    """
    Unified learned decoder with configurable architecture

    Combines different decoder types with optional enhancements.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        decoder_type: str = "mlp",
        sparsity_prior: bool = True,
        **kwargs,
    ):
        """
        Args:
            input_dim: Compressed dimension m
            output_dim: Original dimension n
            decoder_type: Type of decoder ("linear", "mlp", "transformer")
            sparsity_prior: Whether to apply soft sparsity activation
            **kwargs: Additional arguments for specific decoder types
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.sparsity_prior = sparsity_prior

        # Create decoder
        if decoder_type == "linear":
            self.decoder = LinearDecoder(input_dim, output_dim, **kwargs)
        elif decoder_type == "mlp":
            self.decoder = MLPDecoder(input_dim, output_dim, **kwargs)
        elif decoder_type == "transformer":
            self.decoder = TransformerDecoder(input_dim, output_dim, **kwargs)
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")

        # Optional sparsity enhancement
        if sparsity_prior:
            self.sparsity_threshold = nn.Parameter(torch.tensor(0.01))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Decode compressed measurements

        Args:
            y: Compressed tensor

        Returns:
            Reconstructed tensor with optional sparsity
        """
        x = self.decoder(y)

        if self.sparsity_prior:
            # Soft thresholding to encourage sparsity
            threshold = F.softplus(self.sparsity_threshold)
            x = torch.sign(x) * F.relu(torch.abs(x) - threshold)

        return x


class HybridDecoder(nn.Module):
    """
    Hybrid decoder combining learned and algorithmic approaches

    Uses a learned network to predict an initial estimate,
    then refines with ISTA iterations.
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        hidden_dim: Optional[int] = None,
        num_refine_iterations: int = 5,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            hidden_dim: Hidden dimension for initial decoder
            num_refine_iterations: Number of ISTA refinement iterations
        """
        super().__init__()
        m, n = measurement_matrix.shape
        self.register_buffer('phi', measurement_matrix)
        self.register_buffer('phi_t', measurement_matrix.t())

        # Initial decoder
        if hidden_dim is None:
            hidden_dim = (m + n) // 2

        self.initial_decoder = nn.Sequential(
            nn.Linear(m, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n),
        )

        # Refinement parameters (learned ISTA)
        self.num_refine = num_refine_iterations
        self.step_size = nn.Parameter(torch.tensor(0.1))
        self.threshold = nn.Parameter(torch.tensor(0.01))

        # Compute Lipschitz constant for initialization
        with torch.no_grad():
            gram = measurement_matrix.t() @ measurement_matrix
            L = torch.linalg.eigvalsh(gram).max().item()
            self.step_size.data.fill_(1.0 / L)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Hybrid decoding: learned initialization + ISTA refinement

        Args:
            y: Measurements of shape (batch, m)

        Returns:
            x: Recovered signal of shape (batch, n)
        """
        # Initial estimate from learned decoder
        x = self.initial_decoder(y)

        # ISTA refinement iterations
        step = F.softplus(self.step_size)
        thresh = F.softplus(self.threshold)

        for _ in range(self.num_refine):
            residual = y - F.linear(x, self.phi)
            gradient = F.linear(residual, self.phi_t)
            x = x + step * gradient
            x = torch.sign(x) * F.relu(torch.abs(x) - thresh)

        return x


class UNetDecoder(nn.Module):
    """
    U-Net style decoder with skip connections

    Good for preserving both coarse and fine structure.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        depth: int = 3,
        base_channels: int = 64,
    ):
        """
        Args:
            input_dim: Compressed dimension
            output_dim: Original dimension
            depth: Number of down/up sampling stages
            base_channels: Base number of channels
        """
        super().__init__()
        self.depth = depth

        # Encoder (downsampling)
        self.encoders = nn.ModuleList()
        in_dim = input_dim

        for i in range(depth):
            out_dim = base_channels * (2 ** i)
            self.encoders.append(nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            ))
            in_dim = out_dim

        # Bottleneck
        bottleneck_dim = base_channels * (2 ** depth)
        self.bottleneck = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )

        # Decoder (upsampling) with skip connections
        self.decoders = nn.ModuleList()
        in_dim = bottleneck_dim

        for i in range(depth - 1, -1, -1):
            skip_dim = base_channels * (2 ** i)
            out_dim = skip_dim if i > 0 else output_dim
            self.decoders.append(nn.Sequential(
                nn.Linear(in_dim + skip_dim, out_dim),  # Skip connection
                nn.LayerNorm(out_dim) if i > 0 else nn.Identity(),
                nn.GELU() if i > 0 else nn.Identity(),
            ))
            in_dim = out_dim

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        U-Net style decoding

        Args:
            y: Compressed tensor

        Returns:
            Reconstructed tensor
        """
        # Encoder forward with skip storage
        skips = []
        x = y

        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder with skip connections
        for i, decoder in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            x = torch.cat([x, skip], dim=-1)
            x = decoder(x)

        return x

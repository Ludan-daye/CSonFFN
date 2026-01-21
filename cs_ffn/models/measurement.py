"""
Measurement Matrix Implementations for Compressed Sensing FFN

Implements various measurement matrix types:
- GaussianMeasurement: Random Gaussian matrix Φ ~ N(0, 1/m)
- BinaryMeasurement: Random ±1 matrix
- LearnedMeasurement: End-to-end trainable measurement matrix
- StructuredMeasurement: Partial Hadamard/DCT transforms
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Optional, Tuple


class BaseMeasurement(nn.Module, ABC):
    """Base class for measurement matrices"""

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        normalize: bool = True,
    ):
        """
        Args:
            input_dim: Input dimension (d_ff for FFN)
            compressed_dim: Compressed dimension (m)
            normalize: Whether to normalize the measurement matrix
        """
        super().__init__()
        self.input_dim = input_dim
        self.compressed_dim = compressed_dim
        self.compression_ratio = compressed_dim / input_dim
        self.normalize = normalize

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compress input using measurement matrix

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim) or (batch, input_dim)

        Returns:
            Compressed tensor of shape (batch, seq_len, compressed_dim) or (batch, compressed_dim)
        """
        pass

    @property
    @abstractmethod
    def measurement_matrix(self) -> torch.Tensor:
        """Return the measurement matrix Φ of shape (compressed_dim, input_dim)"""
        pass

    def get_compression_ratio(self) -> float:
        """Return compression ratio m/d_ff"""
        return self.compression_ratio


class GaussianMeasurement(BaseMeasurement):
    """
    Random Gaussian measurement matrix

    Φ ~ N(0, 1/m) satisfies RIP with high probability when m = O(k log(n/k))
    where k is the sparsity level and n is the input dimension.
    """

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        normalize: bool = True,
        fixed: bool = True,
    ):
        """
        Args:
            input_dim: Input dimension
            compressed_dim: Compressed dimension
            normalize: Whether to normalize columns
            fixed: If True, matrix is fixed after initialization; if False, regenerated each forward
        """
        super().__init__(input_dim, compressed_dim, normalize)
        self.fixed = fixed

        # Initialize Gaussian matrix
        phi = torch.randn(compressed_dim, input_dim)

        if normalize:
            # Normalize to have variance 1/m for RIP property
            phi = phi / math.sqrt(compressed_dim)

        if fixed:
            self.register_buffer('phi', phi)
        else:
            # Store for shape reference only
            self.register_buffer('_phi_template', phi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compress input: y = Φx"""
        phi = self.measurement_matrix

        # Handle different input shapes
        if x.dim() == 2:
            # (batch, input_dim) -> (batch, compressed_dim)
            return F.linear(x, phi)
        elif x.dim() == 3:
            # (batch, seq_len, input_dim) -> (batch, seq_len, compressed_dim)
            return F.linear(x, phi)
        else:
            raise ValueError(f"Expected 2D or 3D input, got {x.dim()}D")

    @property
    def measurement_matrix(self) -> torch.Tensor:
        if self.fixed:
            return self.phi
        else:
            # Generate new random matrix each forward pass
            phi = torch.randn(
                self.compressed_dim,
                self.input_dim,
                device=self._phi_template.device,
                dtype=self._phi_template.dtype
            )
            if self.normalize:
                phi = phi / math.sqrt(self.compressed_dim)
            return phi


class BinaryMeasurement(BaseMeasurement):
    """
    Random ±1 measurement matrix

    Φ ∈ {-1, +1}^{m×n} / sqrt(m)
    Computationally efficient and satisfies RIP.
    """

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        normalize: bool = True,
    ):
        super().__init__(input_dim, compressed_dim, normalize)

        # Initialize binary ±1 matrix
        phi = torch.sign(torch.randn(compressed_dim, input_dim))
        phi[phi == 0] = 1  # Handle rare case of exactly 0

        if normalize:
            phi = phi / math.sqrt(compressed_dim)

        self.register_buffer('phi', phi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compress input: y = Φx"""
        return F.linear(x, self.phi)

    @property
    def measurement_matrix(self) -> torch.Tensor:
        return self.phi


class LearnedMeasurement(BaseMeasurement):
    """
    Learnable measurement matrix

    The measurement matrix is trained end-to-end with the model.
    Can optionally enforce structure (e.g., orthogonality).
    """

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        normalize: bool = True,
        init_type: str = "gaussian",
        orthogonal_reg: float = 0.0,
    ):
        """
        Args:
            input_dim: Input dimension
            compressed_dim: Compressed dimension
            normalize: Whether to normalize during forward
            init_type: Initialization type ("gaussian", "orthogonal", "xavier")
            orthogonal_reg: Weight for orthogonality regularization loss
        """
        super().__init__(input_dim, compressed_dim, normalize)
        self.orthogonal_reg = orthogonal_reg

        # Learnable measurement matrix
        self.phi = nn.Parameter(torch.empty(compressed_dim, input_dim))

        # Initialize
        if init_type == "gaussian":
            nn.init.normal_(self.phi, std=1.0/math.sqrt(compressed_dim))
        elif init_type == "orthogonal":
            nn.init.orthogonal_(self.phi)
        elif init_type == "xavier":
            nn.init.xavier_uniform_(self.phi)
        else:
            raise ValueError(f"Unknown init_type: {init_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compress input: y = Φx"""
        phi = self.phi

        if self.normalize:
            # Normalize rows to unit norm
            phi = F.normalize(phi, p=2, dim=1) / math.sqrt(self.compressed_dim / self.input_dim)

        return F.linear(x, phi)

    @property
    def measurement_matrix(self) -> torch.Tensor:
        if self.normalize:
            return F.normalize(self.phi, p=2, dim=1) / math.sqrt(self.compressed_dim / self.input_dim)
        return self.phi

    def get_orthogonality_loss(self) -> torch.Tensor:
        """
        Compute orthogonality regularization loss

        Encourages Φ^T Φ ≈ I to preserve RIP-like properties
        """
        if self.orthogonal_reg == 0:
            return torch.tensor(0.0, device=self.phi.device)

        phi = self.measurement_matrix
        gram = torch.mm(phi, phi.t())  # (m, m)
        identity = torch.eye(self.compressed_dim, device=phi.device)

        return self.orthogonal_reg * torch.norm(gram - identity, p='fro') ** 2


class StructuredMeasurement(BaseMeasurement):
    """
    Structured measurement matrix using partial transforms

    Uses subsampled orthogonal transforms (e.g., Hadamard, DCT)
    which are fast to compute: O(n log n) instead of O(mn)
    """

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        transform_type: str = "hadamard",
        normalize: bool = True,
    ):
        """
        Args:
            input_dim: Input dimension (must be power of 2 for Hadamard)
            compressed_dim: Compressed dimension
            transform_type: Type of transform ("hadamard" or "dct")
            normalize: Whether to normalize
        """
        super().__init__(input_dim, compressed_dim, normalize)
        self.transform_type = transform_type

        if transform_type == "hadamard":
            # Check if input_dim is power of 2, if not pad
            log2_n = math.ceil(math.log2(input_dim))
            self.padded_dim = 2 ** log2_n

            # Generate Hadamard matrix
            H = self._generate_hadamard(self.padded_dim)
            self.register_buffer('H', H)

        elif transform_type == "dct":
            self.padded_dim = input_dim
            # DCT is applied via torch.fft
        else:
            raise ValueError(f"Unknown transform_type: {transform_type}")

        # Random sign flipping for randomization
        signs = torch.sign(torch.randn(self.padded_dim))
        signs[signs == 0] = 1
        self.register_buffer('signs', signs)

        # Random subsampling indices
        indices = torch.randperm(self.padded_dim)[:compressed_dim]
        self.register_buffer('indices', indices)

    def _generate_hadamard(self, n: int) -> torch.Tensor:
        """Generate normalized Hadamard matrix of size n×n"""
        # Sylvester construction
        H = torch.tensor([[1.0]])
        while H.shape[0] < n:
            H = torch.cat([
                torch.cat([H, H], dim=1),
                torch.cat([H, -H], dim=1)
            ], dim=0)
        return H / math.sqrt(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compress input using structured transform"""
        original_shape = x.shape

        if x.dim() == 3:
            batch, seq_len, _ = x.shape
            x = x.reshape(-1, x.shape[-1])

        # Pad if necessary
        if x.shape[-1] < self.padded_dim:
            x = F.pad(x, (0, self.padded_dim - x.shape[-1]))

        # Apply random sign flipping
        x = x * self.signs

        if self.transform_type == "hadamard":
            # Apply Hadamard transform
            y = F.linear(x, self.H)
        else:
            # Apply DCT
            y = torch.fft.dct(x, norm='ortho')

        # Subsample
        y = y[:, self.indices]

        if self.normalize:
            y = y / math.sqrt(self.compressed_dim / self.input_dim)

        # Reshape back
        if len(original_shape) == 3:
            y = y.reshape(batch, seq_len, -1)

        return y

    @property
    def measurement_matrix(self) -> torch.Tensor:
        """Construct explicit measurement matrix (for analysis only)"""
        # This is expensive and should only be used for debugging
        if self.transform_type == "hadamard":
            phi = self.H[self.indices, :self.input_dim] * self.signs[:self.input_dim]
        else:
            # For DCT, construct explicitly
            n = self.input_dim
            k = torch.arange(n, dtype=torch.float32)
            i = self.indices.float().unsqueeze(1)
            phi = torch.cos(math.pi * i * (2*k + 1) / (2*n)) * math.sqrt(2/n)
            phi = phi * self.signs[:self.input_dim]

        if self.normalize:
            phi = phi / math.sqrt(self.compressed_dim / self.input_dim)

        return phi


def create_measurement(
    measurement_type: str,
    input_dim: int,
    compressed_dim: int,
    **kwargs
) -> BaseMeasurement:
    """
    Factory function to create measurement matrices

    Args:
        measurement_type: Type of measurement ("gaussian", "binary", "learned", "structured")
        input_dim: Input dimension
        compressed_dim: Compressed dimension
        **kwargs: Additional arguments for specific measurement types

    Returns:
        Measurement matrix module
    """
    measurement_classes = {
        "gaussian": GaussianMeasurement,
        "binary": BinaryMeasurement,
        "learned": LearnedMeasurement,
        "structured": StructuredMeasurement,
    }

    if measurement_type not in measurement_classes:
        raise ValueError(f"Unknown measurement_type: {measurement_type}. "
                        f"Choose from {list(measurement_classes.keys())}")

    return measurement_classes[measurement_type](input_dim, compressed_dim, **kwargs)

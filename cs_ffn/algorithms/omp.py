"""
Orthogonal Matching Pursuit (OMP) Algorithm for Sparse Recovery

OMP is a greedy algorithm that iteratively selects the column of the
measurement matrix that is most correlated with the current residual.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class OMP(nn.Module):
    """
    Orthogonal Matching Pursuit for sparse signal recovery

    Given measurement y = Φx where x is sparse, OMP recovers x by
    greedily selecting support elements.

    Note: OMP is primarily for inference/analysis. For training,
    use LearnedDecoder as it's differentiable.
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        max_iterations: Optional[int] = None,
        tolerance: float = 1e-6,
        sparsity_level: Optional[int] = None,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            max_iterations: Maximum number of iterations (default: m)
            tolerance: Stopping tolerance for residual norm
            sparsity_level: Known sparsity level k (if known, stops after k iterations)
        """
        super().__init__()
        self.register_buffer('phi', measurement_matrix)
        self.m, self.n = measurement_matrix.shape
        self.max_iterations = max_iterations or self.m
        self.tolerance = tolerance
        self.sparsity_level = sparsity_level

    def forward(
        self,
        y: torch.Tensor,
        return_support: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Recover sparse signal from compressed measurements

        Args:
            y: Compressed measurements of shape (batch, m) or (batch, seq, m)
            return_support: If True, also return the support set indices

        Returns:
            x_hat: Recovered signal of shape (batch, n) or (batch, seq, n)
            support: (optional) Support indices
        """
        original_shape = y.shape
        is_3d = y.dim() == 3

        if is_3d:
            batch, seq_len, m = y.shape
            y = y.reshape(-1, m)  # (batch*seq, m)
        else:
            batch = y.shape[0]

        # Run OMP for each sample
        x_hat_list = []
        support_list = []

        for i in range(y.shape[0]):
            x_i, support_i = self._omp_single(y[i])
            x_hat_list.append(x_i)
            support_list.append(support_i)

        x_hat = torch.stack(x_hat_list, dim=0)

        if is_3d:
            x_hat = x_hat.reshape(batch, seq_len, -1)

        if return_support:
            return x_hat, support_list
        return x_hat

    def _omp_single(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run OMP on a single measurement vector

        Args:
            y: Measurement vector of shape (m,)

        Returns:
            x_hat: Recovered signal of shape (n,)
            support: Support indices
        """
        device = y.device
        dtype = y.dtype

        # Initialize
        residual = y.clone()
        support = []
        x_hat = torch.zeros(self.n, device=device, dtype=dtype)

        # Normalize columns of Phi for correlation computation
        phi_normalized = self.phi / (self.phi.norm(dim=0, keepdim=True) + 1e-10)

        max_iters = self.sparsity_level if self.sparsity_level else self.max_iterations

        for _ in range(max_iters):
            # Find most correlated column
            correlations = torch.abs(phi_normalized.t() @ residual)

            # Mask already selected indices
            for idx in support:
                correlations[idx] = -float('inf')

            # Select best index
            best_idx = correlations.argmax().item()
            support.append(best_idx)

            # Solve least squares on current support
            phi_support = self.phi[:, support]  # (m, |support|)

            # x_support = (Φ_S^T Φ_S)^{-1} Φ_S^T y
            try:
                x_support = torch.linalg.lstsq(phi_support, y.unsqueeze(1)).solution.squeeze()
            except:
                # Fallback to pseudo-inverse
                x_support = torch.linalg.pinv(phi_support) @ y

            # Update residual
            residual = y - phi_support @ x_support

            # Check convergence
            if residual.norm() < self.tolerance:
                break

        # Construct full solution
        x_hat[support] = x_support if len(support) > 1 else x_support.unsqueeze(0)

        return x_hat, torch.tensor(support, device=device)


class BatchOMP(nn.Module):
    """
    Batched OMP implementation for better GPU utilization

    Uses vectorized operations where possible.
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        sparsity_level: int,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            sparsity_level: Known sparsity level k
        """
        super().__init__()
        self.register_buffer('phi', measurement_matrix)
        self.m, self.n = measurement_matrix.shape
        self.k = sparsity_level

        # Precompute Gram matrix for efficiency
        self.register_buffer('gram', measurement_matrix.t() @ measurement_matrix)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Batched OMP recovery

        Args:
            y: Measurements of shape (batch, m)

        Returns:
            x_hat: Recovered signals of shape (batch, n)
        """
        batch_size = y.shape[0]
        device = y.device
        dtype = y.dtype

        # Initialize
        x_hat = torch.zeros(batch_size, self.n, device=device, dtype=dtype)
        residual = y.clone()
        supports = torch.zeros(batch_size, self.k, dtype=torch.long, device=device)

        # Correlation with residual
        for k in range(self.k):
            # Compute correlations: Φ^T @ residual
            corr = torch.abs(self.phi.t() @ residual.t()).t()  # (batch, n)

            # Mask selected indices
            if k > 0:
                batch_idx = torch.arange(batch_size, device=device).unsqueeze(1)
                corr[batch_idx.expand(-1, k), supports[:, :k]] = -float('inf')

            # Select best index for each sample
            best_idx = corr.argmax(dim=1)  # (batch,)
            supports[:, k] = best_idx

            # Update x_hat using least squares (simplified for batching)
            # This is an approximation; exact LS would require per-sample solve
            for i in range(batch_size):
                support_i = supports[i, :k+1]
                phi_s = self.phi[:, support_i]
                x_s = torch.linalg.lstsq(phi_s, y[i:i+1].t()).solution.squeeze()
                x_hat[i, support_i] = x_s

            # Update residual
            residual = y - x_hat @ self.phi.t()

        return x_hat


class DifferentiableOMP(nn.Module):
    """
    Differentiable approximation of OMP using soft selection

    Replaces hard argmax with softmax for gradient flow.
    Useful for end-to-end training.
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        sparsity_level: int,
        temperature: float = 1.0,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            sparsity_level: Target sparsity level k
            temperature: Softmax temperature (lower = closer to hard selection)
        """
        super().__init__()
        self.register_buffer('phi', measurement_matrix)
        self.m, self.n = measurement_matrix.shape
        self.k = sparsity_level
        self.temperature = temperature

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Soft OMP recovery

        Args:
            y: Measurements of shape (batch, m)

        Returns:
            x_hat: Recovered signals of shape (batch, n)
        """
        batch_size = y.shape[0]
        device = y.device

        # Initialize
        residual = y.clone()
        accumulated_weight = torch.zeros(batch_size, self.n, device=device)

        for _ in range(self.k):
            # Compute correlations
            corr = torch.abs(self.phi.t() @ residual.t()).t()  # (batch, n)

            # Soft selection via softmax
            weights = torch.softmax(corr / self.temperature, dim=1)

            # Update accumulated weights
            accumulated_weight = accumulated_weight + weights

            # Soft least squares update
            # x_partial ≈ (Φ^T Φ + λI)^{-1} Φ^T y weighted by selection
            x_partial = weights * (self.phi.t() @ residual.t()).t()

            # Update residual
            residual = residual - (self.phi @ x_partial.t()).t()

        # Final solution
        x_hat = accumulated_weight * (self.phi.t() @ y.t()).t()

        return x_hat

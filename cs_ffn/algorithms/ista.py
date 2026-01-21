"""
Iterative Shrinkage-Thresholding Algorithm (ISTA) and Fast ISTA (FISTA)
for Sparse Recovery

ISTA solves the LASSO problem:
    min_x  (1/2)||y - Φx||_2^2 + λ||x||_1

FISTA adds Nesterov acceleration for faster convergence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def soft_threshold(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Soft thresholding operator (proximal operator for L1 norm)

    S_λ(x) = sign(x) * max(|x| - λ, 0)
    """
    return torch.sign(x) * F.relu(torch.abs(x) - threshold)


class ISTA(nn.Module):
    """
    Iterative Shrinkage-Thresholding Algorithm

    Solves: min_x (1/2)||y - Φx||_2^2 + λ||x||_1

    Update rule:
        x^{k+1} = S_λ(x^k + Φ^T(y - Φx^k) / L)

    where L is the Lipschitz constant (largest eigenvalue of Φ^T Φ)
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        lambda_param: float = 0.1,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        step_size: Optional[float] = None,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            lambda_param: Sparsity regularization parameter λ
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            step_size: Step size (1/L). If None, computed from Φ
        """
        super().__init__()
        self.register_buffer('phi', measurement_matrix)
        self.register_buffer('phi_t', measurement_matrix.t())
        self.m, self.n = measurement_matrix.shape
        self.lambda_param = lambda_param
        self.max_iterations = max_iterations
        self.tolerance = tolerance

        # Compute step size from Lipschitz constant
        if step_size is None:
            # L = ||Φ^T Φ||_2 = σ_max^2(Φ)
            with torch.no_grad():
                gram = measurement_matrix.t() @ measurement_matrix
                L = torch.linalg.eigvalsh(gram).max().item()
                self.step_size = 1.0 / L
        else:
            self.step_size = step_size

        # Threshold for soft thresholding
        self.threshold = self.lambda_param * self.step_size

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Recover sparse signal from compressed measurements

        Args:
            y: Compressed measurements of shape (batch, m) or (batch, seq, m)

        Returns:
            x_hat: Recovered signal of shape (batch, n) or (batch, seq, n)
        """
        original_shape = y.shape
        is_3d = y.dim() == 3

        if is_3d:
            batch, seq_len, m = y.shape
            y = y.reshape(-1, m)

        # Initialize x = 0
        x = torch.zeros(y.shape[0], self.n, device=y.device, dtype=y.dtype)

        for _ in range(self.max_iterations):
            x_old = x.clone()

            # Gradient step: x + (1/L) * Φ^T(y - Φx)
            residual = y - x @ self.phi_t.t()  # y - Φx
            gradient = residual @ self.phi  # Φ^T(y - Φx)
            x = x + self.step_size * gradient

            # Proximal step: soft thresholding
            x = soft_threshold(x, self.threshold)

            # Check convergence
            if (x - x_old).norm() / (x.norm() + 1e-10) < self.tolerance:
                break

        if is_3d:
            x = x.reshape(batch, seq_len, -1)

        return x


class FISTA(nn.Module):
    """
    Fast Iterative Shrinkage-Thresholding Algorithm

    ISTA with Nesterov momentum acceleration.
    Convergence rate: O(1/k^2) vs O(1/k) for ISTA
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        lambda_param: float = 0.1,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        step_size: Optional[float] = None,
        restart: bool = True,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            lambda_param: Sparsity regularization parameter λ
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            step_size: Step size (1/L). If None, computed from Φ
            restart: Whether to use adaptive restart
        """
        super().__init__()
        self.register_buffer('phi', measurement_matrix)
        self.register_buffer('phi_t', measurement_matrix.t())
        self.m, self.n = measurement_matrix.shape
        self.lambda_param = lambda_param
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.restart = restart

        # Compute step size
        if step_size is None:
            with torch.no_grad():
                gram = measurement_matrix.t() @ measurement_matrix
                L = torch.linalg.eigvalsh(gram).max().item()
                self.step_size = 1.0 / L
        else:
            self.step_size = step_size

        self.threshold = self.lambda_param * self.step_size

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Recover sparse signal using FISTA

        Args:
            y: Compressed measurements of shape (batch, m) or (batch, seq, m)

        Returns:
            x_hat: Recovered signal of shape (batch, n) or (batch, seq, n)
        """
        original_shape = y.shape
        is_3d = y.dim() == 3

        if is_3d:
            batch, seq_len, m = y.shape
            y = y.reshape(-1, m)

        # Initialize
        x = torch.zeros(y.shape[0], self.n, device=y.device, dtype=y.dtype)
        z = x.clone()  # Auxiliary variable
        t = 1.0

        for k in range(self.max_iterations):
            x_old = x.clone()

            # Gradient step on z
            residual = y - z @ self.phi_t.t()
            gradient = residual @ self.phi
            x_new = z + self.step_size * gradient

            # Proximal step
            x = soft_threshold(x_new, self.threshold)

            # Momentum update
            t_new = (1 + (1 + 4 * t**2)**0.5) / 2
            momentum = (t - 1) / t_new

            # Adaptive restart
            if self.restart and ((z - x) * (x - x_old)).sum() > 0:
                t_new = 1.0
                momentum = 0.0

            z = x + momentum * (x - x_old)
            t = t_new

            # Check convergence
            if (x - x_old).norm() / (x.norm() + 1e-10) < self.tolerance:
                break

        if is_3d:
            x = x.reshape(batch, seq_len, -1)

        return x


class LearnedISTA(nn.Module):
    """
    Learned ISTA (LISTA) - Unfolded ISTA with learnable parameters

    Each iteration becomes a layer with learnable step size and threshold.
    Fully differentiable for end-to-end training.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_iterations: int = 10,
        shared_weights: bool = False,
    ):
        """
        Args:
            input_dim: Measurement dimension m
            output_dim: Signal dimension n
            num_iterations: Number of unfolded iterations (layers)
            shared_weights: Whether to share weights across iterations
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_iterations = num_iterations
        self.shared_weights = shared_weights

        if shared_weights:
            # Shared weight matrix W ≈ Φ^T
            self.W = nn.Linear(input_dim, output_dim, bias=False)
            # Shared step matrix S ≈ I - (1/L)Φ^TΦ
            self.S = nn.Linear(output_dim, output_dim, bias=False)
            # Learnable thresholds per iteration
            self.thresholds = nn.Parameter(torch.ones(num_iterations) * 0.1)
        else:
            # Separate weights for each iteration
            self.W_layers = nn.ModuleList([
                nn.Linear(input_dim, output_dim, bias=False)
                for _ in range(num_iterations)
            ])
            self.S_layers = nn.ModuleList([
                nn.Linear(output_dim, output_dim, bias=False)
                for _ in range(num_iterations)
            ])
            self.thresholds = nn.Parameter(torch.ones(num_iterations) * 0.1)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through unfolded ISTA

        Args:
            y: Measurements of shape (batch, m) or (batch, seq, m)

        Returns:
            x: Recovered signal of shape (batch, n) or (batch, seq, n)
        """
        # Initialize
        if self.shared_weights:
            x = self.W(y)
        else:
            x = self.W_layers[0](y)

        x = soft_threshold(x, self.thresholds[0].abs())

        for k in range(1, self.num_iterations):
            if self.shared_weights:
                x = self.S(x) + self.W(y)
            else:
                x = self.S_layers[k](x) + self.W_layers[k](y)

            x = soft_threshold(x, self.thresholds[k].abs())

        return x


class AdaptiveISTA(nn.Module):
    """
    ISTA with adaptive/learned lambda parameter

    Lambda is predicted from the input measurement.
    """

    def __init__(
        self,
        measurement_matrix: torch.Tensor,
        max_iterations: int = 50,
        lambda_network: Optional[nn.Module] = None,
    ):
        """
        Args:
            measurement_matrix: Φ of shape (m, n)
            max_iterations: Maximum iterations
            lambda_network: Network to predict lambda from y (default: small MLP)
        """
        super().__init__()
        self.register_buffer('phi', measurement_matrix)
        self.register_buffer('phi_t', measurement_matrix.t())
        self.m, self.n = measurement_matrix.shape
        self.max_iterations = max_iterations

        # Compute step size
        with torch.no_grad():
            gram = measurement_matrix.t() @ measurement_matrix
            L = torch.linalg.eigvalsh(gram).max().item()
            self.step_size = 1.0 / L

        # Lambda prediction network
        if lambda_network is None:
            self.lambda_net = nn.Sequential(
                nn.Linear(self.m, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Softplus(),  # Ensure positive lambda
            )
        else:
            self.lambda_net = lambda_network

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        ISTA with adaptive lambda

        Args:
            y: Measurements of shape (batch, m)

        Returns:
            x: Recovered signal of shape (batch, n)
        """
        # Predict lambda for each sample
        lambda_pred = self.lambda_net(y)  # (batch, 1)
        threshold = lambda_pred * self.step_size

        # Initialize
        x = torch.zeros(y.shape[0], self.n, device=y.device, dtype=y.dtype)

        for _ in range(self.max_iterations):
            residual = y - x @ self.phi_t.t()
            gradient = residual @ self.phi
            x = x + self.step_size * gradient
            x = torch.sign(x) * F.relu(torch.abs(x) - threshold)

        return x

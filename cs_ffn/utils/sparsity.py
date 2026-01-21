"""
Sparsity analysis utilities for CS-FFN

Provides functions to:
- Analyze activation sparsity in FFN layers
- Compute sparsity metrics
- Visualize sparsity patterns
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any, Callable
from collections import defaultdict


def compute_sparsity_ratio(
    tensor: torch.Tensor,
    threshold: float = 1e-5,
    method: str = "threshold",
) -> float:
    """
    Compute sparsity ratio of a tensor

    Args:
        tensor: Input tensor
        threshold: Threshold for near-zero detection
        method: "threshold" (values below threshold) or "exact" (exactly zero)

    Returns:
        Sparsity ratio (fraction of sparse elements)
    """
    flat = tensor.flatten()

    if method == "exact":
        sparse_count = (flat == 0).sum().item()
    else:
        sparse_count = (flat.abs() < threshold).sum().item()

    return sparse_count / flat.numel()


def compute_gini_coefficient(tensor: torch.Tensor) -> float:
    """
    Compute Gini coefficient as a measure of sparsity

    Gini = 1 means perfect sparsity (all values in one element)
    Gini = 0 means uniform distribution

    Args:
        tensor: Input tensor

    Returns:
        Gini coefficient
    """
    flat = tensor.abs().flatten()
    sorted_vals = torch.sort(flat).values
    n = len(sorted_vals)

    cumsum = torch.cumsum(sorted_vals, dim=0)
    sum_val = cumsum[-1]

    if sum_val == 0:
        return 1.0  # All zeros = maximum sparsity

    gini = 1 - 2 * cumsum.sum() / (n * sum_val) + 1 / n
    return gini.item()


def compute_hoyer_sparsity(tensor: torch.Tensor) -> float:
    """
    Compute Hoyer sparsity measure

    Hoyer = (sqrt(n) - ||x||_1 / ||x||_2) / (sqrt(n) - 1)

    Range: [0, 1] where 1 is maximally sparse

    Args:
        tensor: Input tensor

    Returns:
        Hoyer sparsity measure
    """
    flat = tensor.flatten()
    n = flat.numel()

    l1_norm = flat.abs().sum()
    l2_norm = flat.norm(2)

    if l2_norm == 0:
        return 1.0

    sqrt_n = np.sqrt(n)
    hoyer = (sqrt_n - l1_norm / l2_norm) / (sqrt_n - 1)

    return max(0, min(1, hoyer.item()))


def compute_topk_energy(
    tensor: torch.Tensor,
    k_ratios: List[float] = [0.01, 0.05, 0.1, 0.2],
) -> Dict[str, float]:
    """
    Compute fraction of energy in top-k% of values

    Args:
        tensor: Input tensor
        k_ratios: List of k ratios to compute

    Returns:
        Dictionary with energy fractions
    """
    flat = tensor.abs().flatten()
    sorted_vals = torch.sort(flat, descending=True).values
    total_energy = (flat ** 2).sum()

    if total_energy == 0:
        return {f"top_{int(k*100)}%_energy": 1.0 for k in k_ratios}

    results = {}
    for k_ratio in k_ratios:
        k = max(1, int(len(sorted_vals) * k_ratio))
        top_k_energy = (sorted_vals[:k] ** 2).sum() / total_energy
        results[f"top_{int(k_ratio*100)}%_energy"] = top_k_energy.item()

    return results


def analyze_sparsity(
    tensor: torch.Tensor,
    threshold: float = 1e-5,
) -> Dict[str, Any]:
    """
    Comprehensive sparsity analysis of a tensor

    Args:
        tensor: Input tensor
        threshold: Threshold for near-zero detection

    Returns:
        Dictionary with various sparsity metrics
    """
    flat = tensor.flatten()

    results = {
        # Basic statistics
        "shape": list(tensor.shape),
        "numel": flat.numel(),
        "mean": flat.mean().item(),
        "std": flat.std().item(),
        "min": flat.min().item(),
        "max": flat.max().item(),
        "mean_abs": flat.abs().mean().item(),

        # Sparsity metrics
        "sparsity_exact": compute_sparsity_ratio(tensor, method="exact"),
        "sparsity_threshold": compute_sparsity_ratio(tensor, threshold=threshold),
        "gini": compute_gini_coefficient(tensor),
        "hoyer": compute_hoyer_sparsity(tensor),

        # Energy distribution
        **compute_topk_energy(tensor),
    }

    # Distribution percentiles
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    abs_flat = flat.abs()
    for p in percentiles:
        results[f"percentile_{p}"] = torch.quantile(abs_flat, p / 100).item()

    return results


class SparsityAnalyzer:
    """
    Analyzer for FFN activation sparsity in neural networks

    Usage:
        analyzer = SparsityAnalyzer(model)
        analyzer.register_hooks()

        # Run forward passes
        for batch in dataloader:
            model(batch)

        analyzer.remove_hooks()
        stats = analyzer.get_statistics()
    """

    def __init__(
        self,
        model: nn.Module,
        layer_filter: Optional[Callable[[str, nn.Module], bool]] = None,
    ):
        """
        Args:
            model: Model to analyze
            layer_filter: Function to select which layers to analyze
        """
        self.model = model
        self.layer_filter = layer_filter or self._default_filter
        self.hooks = []
        self.activations = defaultdict(list)

    def _default_filter(self, name: str, module: nn.Module) -> bool:
        """Default filter: analyze all Linear layers in mlp/ffn modules"""
        return ('mlp' in name.lower() or 'ffn' in name.lower()) and isinstance(module, nn.Linear)

    def _hook_fn(self, name: str):
        def hook(module, input, output):
            # Store output activations
            self.activations[name].append(output.detach().cpu())
        return hook

    def register_hooks(self):
        """Register forward hooks on selected layers"""
        for name, module in self.model.named_modules():
            if self.layer_filter(name, module):
                hook = module.register_forward_hook(self._hook_fn(name))
                self.hooks.append(hook)

    def remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def clear_activations(self):
        """Clear stored activations"""
        self.activations.clear()

    def get_statistics(self, threshold: float = 1e-5) -> Dict[str, Dict[str, Any]]:
        """
        Compute sparsity statistics for all captured layers

        Args:
            threshold: Threshold for sparsity computation

        Returns:
            Dictionary mapping layer names to sparsity statistics
        """
        stats = {}

        for name, acts in self.activations.items():
            # Concatenate all activations
            all_acts = torch.cat(acts, dim=0)

            stats[name] = analyze_sparsity(all_acts, threshold=threshold)
            stats[name]["num_samples"] = len(acts)

        return stats


def visualize_sparsity_distribution(
    tensor: torch.Tensor,
    bins: int = 100,
    log_scale: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Create histogram data for sparsity visualization

    Args:
        tensor: Input tensor
        bins: Number of histogram bins
        log_scale: Whether to use log scale for y-axis

    Returns:
        Dictionary with histogram data
    """
    flat = tensor.abs().flatten().cpu().numpy()

    # Linear histogram
    hist, bin_edges = np.histogram(flat, bins=bins)

    # Log histogram (for better visualization of sparse data)
    log_flat = np.log10(flat + 1e-10)
    log_hist, log_bin_edges = np.histogram(log_flat, bins=bins)

    return {
        "values": flat,
        "hist": hist,
        "bin_edges": bin_edges,
        "log_hist": log_hist,
        "log_bin_edges": log_bin_edges,
    }


def compare_sparsity_before_after(
    original: torch.Tensor,
    compressed: torch.Tensor,
    recovered: torch.Tensor,
    threshold: float = 1e-5,
) -> Dict[str, Dict[str, Any]]:
    """
    Compare sparsity before and after compression/recovery

    Args:
        original: Original FFN activations
        compressed: Compressed measurements
        recovered: Recovered activations
        threshold: Threshold for sparsity computation

    Returns:
        Comparison statistics
    """
    return {
        "original": analyze_sparsity(original, threshold),
        "compressed": analyze_sparsity(compressed, threshold),
        "recovered": analyze_sparsity(recovered, threshold),
        "reconstruction": {
            "mse": torch.nn.functional.mse_loss(recovered, original).item(),
            "cosine_sim": torch.nn.functional.cosine_similarity(
                original.flatten(1), recovered.flatten(1), dim=1
            ).mean().item(),
        },
    }

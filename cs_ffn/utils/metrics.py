"""
Evaluation metrics for CS-FFN

Provides functions to compute:
- Classification accuracy (top-1, top-5)
- Reconstruction error (MSE, cosine similarity)
- Compression metrics
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


def compute_accuracy(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5),
) -> Dict[str, float]:
    """
    Compute top-k accuracy

    Args:
        outputs: Model outputs of shape (batch, num_classes)
        labels: Ground truth labels of shape (batch,)
        topk: Tuple of k values for top-k accuracy

    Returns:
        Dictionary with accuracy for each k
    """
    maxk = max(topk)
    batch_size = labels.size(0)

    _, pred = outputs.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(labels.view(1, -1).expand_as(pred))

    results = {}
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        results[f"top{k}_accuracy"] = (correct_k / batch_size * 100).item()

    return results


def compute_reconstruction_error(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    reduction: str = "mean",
) -> Dict[str, float]:
    """
    Compute reconstruction error between original and reconstructed tensors

    Args:
        original: Original tensor
        reconstructed: Reconstructed tensor
        reduction: Reduction method ("mean", "sum", "none")

    Returns:
        Dictionary with various error metrics
    """
    # Flatten for comparison
    orig_flat = original.flatten(start_dim=1) if original.dim() > 2 else original
    rec_flat = reconstructed.flatten(start_dim=1) if reconstructed.dim() > 2 else reconstructed

    # MSE
    mse = F.mse_loss(rec_flat, orig_flat, reduction=reduction)

    # MAE
    mae = F.l1_loss(rec_flat, orig_flat, reduction=reduction)

    # Relative error
    rel_error = (orig_flat - rec_flat).norm(dim=-1) / (orig_flat.norm(dim=-1) + 1e-8)

    # Cosine similarity
    cosine_sim = F.cosine_similarity(orig_flat, rec_flat, dim=-1)

    # PSNR (Peak Signal-to-Noise Ratio)
    # Assume values in [-1, 1] range
    max_val = max(original.abs().max().item(), 1.0)
    psnr = 10 * torch.log10(max_val ** 2 / (mse + 1e-8))

    if reduction == "mean":
        return {
            "mse": mse.item(),
            "mae": mae.item(),
            "relative_error": rel_error.mean().item(),
            "cosine_similarity": cosine_sim.mean().item(),
            "psnr": psnr.item(),
        }
    else:
        return {
            "mse": mse,
            "mae": mae,
            "relative_error": rel_error,
            "cosine_similarity": cosine_sim,
            "psnr": psnr,
        }


def compute_compression_metrics(
    original_params: int,
    compressed_params: int,
    original_flops: Optional[int] = None,
    compressed_flops: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute compression metrics

    Args:
        original_params: Number of parameters in original model
        compressed_params: Number of parameters in compressed model
        original_flops: FLOPs of original model (optional)
        compressed_flops: FLOPs of compressed model (optional)

    Returns:
        Dictionary with compression metrics
    """
    param_ratio = compressed_params / original_params
    param_reduction = 1 - param_ratio

    results = {
        "param_ratio": param_ratio,
        "param_reduction": param_reduction,
        "compression_ratio": 1 / param_ratio if param_ratio > 0 else float('inf'),
    }

    if original_flops is not None and compressed_flops is not None:
        flops_ratio = compressed_flops / original_flops
        results["flops_ratio"] = flops_ratio
        results["flops_reduction"] = 1 - flops_ratio
        results["speedup"] = 1 / flops_ratio if flops_ratio > 0 else float('inf')

    return results


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


class MetricTracker:
    """Track multiple metrics during training/evaluation"""

    def __init__(self, *metric_names: str):
        self.metrics = {name: AverageMeter(name) for name in metric_names}

    def update(self, **kwargs):
        for name, value in kwargs.items():
            if name in self.metrics:
                if isinstance(value, tuple):
                    self.metrics[name].update(value[0], value[1])
                else:
                    self.metrics[name].update(value)

    def reset(self):
        for meter in self.metrics.values():
            meter.reset()

    def get_metrics(self) -> Dict[str, float]:
        return {name: meter.avg for name, meter in self.metrics.items()}

    def __str__(self):
        return ", ".join(str(meter) for meter in self.metrics.values())

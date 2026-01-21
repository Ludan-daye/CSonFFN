"""
Model profiling utilities for CS-FFN

Provides functions to:
- Count model parameters
- Estimate FLOPs
- Profile inference time and memory
"""

import time
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn


def count_parameters(
    model: nn.Module,
    trainable_only: bool = False,
) -> Dict[str, int]:
    """
    Count model parameters

    Args:
        model: PyTorch model
        trainable_only: Only count trainable parameters

    Returns:
        Dictionary with parameter counts
    """
    total = 0
    trainable = 0
    by_module = {}

    for name, param in model.named_parameters():
        numel = param.numel()
        total += numel
        if param.requires_grad:
            trainable += numel

        # Group by top-level module
        top_module = name.split('.')[0] if '.' in name else name
        by_module[top_module] = by_module.get(top_module, 0) + numel

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "by_module": by_module,
    }


def count_flops(
    model: nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 224, 224),
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Estimate FLOPs for a model

    Note: This is a simplified estimation. For more accurate results,
    use tools like fvcore or ptflops.

    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device to run on

    Returns:
        Dictionary with FLOPs estimates
    """
    if device is None:
        device = next(model.parameters()).device

    total_flops = 0
    flops_by_type = {}

    def hook_fn(module, input, output, name=""):
        nonlocal total_flops

        flops = 0

        if isinstance(module, nn.Linear):
            # FLOPs = 2 * in_features * out_features (multiply-add)
            flops = 2 * module.in_features * module.out_features
            if input[0].dim() > 2:
                # Batch and sequence dimensions
                flops *= input[0].shape[0] * input[0].shape[1]
            else:
                flops *= input[0].shape[0]

        elif isinstance(module, nn.Conv2d):
            # FLOPs = 2 * K^2 * C_in * C_out * H_out * W_out
            k = module.kernel_size[0] * module.kernel_size[1]
            flops = 2 * k * module.in_channels * module.out_channels
            flops *= output.shape[2] * output.shape[3] * output.shape[0]

        elif isinstance(module, nn.MultiheadAttention):
            # Simplified attention FLOPs
            embed_dim = module.embed_dim
            seq_len = input[0].shape[1]
            batch = input[0].shape[0]
            # Q, K, V projections + attention + output projection
            flops = batch * seq_len * (4 * embed_dim * embed_dim + 2 * seq_len * embed_dim)

        elif isinstance(module, nn.LayerNorm):
            # Mean, var, normalize: ~5 ops per element
            flops = 5 * input[0].numel()

        elif isinstance(module, (nn.GELU, nn.ReLU, nn.SiLU)):
            # 1 op per element (approximation)
            flops = input[0].numel()

        total_flops += flops

        # Track by module type
        module_type = module.__class__.__name__
        flops_by_type[module_type] = flops_by_type.get(module_type, 0) + flops

    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        hook = module.register_forward_hook(
            lambda m, i, o, n=name: hook_fn(m, i, o, n)
        )
        hooks.append(hook)

    # Forward pass
    model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(*input_size, device=device)
        _ = model(dummy_input)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    return {
        "total_flops": total_flops,
        "gflops": total_flops / 1e9,
        "by_type": flops_by_type,
    }


def profile_model(
    model: nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 224, 224),
    device: Optional[torch.device] = None,
    num_warmup: int = 10,
    num_runs: int = 100,
) -> Dict[str, Any]:
    """
    Profile model performance

    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device to run on
        num_warmup: Number of warmup iterations
        num_runs: Number of timing iterations

    Returns:
        Dictionary with profiling results
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    dummy_input = torch.randn(*input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)

    # Sync before timing
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timing
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(dummy_input)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms

    import numpy as np
    times = np.array(times)

    # Memory profiling (CUDA only)
    memory_info = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            _ = model(dummy_input)

        memory_info = {
            "peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "current_memory_mb": torch.cuda.memory_allocated() / (1024 ** 2),
        }

    # Parameter count
    param_info = count_parameters(model)

    # FLOPs estimate
    flops_info = count_flops(model, input_size, device)

    return {
        "timing": {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "median_ms": float(np.median(times)),
            "throughput_fps": float(1000 / np.mean(times)),
        },
        "memory": memory_info,
        "parameters": param_info,
        "flops": flops_info,
        "input_size": list(input_size),
        "device": str(device),
    }


def compare_models(
    original_model: nn.Module,
    compressed_model: nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 224, 224),
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Compare original and compressed models

    Args:
        original_model: Original model
        compressed_model: Compressed model (e.g., with CS-FFN)
        input_size: Input tensor size
        device: Device to run on

    Returns:
        Comparison results
    """
    original_profile = profile_model(original_model, input_size, device)
    compressed_profile = profile_model(compressed_model, input_size, device)

    # Compute speedup and compression ratios
    speedup = original_profile["timing"]["mean_ms"] / compressed_profile["timing"]["mean_ms"]
    param_reduction = 1 - (
        compressed_profile["parameters"]["total"] /
        original_profile["parameters"]["total"]
    )
    flops_reduction = 1 - (
        compressed_profile["flops"]["total_flops"] /
        original_profile["flops"]["total_flops"]
    )

    return {
        "original": original_profile,
        "compressed": compressed_profile,
        "comparison": {
            "speedup": speedup,
            "param_reduction": param_reduction,
            "flops_reduction": flops_reduction,
            "memory_reduction": (
                1 - compressed_profile["memory"].get("peak_memory_mb", 0) /
                original_profile["memory"].get("peak_memory_mb", 1)
            ) if original_profile["memory"] else None,
        },
    }


class ModelProfiler:
    """
    Context manager for profiling model sections

    Usage:
        with ModelProfiler() as profiler:
            # Forward pass
            output = model(input)

        print(profiler.results)
    """

    def __init__(self, cuda_sync: bool = True):
        self.cuda_sync = cuda_sync
        self.start_time = None
        self.end_time = None
        self.start_memory = None
        self.end_memory = None
        self.results = {}

    def __enter__(self):
        if self.cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
            self.start_memory = torch.cuda.memory_allocated()

        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
            self.end_memory = torch.cuda.memory_allocated()

        self.end_time = time.perf_counter()

        self.results = {
            "elapsed_ms": (self.end_time - self.start_time) * 1000,
        }

        if self.start_memory is not None and self.end_memory is not None:
            self.results["memory_delta_mb"] = (
                (self.end_memory - self.start_memory) / (1024 ** 2)
            )

        return False

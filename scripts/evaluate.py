"""
Evaluation script for CS-FFN models

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pth
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --analyze_sparsity
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Any

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from cs_ffn.models.vit import create_cs_vit, CSViT, analyze_ffn_sparsity
from cs_ffn.models.cs_ffn import CSFFN
from cs_ffn.data.datasets import create_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CS-FFN model")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, default=None,
                       help="Override data directory")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size for evaluation")
    parser.add_argument("--analyze_sparsity", action="store_true",
                       help="Analyze FFN activation sparsity")
    parser.add_argument("--analyze_reconstruction", action="store_true",
                       help="Analyze reconstruction quality")
    parser.add_argument("--benchmark", action="store_true",
                       help="Run inference speed benchmark")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file for results (JSON)")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint["config"]

    # Create model
    model = create_cs_vit(
        model_name=config["model"]["name"],
        compression_ratio=config["cs_ffn"]["compression_ratio"],
        measurement_type=config["cs_ffn"]["measurement_type"],
        recovery_type=config["cs_ffn"]["recovery_type"],
        pretrained=False,
        num_classes=config["model"]["num_classes"],
        replace_layers=config["cs_ffn"].get("replace_layers"),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, config


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    val_loader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model accuracy"""
    model.eval()

    correct_top1 = 0
    correct_top5 = 0
    total = 0

    for images, labels in tqdm(val_loader, desc="Evaluating accuracy"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)

        # Top-1
        _, predicted = outputs.max(1)
        correct_top1 += predicted.eq(labels).sum().item()

        # Top-5
        _, pred_top5 = outputs.topk(5, 1, True, True)
        correct_top5 += pred_top5.eq(labels.view(-1, 1).expand_as(pred_top5)).any(1).sum().item()

        total += labels.size(0)

    return {
        "top1_accuracy": 100. * correct_top1 / total,
        "top5_accuracy": 100. * correct_top5 / total,
        "total_samples": total,
    }


@torch.no_grad()
def analyze_reconstruction(
    model: CSViT,
    val_loader,
    device: torch.device,
    num_batches: int = 10,
) -> Dict[str, Any]:
    """Analyze reconstruction quality of CS-FFN layers"""
    model.eval()

    cs_layers = model.get_cs_layers()
    if not cs_layers:
        return {"error": "No CS-FFN layers found"}

    # Collect reconstruction errors
    layer_errors = {i: {"mse": [], "cosine": []} for i in range(len(cs_layers))}

    for batch_idx, (images, _) in enumerate(val_loader):
        if batch_idx >= num_batches:
            break

        images = images.to(device)
        _ = model(images)

        # Collect errors from each layer
        for i, layer in enumerate(cs_layers):
            error = layer.get_reconstruction_error()
            if error:
                layer_errors[i]["mse"].append(error["mse"])
                layer_errors[i]["cosine"].append(error["cosine_similarity"])

    # Aggregate statistics
    results = {}
    for i, errors in layer_errors.items():
        if errors["mse"]:
            results[f"layer_{i}"] = {
                "mse_mean": float(np.mean(errors["mse"])),
                "mse_std": float(np.std(errors["mse"])),
                "cosine_mean": float(np.mean(errors["cosine"])),
                "cosine_std": float(np.std(errors["cosine"])),
            }

    # Overall statistics
    all_mse = []
    all_cosine = []
    for errors in layer_errors.values():
        all_mse.extend(errors["mse"])
        all_cosine.extend(errors["cosine"])

    results["overall"] = {
        "mse_mean": float(np.mean(all_mse)),
        "mse_std": float(np.std(all_mse)),
        "cosine_mean": float(np.mean(all_cosine)),
        "cosine_std": float(np.std(all_cosine)),
    }

    return results


def benchmark_inference(
    model: nn.Module,
    input_size: tuple = (1, 3, 224, 224),
    device: torch.device = None,
    num_warmup: int = 10,
    num_runs: int = 100,
) -> Dict[str, float]:
    """Benchmark inference speed"""
    model.eval()

    dummy_input = torch.randn(*input_size, device=device)

    # Warmup
    for _ in range(num_warmup):
        _ = model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timing
    import time

    times = []
    for _ in range(num_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        _ = model(dummy_input)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    return {
        "mean_latency_ms": float(np.mean(times)),
        "std_latency_ms": float(np.std(times)),
        "min_latency_ms": float(np.min(times)),
        "max_latency_ms": float(np.max(times)),
        "throughput_fps": float(1000 / np.mean(times)),
    }


def measure_memory(
    model: nn.Module,
    input_size: tuple = (32, 3, 224, 224),
    device: torch.device = None,
) -> Dict[str, float]:
    """Measure GPU memory usage"""
    if device.type != "cuda":
        return {"error": "Memory measurement only available on CUDA"}

    model.eval()

    # Clear cache
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    dummy_input = torch.randn(*input_size, device=device)

    # Forward pass
    with torch.no_grad():
        _ = model(dummy_input)

    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB

    return {
        "peak_memory_gb": float(peak_memory),
        "batch_size": input_size[0],
    }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Count by module type
    cs_ffn_params = 0
    other_params = 0

    for name, module in model.named_modules():
        if isinstance(module, CSFFN):
            cs_ffn_params += sum(p.numel() for p in module.parameters())
        elif hasattr(module, 'parameters'):
            for p in module.parameters(recurse=False):
                other_params += p.numel()

    return {
        "total_params": total,
        "trainable_params": trainable,
        "cs_ffn_params": cs_ffn_params,
    }


def main():
    args = parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.checkpoint}")
    model, config = load_model(args.checkpoint, device)

    # Override data dir if provided
    if args.data_dir:
        config["data"]["data_dir"] = args.data_dir

    # Results dictionary
    results = {
        "checkpoint": args.checkpoint,
        "config": config,
    }

    # Model info
    results["model_info"] = count_parameters(model)
    results["compression_stats"] = model.get_compression_stats()
    print(f"Model parameters: {results['model_info']}")
    print(f"Compression stats: {results['compression_stats']}")

    # Create data loader
    print("Creating data loader...")
    config["training"]["batch_size"] = args.batch_size
    _, val_loader = create_dataloaders(config)

    # Accuracy evaluation
    print("\nEvaluating accuracy...")
    accuracy_results = evaluate_accuracy(model, val_loader, device)
    results["accuracy"] = accuracy_results
    print(f"Top-1 Accuracy: {accuracy_results['top1_accuracy']:.2f}%")
    print(f"Top-5 Accuracy: {accuracy_results['top5_accuracy']:.2f}%")

    # Sparsity analysis
    if args.analyze_sparsity:
        print("\nAnalyzing FFN sparsity...")
        sparsity_results = analyze_ffn_sparsity(
            model.model, val_loader, num_batches=10
        )
        results["sparsity"] = sparsity_results
        for layer_name, stats in sparsity_results.items():
            print(f"  {layer_name}: sparsity={stats['sparsity_near_zero']:.2%}")

    # Reconstruction analysis
    if args.analyze_reconstruction:
        print("\nAnalyzing reconstruction quality...")
        reconstruction_results = analyze_reconstruction(
            model, val_loader, device, num_batches=10
        )
        results["reconstruction"] = reconstruction_results
        if "overall" in reconstruction_results:
            print(f"  Overall MSE: {reconstruction_results['overall']['mse_mean']:.6f}")
            print(f"  Overall Cosine Sim: {reconstruction_results['overall']['cosine_mean']:.4f}")

    # Benchmark
    if args.benchmark:
        print("\nRunning inference benchmark...")

        # Latency
        latency_results = benchmark_inference(
            model, input_size=(1, 3, 224, 224), device=device
        )
        results["latency"] = latency_results
        print(f"  Latency: {latency_results['mean_latency_ms']:.2f} ± {latency_results['std_latency_ms']:.2f} ms")
        print(f"  Throughput: {latency_results['throughput_fps']:.1f} FPS")

        # Memory
        memory_results = measure_memory(
            model, input_size=(32, 3, 224, 224), device=device
        )
        results["memory"] = memory_results
        if "peak_memory_gb" in memory_results:
            print(f"  Peak Memory (batch=32): {memory_results['peak_memory_gb']:.2f} GB")

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"\nResults saved to {output_path}")

    return results


if __name__ == "__main__":
    main()

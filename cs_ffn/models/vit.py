"""
ViT Integration for CS-FFN

Provides utilities to:
1. Load pretrained ViT models from timm
2. Replace FFN layers with CS-FFN
3. Fine-tune the compressed model
"""

import math
import copy
from typing import Optional, List, Dict, Any, Callable

import torch
import torch.nn as nn

try:
    import timm
    from timm.models.vision_transformer import VisionTransformer, Block
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

from .cs_ffn import CSFFN, CSFFNConfig, StandardFFN


def get_vit_model(
    model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    num_classes: int = 1000,
) -> nn.Module:
    """
    Load a pretrained ViT model from timm

    Args:
        model_name: Model name (e.g., "vit_base_patch16_224", "vit_small_patch16_224")
        pretrained: Whether to load pretrained weights
        num_classes: Number of output classes

    Returns:
        ViT model
    """
    if not TIMM_AVAILABLE:
        raise ImportError("timm is required. Install with: pip install timm")

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


def get_vit_config(model: nn.Module) -> Dict[str, Any]:
    """
    Extract configuration from ViT model

    Args:
        model: ViT model

    Returns:
        Configuration dictionary
    """
    if hasattr(model, 'embed_dim'):
        embed_dim = model.embed_dim
    else:
        # Try to infer from first block
        embed_dim = model.blocks[0].norm1.normalized_shape[0]

    if hasattr(model, 'depth'):
        num_layers = model.depth
    else:
        num_layers = len(model.blocks)

    # FFN hidden dim is typically 4x embed_dim
    if hasattr(model.blocks[0].mlp, 'fc1'):
        mlp_ratio = model.blocks[0].mlp.fc1.out_features / embed_dim
    else:
        mlp_ratio = 4.0

    return {
        "embed_dim": embed_dim,
        "num_layers": num_layers,
        "mlp_ratio": mlp_ratio,
        "hidden_dim": int(embed_dim * mlp_ratio),
    }


class CSViT(nn.Module):
    """
    Vision Transformer with Compressed Sensing FFN

    Wraps a pretrained ViT and replaces FFN layers with CS-FFN.
    """

    def __init__(
        self,
        base_model: nn.Module,
        cs_config: CSFFNConfig,
        replace_layers: Optional[List[int]] = None,
        freeze_non_cs: bool = False,
    ):
        """
        Args:
            base_model: Pretrained ViT model
            cs_config: CS-FFN configuration
            replace_layers: Which layer indices to replace (None = all)
            freeze_non_cs: Whether to freeze non-CS-FFN parameters
        """
        super().__init__()

        self.cs_config = cs_config
        self.replace_layers = replace_layers

        # Deep copy the base model
        self.model = copy.deepcopy(base_model)

        # Get model config
        self.vit_config = get_vit_config(self.model)

        # Replace FFN layers
        self._replace_ffn_layers()

        # Optionally freeze non-CS parameters
        if freeze_non_cs:
            self._freeze_non_cs_params()

    def _replace_ffn_layers(self):
        """Replace FFN (MLP) layers in transformer blocks with CS-FFN"""
        num_layers = self.vit_config["num_layers"]
        embed_dim = self.vit_config["embed_dim"]
        hidden_dim = self.vit_config["hidden_dim"]

        layers_to_replace = self.replace_layers or list(range(num_layers))

        for i, block in enumerate(self.model.blocks):
            if i not in layers_to_replace:
                continue

            # Get original MLP config
            original_mlp = block.mlp

            # Determine activation from original
            if hasattr(original_mlp, 'act'):
                if isinstance(original_mlp.act, nn.GELU):
                    activation = "gelu"
                elif isinstance(original_mlp.act, nn.ReLU):
                    activation = "relu"
                else:
                    activation = "gelu"
            else:
                activation = "gelu"

            # Get dropout
            if hasattr(original_mlp, 'drop'):
                if hasattr(original_mlp.drop, 'p'):
                    dropout = original_mlp.drop.p
                else:
                    dropout = 0.0
            else:
                dropout = 0.0

            # Create CS-FFN
            cs_ffn = CSFFN(
                in_features=embed_dim,
                hidden_features=hidden_dim,
                out_features=embed_dim,
                compression_ratio=self.cs_config.compression_ratio,
                measurement_type=self.cs_config.measurement_type,
                recovery_type=self.cs_config.recovery_type,
                activation=activation,
                dropout=dropout,
                decoder_hidden_dims=self.cs_config.decoder_hidden_dims,
                num_ista_iterations=self.cs_config.num_ista_iterations,
                ista_lambda=self.cs_config.ista_lambda,
            )

            # Copy weights from original FFN
            self._copy_ffn_weights(original_mlp, cs_ffn)

            # Replace
            block.mlp = cs_ffn

    def _copy_ffn_weights(self, original_mlp: nn.Module, cs_ffn: CSFFN):
        """Copy weights from original MLP to CS-FFN"""
        with torch.no_grad():
            # Copy fc1 weights
            if hasattr(original_mlp, 'fc1'):
                cs_ffn.fc1.weight.copy_(original_mlp.fc1.weight)
                if original_mlp.fc1.bias is not None:
                    cs_ffn.fc1.bias.copy_(original_mlp.fc1.bias)

            # Copy fc2 weights
            if hasattr(original_mlp, 'fc2'):
                cs_ffn.fc2.weight.copy_(original_mlp.fc2.weight)
                if original_mlp.fc2.bias is not None:
                    cs_ffn.fc2.bias.copy_(original_mlp.fc2.bias)

    def _freeze_non_cs_params(self):
        """Freeze all parameters except CS-FFN measurement and recovery"""
        for name, param in self.model.named_parameters():
            if 'measurement' not in name and 'recovery' not in name:
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through CS-ViT"""
        return self.model(x)

    def get_trainable_params(self) -> List[nn.Parameter]:
        """Get list of trainable parameters"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_cs_layers(self) -> List[CSFFN]:
        """Get all CS-FFN layers"""
        cs_layers = []
        for block in self.model.blocks:
            if isinstance(block.mlp, CSFFN):
                cs_layers.append(block.mlp)
        return cs_layers

    def get_compression_stats(self) -> Dict[str, Any]:
        """Get compression statistics for all CS-FFN layers"""
        cs_layers = self.get_cs_layers()
        if not cs_layers:
            return {}

        stats = {
            "num_cs_layers": len(cs_layers),
            "compression_ratio": self.cs_config.compression_ratio,
            "total_params_original": 0,
            "total_params_compressed": 0,
        }

        for layer in cs_layers:
            layer_stats = layer.get_compression_stats()
            # Original FFN: 2 * d * d_ff parameters
            original = 2 * layer_stats["input_dim"] * layer_stats["hidden_dim"]
            # CS-FFN: d*d_ff + m*d_ff + decoder_params + d_ff*d
            compressed = sum(p.numel() for p in layer.parameters())

            stats["total_params_original"] += original
            stats["total_params_compressed"] += compressed

        stats["param_reduction"] = 1 - (
            stats["total_params_compressed"] / stats["total_params_original"]
        )

        return stats


def create_cs_vit(
    model_name: str = "vit_base_patch16_224",
    compression_ratio: float = 0.3,
    measurement_type: str = "learned",
    recovery_type: str = "learned",
    pretrained: bool = True,
    num_classes: int = 1000,
    replace_layers: Optional[List[int]] = None,
    freeze_non_cs: bool = False,
    **cs_kwargs,
) -> CSViT:
    """
    Create a CS-ViT model from a pretrained ViT

    Args:
        model_name: ViT model name from timm
        compression_ratio: CS compression ratio (m/d_ff)
        measurement_type: Type of measurement matrix
        recovery_type: Type of recovery algorithm
        pretrained: Whether to use pretrained weights
        num_classes: Number of output classes
        replace_layers: Which layers to replace (None = all)
        freeze_non_cs: Whether to freeze non-CS parameters
        **cs_kwargs: Additional CS-FFN arguments

    Returns:
        CSViT model
    """
    # Load base model
    base_model = get_vit_model(
        model_name=model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )

    # Create CS config
    cs_config = CSFFNConfig(
        compression_ratio=compression_ratio,
        measurement_type=measurement_type,
        recovery_type=recovery_type,
        **cs_kwargs,
    )

    # Create CS-ViT
    cs_vit = CSViT(
        base_model=base_model,
        cs_config=cs_config,
        replace_layers=replace_layers,
        freeze_non_cs=freeze_non_cs,
    )

    return cs_vit


def analyze_ffn_sparsity(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    num_batches: int = 10,
    threshold: float = 0.01,
) -> Dict[str, Any]:
    """
    Analyze sparsity of FFN intermediate activations

    This helps determine if CS is applicable and what compression
    ratios are feasible.

    Args:
        model: ViT model
        dataloader: Data loader for analysis
        num_batches: Number of batches to analyze
        threshold: Threshold for considering a value as "zero"

    Returns:
        Sparsity statistics per layer
    """
    model.eval()
    device = next(model.parameters()).device

    # Hooks to capture FFN activations
    activations = {}

    def make_hook(name):
        def hook(module, input, output):
            # Capture activation after first FC + activation
            if name not in activations:
                activations[name] = []
            # Get intermediate activation (after fc1 and activation)
            activations[name].append(input[0].detach().cpu())
        return hook

    # Register hooks on fc2 to capture input (which is fc1 + activation output)
    hooks = []
    for i, block in enumerate(model.blocks):
        if hasattr(block.mlp, 'fc2'):
            h = block.mlp.fc2.register_forward_hook(make_hook(f"block_{i}"))
            hooks.append(h)

    # Run forward passes
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(dataloader):
            if batch_idx >= num_batches:
                break
            images = images.to(device)
            _ = model(images)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Compute statistics
    stats = {}
    for name, acts in activations.items():
        all_acts = torch.cat(acts, dim=0)  # (N, seq_len, hidden_dim)

        # Flatten
        flat_acts = all_acts.flatten()

        # Sparsity metrics
        near_zero = (flat_acts.abs() < threshold).float().mean().item()
        exact_zero = (flat_acts == 0).float().mean().item()

        # Distribution statistics
        mean_abs = flat_acts.abs().mean().item()
        std = flat_acts.std().item()

        # Top-k energy (what fraction of energy in top k% of values)
        sorted_abs = flat_acts.abs().sort(descending=True).values
        total_energy = (sorted_abs ** 2).sum()
        k_percent = 0.1  # top 10%
        k = int(len(sorted_abs) * k_percent)
        top_k_energy = (sorted_abs[:k] ** 2).sum() / total_energy

        stats[name] = {
            "sparsity_near_zero": near_zero,
            "sparsity_exact_zero": exact_zero,
            "mean_abs": mean_abs,
            "std": std,
            f"top_{int(k_percent*100)}%_energy": top_k_energy.item(),
            "shape": list(all_acts.shape),
        }

    return stats


# Utility functions for training

def get_cs_parameters(model: CSViT) -> Dict[str, List[nn.Parameter]]:
    """
    Get parameters grouped by type for different learning rates

    Args:
        model: CSViT model

    Returns:
        Dictionary with parameter groups
    """
    cs_measurement_params = []
    cs_recovery_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if 'measurement' in name:
            cs_measurement_params.append(param)
        elif 'recovery' in name:
            cs_recovery_params.append(param)
        else:
            other_params.append(param)

    return {
        "measurement": cs_measurement_params,
        "recovery": cs_recovery_params,
        "other": other_params,
    }


def create_optimizer(
    model: CSViT,
    base_lr: float = 1e-4,
    cs_lr_multiplier: float = 10.0,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """
    Create optimizer with different learning rates for CS parameters

    Args:
        model: CSViT model
        base_lr: Base learning rate
        cs_lr_multiplier: Multiplier for CS-FFN parameters
        weight_decay: Weight decay

    Returns:
        Optimizer
    """
    param_groups = get_cs_parameters(model)

    optimizer = torch.optim.AdamW([
        {
            "params": param_groups["measurement"],
            "lr": base_lr * cs_lr_multiplier,
            "weight_decay": 0.0,  # No weight decay for measurement matrices
        },
        {
            "params": param_groups["recovery"],
            "lr": base_lr * cs_lr_multiplier,
            "weight_decay": weight_decay,
        },
        {
            "params": param_groups["other"],
            "lr": base_lr,
            "weight_decay": weight_decay,
        },
    ])

    return optimizer

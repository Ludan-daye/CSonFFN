"""
Train Learned Compressor-Decoder for CS-FFN

训练学习型压缩矩阵和解码器，用于压缩FFN中间激活。

训练目标：
    min_{Φ, D} E[||h - D(Φh)||²]

其中:
    h: FFN中间激活 (dim: d_ff = 3072)
    Φ: 学习型测量矩阵 (dim: m × d_ff)
    D: 学习型解码器 (input: m, output: d_ff)

Usage:
    python scripts/train_compressor.py --data_dir data/activations_gpt2_50k --compression_ratio 0.25
    python scripts/train_compressor.py --data_dir data/activations_gpt2_50k --compression_ratio 0.1 --layer 6
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import numpy as np


class ActivationDataset(Dataset):
    """FFN激活数据集"""

    def __init__(self, data_path: str):
        """
        Args:
            data_path: Path to .pt file containing activations
        """
        data = torch.load(data_path)
        self.activations = data["activations"].float()  # (num_samples, d_ff)
        self.d_ff = self.activations.shape[1]

    def __len__(self):
        return len(self.activations)

    def __getitem__(self, idx):
        return self.activations[idx]


class LearnedCompressor(nn.Module):
    """
    学习型压缩矩阵

    y = Φ @ h, where Φ ∈ R^{m × d_ff}
    """

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        init_type: str = "xavier",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.compressed_dim = compressed_dim

        # 压缩矩阵 Φ
        self.weight = nn.Parameter(torch.empty(compressed_dim, input_dim))

        # 初始化
        if init_type == "xavier":
            nn.init.xavier_uniform_(self.weight)
        elif init_type == "orthogonal":
            nn.init.orthogonal_(self.weight)
        elif init_type == "gaussian":
            nn.init.normal_(self.weight, std=1.0 / np.sqrt(compressed_dim))
        else:
            nn.init.kaiming_uniform_(self.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        压缩激活

        Args:
            h: (batch, d_ff)

        Returns:
            y: (batch, m)
        """
        return F.linear(h, self.weight)

    @property
    def compression_ratio(self) -> float:
        return self.compressed_dim / self.input_dim


class LearnedDecoder(nn.Module):
    """
    学习型解码器

    Multiple architecture options:
    - linear: 单层线性
    - mlp: 多层MLP
    - residual: 带残差连接的MLP
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Optional[list] = None,
        architecture: str = "mlp",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.architecture = architecture
        self.dropout = dropout

        if architecture == "linear":
            self.decoder = nn.Linear(input_dim, output_dim)

        elif architecture == "mlp":
            if hidden_dims is None:
                # 默认: 逐渐扩展
                hidden_dims = [input_dim * 2, input_dim * 4]

            layers = []
            prev_dim = input_dim
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                ])
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                prev_dim = hidden_dim

            layers.append(nn.Linear(prev_dim, output_dim))
            self.decoder = nn.Sequential(*layers)

        elif architecture == "residual":
            if hidden_dims is None:
                hidden_dims = [output_dim, output_dim]

            # 输入投影
            self.input_proj = nn.Linear(input_dim, hidden_dims[0])

            # 残差块
            self.res_blocks = nn.ModuleList()
            for i, hidden_dim in enumerate(hidden_dims):
                self.res_blocks.append(nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                ))

            # 输出投影
            self.output_proj = nn.Linear(hidden_dims[-1], output_dim)

        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        self.hidden_dims = hidden_dims

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """
        解码压缩表示

        Args:
            y: (batch, m)

        Returns:
            h_rec: (batch, d_ff)
        """
        if self.architecture == "residual":
            x = self.input_proj(y)
            for res_block in self.res_blocks:
                x = x + res_block(x)
            return self.output_proj(x)
        else:
            return self.decoder(y)


class CompressorDecoder(nn.Module):
    """
    完整的压缩-解码器模块

    h → [Compressor] → y → [Decoder] → h_rec
    """

    def __init__(
        self,
        d_ff: int,
        compression_ratio: float,
        decoder_architecture: str = "mlp",
        decoder_hidden_dims: Optional[list] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_ff = d_ff
        self.compressed_dim = int(d_ff * compression_ratio)
        self.compression_ratio = compression_ratio
        self.decoder_architecture = decoder_architecture
        self.decoder_hidden_dims = decoder_hidden_dims
        self.dropout = dropout

        print(f"Creating CompressorDecoder: {d_ff} → {self.compressed_dim} → {d_ff}")
        print(f"Compression ratio: {compression_ratio:.1%}")

        self.compressor = LearnedCompressor(
            input_dim=d_ff,
            compressed_dim=self.compressed_dim,
        )

        self.decoder = LearnedDecoder(
            input_dim=self.compressed_dim,
            output_dim=d_ff,
            hidden_dims=decoder_hidden_dims,
            architecture=decoder_architecture,
            dropout=dropout,
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            h: 原始激活 (batch, d_ff)

        Returns:
            h_rec: 重建激活 (batch, d_ff)
            y: 压缩表示 (batch, m)
        """
        y = self.compressor(h)
        h_rec = self.decoder(y)
        return h_rec, y

    def compress(self, h: torch.Tensor) -> torch.Tensor:
        """只压缩"""
        return self.compressor(h)

    def decompress(self, y: torch.Tensor) -> torch.Tensor:
        """只解压"""
        return self.decoder(y)


def reconstruction_loss(h: torch.Tensor, h_rec: torch.Tensor) -> torch.Tensor:
    """重建损失 (MSE)"""
    return F.mse_loss(h_rec, h)


def cosine_loss(h: torch.Tensor, h_rec: torch.Tensor) -> torch.Tensor:
    """余弦相似度损失"""
    return 1 - F.cosine_similarity(h, h_rec, dim=-1).mean()


def combined_loss(
    h: torch.Tensor,
    h_rec: torch.Tensor,
    mse_weight: float = 1.0,
    cosine_weight: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """组合损失"""
    mse = reconstruction_loss(h, h_rec)
    cos = cosine_loss(h, h_rec)
    total = mse_weight * mse + cosine_weight * cos

    return total, {
        "mse": mse.item(),
        "cosine": cos.item(),
        "total": total.item(),
    }


def evaluate(
    model: CompressorDecoder,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """评估模型"""
    model.eval()
    total_mse = 0
    total_cosine = 0
    num_batches = 0

    with torch.no_grad():
        for h in dataloader:
            h = h.to(device)
            h_rec, _ = model(h)

            total_mse += F.mse_loss(h_rec, h).item()
            total_cosine += F.cosine_similarity(h, h_rec, dim=-1).mean().item()
            num_batches += 1

    return {
        "mse": total_mse / num_batches,
        "cosine_sim": total_cosine / num_batches,
        "rmse": np.sqrt(total_mse / num_batches),
    }


def train(
    model: CompressorDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    save_dir: Path,
    cosine_weight: float = 0.1,
):
    """训练循环"""
    best_val_mse = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_mse = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for h in pbar:
            h = h.to(device)

            optimizer.zero_grad()

            h_rec, y = model(h)
            loss, loss_dict = combined_loss(h, h_rec, cosine_weight=cosine_weight)

            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss_dict["total"]
            total_mse += loss_dict["mse"]

            pbar.set_postfix({
                "loss": f"{loss_dict['total']:.6f}",
                "mse": f"{loss_dict['mse']:.6f}",
            })

        # 学习率调度
        if scheduler is not None:
            scheduler.step()

        # 验证
        val_metrics = evaluate(model, val_loader, device)

        avg_train_loss = total_loss / len(train_loader)
        avg_train_mse = total_mse / len(train_loader)

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"  Train - Loss: {avg_train_loss:.6f}, MSE: {avg_train_mse:.6f}")
        print(f"  Val   - MSE: {val_metrics['mse']:.6f}, "
              f"RMSE: {val_metrics['rmse']:.6f}, "
              f"Cosine: {val_metrics['cosine_sim']:.4f}")

        # 保存最佳模型
        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            save_path = save_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mse": val_metrics["mse"],
                "compression_ratio": model.compression_ratio,
                "d_ff": model.d_ff,
                "compressed_dim": model.compressed_dim,
                "decoder_architecture": model.decoder_architecture,
                "decoder_hidden_dims": getattr(model.decoder, "hidden_dims", None),
                "dropout": model.dropout,
            }, save_path)
            print(f"  Saved best model (val_mse: {val_metrics['mse']:.6f})")

    return best_val_mse


def parse_args():
    parser = argparse.ArgumentParser(description="Train CS compressor-decoder")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Directory with activation data")
    parser.add_argument("--layer", type=int, default=6,
                       help="Which layer to train on (default: 6)")
    parser.add_argument("--compression_ratio", type=float, default=0.25,
                       help="Compression ratio m/d_ff (default: 0.25)")
    parser.add_argument("--decoder_arch", type=str, default="mlp",
                       choices=["linear", "mlp", "residual"],
                       help="Decoder architecture")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                       help="Weight decay")
    parser.add_argument("--cosine_weight", type=float, default=0.1,
                       help="Weight for cosine similarity loss")
    parser.add_argument("--output_dir", type=str, default="checkpoints/compressor",
                       help="Output directory for checkpoints")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device (auto, cuda, cpu)")
    return parser.parse_args()


def main():
    args = parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 设置设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # 加载数据
    data_path = Path(args.data_dir) / f"layer_{args.layer}_activations.pt"
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        sys.exit(1)

    print(f"Loading data from {data_path}")
    dataset = ActivationDataset(data_path)
    print(f"Dataset size: {len(dataset)}, d_ff: {dataset.d_ff}")

    # 划分训练/验证集
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # 创建模型
    model = CompressorDecoder(
        d_ff=dataset.d_ff,
        compression_ratio=args.compression_ratio,
        decoder_architecture=args.decoder_arch,
        dropout=0.1,
    )
    model = model.to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # 创建优化器和调度器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )

    # 创建输出目录
    save_dir = Path(args.output_dir) / f"layer{args.layer}_cr{args.compression_ratio}"
    save_dir.mkdir(parents=True, exist_ok=True)

    # 训练
    print(f"\nStarting training...")
    print(f"  Compression ratio: {args.compression_ratio}")
    print(f"  Decoder architecture: {args.decoder_arch}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Output: {save_dir}")
    print()

    best_mse = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        save_dir=save_dir,
        cosine_weight=args.cosine_weight,
    )

    print(f"\nTraining complete!")
    print(f"Best validation MSE: {best_mse:.6f}")
    print(f"Best validation RMSE: {np.sqrt(best_mse):.6f}")
    print(f"Model saved to: {save_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()

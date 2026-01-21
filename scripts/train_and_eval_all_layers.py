#!/usr/bin/env python
"""
训练并评估所有32层的CS模型
多进程并行训练，然后逐层评估PPL
"""
import os
import sys
import subprocess
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data/activations_opt6.7b"
OUTPUT_DIR = PROJECT_ROOT / "checkpoints/compressor_opt6.7b"
LOGS_DIR = PROJECT_ROOT / "logs"

LOGS_DIR.mkdir(exist_ok=True)


def train_layer(layer: int, cr: float = 0.05, epochs: int = 30):
    """训练单层CS模型"""
    ckpt_path = OUTPUT_DIR / f"layer{layer}_cr{cr}" / "best_model.pt"
    if ckpt_path.exists():
        print(f"Layer {layer} already trained, skipping...")
        return layer, True, "already_exists"
    
    log_file = LOGS_DIR / f"train_layer_{layer}.log"
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts/train_compressor.py"),
        "--data_dir", str(DATA_DIR),
        "--layer", str(layer),
        "--compression_ratio", str(cr),
        "--decoder_arch", "linear",
        "--epochs", str(epochs),
        "--batch_size", "512",
        "--lr", "1e-3",
        "--output_dir", str(OUTPUT_DIR),
        "--device", "cuda",
    ]
    
    with open(log_file, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    
    success = result.returncode == 0 and ckpt_path.exists()
    return layer, success, str(log_file)


def get_training_status():
    """获取所有层的训练状态"""
    status = {}
    for layer in range(32):
        ckpt_path = OUTPUT_DIR / f"layer{layer}_cr0.05" / "best_model.pt"
        status[layer] = ckpt_path.exists()
    return status


def load_checkpoint_info(layer: int):
    """加载checkpoint信息"""
    ckpt_path = OUTPUT_DIR / f"layer{layer}_cr0.05" / "best_model.pt"
    if not ckpt_path.exists():
        return None
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    return {
        "layer": layer,
        "d_ff": ckpt.get("d_ff"),
        "compressed_dim": ckpt.get("compressed_dim"),
        "compression_ratio": ckpt.get("compression_ratio"),
        "decoder_architecture": ckpt.get("decoder_architecture"),
        "dropout": ckpt.get("dropout"),
        "epoch": ckpt.get("epoch"),
        "val_mse": ckpt.get("val_mse"),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train missing layers")
    parser.add_argument("--status", action="store_true", help="Show training status")
    parser.add_argument("--max_workers", type=int, default=4, help="Max parallel workers")
    args = parser.parse_args()
    
    if args.status:
        print("\n" + "="*60)
        print("训练状态")
        print("="*60)
        status = get_training_status()
        trained = [l for l, s in status.items() if s]
        missing = [l for l, s in status.items() if not s]
        print(f"已训练: {len(trained)} 层 - {trained}")
        print(f"未训练: {len(missing)} 层 - {missing}")
        
        if trained:
            print("\n" + "="*60)
            print("已训练层详情")
            print("="*60)
            print(f"{'Layer':>5} | {'d_ff':>6} | {'m':>5} | {'CR':>5} | {'Decoder':>8} | {'Epoch':>5} | {'val_mse':>10}")
            print("-"*60)
            for layer in sorted(trained):
                info = load_checkpoint_info(layer)
                if info:
                    print(f"{info['layer']:>5} | {info['d_ff']:>6} | {info['compressed_dim']:>5} | {info['compression_ratio']:>5.2f} | {info['decoder_architecture']:>8} | {info['epoch']:>5} | {info['val_mse']:>10.6f}")
        return
    
    if args.train:
        status = get_training_status()
        missing = [l for l, s in status.items() if not s]
        
        if not missing:
            print("所有层已训练完成!")
            return
        
        print(f"\n需要训练 {len(missing)} 层: {missing}")
        print(f"使用 {args.max_workers} 个并行进程")
        
        with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(train_layer, layer): layer for layer in missing}
            
            for future in as_completed(futures):
                layer, success, msg = future.result()
                status_str = "✓" if success else "✗"
                print(f"Layer {layer}: {status_str} ({msg})")
        
        print("\n训练完成!")
        return
    
    # 默认显示状态
    parser.print_help()


if __name__ == "__main__":
    main()

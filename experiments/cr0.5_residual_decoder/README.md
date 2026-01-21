# OPT-6.7B CR=0.5 Residual解码器实验

## 实验目标

对比 **Residual解码器** 与 **Linear解码器** 在CR=0.5压缩下的效果差异，验证更强的解码器架构能否降低重建误差。

## 实验背景

在之前的Linear解码器实验中，我们发现：
- 单层压缩效果良好（PPL从10.86升至10.88）
- 多层压缩时误差累积严重（32层压缩PPL崩溃至>1000）

本实验尝试使用更强的Residual解码器来缓解误差累积问题。

## 实验配置

### Residual解码器结构

```
y (8192) → [input_proj] → x (16384) → [ResBlock] → [ResBlock] → [output_proj] → h_rec (16384)
                              ↓           ↑           ↓           ↑
                              └───────────┘           └───────────┘
                               残差连接                 残差连接

ResBlock:
x → LayerNorm → Linear → GELU → Linear → (+x) → output
```

### 参数量对比

| 解码器 | 参数量 |
|--------|--------|
| Linear | ~134M |
| Residual | ~670M |

## 实验过程

### 第一轮：lr=1e-3, epochs=30

使用与Linear相同的训练配置：

```bash
python scripts/train_compressor.py \
    --data_dir data/activations_opt6.7b \
    --layer $layer \
    --compression_ratio 0.5 \
    --decoder_arch residual \
    --epochs 30 \
    --batch_size 512 \
    --lr 1e-3 \
    --output_dir checkpoints/compressor_opt6.7b_cr0.5_residual \
    --device cuda
```

**结果：MSE比Linear更差**

| Layer | Residual v1 MSE | Linear MSE | 对比 |
|-------|-----------------|------------|------|
| 2 | 0.000447 | 0.000054 | -721.9% |
| 9 | 0.000727 | 0.000440 | -65.3% |
| 16 | 0.002794 | 0.002408 | -16.0% |

**问题分析**：
1. Residual网络参数量大（670M），lr=1e-3过高导致训练不稳定
2. 训练过程中MSE波动剧烈（从7.39跳到122再降下来）
3. 30个epoch不足以让大模型收敛

### 第二轮：lr=1e-4, epochs=50

降低学习率，增加训练轮数：

```bash
python scripts/train_compressor.py \
    --data_dir data/activations_opt6.7b \
    --layer $layer \
    --compression_ratio 0.5 \
    --decoder_arch residual \
    --epochs 50 \
    --batch_size 512 \
    --lr 1e-4 \
    --output_dir checkpoints/compressor_opt6.7b_cr0.5_residual_v2 \
    --device cuda
```

**结果：深层MSE优于Linear**

| Layer | Residual v2 MSE | Linear MSE | 对比 |
|-------|-----------------|------------|------|
| 2 | 0.000150 | 0.000054 | -177.8% (Linear更好) |
| 9 | 0.000335 | 0.000440 | **+23.9%** (Residual更好) |
| 16 | 0.002164 | 0.002408 | **+10.1%** (Residual更好) |
| 28 | 0.013630 | 0.015973 | **+14.7%** (Residual更好) |

## 实验结论

### 1. 学习率对Residual网络至关重要

| 配置 | Layer 2 MSE | 效果 |
|------|-------------|------|
| lr=1e-3, epochs=30 | 0.000447 | 差 |
| lr=1e-4, epochs=50 | 0.000150 | 好 |

### 2. Residual在深层表现更好

- **浅层(Layer 2)**：Linear更好（0.000054 vs 0.000150）
- **深层(Layer 9/16/28)**：Residual更好（平均改善16%）

### 3. 可能的解释

- 浅层激活分布简单，线性映射足够
- 深层激活分布复杂，非线性解码器能更好地建模

## Checkpoints位置

```
# 第一轮 (lr=1e-3)
checkpoints/compressor_opt6.7b_cr0.5_residual/layer{0-31}_cr0.5/best_model.pt

# 第二轮 (lr=1e-4) - 推荐使用
checkpoints/compressor_opt6.7b_cr0.5_residual_v2/layer{2,9,16,28}_cr0.5/best_model.pt
```

## 文件结构

```
experiments/cr0.5_residual_decoder/
├── README.md                    # 本文件
├── configs/
│   └── train_config.yaml        # 训练配置
├── results/
│   ├── train_layer2.log         # Layer 2训练日志
│   ├── train_v2.log             # v2训练日志
│   └── train_sequential.log     # 串行训练日志
└── scripts/
    └── train_all_layers.sh      # 训练脚本
```

## 下一步

- [ ] 评估Residual v2的PPL效果
- [ ] 测试多层压缩是否能缓解误差累积
- [ ] 考虑混合策略：浅层用Linear，深层用Residual

## 实验状态

- [x] 第一轮训练 (lr=1e-3) - 效果不佳
- [x] 第二轮训练 (lr=1e-4) - 深层效果优于Linear
- [ ] PPL评估
- [ ] 多层压缩测试

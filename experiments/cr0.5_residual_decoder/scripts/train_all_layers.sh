#!/bin/bash
# CR=0.5 Residual解码器 - 训练所有32层
# 使用方法: bash experiments/cr0.5_residual_decoder/scripts/train_all_layers.sh

set -e

DATA_DIR="data/activations_opt6.7b"
OUTPUT_DIR="checkpoints/compressor_opt6.7b_cr0.5_residual"
CR=0.5
DECODER_ARCH="residual"
EPOCHS=30
BATCH_SIZE=512
LR=1e-3

echo "=========================================="
echo "CR=0.5 Residual解码器训练"
echo "=========================================="
echo "数据目录: $DATA_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "压缩比: $CR"
echo "解码器: $DECODER_ARCH"
echo "=========================================="

mkdir -p $OUTPUT_DIR

for layer in {0..31}; do
    echo ""
    echo ">>> 训练 Layer $layer / 31"
    echo ""
    
    python scripts/train_compressor.py \
        --data_dir $DATA_DIR \
        --layer $layer \
        --compression_ratio $CR \
        --decoder_arch $DECODER_ARCH \
        --epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --lr $LR \
        --output_dir $OUTPUT_DIR \
        --device cuda
    
    echo ">>> Layer $layer 完成"
done

echo ""
echo "=========================================="
echo "所有层训练完成!"
echo "=========================================="

# 统计训练结果
echo "检查训练结果..."
find $OUTPUT_DIR -name "best_model.pt" | wc -l

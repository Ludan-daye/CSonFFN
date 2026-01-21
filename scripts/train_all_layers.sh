#!/bin/bash
# 多线程训练所有32层的CS模型
# 每个GPU可以同时训练多个层（因为训练只需要CPU和少量GPU内存）

DATA_DIR="data/activations_opt6.7b"
OUTPUT_DIR="checkpoints/compressor_opt6.7b"
CR=0.05
EPOCHS=30

# 已训练的层: 0, 8, 16, 24, 31
# 需要训练的层: 1,2,3,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21,22,23,25,26,27,28,29,30

# 并行训练，每次4个进程
train_layer() {
    layer=$1
    echo "Training layer $layer..."
    python scripts/train_compressor.py \
        --data_dir $DATA_DIR \
        --layer $layer \
        --compression_ratio $CR \
        --decoder_architecture linear \
        --epochs $EPOCHS \
        --batch_size 512 \
        --lr 1e-3 \
        --output_dir $OUTPUT_DIR \
        --device cuda \
        > logs/train_layer_${layer}.log 2>&1
    echo "Layer $layer done!"
}

export -f train_layer
export DATA_DIR OUTPUT_DIR CR EPOCHS

mkdir -p logs

# 使用 GNU parallel 或 xargs 并行执行
# 需要训练的层
LAYERS_TO_TRAIN="1 2 3 4 5 6 7 9 10 11 12 13 14 15 17 18 19 20 21 22 23 25 26 27 28 29 30"

echo "Starting parallel training for layers: $LAYERS_TO_TRAIN"
echo "$LAYERS_TO_TRAIN" | tr ' ' '\n' | xargs -P 4 -I {} bash -c 'train_layer {}'

echo "All layers trained!"

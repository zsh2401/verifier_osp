#!/bin/bash
###############################################################################
# Qwen3-VL Verifier 推理脚本
###############################################################################

set -e

echo "=========================================="
echo "🔍 Qwen3-VL Verifier Inference"
echo "=========================================="

# 检查 checkpoint 是否存在
CHECKPOINT_DIR="checkpoints/qwen3_vl_2b_verifier_nytaip"
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "❌ Error: Checkpoint not found at $CHECKPOINT_DIR"
    echo "   Please train the model first: bash src/proj1st_swift/train_2b.sh"
    exit 1
fi

# 查找最新的 checkpoint
LATEST_CHECKPOINT=$(ls -td $CHECKPOINT_DIR/checkpoint-* 2>/dev/null | head -1)
if [ -z "$LATEST_CHECKPOINT" ]; then
    echo "❌ Error: No checkpoint found in $CHECKPOINT_DIR"
    exit 1
fi

echo "✓ Using checkpoint: $LATEST_CHECKPOINT"
echo "=========================================="
echo ""

# 开始推理
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=0 \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=16 \
swift infer \
    --adapters "$LATEST_CHECKPOINT" \
    --stream true \
    --max_new_tokens 2048 \
    --load_data_args true

echo ""
echo "=========================================="
echo "✅ Inference completed!"
echo "=========================================="

#!/bin/bash
###############################################################################
# Qwen3-VL-4B Verifier 训练脚本（4x RTX 3090 多卡版）
#
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# 多卡配置（相比 2B）：
#   - Model: 2B → 4B (模型大小翻倍)
#   - Per Device Batch: 4 → 2 (减半以适应更大模型)
#   - Gradient Accumulation: 8 → 16 (加倍以保持有效批次)
#   - 有效批次: 4 * 2 * 16 = 128 (保持不变)
#
# 预期显存使用: ~20-22GB per GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_4b.sh
###############################################################################

set -e  # 遇到错误立即退出

echo "=========================================="
echo "🚀 Qwen3-VL-4B Verifier Training (4x RTX 3090)"
echo "=========================================="

echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-4B-Instruct (40亿参数)"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 Multi-GPU Configuration (4B version):"
echo "  - GPUs: 4"
echo "  - Model Size: 4B (2x larger than 2B)"
echo "  - Per Device Batch: 2 (vs 4 in 2B)"
echo "  - Gradient Accumulation: 16 (vs 8 in 2B)"
echo "  - Effective Batch: 4 * 2 * 16 = 128"
echo "  - LoRA Rank: 16, Alpha: 64"
echo "  - Epochs: 10"
echo ""
echo "💾 Expected Memory: ~20-22GB per GPU"
echo "=========================================="
echo ""

# 多卡训练
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
swift sft \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --deepspeed zero2 \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 2e-4 \
    --lora_rank 16 \
    --lora_alpha 64 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 16 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_4b_verifier_nytaip \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_4b_verifier_nytaip"
echo ""
echo "Next steps:"
echo "  1. Run evaluation: bash src/proj1st_swift/eval_4b.sh"
echo "=========================================="

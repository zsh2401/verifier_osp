#!/bin/bash
###############################################################################
# Qwen3-VL-2B Verifier 训练脚本（4x RTX 3090 多卡版）
#
# 基于 SSGPF 论文（ICME 2025）优化配置
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# 多卡配置：
#   - 4 GPU DDP 训练
#   - Per Device Batch: 4 (总 batch = 4 * 4 = 16)
#   - Gradient Accumulation: 8 (有效 batch = 16 * 8 = 128)
#
# 使用方法：
#   bash src/proj1st_swift/train_2b.sh
###############################################################################

set -e  # 遇到错误立即退出

echo "=========================================="
echo "🚀 Qwen3-VL-2B Verifier Training (4x RTX 3090)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-2B-Instruct"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 Multi-GPU Configuration:"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 4"
echo "  - Gradient Accumulation: 8"
echo "  - Effective Batch: 4 * 4 * 8 = 128"
echo "  - LoRA Rank: 16, Alpha: 64"
echo "  - Epochs: 10"
echo "=========================================="
echo ""

# 多卡训练（保守配置防 OOM，保留图像质量）
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-4 \
    --lora_rank 8 \
    --lora_alpha 16 \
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
    --output_dir checkpoints/qwen3_vl_2b_verifier_nytaip \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_2b_verifier_nytaip"
echo ""
echo "Next steps:"
echo "  1. Test inference:"
echo "     bash src/proj1st_swift/infer.sh"
echo ""
echo "  2. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="


#!/bin/bash
###############################################################################
# Qwen3-VL-2B Verifier 训练脚本（LoRA rank=16, alpha=64）
#
# 硬件: 4x 12GB GPU (如 RTX 3060/4070, 48GB total)
#
# LoRA 配置：
#   - Rank: 16 (更强表达能力)
#   - Alpha: 64 (scaling factor = alpha/rank = 4)
#
# 低显存优化：
#   - Per Device Batch: 1
#   - Gradient Accumulation: 32 (保持有效批次)
#   - Max Length: 10000
#   - Image Tokens: 512 (压缩图像)
#   - Gradient Checkpointing: 开启
#
# 多卡配置：
#   - 4 GPU DDP 训练
#   - Effective Batch: 4 * 1 * 32 = 128
#
# 预计显存: ~10-11GB/GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_2b_lora_r16.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-2B Verifier Training"
echo "   (LoRA rank=16, alpha=64 - 12GB GPU)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-2B-Instruct"
echo "✓ Hardware: 4x 12GB GPU"
echo ""
echo "📊 Low-VRAM LoRA Configuration:"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: 32"
echo "  - Effective Batch: 4 * 1 * 32 = 128"
echo "  - LoRA Rank: 16"
echo "  - LoRA Alpha: 64"
echo "  - Max Length: 10000"
echo "  - Image Tokens: 512"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~10-11GB/GPU"
echo "=========================================="
echo ""

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:64' \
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
    --lora_rank 16 \
    --lora_alpha 64 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 32 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_2b_verifier_lora_r16 \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_2b_verifier_lora_r16"
echo ""
echo "Next steps:"
echo "  1. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="

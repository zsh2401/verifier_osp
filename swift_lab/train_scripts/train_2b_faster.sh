#!/bin/bash
###############################################################################
# Qwen3-VL-2B Verifier 训练脚本（单卡安全版 - QLoRA 4-bit）
#
# 硬件: 1x NVIDIA RTX 3080 Ti (12GB)
#
# 🛡️ 最安全配置：
#   - 单卡训练，无 DDP/NCCL 问题
#   - 无 DataLoader worker，无共享内存问题
#   - QLoRA 4-bit 量化，省显存
#   - 保守的 max_length
#
# 配置：
#   - Per Device Batch: 1
#   - Gradient Accumulation: 64
#   - Effective Batch: 1 * 1 * 64 = 64
#
# 预计显存: ~8-10GB
#
# 使用方法：
#   bash src/proj1st_swift/train_2b_faster.sh
###############################################################################

set -e

echo "=========================================="
echo "🛡️ Qwen3-VL-2B Verifier Training (单卡安全版)"
echo "=========================================="


echo "✓ Model: Qwen3-VL-2B-Instruct (4-bit QLoRA)"
echo "✓ Hardware: 1x RTX 3080 Ti (12GB) - 单卡模式"
echo ""
echo "🛡️ 安全配置:"
echo "  - 单卡训练 (无 DDP)"
echo "  - num_workers=0 (无共享内存)"
echo "  - QLoRA 4-bit 量化"
echo "  - max_length=4096"
echo ""
echo "📊 训练参数:"
echo "  - Batch: 1"
echo "  - Gradient Accumulation: 64"
echo "  - Effective Batch: 64"
echo "  - LoRA Rank: 8, Alpha: 16"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~8-10GB"
echo "=========================================="
echo ""

# 单卡训练 - 最安全
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128' \
swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --quant_bits 4 \
    --bnb_4bit_compute_dtype bfloat16 \
    --bnb_4bit_quant_type nf4 \
    --bnb_4bit_use_double_quant true \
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
    --gradient_accumulation_steps 64 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_2b_verifier_faster_qlora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 0

echo ""
echo "✅ Done! Model: checkpoints/qwen3_vl_2b_verifier_faster_qlora"

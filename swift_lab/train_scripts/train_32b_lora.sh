#!/bin/bash
###############################################################################
# Qwen3-VL-32B-Instruct Verifier 训练脚本（自动适配 GPU）
#
# 🔄 自动检测并使用所有可用 GPU
#   - DeepSpeed ZeRO-2 分布式训练
#
# 使用方法：
#   bash src/proj1st_swift/train_32b_lora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-32B-Instruct Verifier Training"
echo "=========================================="


# 自动检测 GPU 数量
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "✓ Detected GPUs: $GPU_COUNT"
echo "✓ Model: Qwen3-VL-32B-Instruct (LoRA)"

# 计算 gradient_accumulation_steps，保持 effective batch ~32
GRAD_ACCUM=$((32 / GPU_COUNT))
if [ "$GRAD_ACCUM" -lt 1 ]; then
    GRAD_ACCUM=1
fi
EFFECTIVE_BATCH=$((GPU_COUNT * 1 * GRAD_ACCUM))

echo ""
echo "📊 Configuration:"
echo "  - GPUs: $GPU_COUNT"
echo "  - DeepSpeed: ZeRO-2"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: $GRAD_ACCUM"
echo "  - Effective Batch: $EFFECTIVE_BATCH"
echo "  - LoRA Rank: 32, Alpha: 64"
echo "  - freeze_vit: true"
echo "  - freeze_aligner: false (训练图文对齐)"
echo "=========================================="
echo ""

# DeepSpeed 多卡训练 - 必须设置 NPROC_PER_NODE
NPROC_PER_NODE=$GPU_COUNT \
swift sft \
    --model Qwen/Qwen3-VL-32B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --deepspeed zero2 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_32b_instruct_verifier_lora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_32b_instruct_verifier_lora"
echo "=========================================="

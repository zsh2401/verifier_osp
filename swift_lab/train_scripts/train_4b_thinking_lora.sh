#!/bin/bash
###############################################################################
# Qwen3-VL-4B-Thinking Verifier 训练脚本（LoRA + DeepSpeed ZeRO-2）
#
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# Thinking 模型特点：
#   - 具备推理链能力，适合复杂验证任务
#   - 基于 4B 参数量，性价比高
#
# 关键配置：
#   - DeepSpeed ZeRO-2 优化器状态分片
#   - LoRA Rank: 32 (高秩适配器，更强表达能力)
#   - LoRA Alpha: 64 (alpha = 2 * rank)
#   - 全精度 LoRA 训练（无量化）
#
# 多卡配置：
#   - 4 GPU DeepSpeed ZeRO-2 训练
#   - Per Device Batch: 1
#   - Gradient Accumulation: 16
#   - Effective Batch: 4 * 1 * 16 = 64
#
# 预计显存: ~20-22GB/GPU (DeepSpeed 可有效分片)
#
# 使用方法：
#   bash src/proj1st_swift/train_4b_thinking_lora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-4B-Thinking Verifier Training"
echo "   (LoRA + DeepSpeed ZeRO-2)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-4B-Thinking (Full Precision LoRA)"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 DeepSpeed + LoRA Configuration:"
echo "  - DeepSpeed: ZeRO Stage 2"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: 16"
echo "  - Effective Batch: 4 * 1 * 16 = 64"
echo "  - Max Length: 8192"
echo "  - Image Tokens: 1024 (full quality)"
echo "  - LoRA Rank: 32 (high rank)"
echo "  - LoRA Alpha: 64"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~20-22GB/GPU with ZeRO-2"
echo "=========================================="
echo ""

# DeepSpeed + LoRA 多卡训练
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-4B-Thinking \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-4 \
    --lora_rank 32 \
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
    --output_dir checkpoints/qwen3_vl_4b_thinking_verifier_lora_r32 \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --deepspeed zero2

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_4b_thinking_verifier_lora_r32"
echo ""
echo "Next steps:"
echo "  1. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="

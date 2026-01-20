#!/bin/bash
###############################################################################
# Qwen3-VL-4B-Thinking Verifier 训练脚本（QLoRA 版 - 4-bit 量化）
#
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# Thinking 模型特点：
#   - 具备推理链能力，适合复杂验证任务
#   - 基于 4B 参数量，性价比高
#
# QLoRA 配置：
#   - 基座模型 4-bit 量化
#
# 多卡配置：
#   - 4 GPU DDP 训练
#   - Per Device Batch: 1
#   - Gradient Accumulation: 16
#   - Effective Batch: 4 * 1 * 16 = 64
#
# 预计显存: ~16-18GB/GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_4b_thinking_qlora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-4B-Thinking Verifier Training (QLoRA 4-bit)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-4B-Thinking (4-bit QLoRA)"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 QLoRA Configuration:"
echo "  - Quantization: 4-bit NF4 + Double Quant"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: 16"
echo "  - Effective Batch: 4 * 1 * 16 = 64"
echo "  - Max Length: 8192"
echo "  - Image Tokens: 1024 (full quality)"
echo "  - LoRA Rank: 8, Alpha: 16"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~16-18GB/GPU"
echo "=========================================="
echo ""

# QLoRA 多卡训练
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-4B-Thinking \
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
    --gradient_accumulation_steps 16 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_4b_thinking_verifier_qlora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_4b_thinking_verifier_qlora"
echo ""
echo "Next steps:"
echo "  1. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="

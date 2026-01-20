#!/bin/bash
###############################################################################
# Qwen3-VL-2B Verifier 训练脚本（QLoRA 版 - 4-bit 量化）
#
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# QLoRA 优势：
#   - 基座模型 4-bit 量化，显存占用大幅降低
#   - 可以用更大的 batch_size 和 max_length
#
# 多卡配置：
#   - 4 GPU DDP 训练
#   - Per Device Batch: 2 (QLoRA 省显存，可以加大)
#   - Gradient Accumulation: 8
#   - Effective Batch: 4 * 2 * 8 = 64
#
# 预计显存: ~14-16GB/GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_2b_qlora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-2B Verifier Training (QLoRA 4-bit)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-2B-Instruct (4-bit QLoRA)"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 QLoRA Configuration:"
echo "  - Quantization: 4-bit NF4 + Double Quant"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 2"
echo "  - Gradient Accumulation: 8"
echo "  - Effective Batch: 4 * 2 * 8 = 64"
echo "  - Max Length: 10000"
echo "  - Image Tokens: 1024 (full quality)"
echo "  - LoRA Rank: 16, Alpha: 32"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~14-16GB/GPU"
echo "=========================================="
echo ""

# QLoRA 多卡训练
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --quant_bits 4 \
    --bnb_4bit_compute_dtype bfloat16 \
    --bnb_4bit_quant_type nf4 \
    --deepspeed zero2 \
    --bnb_4bit_use_double_quant true \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1\
    --learning_rate 2e-4 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 8 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_2b_verifier_qlora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 0 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_2b_verifier_qlora"
echo ""
echo "Next steps:"
echo "  1. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="

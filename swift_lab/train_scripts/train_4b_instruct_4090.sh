#!/bin/bash
###############################################################################
# Qwen3-VL-4B-Instruct Verifier 训练脚本（RTX 4090 48GB 单卡版）
#
# 硬件: 1x NVIDIA RTX 4090 (48GB)
#
# 大显存配置：
#   - LoRA Rank: 32, Alpha: 64
#   - Per Device Batch: 4
#   - Max Length: 16384
#   - Image Tokens: 1024 (全质量)
#   - Gradient Checkpointing: 开启
#
# 单卡配置：
#   - Gradient Accumulation: 8
#   - Effective Batch: 1 * 4 * 8 = 32
#
# 预计显存: ~38-42GB
#
# 使用方法：
#   bash src/proj1st_swift/train_4b_instruct_4090.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-4B-Instruct Verifier Training"
echo "   (RTX 4090 48GB - Single GPU)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-4B-Instruct"
echo "✓ Hardware: 1x RTX 4090 (48GB)"
echo ""
echo "📊 High-VRAM Configuration:"
echo "  - GPU: 1x RTX 4090"
echo "  - Per Device Batch: 4"
echo "  - Gradient Accumulation: 8"
echo "  - Effective Batch: 32"
echo "  - LoRA Rank: 32, Alpha: 64"
echo "  - Max Length: 16384"
echo "  - Image Tokens: 1024"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~38-42GB"
echo "=========================================="
echo ""

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
swift sft \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 2e-4 \
    --lora_rank 32 \
    --lora_alpha 64 \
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
    --output_dir checkpoints/qwen3_vl_4b_instruct_verifier_4090 \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_4b_instruct_verifier_4090"
echo "=========================================="

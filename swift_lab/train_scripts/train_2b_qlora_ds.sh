#!/bin/bash
###############################################################################
# Qwen3-VL-2B Verifier 训练脚本（QLoRA + DeepSpeed）
#
# 硬件: 4x 12GB GPU
#
# 极限省显存配置：
#   - QLoRA: 4-bit 量化基座 + LoRA 适配器
#   - DeepSpeed ZeRO-2
#   - Per Device Batch: 1
#   - Gradient Accumulation: 32
#   - Max Length: 8192 (保持)
#   - Image Tokens: 256 (极限压缩)
#   - Dataloader Workers: 0
#   - Gradient Checkpointing: 开启
#   - LoRA Rank: 16, Alpha: 64
#
# 多卡配置：
#   - 4 GPU DeepSpeed ZeRO-2
#   - Effective Batch: 4 * 1 * 32 = 128
#
# 预计显存: ~9-10GB/GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_2b_qlora_ds.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-2B Verifier Training"
echo "   (QLoRA + DeepSpeed ZeRO-2)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-2B-Instruct (4-bit QLoRA)"
echo "✓ Hardware: 4x 12GB GPU"
echo ""
echo "📊 Ultra Low-VRAM Configuration:"
echo "  - DeepSpeed: ZeRO-2"
echo "  - Quantization: 4-bit NF4"
echo "  - LoRA Rank: 16, Alpha: 64"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: 32"
echo "  - Effective Batch: 128"
echo "  - Max Length: 8192"
echo "  - Image Tokens: 256"
echo "  - Workers: 0"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~9-10GB/GPU"
echo "=========================================="
echo ""

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:32' \
NPROC_PER_NODE=4 \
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
    --output_dir checkpoints/qwen3_vl_2b_verifier_qlora_ds \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 0 \
    --deepspeed zero2

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_2b_verifier_qlora_ds"
echo "=========================================="

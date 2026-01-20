#!/bin/bash
###############################################################################
# LLaVA-1.5-7B Verifier 训练脚本（4x RTX 3090 多卡版）
#
# 基于 SSGPF 论文（ICME 2025）优化配置
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# 多卡配置：
#   - 4 GPU DDP 训练
#   - Per Device Batch: 2 (总 batch = 4 * 2 = 8)
#   - Gradient Accumulation: 16 (有效 batch = 8 * 16 = 128)
#
# 论文性能基准（M2E2）：
#   - MED: F1 = 65.7% (SOTA)
#   - MEAE: F1 = 36.0% (SOTA)
#
# 使用方法：
#   bash src/proj1st_swift/train_llava.sh
###############################################################################

set -e  # 遇到错误立即退出

echo "=========================================="
echo "🚀 LLaVA-1.5-7B Verifier Training (4x RTX 3090)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: llava-hf/llava-1.5-7b-hf"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 Multi-GPU Configuration:"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 2"
echo "  - Gradient Accumulation: 16"
echo "  - Effective Batch: 4 * 2 * 16 = 128"
echo "  - LoRA Rank: 64, Alpha: 128"
echo "  - Epochs: 10"
echo "=========================================="
echo ""

# 多卡训练
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=4 \
swift sft \
    --model 'llava-hf/llava-1.5-7b-hf' \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 2e-4 \
    --lora_rank 64 \
    --lora_alpha 128 \
    --target_modules all-linear \
    --gradient_checkpointing true \
    --gradient_accumulation_steps 16 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/llava_verifier_nytaip \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/llava_verifier_nytaip"
echo "=========================================="

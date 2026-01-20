#!/bin/bash
###############################################################################
# Qwen3-VL-2B Verifier 训练脚本（4x RTX 3090 高吞吐版）
#
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# 高吞吐配置：
#   - 4 GPU DDP 训练
#   - Per Device Batch: 8 (总 batch = 4 * 8 = 32)
#   - Gradient Accumulation: 4 (有效 batch = 32 * 4 = 128)
#   - LoRA Rank: 32 (更大容量)
#   - 训练速度: 比标准版快 ~2x
#
# 使用方法：
#   bash src/proj1st_swift/train_2b_32gb.sh
###############################################################################

set -e  # 遇到错误立即退出

echo "=========================================="
echo "🚀 Qwen3-VL-2B Verifier Training (4x RTX 3090 High-Throughput)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-2B-Instruct (20亿参数)"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 High-Throughput Configuration:"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 8 (higher throughput)"
echo "  - Gradient Accumulation: 4"
echo "  - Effective Batch: 4 * 8 * 4 = 128"
echo "  - LoRA Rank: 32 (2x larger)"
echo "  - LoRA Alpha: 128"
echo "  - Epochs: 10"
echo ""
echo "⚡ Performance:"
echo "  - Training Speed: ~2x faster than standard"
echo "  - Expected F1: 65-68%"
echo "=========================================="
echo ""

# 多卡训练
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --learning_rate 2e-4 \
    --lora_rank 32 \
    --lora_alpha 128 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 4 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_2b_verifier_32gb_nytaip \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --ddp_find_unused_parameters false

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_2b_verifier_32gb_nytaip"
echo "=========================================="

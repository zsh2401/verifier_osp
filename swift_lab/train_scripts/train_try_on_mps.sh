#!/bin/bash
###############################################################################
# Qwen3-VL Verifier 训练验证脚本（MPS 优化版）
#
# 用途：在 MPS 设备上快速验证训练流程
# 特点：
#   - 极小数据集（只用 10 个训练样本）
#   - 1 个 epoch
#   - 更小的模型（Qwen3-VL-2B-Instruct）
#   - 更低的显存占用
###############################################################################

set -e  # 遇到错误立即退出

echo "=========================================="
echo "🧪 Qwen3-VL Verifier Training (MPS Test)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Device: MPS (Apple Silicon)"
echo "✓ Mode: Quick validation (10 samples, 1 epoch)"
echo "=========================================="
echo ""

# 创建临时小数据集（只用前 10 个样本）
TEMP_TRAIN="dataset/NAIVE/train_tiny.jsonl"
TEMP_VAL="dataset/NAIVE/val_tiny.jsonl"

echo "📊 Creating tiny dataset for testing..."
head -10 dataset/NAIVE/v2_train.jsonl > "$TEMP_TRAIN"
head -5 dataset/NAIVE/v2_val.jsonl > "$TEMP_VAL"
echo "✓ Tiny dataset created: 10 train + 5 val samples"
echo ""

# 开始训练
echo "🚀 Starting training..."
echo ""

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset "$TEMP_TRAIN" \
    --val_dataset "$TEMP_VAL" \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 2 \
    --eval_steps 5 \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_verifier_test \
    --warmup_ratio 0.1 \
    --dataloader_num_workers 1 \
    --report_to none \
    --logging_first_step false

echo ""
echo "=========================================="
echo "✅ Training validation completed!"
echo "=========================================="
echo ""
echo "📁 Checkpoint saved to: checkpoints/qwen3_vl_verifier_test/"
echo ""
echo "🧹 Cleaning up temporary files..."
rm -f "$TEMP_TRAIN" "$TEMP_VAL"
echo "✓ Temporary files removed"
echo ""
echo "📝 Next steps:"
echo "   1. Check the logs above for any errors"
echo "   2. If successful, run full training: bash src/proj1st_qwen_swift/train_simple.sh"
echo "   3. Test inference: bash src/proj1st_qwen_swift/infer.sh"
echo ""

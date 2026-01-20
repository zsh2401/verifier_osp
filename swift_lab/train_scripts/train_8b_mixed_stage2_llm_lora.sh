#!/bin/bash
###############################################################################
# Qwen3-VL-8B 两阶段训练 - Stage 2: LLM LoRA 微调
#
# 📚 参考: MS-SWIFT 官方最佳实践
# https://swift.readthedocs.io/zh-cn/v3.4/BestPractices/快速训练VL模型.html
#
# 🎯 Stage 2 目标：
#   - 加载 Stage 1 训练好的模型（含 Aligner 权重）
#   - 冻结 ViT
#   - 使用 LoRA 微调 LLM
#   - 继续训练 Aligner
#
# 🔧 配置：
#   - 基于 Stage 1 checkpoint
#   - 学习率: 5e-6 (官方推荐)
#   - LoRA rank: 16
#   - DeepSpeed ZeRO-2
#
# 前置条件：
#   已运行 train_8b_mixed_stage1_aligner.sh
#
# 使用方法：
#   bash src/proj1st_swift/train_8b_mixed_stage2_llm_lora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Stage 2: LLM LoRA Training (8B)"
echo "=========================================="
echo ""
echo "📋 训练策略："
echo "  - ViT: ❄️ 冻结"
echo "  - Aligner: 🔥 继续训练"
echo "  - LLM: 🔥 LoRA 微调"
echo ""

# 查找 Stage 1 的最新 checkpoint
STAGE1_DIR="checkpoints/qwen3_vl_8b_stage1_aligner"
if [ -d "$STAGE1_DIR" ]; then
    # 找到最新的 checkpoint 目录
    STAGE1_CKPT=$(ls -d ${STAGE1_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)
    if [ -n "$STAGE1_CKPT" ]; then
        echo "✓ 使用 Stage 1 checkpoint: $STAGE1_CKPT"
        MODEL_PATH="$STAGE1_CKPT"
    else
        echo "❌ 未找到 Stage 1 checkpoint，请先运行 Stage 1"
        echo "   bash src/proj1st_swift/train_8b_mixed_stage1_aligner.sh"
        exit 1
    fi
else
    echo "❌ 未找到 Stage 1 目录: $STAGE1_DIR"
    echo "   请先运行 Stage 1:"
    echo "   bash src/proj1st_swift/train_8b_mixed_stage1_aligner.sh"
    exit 1
fi

# 自动检测 GPU 数量
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "✓ Detected GPUs: $GPU_COUNT"

# 动态计算 gradient_accumulation_steps
GRAD_ACCUM=$((32 / GPU_COUNT))
if [ "$GRAD_ACCUM" -lt 1 ]; then GRAD_ACCUM=1; fi

echo "✓ Gradient Accumulation: $GRAD_ACCUM"
echo "✓ Effective Batch: $((GPU_COUNT * 2 * GRAD_ACCUM))"
echo "=========================================="
echo ""

# Stage 2: 基于 Stage 1 checkpoint 进行 LLM LoRA 微调
NPROC_PER_NODE=$GPU_COUNT \
MAX_PIXELS=1003520 \
swift sft \
    --model "$MODEL_PATH" \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --deepspeed zero2 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 5e-6 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --attn_impl flash_attn \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --eval_steps 500 \
    --save_steps 500 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_8b_stage2_lora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8

echo ""
echo "=========================================="
echo "✅ Stage 2 完成！"
echo "=========================================="
echo "最终模型保存到: checkpoints/qwen3_vl_8b_stage2_lora"
echo ""
echo "下一步：运行评估"
echo "  bash src/proj1st_swift/eval.sh"
echo "=========================================="

#!/bin/bash
###############################################################################
# Qwen3-VL-8B 两阶段训练 - Stage 1: 仅训练 Aligner
#
# 📚 参考: MS-SWIFT 官方最佳实践
# https://swift.readthedocs.io/zh-cn/v3.4/BestPractices/快速训练VL模型.html
#
# 🎯 Stage 1 目标：
#   - 冻结 ViT 和 LLM
#   - 仅训练 Aligner (Projector) 层
#   - 让 Aligner 适应下游任务的图文对齐需求
#
# 🔧 配置：
#   - 学习率: 5e-6 (官方推荐)
#   - 不使用 LoRA，直接训练 Aligner 全参数
#   - DeepSpeed ZeRO-2
#
# 使用方法：
#   bash src/proj1st_swift/train_8b_mixed_stage1_aligner.sh
#
# 下一步：
#   bash src/proj1st_swift/train_8b_mixed_stage2_llm_lora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Stage 1: Aligner Training (8B)"
echo "=========================================="
echo ""
echo "📋 训练策略："
echo "  - ViT: ❄️ 冻结"
echo "  - Aligner: 🔥 全参数训练"
echo "  - LLM: ❄️ 冻结"
echo ""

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

# Stage 1: 仅训练 Aligner
NPROC_PER_NODE=$GPU_COUNT \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type full \
    --torch_dtype bfloat16 \
    --deepspeed zero3 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-6 \
    --attn_impl flash_attn \
    --freeze_vit true \
    --freeze_llm true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_8b_stage1_aligner \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --dataset_num_proc 4

echo ""
echo "=========================================="
echo "✅ Stage 1 完成！"
echo "=========================================="
echo "Aligner 权重保存到: checkpoints/qwen3_vl_8b_stage1_aligner"
echo ""
echo "下一步运行 Stage 2:"
echo "  bash src/proj1st_swift/train_8b_mixed_stage2_llm_lora.sh"
echo "=========================================="

#!/bin/bash
###############################################################################
# Qwen3-VL-8B Verifier SFT Stage 1 训练脚本
#
# 📂 数据集（由 make_mixed_dataset.py 生成）：
#   - sft_rem_stct.jsonl: 验证任务记忆数据（含 [VERIFY_MODE]）
#   - sft_schema.jsonl: Schema 理解数据（26 个模板变体）
#   - sft_general.jsonl: 通用指令数据（Alpaca-GPT4，防止过拟合）
#
# 使用方法：
#   bash src/proj1st_swift/train_8b_stage1_sft.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-8B Verifier SFT Stage 1"
echo "=========================================="

# 自动检测 GPU 数量
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
GRAD_ACCUM=$((128 / GPU_COUNT))
if [ "$GRAD_ACCUM" -lt 1 ]; then GRAD_ACCUM=1; fi

echo "✓ GPUs: $GPU_COUNT"
echo "✓ Gradient Accumulation: $GRAD_ACCUM"
echo "✓ Effective Batch: $((GPU_COUNT * GRAD_ACCUM))"
echo "=========================================="

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=$GPU_COUNT \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset dataset/NAIVE/v3_sft_rem.jsonl dataset/NAIVE/v3_sft_schema.jsonl dataset/NAIVE/v3_sft_general.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-4 \
    --lora_rank 16 \
    --lora_alpha 64 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_checkpointing true \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --save_steps 200 \
    --save_total_limit 3 \
    --logging_steps 1 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_8b_verifier_stage1_sft \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --dataset_num_proc 4 \
    --ddp_find_unused_parameters false

echo "✅ SFT Stage 1 完成！"
echo "模型保存到: checkpoints/qwen3_vl_8b_verifier_stage1_sft"

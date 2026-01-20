#!/bin/bash
###############################################################################
# Qwen3-VL-8B Verifier GRPO 强化学习训练脚本
#
# 自动适配单卡/多卡环境
#
# 使用方法：
#   bash src/proj1st_swift/train_8b_rl.sh
###############################################################################

set -e

echo "=========================================="
echo "🎮 GRPO Reinforcement Learning (8B)"
echo "=========================================="

# 自动检测 GPU 数量
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "✓ Detected GPUs: $GPU_COUNT"

# 根据 GPU 数量设置参数
if [ $GPU_COUNT -eq 1 ]; then
    echo "✓ 单卡模式"
    DEEPSPEED_ARGS=""
    NPROC_PREFIX=""
    BATCH_SIZE=4
    GRAD_ACCUM=8
    NUM_GEN=4
    NUM_EPOCHS=0.3
else
    echo "✓ 多卡模式 (DeepSpeed ZeRO-2)"
    DEEPSPEED_ARGS="--deepspeed zero2"
    NPROC_PREFIX="NPROC_PER_NODE=$GPU_COUNT"
    BATCH_SIZE=1
    GRAD_ACCUM=$((16 / GPU_COUNT))
    NUM_GEN=4
    NUM_EPOCHS=0.3
fi

echo "  - Batch Size: $BATCH_SIZE"
echo "  - Gradient Accumulation: $GRAD_ACCUM"
echo "  - Num Generations: $NUM_GEN"
echo "  - Epochs: $NUM_EPOCHS"
echo "=========================================="

# GRPO 强化学习训练
if [ $GPU_COUNT -eq 1 ]; then
    # 单卡
    MAX_PIXELS=1003520 \
    swift rlhf \
        --rlhf_type grpo \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --dataset $(pwd)/dataset/NAIVE/v3_rl_train.jsonl \
        --external_plugins src/proj1st_swift/reward_functions.py \
        --reward_funcs verifier_format solution correct \
        --num_generations $NUM_GEN \
        --use_vllm true \
        --enable_prefix_caching true \
        --generation_batch_size $NUM_GEN \
        --torch_dtype bfloat16 \
        --num_train_epochs $NUM_EPOCHS \
        --per_device_train_batch_size $BATCH_SIZE \
        --per_device_eval_batch_size $BATCH_SIZE \
        --learning_rate 1e-6 \
        --attn_impl flash_attn \
        --gradient_checkpointing true \
        --gradient_accumulation_steps $GRAD_ACCUM \
        --eval_steps 100 \
        --save_steps 100 \
        --save_total_limit 2 \
        --logging_steps 1 \
        --max_length 8192 \
        --max_completion_length 2048 \
        --output_dir checkpoints/qwen3_vl_8b_grpo \
        --warmup_ratio 0.05 \
        --log_completions true \
        --dataloader_num_workers 4
else
    # 多卡
    NPROC_PER_NODE=$GPU_COUNT \
    MAX_PIXELS=1003520 \
    swift rlhf \
        --rlhf_type grpo \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --dataset $(pwd)/dataset/NAIVE/v3_rl_train.jsonl \
        --external_plugins src/proj1st_swift/reward_functions.py \
        --reward_funcs verifier_format solution correct \
        --num_generations $NUM_GEN \
        --torch_dtype bfloat16 \
        --deepspeed zero2 \
        --num_train_epochs $NUM_EPOCHS \
        --per_device_train_batch_size $BATCH_SIZE \
        --per_device_eval_batch_size $BATCH_SIZE \
        --learning_rate 1e-6 \
        --attn_impl flash_attn \
        --gradient_checkpointing true \
        --gradient_accumulation_steps $GRAD_ACCUM \
        --eval_steps 100 \
        --save_steps 100 \
        --save_total_limit 2 \
        --logging_steps 1 \
        --max_length 8192 \
        --max_completion_length 2048 \
        --output_dir checkpoints/qwen3_vl_8b_grpo \
        --warmup_ratio 0.05 \
        --log_completions true \
        --dataloader_num_workers 4
fi

echo ""
echo "✅ GRPO 训练完成！"
echo "模型保存到: checkpoints/qwen3_vl_8b_grpo"

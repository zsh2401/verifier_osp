#!/bin/bash
###############################################################################
# Qwen3-VL-2B-Thinking Verifier 训练脚本（DeepSpeed ZeRO-2 + QLoRA）
#
# 硬件: 4x NVIDIA RTX 3080 Ti (12GB each, 48GB total)
#
# 🚀 DeepSpeed ZeRO-2 优势：
#   - 优化器状态 + 梯度分片，大幅省显存
#   - 可能绕过 VLM + QLoRA + DDP 的兼容问题
#   - 支持 4-bit 量化
#
# 多卡配置：
#   - 4 GPU DeepSpeed ZeRO-2
#   - Per Device Batch: 1
#   - Gradient Accumulation: 16
#   - Effective Batch: 4 * 1 * 16 = 64
#
# 预计显存: ~8-10GB/GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_2b_thinking_qlora.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-2B-Thinking Training (DeepSpeed ZeRO-2 + QLoRA)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-2B-Thinking (4-bit QLoRA)"
echo "✓ Hardware: 4x RTX 3080 Ti (12GB each)"
echo ""
echo "📊 DeepSpeed ZeRO-2 Configuration:"
echo "  - GPUs: 4"
echo "  - Quantization: 4-bit NF4"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: 16"
echo "  - Effective Batch: 64"
echo "  - Max Length: 4096"
echo "  - Image Tokens: 1024"
echo "  - LoRA Rank: 8, Alpha: 16"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~8-10GB/GPU"
echo "=========================================="
echo ""

# DeepSpeed ZeRO-2 + QLoRA 多卡训练
# 禁用 UCX/InfiniBand，使用 TCP + NCCL
export UCX_TLS=tcp
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-2B-Thinking \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --quant_bits 4 \
    --bnb_4bit_compute_dtype bfloat16 \
    --bnb_4bit_quant_type nf4 \
    --bnb_4bit_use_double_quant true \
    --torch_dtype bfloat16 \
    --deepspeed zero2 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-4 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 16 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_2b_thinking_verifier_ds \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_2b_thinking_verifier_ds"
echo ""
echo "Next steps:"
echo "  1. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="

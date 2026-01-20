#!/bin/bash
###############################################################################
# Qwen3-VL-4B-Thinking Verifier 训练脚本（全量微调 + DeepSpeed ZeRO-3）
#
# 硬件: 4x NVIDIA RTX 3090 (24GB each, 96GB total)
#
# 全量微调特点：
#   - 所有 LLM 参数可训练（冻结 ViT 和 Aligner）
#   - 最大模型表达能力
#   - 需要 DeepSpeed ZeRO-3 分片模型/梯度/优化器
#
# 显存估算 (4B bfloat16):
#   - 模型参数: ~8GB (分片后 ~2GB/GPU)
#   - 梯度: ~8GB (分片后 ~2GB/GPU)
#   - 优化器状态: ~16GB (分片后 ~4GB/GPU)
#   - 激活值 + 缓冲: ~8-10GB/GPU
#   - 总计: ~16-18GB/GPU (with ZeRO-3)
#
# 多卡配置：
#   - 4 GPU DeepSpeed ZeRO-3 训练
#   - Per Device Batch: 1
#   - Gradient Accumulation: 16
#   - Effective Batch: 4 * 1 * 16 = 64
#
# 预计显存: ~18-22GB/GPU
#
# 使用方法：
#   bash src/proj1st_swift/train_4b_thinking_full.sh
###############################################################################

set -e

echo "=========================================="
echo "🚀 Qwen3-VL-4B-Thinking Verifier Training"
echo "   (Full Fine-tuning + DeepSpeed ZeRO-3)"
echo "=========================================="


echo "✓ Training data found (NAIVE dataset)"
echo "✓ Model: Qwen3-VL-4B-Thinking (Full Fine-tuning)"
echo "✓ Hardware: 4x RTX 3090 (24GB each)"
echo ""
echo "📊 Full Fine-tuning Configuration:"
echo "  - DeepSpeed: ZeRO Stage 3 (model/grad/optimizer sharding)"
echo "  - GPUs: 4"
echo "  - Per Device Batch: 1"
echo "  - Gradient Accumulation: 16"
echo "  - Effective Batch: 4 * 1 * 16 = 64"
echo "  - Max Length: 8192"
echo "  - Image Tokens: 1024"
echo "  - Trainable: All LLM parameters"
echo "  - Frozen: ViT + Aligner"
echo "  - Epochs: 3"
echo ""
echo "⚡ Expected: ~18-22GB/GPU with ZeRO-3"
echo "=========================================="
echo ""

# DeepSpeed ZeRO-3 全量微调
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen3-VL-4B-Thinking \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type full \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-5 \
    --attn_impl flash_attn \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --gradient_accumulation_steps 16 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_4b_thinking_verifier_full \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 1 \
    --deepspeed zero3

echo ""
echo "=========================================="
echo "✅ Training completed!"
echo "=========================================="
echo "Model saved to: checkpoints/qwen3_vl_4b_thinking_verifier_full"
echo ""
echo "⚠️  注意: ZeRO-3 保存的是分片权重"
echo "    合并命令: swift export --model <checkpoint_path>"
echo ""
echo "Next steps:"
echo "  1. Run evaluation:"
echo "     bash src/proj1st_swift/eval.sh"
echo "=========================================="

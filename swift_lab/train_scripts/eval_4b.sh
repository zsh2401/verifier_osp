#!/bin/bash
###############################################################################
# Qwen3-VL-4B Verifier 评估脚本
#
# 两步评估流程:
# 1. 使用 MS-SWIFT 生成预测结果
# 2. 使用共享评估指标计算分数
###############################################################################

set -e

echo "=========================================="
echo "📊 Qwen3-VL-4B Verifier Evaluation"
echo "=========================================="

# 配置参数
CHECKPOINT_DIR="checkpoints/qwen3_vl_4b_verifier_nytaip"
VAL_DATASET="dataset/NAIVE/v2_val.jsonl"
OUTPUT_DIR="results/qwen3_vl_4b_verifier_nytaip"
PREDICTIONS_FILE="$OUTPUT_DIR/predictions.jsonl"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 查找最新的 checkpoint
LATEST_CHECKPOINT=$(ls -td $CHECKPOINT_DIR/checkpoint-* 2>/dev/null | head -1)
if [ -z "$LATEST_CHECKPOINT" ]; then
    echo "❌ Error: No checkpoint found in $CHECKPOINT_DIR"
    exit 1
fi

echo "✓ Using checkpoint: $LATEST_CHECKPOINT"
echo "✓ Validation dataset: $VAL_DATASET"
echo "✓ Output directory: $OUTPUT_DIR"
echo "=========================================="
echo ""

# ============================================================================
# 步骤 1: 使用 MS-SWIFT 生成预测
# ============================================================================
echo "📝 Step 1: Generating predictions with MS-SWIFT..."
echo ""

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=0 \
IMAGE_MAX_TOKEN_NUM=1024 \
swift infer \
    --adapters "$LATEST_CHECKPOINT" \
    --val_dataset "$VAL_DATASET" \
    --stream false \
    --max_new_tokens 256 \
    --temperature 0.3 \
    --top_p 0.9 \
    --load_data_args true \
    > "$PREDICTIONS_FILE"

echo ""
echo "✅ Predictions saved to: $PREDICTIONS_FILE"
echo ""

# ============================================================================
# 步骤 2: 使用共享评估脚本计算指标
# ============================================================================
echo "📊 Step 2: Computing evaluation metrics..."
echo ""

# 提取 ground truth 和 predictions
python -c "
import json

# 读取验证集（ground truth）
with open('$VAL_DATASET', 'r') as f:
    val_data = [json.loads(line) for line in f]

# 读取预测结果
with open('$PREDICTIONS_FILE', 'r') as f:
    pred_data = [json.loads(line) for line in f]

# 提取文本
gold_texts = []
pred_texts = []

for val_item, pred_item in zip(val_data, pred_data):
    # Ground truth: assistant 消息
    gold = val_item['messages'][-1]['content']
    gold_texts.append(gold)

    # Prediction: 模型输出
    pred = pred_item.get('response', '')
    pred_texts.append(pred)

# 保存为文本文件
with open('$OUTPUT_DIR/gold.txt', 'w') as f:
    f.write('\n'.join(gold_texts))

with open('$OUTPUT_DIR/pred.txt', 'w') as f:
    f.write('\n'.join(pred_texts))

print(f'✓ Extracted {len(gold_texts)} samples')
"

# 使用共享评估脚本
python -m src.common.evaluate \
    "$OUTPUT_DIR/gold.txt" \
    "$OUTPUT_DIR/pred.txt" \
    --output "$OUTPUT_DIR/metrics.json"

echo ""
echo "=========================================="
echo "✅ Evaluation completed!"
echo "=========================================="
echo ""
echo "📁 Results:"
echo "  - Predictions: $PREDICTIONS_FILE"
echo "  - Gold/Pred texts: $OUTPUT_DIR/{gold,pred}.txt"
echo "  - Metrics: $OUTPUT_DIR/metrics.json"
echo ""
echo "📊 View metrics:"
echo "  cat $OUTPUT_DIR/metrics.json | python -m json.tool"
echo ""

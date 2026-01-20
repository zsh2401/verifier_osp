#!/usr/bin/env python3
"""
Qwen3-VL-4B Verifier 评估脚本
使用 MS-SWIFT 推理结果计算评估指标
"""

import json
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, '/root/autodl-tmp/verifier')

from src.common.metrics import compute_all_metrics

def main():
    # 推理结果文件路径
    infer_result = "checkpoints/qwen3_vl_4b_verifier/v1-20251209-215532/checkpoint-80/infer_result/20251210-003129.jsonl"
    output_dir = "results/qwen3_vl_4b_verifier"

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 50)
    print("📊 Qwen3-VL-4B Verifier Evaluation")
    print("=" * 50)
    print(f"✓ Inference result: {infer_result}")
    print(f"✓ Output directory: {output_dir}")
    print()

    # 读取推理结果
    print("📝 Loading inference results...")
    predictions = []
    ground_truths = []

    with open(infer_result, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            predictions.append(data['response'])
            ground_truths.append(data['labels'])

    print(f"✓ Loaded {len(predictions)} samples")
    print()

    # 保存为文本文件
    gold_file = os.path.join(output_dir, "gold.txt")
    pred_file = os.path.join(output_dir, "pred.txt")

    with open(gold_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(ground_truths))

    with open(pred_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(predictions))

    print("📊 Computing evaluation metrics...")
    print()

    # 计算评估指标
    metrics = compute_all_metrics(ground_truths, predictions)

    # 保存指标
    metrics_file = os.path.join(output_dir, "metrics.json")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # 打印结果
    print("=" * 50)
    print("✅ Evaluation Results")
    print("=" * 50)
    print()
    print("📈 Structured Metrics:")
    print(f"  Precision: {metrics['structured']['overall']['precision']:.2%}")
    print(f"  Recall:    {metrics['structured']['overall']['recall']:.2%}")
    print(f"  F1 Score:  {metrics['structured']['overall']['f1']:.2%}")
    print()

    if 'semantic' in metrics:
        if 'bertscore' in metrics['semantic']:
            print("📊 BERTScore:")
            print(f"  Precision: {metrics['semantic']['bertscore']['precision']:.2%}")
            print(f"  Recall:    {metrics['semantic']['bertscore']['recall']:.2%}")
            print(f"  F1 Score:  {metrics['semantic']['bertscore']['f1']:.2%}")
            print()

        if 'rougeL' in metrics['semantic']:
            print("📝 ROUGE-L:")
            print(f"  Precision: {metrics['semantic']['rougeL']['precision']:.2%}")
            print(f"  Recall:    {metrics['semantic']['rougeL']['recall']:.2%}")
            print(f"  F1 Score:  {metrics['semantic']['rougeL']['f1']:.2%}")
            print()

    print("=" * 50)
    print("📁 Results saved to:")
    print(f"  - Metrics: {metrics_file}")
    print(f"  - Gold/Pred: {gold_file}, {pred_file}")
    print("=" * 50)

if __name__ == "__main__":
    main()
